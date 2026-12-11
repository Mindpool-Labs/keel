//! The `gov-foia-cui-v1` inference and verification pipeline (Spec 04 §1 Goal 4).
//!
//! Order of checks:
//! 1. Stage 0 (`Stage0ExtractRequest` already verified for UTF-8, duplicate keys, depth, shape),
//! 2. `FoiaGenerateConfig` and immutable `FoiaEffectivePolicy` checks,
//! 3. **Stage A pre-inference input gate (`pre_validate_foia_document`)** — runs strictly BEFORE
//!    prompt rendering, tokenization, or model inference (0 tokenizer and 0 inference calls on any
//!    Stage A refusal),
//! 4. Prompt rendering (`public_prefix` = static `system_prompt` ONLY; zero caller bytes in cache),
//! 5. Greedy backend generation (`temperature = 0.0`; `InputTooLong` after tokenization ->
//!    `Refuse(resource_limit_exceeded)` with 0 inference calls),
//! 6. Truncation check + Stage B2 deterministic output parse, `{value, anchor, quote}` resolution,
//!    exact equality binding against the Stage A `ValidatedFoiaDocument`, and
//!    `FoiaCuiTriagePackageV1` synthesis,
//! 7. Mandatory calibrated confidence gate (`non_quote_token_logprob_exp_v1`,
//!    `score_bp >= min_score_bp`; missing or uncomputable -> `Abstain(low_confidence)`).

use keel_core::error::CoreError;
use keel_core::foia::{
    FoiaAbstainReasonCode, FoiaDocType, FoiaPiiFloorPolicy, FoiaProvenance, FoiaRefuseReasonCode,
    KeelFoiaExtractRequestV1, KeelFoiaPolicyV1, KeelFoiaResponseV1,
};
use keel_core::limits::{MAX_SCORE_BP, SCHEMA_VERSION};
use keel_core::wire::PackKind;
use keel_foia::{
    pre_validate_foia_document, validate_model_foia_output, FoiaEffectivePolicy, FoiaPolicyError,
    ModelFoiaOutcome, Stage0ExtractRequest,
};
use serde_json::json;

use crate::error::RuntimeError;
use crate::finance_pipeline::score_bp_non_quote;
use crate::pack::FoiaPackManifestV1;
use crate::pipeline::{GenerationBounds, GeneratorBackend};
use crate::prompt::RenderedPrompt;
use crate::verify::FoiaAcceptanceManifestV1;

/// Generation configuration for `gov-foia-cui-v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoiaGenerateConfig {
    pub min_score_bp: u16,
    pub provenance: FoiaProvenance,
}

const fn policy_error_code(error: FoiaPolicyError) -> &'static str {
    match error {
        FoiaPolicyError::AllowedDocTypesNotAccepted => "policy_doc_types_outside_pack",
        other => other.code(),
    }
}

/// Derives the immutable startup effective policy for `gov-foia-cui-v1`.
///
/// Intersects `policy` against `pack` and (when present) `acceptance`, enforcing
/// `allowed_doc_types ⊆ pack ∩ acceptance`, `StrictNoRawPiiNoClassified`, and
/// `min(pack, policy)` bounds.
///
/// # Errors
///
/// Returns [`CoreError`] when the policy violates any closed bound or subset rule.
pub fn effective_foia_policy(
    pack: &FoiaPackManifestV1,
    acceptance: Option<&FoiaAcceptanceManifestV1>,
    policy: &KeelFoiaPolicyV1,
) -> Result<KeelFoiaPolicyV1, CoreError> {
    let acceptance_doc_types = acceptance.map_or(pack.accepted_doc_types(), |a| {
        a.accepted_doc_types.as_slice()
    });
    let eff = FoiaEffectivePolicy::derive_effective(
        pack.accepted_doc_types(),
        acceptance_doc_types,
        policy,
        pack.max_document_bytes(),
        pack.max_items_per_section(),
    )
    .map_err(|e| CoreError::new(policy_error_code(e)))?;

    Ok(KeelFoiaPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: pack.pack_id().to_owned(),
        pack_kind: PackKind::GovFoiaCui,
        allowed_doc_types: eff.allowed_doc_types().to_vec(),
        pii_floor_policy: FoiaPiiFloorPolicy::StrictNoRawPiiNoClassified,
        max_document_bytes: eff.max_document_bytes(),
        max_items_per_section: eff.max_items_per_section(),
    })
}

/// Renders the `keel-foia-json-v1` prompt.
///
/// `public_prefix` contains ONLY the authenticated static `pack.system_prompt()`.
/// `document_text` is confined strictly to `private_suffix` and never enters
/// any shared prefix cache.
///
/// # Errors
///
/// Returns [`RuntimeError::Prompt`] if JSON encoding fails.
pub fn render_foia_prompt(
    pack: &FoiaPackManifestV1,
    request: &KeelFoiaExtractRequestV1,
) -> Result<RenderedPrompt, RuntimeError> {
    let payload = json!({
        "doc_type": request.doc_type,
        "document_text": request.document_text,
        "prompt_format": pack.prompt_format(),
    });
    let payload_json = serde_json::to_string(&payload)
        .map_err(|_| RuntimeError::Prompt("foia_prompt_encode_failed"))?;
    let system_segment = format!("system\n{}", pack.system_prompt());
    let payload_segment = format!("user\n{payload_json}");
    Ok(RenderedPrompt::from_segments(
        pack.pack_id(),
        system_segment,
        payload_segment,
    ))
}

fn check_foia_config(
    pack: &FoiaPackManifestV1,
    config: &FoiaGenerateConfig,
) -> Result<(), RuntimeError> {
    if config.min_score_bp == 0 || config.min_score_bp > MAX_SCORE_BP {
        return Err(RuntimeError::InvalidConfig("min_score_bp_out_of_range"));
    }
    if config.provenance.pack_id != pack.pack_id() {
        return Err(RuntimeError::InvalidConfig("provenance_pack_mismatch"));
    }
    Ok(())
}

fn refuse(
    doc_type: FoiaDocType,
    reason_code: FoiaRefuseReasonCode,
    config: &FoiaGenerateConfig,
) -> KeelFoiaResponseV1 {
    KeelFoiaResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        provenance: config.provenance.clone(),
    }
}

fn abstain(
    doc_type: FoiaDocType,
    reason_code: FoiaAbstainReasonCode,
    score_bp: Option<u16>,
    config: &FoiaGenerateConfig,
) -> KeelFoiaResponseV1 {
    KeelFoiaResponseV1::Abstain {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        score_bp,
        provenance: config.provenance.clone(),
    }
}

/// Runs the full `gov-foia-cui-v1` Stage A pre-inference gate, model extraction,
/// Stage B2 deterministic binding/synthesis, and calibrated confidence gate.
///
/// Any Stage A failure returns `Refuse` immediately with **zero** backend calls,
/// so the tokenizer and the runtime never see the request.
///
/// # Errors
///
/// Returns [`RuntimeError`] for pack/policy/config faults or backend failures.
pub fn generate_foia<B: GeneratorBackend>(
    backend: &mut B,
    pack: &FoiaPackManifestV1,
    policy: &KeelFoiaPolicyV1,
    request: &Stage0ExtractRequest,
    config: &FoiaGenerateConfig,
) -> Result<KeelFoiaResponseV1, RuntimeError> {
    check_foia_config(pack, config)?;
    let req = request.as_ref();
    let effective = FoiaEffectivePolicy::derive_effective(
        pack.accepted_doc_types(),
        pack.accepted_doc_types(),
        policy,
        pack.max_document_bytes(),
        pack.max_items_per_section(),
    )
    .map_err(|_| RuntimeError::InvalidRequest(CoreError::new("policy_invalid")))?;

    // Stage A: complete deterministic pre-inference gate (0 tokenizer/runtime calls on failure).
    let validated = match pre_validate_foia_document(&effective, req.doc_type, &req.document_text) {
        Ok(v) => v,
        Err(reason_code) => return Ok(refuse(req.doc_type, reason_code, config)),
    };

    // Stage B2 Step 2: render public-prefix/private-suffix prompt, enforce the
    // input token budget, and run greedy inference.
    let rendered = render_foia_prompt(pack, req)?;
    let bounds = GenerationBounds {
        max_input_tokens: pack.max_input_tokens(),
        max_output_tokens: pack.max_output_tokens(),
    };
    let raw = match backend.generate_raw(&rendered, bounds) {
        Ok(raw) => raw,
        Err(RuntimeError::InputTooLong { .. }) => {
            return Ok(refuse(
                req.doc_type,
                FoiaRefuseReasonCode::ResourceLimitExceeded,
                config,
            ));
        }
        Err(err) => return Err(err),
    };

    // Stage B2 Step 3: truncated output is malformed by construction.
    if raw.truncated {
        return Ok(abstain(
            req.doc_type,
            FoiaAbstainReasonCode::ModelOutputMalformed,
            None,
            config,
        ));
    }

    let computed_score = score_bp_non_quote(&raw.text, &raw.token_logprobs);

    // Stage B2 Steps 3-4: strict parse, span resolution, exact binding, package synthesis.
    match validate_model_foia_output(&validated, raw.text.as_bytes()) {
        ModelFoiaOutcome::Abstain(FoiaAbstainReasonCode::ModelAbstained) => Ok(abstain(
            req.doc_type,
            FoiaAbstainReasonCode::ModelAbstained,
            computed_score,
            config,
        )),
        ModelFoiaOutcome::Abstain(code) => Ok(abstain(req.doc_type, code, None, config)),
        ModelFoiaOutcome::Refuse(code) => Ok(refuse(req.doc_type, code, config)),
        ModelFoiaOutcome::Extract(verified) => {
            // Stage B2 Step 5: mandatory calibrated confidence gate.
            let Some(score_bp) = computed_score.filter(|bp| *bp <= MAX_SCORE_BP) else {
                return Ok(abstain(
                    req.doc_type,
                    FoiaAbstainReasonCode::LowConfidence,
                    None,
                    config,
                ));
            };
            if score_bp < config.min_score_bp {
                return Ok(abstain(
                    req.doc_type,
                    FoiaAbstainReasonCode::LowConfidence,
                    Some(score_bp),
                    config,
                ));
            }
            // Stage B2 Step 6: verified extract.
            let verified = *verified;
            Ok(KeelFoiaResponseV1::Extract {
                schema_version: SCHEMA_VERSION,
                doc_type: req.doc_type,
                extraction: verified.extraction,
                triage_package: verified.triage_package,
                verification: verified.verification,
                score_bp: Some(score_bp),
                provenance: config.provenance.clone(),
            })
        }
    }
}
