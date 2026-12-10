//! The `healthcare-fhir-v1` inference and verification pipeline (Spec 03 §1 Goal 4).
//!
//! Order of checks:
//! 1. Stage 0 (`Stage0ExtractRequest` already verified for UTF-8, duplicate keys, depth, shape),
//! 2. `FhirGenerateConfig` and immutable `FhirEffectivePolicy` checks,
//! 3. **Stage A pre-inference input gate (`pre_validate_fhir_document`)** — runs strictly BEFORE
//!    prompt rendering, tokenization, or model inference (0 backend calls on any Stage A refusal),
//! 4. Prompt rendering (`public_prefix` = static `system_prompt` ONLY; zero caller bytes in cache),
//! 5. Greedy backend generation (`temperature = 0.0`, `InputTooLong` -> `Refuse(ResourceLimitExceeded)`),
//! 6. Truncation check + Stage B2 deterministic output parse, `{value, anchor, quote}` resolution,
//!    exact equality binding against the Stage A `ValidatedFhirDocument`, and FHIR R4 Bundle synthesis,
//! 7. Mandatory calibrated confidence gate (`non_quote_token_logprob_exp_v1`, `score_bp >= min_score_bp`).

use keel_core::error::CoreError;
use keel_core::fhir::{
    FhirAbstainReasonCode, FhirDocType, FhirProvenance, FhirRefuseReasonCode, IdentifierPolicy,
    KeelFhirExtractRequestV1, KeelFhirPolicyV1, KeelFhirResponseV1,
};
use keel_core::limits::{FHIR_VERSION, MAX_SCORE_BP, SCHEMA_VERSION};
use keel_core::wire::PackKind;
use keel_fhir::{
    pre_validate_fhir_document, validate_model_fhir_output, FhirEffectivePolicy, ModelFhirOutcome,
    Stage0ExtractRequest,
};
use serde_json::json;

use crate::error::RuntimeError;
use crate::finance_pipeline::score_bp_non_quote;
use crate::pack::FhirPackManifestV1;
use crate::pipeline::{GenerationBounds, GeneratorBackend};
use crate::prompt::RenderedPrompt;
use crate::verify::FhirAcceptanceManifestV1;

/// Generation configuration for `healthcare-fhir-v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FhirGenerateConfig {
    pub min_score_bp: u16,
    pub provenance: FhirProvenance,
}

/// Derives the immutable startup effective policy for `healthcare-fhir-v1`.
///
/// Intersects `policy` against `pack` and (when present) `acceptance`, enforcing
/// `allowed_doc_types ⊆ pack ∩ acceptance`, `StrictNoDirectIdentifiers`, and
/// `min(pack, policy)` bounds.
///
/// # Errors
///
/// Returns [`CoreError`] when the policy violates any closed bound or subset rule.
pub fn effective_fhir_policy(
    pack: &FhirPackManifestV1,
    acceptance: Option<&FhirAcceptanceManifestV1>,
    policy: &KeelFhirPolicyV1,
) -> Result<KeelFhirPolicyV1, CoreError> {
    let eff = FhirEffectivePolicy::derive_effective(
        pack.accepted_doc_types(),
        acceptance.map(|a| a.accepted_doc_types.as_slice()),
        policy,
        pack.max_document_bytes(),
        pack.max_items_per_section(),
    )
    .map_err(|e| {
        CoreError::new(match e {
            keel_fhir::FhirPolicyError::UnsupportedSchemaVersion => "unsupported_schema_version",
            keel_fhir::FhirPolicyError::UnsupportedPackId => "unsupported_pack_id",
            keel_fhir::FhirPolicyError::PackKindMismatch => "pack_kind_mismatch",
            keel_fhir::FhirPolicyError::AllowedDocTypesEmpty => "allowed_doc_types_empty",
            keel_fhir::FhirPolicyError::AllowedDocTypesDuplicate => "allowed_doc_types_duplicate",
            keel_fhir::FhirPolicyError::AllowedDocTypesNotAccepted => {
                "policy_doc_types_outside_pack"
            }
            keel_fhir::FhirPolicyError::MaxDocumentBytesOutOfRange => {
                "max_document_bytes_out_of_range"
            }
            keel_fhir::FhirPolicyError::MaxItemsPerSectionOutOfRange => {
                "max_items_per_section_out_of_range"
            }
        })
    })?;

    Ok(KeelFhirPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: pack.pack_id().to_owned(),
        pack_kind: PackKind::HealthcareFhir,
        allowed_doc_types: eff.allowed_doc_types().to_vec(),
        identifier_policy: IdentifierPolicy::StrictNoDirectIdentifiers,
        max_document_bytes: eff.max_document_bytes(),
        max_items_per_section: eff.max_items_per_section(),
    })
}

/// Renders the `keel-fhir-json-v1` prompt.
///
/// `public_prefix` contains ONLY the authenticated static `pack.system_prompt()`.
/// `document_text` is confined strictly to `private_suffix` and never enters
/// any shared prefix cache. Matches `tools/train_fhir_specialist.py` byte for byte.
///
/// # Errors
///
/// Returns [`RuntimeError::Prompt`] if JSON encoding fails.
pub fn render_fhir_prompt(
    pack: &FhirPackManifestV1,
    request: &KeelFhirExtractRequestV1,
) -> Result<RenderedPrompt, RuntimeError> {
    let payload = json!({
        "doc_type": request.doc_type,
        "document_text": request.document_text,
        "prompt_format": pack.prompt_format(),
    });
    let payload_json = serde_json::to_string(&payload)
        .map_err(|_| RuntimeError::Prompt("fhir_prompt_encode_failed"))?;
    let system_segment = format!("system\n{}", pack.system_prompt());
    let payload_segment = format!("user\n{payload_json}");
    Ok(RenderedPrompt::from_segments(
        pack.pack_id(),
        system_segment,
        payload_segment,
    ))
}

fn check_fhir_config(
    pack: &FhirPackManifestV1,
    config: &FhirGenerateConfig,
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
    doc_type: FhirDocType,
    reason_code: FhirRefuseReasonCode,
    config: &FhirGenerateConfig,
) -> KeelFhirResponseV1 {
    KeelFhirResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        provenance: config.provenance.clone(),
    }
}

fn abstain(
    doc_type: FhirDocType,
    reason_code: FhirAbstainReasonCode,
    score_bp: Option<u16>,
    config: &FhirGenerateConfig,
) -> KeelFhirResponseV1 {
    KeelFhirResponseV1::Abstain {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        score_bp,
        provenance: config.provenance.clone(),
    }
}

/// Runs the full `healthcare-fhir-v1` Stage A pre-inference gate, model extraction,
/// Stage B2 deterministic binding/synthesis, and calibrated confidence gate.
///
/// Any Stage A failure returns `Refuse` immediately with **zero** backend calls.
///
/// # Errors
///
/// Returns [`RuntimeError`] for pack/policy/config faults or backend failures.
pub fn generate_fhir<B: GeneratorBackend>(
    backend: &mut B,
    pack: &FhirPackManifestV1,
    policy: &KeelFhirPolicyV1,
    request: &Stage0ExtractRequest,
    config: &FhirGenerateConfig,
) -> Result<KeelFhirResponseV1, RuntimeError> {
    check_fhir_config(pack, config)?;
    let req = request.as_ref();
    let effective = FhirEffectivePolicy::derive_effective(
        pack.accepted_doc_types(),
        None,
        policy,
        pack.max_document_bytes(),
        pack.max_items_per_section(),
    )
    .map_err(|_| RuntimeError::InvalidRequest(CoreError::new("policy_invalid")))?;

    // Stage A: complete deterministic pre-inference gate (0 tokenizer/runtime calls on failure).
    let validated = match pre_validate_fhir_document(&effective, req.doc_type, &req.document_text) {
        Ok(v) => v,
        Err(reason_code) => return Ok(refuse(req.doc_type, reason_code, config)),
    };

    // Stage B2 Step 2: render public-prefix/private-suffix prompt & run greedy inference.
    let rendered = render_fhir_prompt(pack, req)?;
    let bounds = GenerationBounds {
        max_input_tokens: pack.max_input_tokens(),
        max_output_tokens: pack.max_output_tokens(),
    };
    let raw = match backend.generate_raw(&rendered, bounds) {
        Ok(raw) => raw,
        Err(RuntimeError::InputTooLong { .. }) => {
            return Ok(refuse(
                req.doc_type,
                FhirRefuseReasonCode::ResourceLimitExceeded,
                config,
            ));
        }
        Err(err) => return Err(err),
    };

    // Stage B2 Step 3: truncated or malformed model output -> Abstain(ModelOutputMalformed).
    if raw.truncated {
        return Ok(abstain(
            req.doc_type,
            FhirAbstainReasonCode::ModelOutputMalformed,
            None,
            config,
        ));
    }

    let computed_score = score_bp_non_quote(&raw.text, &raw.token_logprobs);

    // Stage B2 Steps 3-4: strict parse, span resolution, exact binding, FHIR R4 Bundle synthesis.
    match validate_model_fhir_output(&validated, raw.text.as_bytes()) {
        ModelFhirOutcome::Abstain(FhirAbstainReasonCode::ModelAbstained) => Ok(abstain(
            req.doc_type,
            FhirAbstainReasonCode::ModelAbstained,
            computed_score,
            config,
        )),
        ModelFhirOutcome::Abstain(code) => Ok(abstain(req.doc_type, code, None, config)),
        ModelFhirOutcome::Refuse(code) => Ok(refuse(req.doc_type, code, config)),
        ModelFhirOutcome::Extract(verified) => {
            // Stage B2 Step 5: mandatory calibrated confidence gate.
            let Some(score_bp) = computed_score else {
                return Ok(abstain(
                    req.doc_type,
                    FhirAbstainReasonCode::LowConfidence,
                    None,
                    config,
                ));
            };
            if score_bp < config.min_score_bp {
                return Ok(abstain(
                    req.doc_type,
                    FhirAbstainReasonCode::LowConfidence,
                    Some(score_bp),
                    config,
                ));
            }
            // Stage B2 Step 6: verified extract.
            Ok(KeelFhirResponseV1::Extract {
                schema_version: SCHEMA_VERSION,
                doc_type: req.doc_type,
                fhir_version: FHIR_VERSION.to_owned(),
                extraction: Box::new(verified.extraction),
                fhir_bundle: Box::new(verified.fhir_bundle),
                verification: verified.verification,
                score_bp: Some(score_bp),
                provenance: config.provenance.clone(),
            })
        }
    }
}
