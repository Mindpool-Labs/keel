//! The `gov-oscal-v1` inference and verification pipeline.
//!
//! Order of checks (Spec 02 §1 Goal 3):
//! 1. pack identity, schema version, deployment policy intersection, and size/`doc_type` bounds,
//! 2. prompt rendering (`public_prefix` = static `system_prompt` ONLY; zero document bytes in cache),
//! 3. backend generation (`temperature = 0.0`, input token cap -> `Refuse(ResourceLimitExceeded)`),
//! 4. strict `ModelOscalOutput` JSON parsing (duplicate keys / positional arrays / malformed -> `Abstain(ModelOutputMalformed)`),
//! 5. explicit model `Abstain` handling,
//! 6. deterministic `{value, anchor, quote}` -> `ByteSpan` resolution and `keel-oscal` validation + OSCAL 1.1.2 synthesis,
//! 7. mandatory `non_quote_token_logprob_exp_v1` confidence gate (`score_bp >= fit.min_score_bp`).

use std::collections::BTreeSet;

use keel_core::error::CoreError;
use keel_core::limits::{GOV_OSCAL_PACK_ID, MAX_SCORE_BP, OSCAL_VERSION, SCHEMA_VERSION};
use keel_core::oscal::{
    KeelOscalExtractRequestV1, KeelOscalPolicyV1, KeelOscalResponseV1, OscalAbstainReasonCode,
    OscalDocType, OscalRefuseReasonCode,
};
use keel_core::wire::PackKind;
use keel_oscal::{
    parse_model_output, resolve_model_extraction, validate_oscal_extraction, validate_oscal_policy,
    ModelOscalOutput,
};
use serde_json::json;

use crate::error::RuntimeError;
use crate::finance_pipeline::score_bp_non_quote;
use crate::output::ModelRawOutput;
use crate::pack::OscalPackManifestV1;
use crate::pipeline::{GenerateConfig, GenerationBounds, GeneratorBackend};
use crate::prompt::RenderedPrompt;
use crate::verify::OscalAcceptanceManifestV1;

/// Intersects the deployment policy with the verified pack manifest (and optional acceptance manifest).
///
/// Fails closed if `policy` exceeds any pack bound, requests doc types outside
/// `pack.accepted_doc_types ∩ acceptance.accepted_doc_types`, requests control
/// families outside `pack.allowed_control_families`, or produces an empty intersection.
///
/// # Errors
///
/// Returns [`CoreError`] when the policy is invalid or incompatible with `pack`/`acceptance`.
pub fn effective_oscal_policy(
    pack: &OscalPackManifestV1,
    acceptance: Option<&OscalAcceptanceManifestV1>,
    policy: &KeelOscalPolicyV1,
) -> Result<KeelOscalPolicyV1, CoreError> {
    validate_oscal_policy(policy).map_err(|e| CoreError::new(e.reason()))?;
    if policy.pack_id != pack.pack_id() || policy.pack_kind != pack.pack_kind() {
        return Err(CoreError::new("policy_pack_mismatch"));
    }

    let allowed_doc_types: Vec<OscalDocType> = policy
        .allowed_doc_types
        .iter()
        .copied()
        .filter(|dt| {
            pack.accepted_doc_types().contains(dt)
                && acceptance.is_none_or(|acc| acc.accepted_doc_types.contains(dt))
        })
        .collect();
    if allowed_doc_types.is_empty() || allowed_doc_types.len() != policy.allowed_doc_types.len() {
        return Err(CoreError::new("policy_doc_types_outside_pack"));
    }

    let pack_families: BTreeSet<&str> = pack
        .allowed_control_families()
        .iter()
        .map(String::as_str)
        .collect();
    let allowed_control_families: Vec<String> = policy
        .allowed_control_families
        .iter()
        .filter(|f| pack_families.contains(f.as_str()))
        .cloned()
        .collect();
    if allowed_control_families.is_empty()
        || allowed_control_families.len() != policy.allowed_control_families.len()
    {
        return Err(CoreError::new("policy_control_families_outside_pack"));
    }

    if policy.max_document_bytes > pack.max_document_bytes()
        || policy.max_items_per_section > pack.max_items_per_section()
    {
        return Err(CoreError::new("policy_exceeds_pack_limits"));
    }

    Ok(KeelOscalPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: pack.pack_id().to_owned(),
        pack_kind: PackKind::GovOscal,
        allowed_doc_types,
        allowed_control_families,
        max_document_bytes: policy.max_document_bytes.min(pack.max_document_bytes()),
        max_items_per_section: policy
            .max_items_per_section
            .min(pack.max_items_per_section()),
    })
}

/// Renders the `keel-oscal-json-v1` prompt.
///
/// `public_prefix` contains ONLY the verified static `pack.system_prompt()`.
/// `document_text` is confined strictly to `private_suffix` and never enters
/// any shared prefix cache.
///
/// # Errors
///
/// Returns [`RuntimeError::Prompt`] if JSON encoding fails.
pub fn render_oscal_prompt(
    pack: &OscalPackManifestV1,
    effective: &KeelOscalPolicyV1,
    request: &KeelOscalExtractRequestV1,
) -> Result<RenderedPrompt, RuntimeError> {
    let payload = json!({
        "prompt_format": pack.prompt_format(),
        "doc_type": request.doc_type,
        "allowed_control_families": effective.allowed_control_families,
        "document_text": request.document_text,
    });
    let payload_json = serde_json::to_string(&payload)
        .map_err(|_| RuntimeError::Prompt("oscal_prompt_encode_failed"))?;
    let system_segment = format!("system\n{}", pack.system_prompt());
    let payload_segment = format!("user\n{payload_json}");
    Ok(RenderedPrompt::from_segments(
        pack.pack_id(),
        system_segment,
        payload_segment,
    ))
}

fn parse_raw_model_oscal_output(raw: &ModelRawOutput) -> Option<ModelOscalOutput> {
    if raw.truncated {
        return None;
    }
    if !raw
        .text
        .trim_start_matches([' ', '\t', '\n', '\r'])
        .starts_with('{')
    {
        return None;
    }
    parse_model_output(raw.text.as_bytes()).ok()
}

fn refuse(
    doc_type: OscalDocType,
    reason_code: OscalRefuseReasonCode,
    config: &GenerateConfig,
) -> KeelOscalResponseV1 {
    KeelOscalResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        provenance: config.provenance.clone(),
    }
}

fn abstain(
    doc_type: OscalDocType,
    reason_code: OscalAbstainReasonCode,
    score_bp: Option<u16>,
    config: &GenerateConfig,
) -> KeelOscalResponseV1 {
    KeelOscalResponseV1::Abstain {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        score_bp,
        provenance: config.provenance.clone(),
    }
}

fn check_config(pack: &OscalPackManifestV1, config: &GenerateConfig) -> Result<(), RuntimeError> {
    if config.min_score_bp > MAX_SCORE_BP {
        return Err(RuntimeError::InvalidConfig("min_score_bp_out_of_range"));
    }
    if config.provenance.pack_id != pack.pack_id() {
        return Err(RuntimeError::InvalidConfig("provenance_pack_mismatch"));
    }
    if config.provenance.weights_sha256.is_none() {
        return Err(RuntimeError::InvalidConfig("weights_sha256_missing"));
    }
    Ok(())
}

/// Runs the full `gov-oscal-v1` extraction, deterministic verification, and OSCAL 1.1.2 synthesis pipeline.
///
/// # Errors
///
/// Returns [`RuntimeError`] for pack/policy/config faults or backend failures.
#[allow(clippy::too_many_lines)]
pub fn generate_oscal<B: GeneratorBackend>(
    backend: &mut B,
    pack: &OscalPackManifestV1,
    policy: &KeelOscalPolicyV1,
    request: &KeelOscalExtractRequestV1,
    config: &GenerateConfig,
) -> Result<KeelOscalResponseV1, RuntimeError> {
    check_config(pack, config)?;
    if request.schema_version != SCHEMA_VERSION {
        return Err(RuntimeError::InvalidRequest(CoreError::new(
            "unsupported_schema_version",
        )));
    }
    if request.pack_id != GOV_OSCAL_PACK_ID || request.pack_id != pack.pack_id() {
        return Err(RuntimeError::PackMismatch);
    }
    if request.document_text.is_empty() {
        return Err(RuntimeError::InvalidRequest(CoreError::new(
            "document_text_empty",
        )));
    }

    let effective =
        effective_oscal_policy(pack, None, policy).map_err(RuntimeError::InvalidRequest)?;

    if request.document_text.len() > effective.max_document_bytes {
        return Ok(refuse(
            request.doc_type,
            OscalRefuseReasonCode::ResourceLimitExceeded,
            config,
        ));
    }
    if !effective.allowed_doc_types.contains(&request.doc_type) {
        return Ok(refuse(
            request.doc_type,
            OscalRefuseReasonCode::UnsupportedDocumentType,
            config,
        ));
    }

    let rendered = render_oscal_prompt(pack, &effective, request)?;
    let bounds = GenerationBounds {
        max_input_tokens: pack.max_input_tokens(),
        max_output_tokens: pack.max_output_tokens(),
    };
    let raw = match backend.generate_raw(&rendered, bounds) {
        Ok(raw) => raw,
        Err(RuntimeError::InputTooLong { .. }) => {
            return Ok(refuse(
                request.doc_type,
                OscalRefuseReasonCode::ResourceLimitExceeded,
                config,
            ));
        }
        Err(err) => return Err(err),
    };

    let Some(parsed) = parse_raw_model_oscal_output(&raw) else {
        return Ok(abstain(
            request.doc_type,
            OscalAbstainReasonCode::ModelOutputMalformed,
            None,
            config,
        ));
    };

    let computed_score = score_bp_non_quote(&raw.text, &raw.token_logprobs);

    match parsed {
        ModelOscalOutput::Abstain { reason_code } => {
            if matches!(
                reason_code,
                OscalAbstainReasonCode::LowConfidence
                    | OscalAbstainReasonCode::ModelOutputMalformed
            ) {
                return Ok(abstain(
                    request.doc_type,
                    OscalAbstainReasonCode::ModelOutputMalformed,
                    None,
                    config,
                ));
            }
            Ok(abstain(
                request.doc_type,
                reason_code,
                computed_score,
                config,
            ))
        }
        ModelOscalOutput::Extract { extraction } => {
            let resolved = match resolve_model_extraction(&request.document_text, &extraction) {
                Ok(r) => r,
                Err(reason) => return Ok(refuse(request.doc_type, reason, config)),
            };
            let (oscal_fragment, verification) = match validate_oscal_extraction(
                &effective,
                request.doc_type,
                &request.document_text,
                &resolved,
            ) {
                Ok(pair) => pair,
                Err(reason) => return Ok(refuse(request.doc_type, reason, config)),
            };

            // Mandatory calibrated confidence gate (Spec 02 §1 Goal 3 Step 5).
            let Some(score_bp) = computed_score else {
                return Ok(abstain(
                    request.doc_type,
                    OscalAbstainReasonCode::LowConfidence,
                    None,
                    config,
                ));
            };
            if score_bp < config.min_score_bp {
                return Ok(abstain(
                    request.doc_type,
                    OscalAbstainReasonCode::LowConfidence,
                    Some(score_bp),
                    config,
                ));
            }

            Ok(KeelOscalResponseV1::Extract {
                schema_version: SCHEMA_VERSION,
                doc_type: request.doc_type,
                oscal_version: OSCAL_VERSION.to_owned(),
                extraction: Box::new(resolved),
                oscal_fragment: Box::new(oscal_fragment),
                verification,
                score_bp: Some(score_bp),
                provenance: config.provenance.clone(),
            })
        }
    }
}
