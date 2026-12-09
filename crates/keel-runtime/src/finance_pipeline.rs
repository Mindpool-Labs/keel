//! The `finance-extract-v1` inference and verification pipeline.
//!
//! Order of checks:
//! 1. pack identity, schema version, and deployment policy intersection (`min(pack, policy)`),
//! 2. document byte limit and allowed `doc_type` check (refusal before any backend call),
//! 3. prompt rendering (`public_prefix` = static `system_prompt` ONLY; zero document bytes in cache),
//! 4. backend generation,
//! 5. strict `ModelFinanceOutput` JSON parsing (malformed -> `abstain(model_output_malformed)`),
//! 6. `non_quote_token_logprob_exp_v1` `score_bp` computation & mandatory `score_bp >= min_score_bp` gate,
//! 7. deterministic `{value, anchor, quote}` -> `ByteSpan` resolution,
//! 8. deterministic `keel-finance` validation (`validate_extraction`).

use std::collections::BTreeSet;

use keel_core::error::CoreError;
use keel_core::finance::{
    FinanceAbstainReasonCode, FinanceDocType, FinanceRefuseReasonCode, KeelFinanceExtractRequestV1,
    KeelFinancePolicyV1, KeelFinanceResponseV1,
};
use keel_core::limits::{FINANCE_PACK_ID, MAX_SCORE_BP, SCHEMA_VERSION};
use keel_core::wire::PackKind;
use keel_finance::{
    resolve_model_extraction, validate_extraction, validate_finance_policy, ModelFinanceOutput,
};
use serde_json::json;

use crate::error::RuntimeError;
use crate::output::{score_bp_from_logprobs, ModelRawOutput};
use crate::pack::FinancePackManifestV1;
use crate::pipeline::{GenerateConfig, GenerationBounds, GeneratorBackend};
use crate::prompt::RenderedPrompt;

/// Intersects the deployment policy with the verified pack manifest.
///
/// Fails closed if `policy` exceeds any pack bound or requests doc types or
/// currencies outside the pack's allowlist, or if the intersection is empty.
///
/// # Errors
///
/// Returns [`CoreError`] when the policy is invalid or incompatible with `pack`.
pub fn effective_finance_policy(
    pack: &FinancePackManifestV1,
    policy: &KeelFinancePolicyV1,
) -> Result<KeelFinancePolicyV1, CoreError> {
    validate_finance_policy(policy)?;
    if policy.pack_id != pack.pack_id() || policy.pack_kind != pack.pack_kind() {
        return Err(CoreError::new("policy_pack_mismatch"));
    }

    let allowed_doc_types: Vec<FinanceDocType> = policy
        .allowed_doc_types
        .iter()
        .copied()
        .filter(|dt| pack.accepted_doc_types().contains(dt))
        .collect();
    if allowed_doc_types.is_empty() || allowed_doc_types.len() != policy.allowed_doc_types.len() {
        return Err(CoreError::new("policy_doc_types_outside_pack"));
    }

    let pack_currencies: BTreeSet<&str> = pack
        .allowed_currencies()
        .iter()
        .map(String::as_str)
        .collect();
    let allowed_currencies: Vec<String> = policy
        .allowed_currencies
        .iter()
        .filter(|c| pack_currencies.contains(c.as_str()))
        .cloned()
        .collect();
    if allowed_currencies.is_empty() || allowed_currencies.len() != policy.allowed_currencies.len()
    {
        return Err(CoreError::new("policy_currencies_outside_pack"));
    }

    if policy.max_document_bytes > pack.max_document_bytes()
        || policy.max_line_items > pack.max_line_items()
        || policy.max_total_statement_lines > pack.max_total_statement_lines()
    {
        return Err(CoreError::new("policy_exceeds_pack_limits"));
    }

    Ok(KeelFinancePolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: pack.pack_id().to_owned(),
        pack_kind: PackKind::FinanceExtract,
        allowed_doc_types,
        allowed_currencies,
        max_document_bytes: policy.max_document_bytes.min(pack.max_document_bytes()),
        max_line_items: policy.max_line_items.min(pack.max_line_items()),
        max_total_statement_lines: policy
            .max_total_statement_lines
            .min(pack.max_total_statement_lines()),
    })
}

/// Renders the `keel-finance-json-v1` prompt.
///
/// `public_prefix` contains ONLY the verified static `pack.system_prompt()`.
/// `document_text` is confined strictly to `private_suffix` and never enters
/// any shared prefix cache.
///
/// # Errors
///
/// Returns [`RuntimeError::Prompt`] if JSON encoding fails.
pub fn render_finance_prompt(
    pack: &FinancePackManifestV1,
    effective: &KeelFinancePolicyV1,
    request: &KeelFinanceExtractRequestV1,
) -> Result<RenderedPrompt, RuntimeError> {
    let payload = json!({
        "prompt_format": pack.prompt_format(),
        "doc_type": request.doc_type,
        "allowed_currencies": effective.allowed_currencies,
        "document_text": request.document_text,
    });
    let payload_json = serde_json::to_string(&payload)
        .map_err(|_| RuntimeError::Prompt("finance_prompt_encode_failed"))?;
    let system_segment = format!("system\n{}", pack.system_prompt());
    let payload_segment = format!("user\n{payload_json}");
    Ok(RenderedPrompt::from_segments(
        pack.pack_id(),
        system_segment,
        payload_segment,
    ))
}

/// Builds a byte mask marking interiors of JSON string values for keys
/// `"value"`, `"status"`, and `"reason_code"` as `true` (and excluding
/// `"anchor"` and `"quote"` interiors).
#[must_use]
pub fn build_non_quote_byte_mask(text: &str) -> Vec<bool> {
    let bytes = text.as_bytes();
    let mut mask = vec![false; bytes.len()];
    let mut i = 0;
    let mut last_key: Option<String> = None;
    let mut expect_value = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            let str_start = i + 1;
            let mut j = str_start;
            let mut escaped = false;
            while j < bytes.len() {
                let c = bytes[j];
                if escaped {
                    escaped = false;
                } else if c == b'\\' {
                    escaped = true;
                } else if c == b'"' {
                    break;
                }
                j += 1;
            }
            let str_end = j;
            let mut k = str_end + 1;
            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            let is_key = k < bytes.len() && bytes[k] == b':';
            if is_key {
                if let Ok(key) = std::str::from_utf8(&bytes[str_start..str_end]) {
                    last_key = Some(key.to_owned());
                } else {
                    last_key = None;
                }
                expect_value = true;
            } else if expect_value {
                if matches!(
                    last_key.as_deref(),
                    Some("value" | "status" | "reason_code")
                ) {
                    for slot in &mut mask[str_start..str_end] {
                        *slot = true;
                    }
                }
                expect_value = false;
                last_key = None;
            }
            i = if str_end < bytes.len() {
                str_end + 1
            } else {
                bytes.len()
            };
        } else {
            if matches!(b, b',' | b'}' | b']') {
                expect_value = false;
                last_key = None;
            }
            i += 1;
        }
    }

    mask
}

/// Computes `non_quote_token_logprob_exp_v1` strictly over generated tokens
/// overlapping JSON `"value"`, `"status"`, and `"reason_code"` string interiors.
///
/// Returns `None` when logprobs are empty/invalid or when zero tokens overlap
/// non-quote target fields (triggering mandatory `Abstain(LowConfidence)`).
#[must_use]
pub fn score_bp_non_quote(text: &str, token_logprobs: &[f64]) -> Option<u16> {
    if text.is_empty()
        || token_logprobs.is_empty()
        || token_logprobs.iter().any(|lp| !lp.is_finite() || *lp > 0.0)
    {
        return None;
    }
    let mask = build_non_quote_byte_mask(text);
    let n = token_logprobs.len();
    let len = mask.len();
    let mut selected = Vec::with_capacity(n);

    for (idx, &lp) in token_logprobs.iter().enumerate() {
        let start = idx * len / n;
        let end = ((idx + 1) * len / n).max(start + 1).min(len);
        if mask[start..end].iter().any(|&flag| flag) {
            selected.push(lp);
        }
    }

    if selected.is_empty() {
        return None;
    }
    score_bp_from_logprobs(&selected)
}

fn parse_model_finance_output(raw: &ModelRawOutput) -> Option<ModelFinanceOutput> {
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
    serde_json::from_str::<ModelFinanceOutput>(&raw.text).ok()
}

fn refuse(
    doc_type: FinanceDocType,
    reason_code: FinanceRefuseReasonCode,
    config: &GenerateConfig,
) -> KeelFinanceResponseV1 {
    KeelFinanceResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        provenance: config.provenance.clone(),
    }
}

fn abstain(
    doc_type: FinanceDocType,
    reason_code: FinanceAbstainReasonCode,
    score_bp: u16,
    config: &GenerateConfig,
) -> KeelFinanceResponseV1 {
    KeelFinanceResponseV1::Abstain {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        score_bp,
        provenance: config.provenance.clone(),
    }
}

fn check_config(pack: &FinancePackManifestV1, config: &GenerateConfig) -> Result<(), RuntimeError> {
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

/// Runs the full `finance-extract-v1` extraction and deterministic verification pipeline.
///
/// # Errors
///
/// Returns [`RuntimeError`] for pack/policy/config faults or backend failures.
pub fn generate_finance<B: GeneratorBackend>(
    backend: &mut B,
    pack: &FinancePackManifestV1,
    policy: &KeelFinancePolicyV1,
    request: &KeelFinanceExtractRequestV1,
    config: &GenerateConfig,
) -> Result<KeelFinanceResponseV1, RuntimeError> {
    check_config(pack, config)?;
    if request.schema_version != SCHEMA_VERSION {
        return Err(RuntimeError::InvalidRequest(CoreError::new(
            "unsupported_schema_version",
        )));
    }
    if request.pack_id != FINANCE_PACK_ID || request.pack_id != pack.pack_id() {
        return Err(RuntimeError::PackMismatch);
    }
    if request.document_text.is_empty() {
        return Err(RuntimeError::InvalidRequest(CoreError::new(
            "document_text_empty",
        )));
    }

    let effective = effective_finance_policy(pack, policy).map_err(RuntimeError::InvalidRequest)?;

    if request.document_text.len() > effective.max_document_bytes {
        return Ok(refuse(
            request.doc_type,
            FinanceRefuseReasonCode::ResourceLimitExceeded,
            config,
        ));
    }
    if !effective.allowed_doc_types.contains(&request.doc_type) {
        return Ok(refuse(
            request.doc_type,
            FinanceRefuseReasonCode::UnsupportedDocumentType,
            config,
        ));
    }

    let rendered = render_finance_prompt(pack, &effective, request)?;
    let bounds = GenerationBounds {
        max_input_tokens: pack.max_input_tokens(),
        max_output_tokens: pack.max_output_tokens(),
    };
    let raw = backend.generate_raw(&rendered, bounds)?;

    let Some(parsed) = parse_model_finance_output(&raw) else {
        return Ok(abstain(
            request.doc_type,
            FinanceAbstainReasonCode::ModelOutputMalformed,
            0,
            config,
        ));
    };

    // Mandatory calibrated confidence gate (Spec 01 §2.5).
    let Some(score_bp) = score_bp_non_quote(&raw.text, &raw.token_logprobs) else {
        return Ok(abstain(
            request.doc_type,
            FinanceAbstainReasonCode::LowConfidence,
            0,
            config,
        ));
    };

    match parsed {
        ModelFinanceOutput::Abstain { reason_code } => {
            if matches!(
                reason_code,
                FinanceAbstainReasonCode::LowConfidence
                    | FinanceAbstainReasonCode::ModelOutputMalformed
            ) {
                return Ok(abstain(
                    request.doc_type,
                    FinanceAbstainReasonCode::ModelOutputMalformed,
                    0,
                    config,
                ));
            }
            Ok(abstain(request.doc_type, reason_code, score_bp, config))
        }
        ModelFinanceOutput::Extract { extraction } => {
            if score_bp < config.min_score_bp {
                return Ok(abstain(
                    request.doc_type,
                    FinanceAbstainReasonCode::LowConfidence,
                    score_bp,
                    config,
                ));
            }
            let resolved = match resolve_model_extraction(&request.document_text, &extraction) {
                Ok(r) => r,
                Err(reason) => return Ok(refuse(request.doc_type, reason, config)),
            };
            match validate_extraction(
                &effective,
                request.doc_type,
                &request.document_text,
                &resolved,
            ) {
                Ok(verification) => Ok(KeelFinanceResponseV1::Extract {
                    schema_version: SCHEMA_VERSION,
                    doc_type: request.doc_type,
                    extraction: Box::new(resolved),
                    verification,
                    score_bp,
                    provenance: config.provenance.clone(),
                }),
                Err(reason) => Ok(refuse(request.doc_type, reason, config)),
            }
        }
    }
}
