//! The `generate()` pipeline shared by the CLI and the daemon.
//!
//! Order of checks:
//!
//! 1. pack identity and request schema version,
//! 2. dialect against the pack (refusal, no backend call),
//! 3. policy and schema reduction,
//! 4. prompt rendering,
//! 5. backend generation,
//! 6. strict parsing,
//! 7. deterministic validation, and only then
//! 8. the confidence threshold. Invalid confidence evidence abstains.

use keel_core::limits::{MAX_SCORE_BP, SCHEMA_VERSION};
use keel_core::reduce::{normalize_policy, reduce_schema, Reduction};
use keel_core::wire::{
    AbstainReasonCode, KeelPolicyV1, KeelSqlRequestV1, KeelSqlResponseV1, Provenance,
    RefuseReasonCode,
};
use keel_core::CoreError;
use keel_grammar::validate_sql;

use crate::error::RuntimeError;
use crate::output::{
    parse_model_output, score_bp_from_logprobs, ModelRawOutput, ParsedModelOutput,
};
use crate::pack::PackManifestV1;
use crate::prompt::{render_prompt, RenderedPrompt};

/// The pack bounds a backend must enforce for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationBounds {
    /// The largest rendered prompt, in tokens. Taken from the pack.
    pub max_input_tokens: usize,
    /// The largest generated output, in tokens. Taken from the pack.
    pub max_output_tokens: usize,
}

/// Per-deployment settings for one `generate()` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateConfig {
    /// Calibrated threshold. Valid SQL below it abstains with `low_confidence`.
    pub min_score_bp: u16,
    /// Provenance pins copied into every response. `weights_sha256` is required.
    pub provenance: Provenance,
}

/// One model backend. Implementations run greedy decoding and return raw output.
pub trait GeneratorBackend {
    /// Generates the raw output for one rendered prompt.
    ///
    /// The backend enforces `bounds.max_input_tokens` on the tokens it builds
    /// and `bounds.max_output_tokens` on the tokens it generates. It derives
    /// any cache key from the tokens it builds.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the prompt exceeds the input bound, or
    /// when the backend cannot run the prompt.
    fn generate_raw(
        &mut self,
        rendered: &RenderedPrompt,
        bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError>;
}

fn refuse(
    request: &KeelSqlRequestV1,
    reason: RefuseReasonCode,
    config: &GenerateConfig,
) -> KeelSqlResponseV1 {
    KeelSqlResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        dialect: request.dialect,
        reason_code: reason,
        provenance: config.provenance.clone(),
    }
}

fn abstain(
    request: &KeelSqlRequestV1,
    reason: AbstainReasonCode,
    score_bp: u16,
    config: &GenerateConfig,
) -> KeelSqlResponseV1 {
    KeelSqlResponseV1::Abstain {
        schema_version: SCHEMA_VERSION,
        dialect: request.dialect,
        reason_code: reason,
        score_bp,
        provenance: config.provenance.clone(),
    }
}

/// Runs the full pipeline for one request.
///
/// A refusal or an abstention is a valid `Ok` response. An `Err` means the
/// request or the configuration is invalid, or the backend failed.
///
/// # Errors
///
/// Returns [`RuntimeError`] for a pack mismatch, an invalid request or
/// policy, an invalid config, a prompt failure, or a backend failure.
pub fn generate<B: GeneratorBackend>(
    backend: &mut B,
    pack: &PackManifestV1,
    policy: &KeelPolicyV1,
    request: &KeelSqlRequestV1,
    config: &GenerateConfig,
) -> Result<KeelSqlResponseV1, RuntimeError> {
    if config.min_score_bp > MAX_SCORE_BP {
        return Err(RuntimeError::InvalidConfig("min_score_bp_out_of_range"));
    }
    if config.provenance.weights_sha256.is_none() {
        return Err(RuntimeError::InvalidConfig("weights_sha256_required"));
    }
    if request.pack_id != pack.pack_id() {
        return Err(RuntimeError::PackMismatch);
    }
    if request.schema_version != SCHEMA_VERSION {
        return Err(CoreError::new("unsupported_request_schema_version").into());
    }
    if !pack.accepted_dialects().contains(&request.dialect) {
        return Ok(refuse(
            request,
            RefuseReasonCode::DialectUnsupported,
            config,
        ));
    }

    let normalized = normalize_policy(policy)?;
    let effective = match reduce_schema(
        &normalized,
        request.dialect,
        &request.schema,
        &request.rbac_allowlist,
    )? {
        Reduction::Accepted(effective) => effective,
        Reduction::Refused(reason) => return Ok(refuse(request, reason, config)),
    };

    let rendered = render_prompt(pack, request, &effective)?;
    let bounds = GenerationBounds {
        max_input_tokens: pack.max_input_tokens(),
        max_output_tokens: pack.max_output_tokens(),
    };
    let raw = backend.generate_raw(&rendered, bounds)?;

    Ok(match parse_model_output(&raw) {
        ParsedModelOutput::Malformed => {
            abstain(request, AbstainReasonCode::ModelOutputMalformed, 0, config)
        }
        ParsedModelOutput::Abstain(reason) => abstain(
            request,
            reason,
            score_bp_from_logprobs(&raw.token_logprobs).unwrap_or(0),
            config,
        ),
        ParsedModelOutput::Sql(candidate) => {
            match validate_sql(request.dialect, &candidate, &effective) {
                Err(reason) => refuse(request, reason, config),
                Ok(accepted) => match score_bp_from_logprobs(&raw.token_logprobs) {
                    // Invalid confidence evidence never passes, even at a zero threshold.
                    None => abstain(request, AbstainReasonCode::ModelOutputMalformed, 0, config),
                    Some(score_bp) if score_bp < config.min_score_bp => {
                        abstain(request, AbstainReasonCode::LowConfidence, score_bp, config)
                    }
                    Some(score_bp) => KeelSqlResponseV1::Sql {
                        schema_version: SCHEMA_VERSION,
                        dialect: request.dialect,
                        sql: accepted.canonical_sql,
                        verification: accepted.verification,
                        score_bp,
                        provenance: config.provenance.clone(),
                    },
                },
            }
        }
    })
}
