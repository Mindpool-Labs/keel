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
use keel_core::reduce::{normalize_policy, reduce_schema, EffectiveSchema, Reduction};
use keel_core::wire::{
    AbstainReasonCode, Dialect, KeelPolicyV1, KeelSqlRequestV1, KeelSqlResponseV1, Provenance,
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
    dialect: Dialect,
    reason: RefuseReasonCode,
    config: &GenerateConfig,
) -> KeelSqlResponseV1 {
    KeelSqlResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        dialect,
        reason_code: reason,
        provenance: config.provenance.clone(),
    }
}

fn abstain(
    dialect: Dialect,
    reason: AbstainReasonCode,
    score_bp: u16,
    config: &GenerateConfig,
) -> KeelSqlResponseV1 {
    KeelSqlResponseV1::Abstain {
        schema_version: SCHEMA_VERSION,
        dialect,
        reason_code: reason,
        score_bp,
        provenance: config.provenance.clone(),
    }
}

/// A request that passed every check that needs no model. It holds the reduced
/// schema, the rendered prompt, and the dialect and config it was checked with.
/// Only [`generate_prepared`] consumes it, so no caller can pair it with a
/// different request or config.
#[derive(Debug)]
pub struct PreparedRequest {
    dialect: Dialect,
    config: GenerateConfig,
    effective: EffectiveSchema,
    rendered: RenderedPrompt,
    bounds: GenerationBounds,
}

/// The result of [`prepare_request`]. A refusal is a final response, so no
/// backend needs to load.
#[derive(Debug)]
pub enum PreparedOrRefused {
    /// The request passed. The model may now load and run it.
    Prepared(Box<PreparedRequest>),
    /// The request is refused before any model work.
    Refused(KeelSqlResponseV1),
}

/// Runs every model-independent check and the reduction for one request.
///
/// The order is: the config, the pack identity, the request schema version, the
/// dialect against the pack, policy normalization, schema reduction, and prompt
/// rendering. A caller runs this before it loads any model weights.
///
/// # Errors
///
/// Returns [`RuntimeError`] for a pack mismatch, an invalid request or policy, an
/// invalid config, or a prompt failure.
pub fn prepare_request(
    pack: &PackManifestV1,
    policy: &KeelPolicyV1,
    request: &KeelSqlRequestV1,
    config: &GenerateConfig,
) -> Result<PreparedOrRefused, RuntimeError> {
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
        return Ok(PreparedOrRefused::Refused(refuse(
            request.dialect,
            RefuseReasonCode::DialectUnsupported,
            config,
        )));
    }

    let normalized = normalize_policy(policy)?;
    let effective = match reduce_schema(
        &normalized,
        request.dialect,
        &request.schema,
        &request.rbac_allowlist,
    )? {
        Reduction::Accepted(effective) => effective,
        Reduction::Refused(reason) => {
            return Ok(PreparedOrRefused::Refused(refuse(
                request.dialect,
                reason,
                config,
            )))
        }
    };

    let rendered = render_prompt(pack, request, &effective)?;
    let bounds = GenerationBounds {
        max_input_tokens: pack.max_input_tokens(),
        max_output_tokens: pack.max_output_tokens(),
    };
    Ok(PreparedOrRefused::Prepared(Box::new(PreparedRequest {
        dialect: request.dialect,
        config: config.clone(),
        effective,
        rendered,
        bounds,
    })))
}

/// Runs the backend on a prepared request, then the strict parse and the
/// deterministic validation, then the confidence threshold.
///
/// # Errors
///
/// Returns [`RuntimeError`] when the backend fails.
pub fn generate_prepared<B: GeneratorBackend>(
    backend: &mut B,
    prepared: PreparedRequest,
) -> Result<KeelSqlResponseV1, RuntimeError> {
    let PreparedRequest {
        dialect,
        config,
        effective,
        rendered,
        bounds,
    } = prepared;
    let config = &config;
    let raw = backend.generate_raw(&rendered, bounds)?;

    Ok(match parse_model_output(&raw) {
        ParsedModelOutput::Malformed => {
            abstain(dialect, AbstainReasonCode::ModelOutputMalformed, 0, config)
        }
        ParsedModelOutput::Abstain(reason) => abstain(
            dialect,
            reason,
            score_bp_from_logprobs(&raw.token_logprobs).unwrap_or(0),
            config,
        ),
        ParsedModelOutput::Sql(candidate) => {
            match validate_sql(dialect, &candidate, &effective) {
                Err(reason) => refuse(dialect, reason, config),
                Ok(accepted) => match score_bp_from_logprobs(&raw.token_logprobs) {
                    // Invalid confidence evidence never passes, even at a zero threshold.
                    None => abstain(dialect, AbstainReasonCode::ModelOutputMalformed, 0, config),
                    Some(score_bp) if score_bp < config.min_score_bp => {
                        abstain(dialect, AbstainReasonCode::LowConfidence, score_bp, config)
                    }
                    Some(score_bp) => KeelSqlResponseV1::Sql {
                        schema_version: SCHEMA_VERSION,
                        dialect,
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
    match prepare_request(pack, policy, request, config)? {
        PreparedOrRefused::Refused(response) => Ok(response),
        PreparedOrRefused::Prepared(prepared) => generate_prepared(backend, *prepared),
    }
}
