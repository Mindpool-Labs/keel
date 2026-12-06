//! The request service shared by `keel daemon` and `keel mcp`.
//!
//! A [`Service`] owns one verified release, one deployment policy, and one
//! backend. Both transports call it, so every request takes the same path.
//! The service never logs, and every error it returns carries a fixed code.

use std::path::Path;

use keel_core::reduce::normalize_policy;
use keel_core::wire::{
    KeelPolicyV1, KeelSqlRequestV1, KeelSqlResponseV1, KeelValidateRequestV1, Provenance,
};
use keel_runtime::{
    generate, read_checked_file, verify_release, GenerateConfig, GeneratorBackend, RuntimeError,
    VerifiedRelease,
};
use serde_json::{json, Value};

/// Largest policy file the daemon and the MCP server read (`1 MiB`).
pub const MAX_POLICY_BYTES: u64 = 1024 * 1024;

/// A request or backend failure. Each variant carries a fixed code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceError {
    /// The request breaks a wire, pack, or policy rule. The code names the rule.
    Invalid(&'static str),
    /// The backend failed. The code never names the cause.
    Backend,
}

/// One verified release with its policy and backend, ready to answer requests.
pub struct Service<B> {
    backend: B,
    verified: VerifiedRelease,
    policy: KeelPolicyV1,
    config: GenerateConfig,
}

impl<B> std::fmt::Debug for Service<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Service").finish_non_exhaustive()
    }
}

impl<B: GeneratorBackend> Service<B> {
    /// Builds the service. The config and the provenance pins come from `verified`.
    #[must_use]
    pub fn new(backend: B, verified: VerifiedRelease, policy: KeelPolicyV1) -> Self {
        let config = verified.to_generate_config();
        Self {
            backend,
            verified,
            policy,
            config,
        }
    }

    /// Runs `generate()` for one `KeelSqlRequestV1`.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] for a request that breaks a rule, and
    /// [`ServiceError::Backend`] when the backend fails.
    pub fn generate_sql(
        &mut self,
        request: &KeelSqlRequestV1,
    ) -> Result<KeelSqlResponseV1, ServiceError> {
        generate(
            &mut self.backend,
            self.verified.pack(),
            &self.policy,
            request,
            &self.config,
        )
        .map_err(|error| map_runtime_error(&error))
    }

    /// Runs the deterministic checks for one `KeelValidateRequestV1`. No model runs.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] when the request or the policy breaks a rule.
    pub fn validate_sql(
        &self,
        request: &KeelValidateRequestV1,
    ) -> Result<KeelSqlResponseV1, ServiceError> {
        let mut response = keel_grammar::validate_request(&self.policy, request)
            .map_err(|error| ServiceError::Invalid(error.reason))?;
        stamp(&mut response, &self.config.provenance);
        Ok(response)
    }

    /// The content-free OIPS supply metadata for this release.
    #[must_use]
    pub fn metadata(&self) -> Value {
        let release = self.verified.release();
        json!({
            "tier": "owned",
            "origin": release.base_model,
            "license": release.license,
            "pack_id": release.pack_id,
            "weights_sha256": release.weights_sha256,
            "acceptance_sha256": self.verified.acceptance_sha256(),
            "accepted_dialects": self.verified.pack().accepted_dialects(),
        })
    }
}

/// Maps a runtime error to a request fault or a backend fault. The mapping keeps
/// the error text out of the response.
fn map_runtime_error(error: &RuntimeError) -> ServiceError {
    match error {
        RuntimeError::PackMismatch
        | RuntimeError::InvalidRequest(_)
        | RuntimeError::InputTooLong { .. }
        | RuntimeError::Prompt(_) => ServiceError::Invalid("invalid_request"),
        RuntimeError::InvalidPack(_)
        | RuntimeError::PackJson(_)
        | RuntimeError::PackIo(_)
        | RuntimeError::InvalidConfig(_)
        | RuntimeError::InvalidCacheLimits
        | RuntimeError::Checkpoint(_)
        | RuntimeError::Backend(_)
        | RuntimeError::Verify(_) => ServiceError::Backend,
    }
}

/// Copies the release provenance into every response variant.
fn stamp(response: &mut KeelSqlResponseV1, provenance: &Provenance) {
    match response {
        KeelSqlResponseV1::Sql {
            provenance: slot, ..
        }
        | KeelSqlResponseV1::Abstain {
            provenance: slot, ..
        }
        | KeelSqlResponseV1::Refuse {
            provenance: slot, ..
        } => slot.clone_from(provenance),
    }
}

/// Verifies the release bundle against the pinned `acceptance.json` digest.
///
/// # Errors
///
/// Returns the fixed code of the first failed rule.
pub fn verify_bundle(
    release_dir: &Path,
    acceptance: &Path,
    fit: &Path,
    pinned_acceptance_sha256: &str,
) -> Result<VerifiedRelease, &'static str> {
    verify_release(release_dir, acceptance, fit, pinned_acceptance_sha256)
        .map_err(|error| error.code())
}

/// Reads and validates the deployment policy. The file is symlink-safe and bounded.
///
/// # Errors
///
/// Returns a fixed code when the file is unreadable, is not a valid policy, or
/// fails normalization.
pub fn read_policy(path: &Path) -> Result<KeelPolicyV1, &'static str> {
    let bytes = read_checked_file(path, MAX_POLICY_BYTES).map_err(|_| "policy_unreadable")?;
    let policy: KeelPolicyV1 = serde_json::from_slice(&bytes).map_err(|_| "policy_invalid_json")?;
    normalize_policy(&policy).map_err(|_| "policy_invalid")?;
    Ok(policy)
}
