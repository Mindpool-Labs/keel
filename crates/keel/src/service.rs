//! The request service shared by `keel daemon` and `keel mcp`.
//!
//! A [`Service`] owns one verified release, one kind-matched deployment policy,
//! and one backend. Both transports call it, so every request takes the same
//! path. The service never logs, and every error it returns carries a fixed code.

use std::path::Path;

use keel_core::fhir::{KeelFhirPolicyV1, KeelFhirResponseV1};
use keel_core::finance::{
    KeelFinanceExtractRequestV1, KeelFinancePolicyV1, KeelFinanceResponseV1,
    KeelFinanceValidateRequestV1,
};
use keel_core::foia::{KeelFoiaPolicyV1, KeelFoiaResponseV1};
use keel_core::json_guard::check_no_duplicate_keys;
use keel_core::oscal::{
    KeelOscalExtractRequestV1, KeelOscalPolicyV1, KeelOscalResponseV1, KeelOscalValidateRequestV1,
};
use keel_core::reduce::normalize_policy;
use keel_core::wire::{
    KeelPolicy, KeelPolicyV1, KeelSqlRequestV1, KeelSqlResponseV1, KeelValidateRequestV1, PackKind,
    Provenance,
};
use keel_fhir::{
    validate_fhir_request, FhirEffectivePolicy, Stage0ExtractRequest, Stage0ValidateRequest,
};
use keel_foia::{validate_foia_request, FoiaEffectivePolicy};
use keel_runtime::{
    effective_fhir_policy, effective_finance_policy, effective_foia_policy, effective_oscal_policy,
    generate, generate_fhir, generate_finance, generate_foia, generate_oscal, read_checked_file,
    verify_release, AnyPackManifest, GenerateConfig, GeneratorBackend, RuntimeError,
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
    policy: KeelPolicy,
    config: GenerateConfig,
}

impl<B> std::fmt::Debug for Service<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Service").finish_non_exhaustive()
    }
}

impl<B: GeneratorBackend> Service<B> {
    /// Builds a SQL service. Preserved for backward compatibility with `v0.1.0` callers.
    #[must_use]
    pub fn new(backend: B, verified: VerifiedRelease, policy: KeelPolicyV1) -> Self {
        let config = verified.to_generate_config();
        Self {
            backend,
            verified,
            policy: KeelPolicy::Sql(policy),
            config,
        }
    }

    /// Builds a kind-verified service for any supported vertical pack.
    ///
    /// Fails closed if the policy kind does not match `verified.pack_kind()` or
    /// if a finance policy exceeds the verified pack's bounds/allowlists.
    ///
    /// # Errors
    ///
    /// Returns a fixed error code on kind or policy mismatch.
    pub fn new_with_policy(
        backend: B,
        verified: VerifiedRelease,
        policy: KeelPolicy,
    ) -> Result<Self, &'static str> {
        if policy.pack_kind() != verified.pack_kind() {
            return Err("policy_pack_kind_mismatch");
        }
        let policy = match (policy, verified.pack()) {
            (KeelPolicy::Sql(sql_pol), AnyPackManifest::Sql(_)) => {
                let _ = normalize_policy(&sql_pol).map_err(|_| "policy_invalid")?;
                KeelPolicy::Sql(sql_pol)
            }
            (KeelPolicy::Finance(fin_pol), AnyPackManifest::Finance(fin_pack)) => {
                let effective =
                    effective_finance_policy(fin_pack, &fin_pol).map_err(|_| "policy_invalid")?;
                KeelPolicy::Finance(effective)
            }
            (KeelPolicy::Oscal(oscal_pol), AnyPackManifest::Oscal(oscal_pack)) => {
                let effective = effective_oscal_policy(
                    oscal_pack,
                    verified.acceptance().as_oscal(),
                    &oscal_pol,
                )
                .map_err(|_| "policy_invalid")?;
                KeelPolicy::Oscal(effective)
            }
            (KeelPolicy::Fhir(fhir_pol), AnyPackManifest::Fhir(fhir_pack)) => {
                let effective =
                    effective_fhir_policy(fhir_pack, verified.acceptance().as_fhir(), &fhir_pol)
                        .map_err(|_| "policy_invalid")?;
                KeelPolicy::Fhir(effective)
            }
            (KeelPolicy::Foia(foia_pol), AnyPackManifest::Foia(foia_pack)) => {
                let effective =
                    effective_foia_policy(foia_pack, verified.acceptance().as_foia(), &foia_pol)
                        .map_err(|_| "policy_invalid")?;
                KeelPolicy::Foia(effective)
            }
            _ => return Err("policy_pack_kind_mismatch"),
        };
        let config = verified.to_generate_config();
        Ok(Self {
            backend,
            verified,
            policy,
            config,
        })
    }

    /// Returns the verified vertical pack kind served by this instance.
    #[must_use]
    pub const fn pack_kind(&self) -> PackKind {
        self.verified.pack_kind()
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
        let (Some(sql_pack), KeelPolicy::Sql(sql_policy)) =
            (self.verified.sql_pack(), &self.policy)
        else {
            return Err(ServiceError::Invalid("pack_kind_mismatch"));
        };
        generate(
            &mut self.backend,
            sql_pack,
            sql_policy,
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
        let KeelPolicy::Sql(sql_policy) = &self.policy else {
            return Err(ServiceError::Invalid("pack_kind_mismatch"));
        };
        let mut response = keel_grammar::validate_request(sql_policy, request)
            .map_err(|error| ServiceError::Invalid(error.reason))?;
        stamp_sql(&mut response, &self.config.provenance);
        Ok(response)
    }

    /// Runs `generate_finance()` for one `KeelFinanceExtractRequestV1`.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] for a request fault or [`ServiceError::Backend`].
    pub fn extract_finance(
        &mut self,
        request: &KeelFinanceExtractRequestV1,
    ) -> Result<KeelFinanceResponseV1, ServiceError> {
        let (Some(fin_pack), KeelPolicy::Finance(fin_policy)) =
            (self.verified.finance_pack(), &self.policy)
        else {
            return Err(ServiceError::Invalid("pack_kind_mismatch"));
        };
        generate_finance(
            &mut self.backend,
            fin_pack,
            fin_policy,
            request,
            &self.config,
        )
        .map_err(|error| map_runtime_error(&error))
    }

    /// Runs deterministic finance validation for one `KeelFinanceValidateRequestV1`. No model runs.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] when the request or policy breaks a rule.
    pub fn validate_finance(
        &self,
        request: &KeelFinanceValidateRequestV1,
    ) -> Result<KeelFinanceResponseV1, ServiceError> {
        let KeelPolicy::Finance(fin_policy) = &self.policy else {
            return Err(ServiceError::Invalid("pack_kind_mismatch"));
        };
        let mut response = keel_finance::validate_finance_request(fin_policy, request)
            .map_err(|error| ServiceError::Invalid(error.reason))?;
        stamp_finance(&mut response, &self.config.provenance);
        Ok(response)
    }

    /// Runs `generate_oscal()` for one `KeelOscalExtractRequestV1`.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] for a request fault or [`ServiceError::Backend`].
    pub fn extract_oscal(
        &mut self,
        request: &KeelOscalExtractRequestV1,
    ) -> Result<KeelOscalResponseV1, ServiceError> {
        let (Some(oscal_pack), KeelPolicy::Oscal(oscal_policy)) =
            (self.verified.oscal_pack(), &self.policy)
        else {
            return Err(ServiceError::Invalid("pack_kind_mismatch"));
        };
        generate_oscal(
            &mut self.backend,
            oscal_pack,
            oscal_policy,
            request,
            &self.config,
        )
        .map_err(|error| map_runtime_error(&error))
    }

    /// Runs deterministic OSCAL 1.1.2 validation for one `KeelOscalValidateRequestV1`. No model runs.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] when the request or policy breaks a rule.
    pub fn validate_oscal(
        &self,
        request: &KeelOscalValidateRequestV1,
    ) -> Result<KeelOscalResponseV1, ServiceError> {
        let KeelPolicy::Oscal(oscal_policy) = &self.policy else {
            return Err(ServiceError::Invalid("pack_kind_mismatch"));
        };
        let mut response = keel_oscal::validate_oscal_request(oscal_policy, request)
            .map_err(|error| ServiceError::Invalid(error.reason()))?;
        stamp_oscal(&mut response, &self.config.provenance);
        Ok(response)
    }

    /// Runs `generate_fhir()` for one Stage-0-validated `healthcare-fhir-v1` extract request.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] for pack/policy faults or [`ServiceError::Backend`]
    /// on backend failures.
    pub fn extract_fhir(
        &mut self,
        request: &Stage0ExtractRequest,
    ) -> Result<KeelFhirResponseV1, ServiceError> {
        let (Some(fhir_pack), KeelPolicy::Fhir(fhir_policy), Some(fhir_config)) = (
            self.verified.fhir_pack(),
            &self.policy,
            self.verified.to_fhir_generate_config(),
        ) else {
            return Err(ServiceError::Invalid("pack_mismatch"));
        };
        generate_fhir(
            &mut self.backend,
            fhir_pack,
            fhir_policy,
            request,
            &fhir_config,
        )
        .map_err(|error| map_runtime_error(&error))
    }

    /// Runs deterministic `keel-fhir` validation + FHIR R4 Bundle synthesis without running any model.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] when the service is not configured for `healthcare-fhir-v1`.
    pub fn validate_fhir(
        &self,
        request: &Stage0ValidateRequest,
    ) -> Result<KeelFhirResponseV1, ServiceError> {
        let (Some(fhir_pack), KeelPolicy::Fhir(fhir_policy), Some(fhir_config)) = (
            self.verified.fhir_pack(),
            &self.policy,
            self.verified.to_fhir_generate_config(),
        ) else {
            return Err(ServiceError::Invalid("pack_mismatch"));
        };
        let effective = FhirEffectivePolicy::derive_effective(
            fhir_pack.accepted_doc_types(),
            self.verified
                .acceptance()
                .as_fhir()
                .map(|a| a.accepted_doc_types.as_slice()),
            fhir_policy,
            fhir_pack.max_document_bytes(),
            fhir_pack.max_items_per_section(),
        )
        .map_err(|_| ServiceError::Invalid("policy_invalid"))?;
        Ok(validate_fhir_request(
            &effective,
            request,
            &fhir_config.provenance,
        ))
    }

    /// Runs `generate_foia()` for one Stage-0-validated `gov-foia-cui-v1` extract request.
    ///
    /// Stage A runs inside `generate_foia()` strictly before the backend sees the request.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] for pack/policy faults or [`ServiceError::Backend`]
    /// on backend failures.
    pub fn extract_foia(
        &mut self,
        request: &keel_foia::Stage0ExtractRequest,
    ) -> Result<KeelFoiaResponseV1, ServiceError> {
        let (Some(foia_pack), KeelPolicy::Foia(foia_policy), Some(foia_config)) = (
            self.verified.foia_pack(),
            &self.policy,
            self.verified.to_foia_generate_config(),
        ) else {
            return Err(ServiceError::Invalid("pack_mismatch"));
        };
        generate_foia(
            &mut self.backend,
            foia_pack,
            foia_policy,
            request,
            &foia_config,
        )
        .map_err(|error| map_runtime_error(&error))
    }

    /// Runs deterministic `keel-foia` Stage A + Stage B1 validation and triage package
    /// synthesis without running any model or tokenizer.
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError::Invalid`] when the service is not configured for `gov-foia-cui-v1`.
    pub fn validate_foia(
        &self,
        request: &keel_foia::Stage0ValidateRequest,
    ) -> Result<KeelFoiaResponseV1, ServiceError> {
        let (Some(foia_pack), KeelPolicy::Foia(foia_policy), Some(provenance)) = (
            self.verified.foia_pack(),
            &self.policy,
            self.verified.to_foia_provenance(),
        ) else {
            return Err(ServiceError::Invalid("pack_mismatch"));
        };
        let acceptance_doc_types = self
            .verified
            .acceptance()
            .as_foia()
            .map_or(foia_pack.accepted_doc_types(), |a| {
                a.accepted_doc_types.as_slice()
            });
        let effective = FoiaEffectivePolicy::derive_effective(
            foia_pack.accepted_doc_types(),
            acceptance_doc_types,
            foia_policy,
            foia_pack.max_document_bytes(),
            foia_pack.max_items_per_section(),
        )
        .map_err(|_| ServiceError::Invalid("policy_invalid"))?;
        Ok(validate_foia_request(&effective, request, &provenance))
    }

    /// The content-free OIPS supply metadata for this release.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn metadata(&self) -> Value {
        let release = self.verified.release();
        match self.verified.pack() {
            AnyPackManifest::Sql(sql_pack) => json!({
                "tier": "owned",
                "origin": release.base_model(),
                "license": release.license(),
                "pack_id": release.pack_id(),
                "weights_sha256": release.weights_sha256(),
                "acceptance_sha256": self.verified.acceptance_sha256(),
                "accepted_dialects": sql_pack.accepted_dialects(),
            }),
            AnyPackManifest::Finance(fin_pack) => json!({
                "tier": "owned",
                "origin": release.base_model(),
                "license": release.license(),
                "pack_id": release.pack_id(),
                "pack_kind": fin_pack.pack_kind(),
                "weights_sha256": release.weights_sha256(),
                "acceptance_sha256": self.verified.acceptance_sha256(),
                "accepted_doc_types": fin_pack.accepted_doc_types(),
                "allowed_currencies": fin_pack.allowed_currencies(),
            }),
            AnyPackManifest::Oscal(oscal_pack) => {
                let (allowed_doc_types, allowed_families, max_doc_bytes, max_items) =
                    if let KeelPolicy::Oscal(pol) = &self.policy {
                        (
                            pol.allowed_doc_types.as_slice(),
                            pol.allowed_control_families.as_slice(),
                            pol.max_document_bytes,
                            pol.max_items_per_section,
                        )
                    } else {
                        (
                            oscal_pack.accepted_doc_types(),
                            oscal_pack.allowed_control_families(),
                            oscal_pack.max_document_bytes(),
                            oscal_pack.max_items_per_section(),
                        )
                    };
                json!({
                    "tier": "owned",
                    "origin": release.base_model(),
                    "license": release.license(),
                    "pack_id": release.pack_id(),
                    "pack_kind": oscal_pack.pack_kind(),
                    "oscal_version": oscal_pack.oscal_version(),
                    "catalog_id": oscal_pack.catalog_id(),
                    "weights_sha256": release.weights_sha256(),
                    "acceptance_sha256": self.verified.acceptance_sha256(),
                    "accepted_doc_types": allowed_doc_types,
                    "allowed_control_families": allowed_families,
                    "max_document_bytes": max_doc_bytes,
                    "max_items_per_section": max_items,
                })
            }
            AnyPackManifest::Fhir(fhir_pack) => {
                let (allowed_doc_types, identifier_policy, max_doc_bytes, max_items) =
                    if let KeelPolicy::Fhir(pol) = &self.policy {
                        (
                            pol.allowed_doc_types.as_slice(),
                            pol.identifier_policy,
                            pol.max_document_bytes,
                            pol.max_items_per_section,
                        )
                    } else {
                        (
                            fhir_pack.accepted_doc_types(),
                            fhir_pack.identifier_policy(),
                            fhir_pack.max_document_bytes(),
                            fhir_pack.max_items_per_section(),
                        )
                    };
                json!({
                    "tier": "owned",
                    "origin": release.base_model(),
                    "license": release.license(),
                    "pack_id": release.pack_id(),
                    "pack_kind": fhir_pack.pack_kind(),
                    "fhir_version": fhir_pack.fhir_version(),
                    "terminology_id": fhir_pack.terminology_id(),
                    "identifier_policy": identifier_policy,
                    "weights_sha256": release.weights_sha256(),
                    "acceptance_sha256": self.verified.acceptance_sha256(),
                    "accepted_doc_types": allowed_doc_types,
                    "max_document_bytes": max_doc_bytes,
                    "max_items_per_section": max_items,
                })
            }
            AnyPackManifest::Foia(foia_pack) => {
                let (allowed_doc_types, pii_floor_policy, max_doc_bytes, max_items) =
                    if let KeelPolicy::Foia(pol) = &self.policy {
                        (
                            pol.allowed_doc_types.as_slice(),
                            pol.pii_floor_policy,
                            pol.max_document_bytes,
                            pol.max_items_per_section,
                        )
                    } else {
                        (
                            foia_pack.accepted_doc_types(),
                            foia_pack.pii_floor_policy(),
                            foia_pack.max_document_bytes(),
                            foia_pack.max_items_per_section(),
                        )
                    };
                json!({
                    "tier": "owned",
                    "origin": release.base_model(),
                    "license": release.license(),
                    "pack_id": release.pack_id(),
                    "pack_kind": foia_pack.pack_kind(),
                    "foia_cui_spec_version": foia_pack.foia_cui_spec_version(),
                    "catalog_id": foia_pack.catalog_id(),
                    "pii_floor_policy": pii_floor_policy,
                    "weights_sha256": release.weights_sha256(),
                    "acceptance_sha256": self.verified.acceptance_sha256(),
                    "accepted_doc_types": allowed_doc_types,
                    "max_document_bytes": max_doc_bytes,
                    "max_items_per_section": max_items,
                })
            }
        }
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

/// Copies the release provenance into every SQL response variant.
fn stamp_sql(response: &mut KeelSqlResponseV1, provenance: &Provenance) {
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

/// Copies the release provenance into every finance response variant.
fn stamp_finance(response: &mut KeelFinanceResponseV1, provenance: &Provenance) {
    match response {
        KeelFinanceResponseV1::Extract {
            provenance: slot, ..
        }
        | KeelFinanceResponseV1::Abstain {
            provenance: slot, ..
        }
        | KeelFinanceResponseV1::Refuse {
            provenance: slot, ..
        } => slot.clone_from(provenance),
    }
}

/// Copies the release provenance into every OSCAL response variant.
fn stamp_oscal(response: &mut KeelOscalResponseV1, provenance: &Provenance) {
    match response {
        KeelOscalResponseV1::Extract {
            provenance: slot, ..
        }
        | KeelOscalResponseV1::Abstain {
            provenance: slot, ..
        }
        | KeelOscalResponseV1::Refuse {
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

/// Reads and validates a legacy SQL deployment policy file.
///
/// # Errors
///
/// Returns a fixed code when the file is unsafe, invalid JSON, or violates a policy rule.
pub fn read_policy(path: &Path) -> Result<KeelPolicyV1, &'static str> {
    let bytes = read_checked_file(path, MAX_POLICY_BYTES).map_err(|_| "policy_unreadable")?;
    let policy: KeelPolicyV1 = serde_json::from_slice(&bytes).map_err(|_| "policy_invalid_json")?;
    let _ = normalize_policy(&policy).map_err(|_| "policy_invalid")?;
    Ok(policy)
}

/// Reads and validates the deployment policy matching `verified.pack_kind()`.
///
/// # Errors
///
/// Returns a fixed code when the file is unsafe, invalid JSON, wrong pack kind,
/// or exceeds pack limits/allowlists.
pub fn read_policy_for_release(
    verified: &VerifiedRelease,
    path: &Path,
) -> Result<KeelPolicy, &'static str> {
    let bytes = read_checked_file(path, MAX_POLICY_BYTES).map_err(|_| "policy_unreadable")?;
    match verified.pack() {
        AnyPackManifest::Sql(_) => {
            let policy: KeelPolicyV1 =
                serde_json::from_slice(&bytes).map_err(|_| "policy_invalid_json")?;
            let _ = normalize_policy(&policy).map_err(|_| "policy_invalid")?;
            Ok(KeelPolicy::Sql(policy))
        }
        AnyPackManifest::Finance(fin_pack) => {
            let policy: KeelFinancePolicyV1 =
                serde_json::from_slice(&bytes).map_err(|_| "policy_invalid_json")?;
            let effective =
                effective_finance_policy(fin_pack, &policy).map_err(|_| "policy_invalid")?;
            Ok(KeelPolicy::Finance(effective))
        }
        AnyPackManifest::Oscal(oscal_pack) => {
            check_no_duplicate_keys(&bytes).map_err(|_| "policy_invalid_json")?;
            let val: Value = serde_json::from_slice(&bytes).map_err(|_| "policy_invalid_json")?;
            if !val.is_object() {
                return Err("policy_invalid_json");
            }
            let policy: KeelOscalPolicyV1 =
                serde_json::from_value(val).map_err(|_| "policy_invalid_json")?;
            let effective =
                effective_oscal_policy(oscal_pack, verified.acceptance().as_oscal(), &policy)
                    .map_err(|_| "policy_invalid")?;
            Ok(KeelPolicy::Oscal(effective))
        }
        AnyPackManifest::Fhir(fhir_pack) => {
            check_no_duplicate_keys(&bytes).map_err(|_| "policy_invalid_json")?;
            let val: Value = serde_json::from_slice(&bytes).map_err(|_| "policy_invalid_json")?;
            if !val.is_object() {
                return Err("policy_invalid_json");
            }
            let policy: KeelFhirPolicyV1 =
                serde_json::from_value(val).map_err(|_| "policy_invalid_json")?;
            let effective =
                effective_fhir_policy(fhir_pack, verified.acceptance().as_fhir(), &policy)
                    .map_err(|_| "policy_invalid")?;
            Ok(KeelPolicy::Fhir(effective))
        }
        AnyPackManifest::Foia(foia_pack) => {
            check_no_duplicate_keys(&bytes).map_err(|_| "policy_invalid_json")?;
            let val: Value = serde_json::from_slice(&bytes).map_err(|_| "policy_invalid_json")?;
            if !val.is_object() {
                return Err("policy_invalid_json");
            }
            let policy: KeelFoiaPolicyV1 =
                serde_json::from_value(val).map_err(|_| "policy_invalid_json")?;
            let effective =
                effective_foia_policy(foia_pack, verified.acceptance().as_foia(), &policy)
                    .map_err(|_| "policy_invalid")?;
            Ok(KeelPolicy::Foia(effective))
        }
    }
}
