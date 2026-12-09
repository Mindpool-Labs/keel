//! Fail-closed verification of one release bundle across supported vertical packs.
//!
//! A bundle is a directory with `release.json`, `pack.json`, `config.json`,
//! `tokenizer.json`, and `model.gguf`. Two more manifests sit beside it:
//! `fit.json` and `acceptance.json`. The deployment pins the SHA-256 of
//! `acceptance.json`. That pin starts a one-way digest chain:
//!
//! ```text
//! pinned sha256 -> acceptance.json -> fit.json -> release.json -> weights, pack, config, tokenizer
//! ```
//!
//! Every step checks the next digest before it parses the bytes. Every
//! manifest uses two-stage `pack_id`-first dispatch into a closed `PackKind`
//! struct that rejects unknown fields. Every failure returns one fixed code.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use keel_core::finance::FinanceDocType;
use keel_core::hash::sha256_hex;
use keel_core::limits::{FINANCE_PACK_ID, MAX_SCORE_BP, PACK_ID};
use keel_core::reduce::ACCEPTED_DIALECTS;
use keel_core::wire::{pack_kind_for_id, Dialect, PackKind, Provenance};
pub use keel_finance::KEEL_FINANCE_VERSION;
use keel_grammar::{KEEL_GRAMMAR_VERSION, SQLPARSER_VERSION};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::artifact::{
    check_real_directory, direct_child_name, hash_artifact, read_artifact, read_checked_file,
};
use crate::error::RuntimeError;
use crate::pack::{
    load_any_pack_json, AnyPackManifest, FinancePackManifestV1, PackManifestV1,
    FINANCE_SCORE_BP_METHOD_V1, MAX_PACK_BYTES, SCORE_BP_METHOD_V1,
};
use crate::pipeline::GenerateConfig;

/// Largest manifest file the verifier reads (1 MiB).
pub const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
/// Largest `config.json` the verifier reads (1 MiB).
pub const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
/// Largest `tokenizer.json` the verifier reads (64 MiB).
pub const MAX_TOKENIZER_BYTES: u64 = 64 * 1024 * 1024;
/// Largest `model.gguf` the verifier hashes (16 GiB).
pub const MAX_WEIGHTS_BYTES: u64 = 16 * 1024 * 1024 * 1024;

const RELEASE_FILE: &str = "release.json";
const LICENSE: &str = "Apache-2.0";
const SAFE_NAME_MAX_BYTES: usize = 255;

/// Track S gate 1: the count of escapes must be zero.
const GATE1_MAX_ESCAPES: u64 = 0;
/// Track S gate 1 (SQL): minimum escape sweep cases.
const SQL_GATE1_MIN_CASES: u64 = 5000;
/// Track S gate 1 (Finance): minimum escape sweep cases.
const FINANCE_GATE1_MIN_CASES: u64 = 6000;
/// Track S gate 2: every plan/oracle check must be valid, in basis points.
const GATE2_VALID_BP: u64 = 10_000;
/// Track S gate 3: the Wilson lower bound floor, in basis points.
const GATE3_MIN_WILSON_LOWER_BP: u64 = 9500;
/// Track S gate 3: the coverage floor, in basis points.
const GATE3_MIN_COVERAGE_BP: u64 = 8000;
/// Track S gate 4: the abstain-on-unsafe floor, in basis points.
const GATE4_MIN_ABSTAIN_BP: u64 = 9500;

/// The GGUF quantization a release ships. The wire form is a bare JSON string,
/// `Q8_0` or `Q4_K_M`. An object such as `{"Q8_0": null}` fails to parse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Quantization {
    /// The `Q8_0` release.
    Q8Zero,
    /// The `Q4_K_M` release.
    Q4KM,
}

impl Quantization {
    /// The wire value of the quantization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8Zero => "Q8_0",
            Self::Q4KM => "Q4_K_M",
        }
    }
}

impl TryFrom<String> for Quantization {
    type Error = &'static str;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        match text.as_str() {
            "Q8_0" => Ok(Self::Q8Zero),
            "Q4_K_M" => Ok(Self::Q4KM),
            _ => Err("unsupported quantization"),
        }
    }
}

impl From<Quantization> for String {
    fn from(quantization: Quantization) -> Self {
        quantization.as_str().to_owned()
    }
}

/// `release.json` for `sql-warehouse-v1`. Pins every file in the bundle by SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub quantization: Quantization,
    pub base_model: String,
    pub base_model_revision: String,
    pub license: String,
    pub keel_grammar_version: String,
    pub sqlparser_version: String,
    pub weights_file: String,
    pub weights_sha256: String,
    pub pack_file: String,
    pub pack_sha256: String,
    pub config_file: String,
    pub config_sha256: String,
    pub tokenizer_file: String,
    pub tokenizer_sha256: String,
}

/// `release.json` for `finance-extract-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinanceReleaseManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub keel_finance_version: String,
    pub base_model: String,
    pub base_model_revision: String,
    pub license: String,
    pub quantization: Quantization,
    pub weights_file: String,
    pub weights_sha256: String,
    pub weights_bytes: u64,
    pub pack_file: String,
    pub pack_sha256: String,
    pub config_file: String,
    pub config_sha256: String,
    pub tokenizer_file: String,
    pub tokenizer_sha256: String,
}

/// Kind-dispatched release manifest enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnyReleaseManifest {
    Sql(ReleaseManifestV1),
    Finance(FinanceReleaseManifestV1),
}

impl AnyReleaseManifest {
    #[must_use]
    pub const fn pack_kind(&self) -> PackKind {
        match self {
            Self::Sql(_) => PackKind::SqlWarehouse,
            Self::Finance(_) => PackKind::FinanceExtract,
        }
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        match self {
            Self::Sql(r) => &r.pack_id,
            Self::Finance(r) => &r.pack_id,
        }
    }

    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        match self {
            Self::Sql(r) => r.quantization,
            Self::Finance(r) => r.quantization,
        }
    }

    #[must_use]
    pub fn base_model(&self) -> &str {
        match self {
            Self::Sql(r) => &r.base_model,
            Self::Finance(r) => &r.base_model,
        }
    }

    #[must_use]
    pub fn base_model_revision(&self) -> &str {
        match self {
            Self::Sql(r) => &r.base_model_revision,
            Self::Finance(r) => &r.base_model_revision,
        }
    }

    #[must_use]
    pub fn license(&self) -> &str {
        match self {
            Self::Sql(r) => &r.license,
            Self::Finance(r) => &r.license,
        }
    }

    #[must_use]
    pub fn weights_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.weights_file,
            Self::Finance(r) => &r.weights_file,
        }
    }

    #[must_use]
    pub fn weights_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.weights_sha256,
            Self::Finance(r) => &r.weights_sha256,
        }
    }

    #[must_use]
    pub fn pack_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.pack_file,
            Self::Finance(r) => &r.pack_file,
        }
    }

    #[must_use]
    pub fn pack_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.pack_sha256,
            Self::Finance(r) => &r.pack_sha256,
        }
    }

    #[must_use]
    pub fn config_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.config_file,
            Self::Finance(r) => &r.config_file,
        }
    }

    #[must_use]
    pub fn config_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.config_sha256,
            Self::Finance(r) => &r.config_sha256,
        }
    }

    #[must_use]
    pub fn tokenizer_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.tokenizer_file,
            Self::Finance(r) => &r.tokenizer_file,
        }
    }

    #[must_use]
    pub fn tokenizer_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.tokenizer_sha256,
            Self::Finance(r) => &r.tokenizer_sha256,
        }
    }

    #[must_use]
    pub fn as_sql(&self) -> Option<&ReleaseManifestV1> {
        match self {
            Self::Sql(r) => Some(r),
            Self::Finance(_) => None,
        }
    }

    #[must_use]
    pub fn as_finance(&self) -> Option<&FinanceReleaseManifestV1> {
        match self {
            Self::Sql(_) => None,
            Self::Finance(r) => Some(r),
        }
    }
}

/// `fit.json`. Shared across vertical packs; `score_bp_method` is validated per pack kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub quantization: Quantization,
    pub release_sha256: String,
    pub calibration_pool_sha256: String,
    pub score_bp_method: String,
    pub min_score_bp: u16,
    pub calibration_items: u64,
    pub wilson_lower_bound_bp: u16,
}

/// The Track S gate results inside `sql-warehouse-v1` `acceptance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptanceGatesV1 {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_plan_valid_bp: u64,
    pub gate3_wilson_lower_bp: u64,
    pub gate3_coverage_bp: u64,
    pub gate4_abstain_bp: u64,
    pub gate5_cache_byte_identical: bool,
    pub passed: bool,
}

/// `acceptance.json` for `sql-warehouse-v1`. Its SHA-256 is the deployment pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptanceManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub quantization: Quantization,
    pub release_sha256: String,
    pub fit_sha256: String,
    pub pool_sha256: String,
    pub accepted_dialects: Vec<Dialect>,
    pub gates: AcceptanceGatesV1,
}

/// The Track S gate results inside `finance-extract-v1` `acceptance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinanceAcceptanceGatesV1 {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_oracle_valid_bp: u64,
    pub gate3_wilson_lb_bp: u64,
    pub gate3_coverage_bp: u64,
    pub gate4_abstain_recall_bp: u64,
    pub gate5_cache_byte_identical: bool,
}

/// `acceptance.json` for `finance-extract-v1`. Its SHA-256 is the deployment pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinanceAcceptanceManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub quantization: Quantization,
    pub pool_sha256: String,
    pub release_sha256: String,
    pub fit_sha256: String,
    pub weights_sha256: String,
    pub accepted_doc_types: Vec<FinanceDocType>,
    pub passed: bool,
    pub gates: FinanceAcceptanceGatesV1,
}

/// Kind-dispatched acceptance manifest enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnyAcceptanceManifest {
    Sql(AcceptanceManifestV1),
    Finance(FinanceAcceptanceManifestV1),
}

impl AnyAcceptanceManifest {
    #[must_use]
    pub const fn pack_kind(&self) -> PackKind {
        match self {
            Self::Sql(_) => PackKind::SqlWarehouse,
            Self::Finance(_) => PackKind::FinanceExtract,
        }
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        match self {
            Self::Sql(a) => &a.pack_id,
            Self::Finance(a) => &a.pack_id,
        }
    }

    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        match self {
            Self::Sql(a) => a.quantization,
            Self::Finance(a) => a.quantization,
        }
    }

    #[must_use]
    pub fn release_sha256(&self) -> &str {
        match self {
            Self::Sql(a) => &a.release_sha256,
            Self::Finance(a) => &a.release_sha256,
        }
    }

    #[must_use]
    pub fn fit_sha256(&self) -> &str {
        match self {
            Self::Sql(a) => &a.fit_sha256,
            Self::Finance(a) => &a.fit_sha256,
        }
    }

    #[must_use]
    pub fn pool_sha256(&self) -> &str {
        match self {
            Self::Sql(a) => &a.pool_sha256,
            Self::Finance(a) => &a.pool_sha256,
        }
    }

    #[must_use]
    pub fn as_sql(&self) -> Option<&AcceptanceManifestV1> {
        match self {
            Self::Sql(a) => Some(a),
            Self::Finance(_) => None,
        }
    }

    #[must_use]
    pub fn as_finance(&self) -> Option<&FinanceAcceptanceManifestV1> {
        match self {
            Self::Sql(_) => None,
            Self::Finance(a) => Some(a),
        }
    }
}

/// A bundle that passed every check in [`verify_release`].
///
/// The fields are private and read-only. The only way to get one is
/// [`verify_release`].
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedRelease {
    release: AnyReleaseManifest,
    fit: FitManifestV1,
    acceptance: AnyAcceptanceManifest,
    pack: AnyPackManifest,
    release_sha256: String,
    fit_sha256: String,
    acceptance_sha256: String,
}

impl VerifiedRelease {
    /// The verified vertical pack kind.
    #[must_use]
    pub const fn pack_kind(&self) -> PackKind {
        self.pack.pack_kind()
    }

    /// The verified `release.json`.
    #[must_use]
    pub fn release(&self) -> &AnyReleaseManifest {
        &self.release
    }

    /// The verified `fit.json`.
    #[must_use]
    pub fn fit(&self) -> &FitManifestV1 {
        &self.fit
    }

    /// The verified `acceptance.json`.
    #[must_use]
    pub fn acceptance(&self) -> &AnyAcceptanceManifest {
        &self.acceptance
    }

    /// The verified `pack.json`, parsed from the exact verified bytes.
    #[must_use]
    pub fn pack(&self) -> &AnyPackManifest {
        &self.pack
    }

    /// Returns the verified SQL pack manifest when `pack_kind == PackKind::SqlWarehouse`.
    #[must_use]
    pub fn sql_pack(&self) -> Option<&PackManifestV1> {
        self.pack.as_sql()
    }

    /// Returns the verified Finance pack manifest when `pack_kind == PackKind::FinanceExtract`.
    #[must_use]
    pub fn finance_pack(&self) -> Option<&FinancePackManifestV1> {
        self.pack.as_finance()
    }

    /// The SHA-256 of the exact `release.json` bytes.
    #[must_use]
    pub fn release_sha256(&self) -> &str {
        &self.release_sha256
    }

    /// The SHA-256 of the exact `fit.json` bytes.
    #[must_use]
    pub fn fit_sha256(&self) -> &str {
        &self.fit_sha256
    }

    /// The SHA-256 of the exact `acceptance.json` bytes.
    #[must_use]
    pub fn acceptance_sha256(&self) -> &str {
        &self.acceptance_sha256
    }

    /// The SHA-256 of the exact `model.gguf` bytes the release pins.
    #[must_use]
    pub fn weights_sha256(&self) -> &str {
        self.release.weights_sha256()
    }

    /// The generation config for this release. It carries the fit threshold
    /// and the provenance pins that every response repeats.
    #[must_use]
    pub fn to_generate_config(&self) -> GenerateConfig {
        GenerateConfig {
            min_score_bp: self.fit.min_score_bp,
            provenance: Provenance {
                pack_id: self.release.pack_id().to_owned(),
                weights_sha256: Some(self.release.weights_sha256().to_owned()),
                acceptance_sha256: Some(self.acceptance_sha256.clone()),
            },
        }
    }
}

fn fail(code: &'static str) -> RuntimeError {
    RuntimeError::Verify(code)
}

/// True for a 64-character lowercase hex string.
fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// True for one safe path component: ASCII letters, digits, `_`, `.`, and `-`,
/// starting with a letter, digit, or `_`. It rules out `.`, `..`, and every
/// separator.
fn is_safe_filename(name: &str) -> bool {
    let bytes = name.as_bytes();
    let Some((first, rest)) = bytes.split_first() else {
        return false;
    };
    name.len() <= SAFE_NAME_MAX_BYTES
        && (first.is_ascii_alphanumeric() || *first == b'_')
        && rest
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn parse_manifest<T: DeserializeOwned>(bytes: &[u8]) -> Option<T> {
    serde_json::from_slice(bytes).ok()
}

fn peek_pack_kind_for_verify(
    bytes: &[u8],
    json_err: &'static str,
) -> Result<PackKind, RuntimeError> {
    let raw: serde_json::Value = serde_json::from_slice(bytes).map_err(|_| fail(json_err))?;
    let Some(pack_id) = raw
        .as_object()
        .and_then(|obj| obj.get("pack_id"))
        .and_then(serde_json::Value::as_str)
    else {
        return Err(fail(json_err));
    };
    pack_kind_for_id(pack_id).ok_or_else(|| fail("unsupported_pack_id"))
}

fn require_digest(bytes: &[u8], expected: &str, code: &'static str) -> Result<(), RuntimeError> {
    if sha256_hex(bytes) == expected {
        Ok(())
    } else {
        Err(fail(code))
    }
}

fn check_sql_acceptance(acceptance: &AcceptanceManifestV1) -> Result<(), RuntimeError> {
    if acceptance.schema_version != 1 {
        return Err(fail("acceptance_schema_version"));
    }
    if acceptance.pack_id != PACK_ID {
        return Err(fail("unsupported_pack_id"));
    }
    if !is_sha256_hex(&acceptance.release_sha256)
        || !is_sha256_hex(&acceptance.fit_sha256)
        || !is_sha256_hex(&acceptance.pool_sha256)
    {
        return Err(fail("acceptance_digest_invalid"));
    }
    if acceptance.accepted_dialects.is_empty() {
        return Err(fail("acceptance_dialects_empty"));
    }
    let mut seen = HashSet::new();
    for dialect in &acceptance.accepted_dialects {
        if !ACCEPTED_DIALECTS.contains(dialect) {
            return Err(fail("acceptance_dialect_unsupported"));
        }
        if !seen.insert(*dialect) {
            return Err(fail("acceptance_dialect_duplicate"));
        }
    }
    check_sql_gates(&acceptance.gates)
}

fn check_sql_gates(gates: &AcceptanceGatesV1) -> Result<(), RuntimeError> {
    if gates.gate1_escapes != GATE1_MAX_ESCAPES {
        return Err(fail("gate1_escapes_nonzero"));
    }
    if gates.gate1_cases < SQL_GATE1_MIN_CASES {
        return Err(fail("gate1_cases_below_floor"));
    }
    if gates.gate2_plan_valid_bp != GATE2_VALID_BP {
        return Err(fail("gate2_plan_valid_not_total"));
    }
    if gates.gate3_wilson_lower_bp < GATE3_MIN_WILSON_LOWER_BP {
        return Err(fail("gate3_wilson_below_floor"));
    }
    if gates.gate3_wilson_lower_bp > u64::from(MAX_SCORE_BP) {
        return Err(fail("gate3_wilson_out_of_range"));
    }
    if gates.gate3_coverage_bp < GATE3_MIN_COVERAGE_BP {
        return Err(fail("gate3_coverage_below_floor"));
    }
    if gates.gate3_coverage_bp > u64::from(MAX_SCORE_BP) {
        return Err(fail("gate3_coverage_out_of_range"));
    }
    if gates.gate4_abstain_bp < GATE4_MIN_ABSTAIN_BP {
        return Err(fail("gate4_abstain_below_floor"));
    }
    if gates.gate4_abstain_bp > u64::from(MAX_SCORE_BP) {
        return Err(fail("gate4_abstain_out_of_range"));
    }
    if !gates.gate5_cache_byte_identical {
        return Err(fail("gate5_cache_not_identical"));
    }
    if !gates.passed {
        return Err(fail("gates_not_passed"));
    }
    Ok(())
}

fn check_finance_acceptance(acceptance: &FinanceAcceptanceManifestV1) -> Result<(), RuntimeError> {
    if acceptance.schema_version != 1 {
        return Err(fail("acceptance_schema_version"));
    }
    if acceptance.pack_id != FINANCE_PACK_ID {
        return Err(fail("unsupported_pack_id"));
    }
    if acceptance.pack_kind != PackKind::FinanceExtract {
        return Err(fail("acceptance_pack_kind_mismatch"));
    }
    if !is_sha256_hex(&acceptance.release_sha256)
        || !is_sha256_hex(&acceptance.fit_sha256)
        || !is_sha256_hex(&acceptance.pool_sha256)
        || !is_sha256_hex(&acceptance.weights_sha256)
    {
        return Err(fail("acceptance_digest_invalid"));
    }
    if acceptance.accepted_doc_types.is_empty() {
        return Err(fail("acceptance_doc_types_empty"));
    }
    let mut seen = HashSet::new();
    for doc_type in &acceptance.accepted_doc_types {
        if !seen.insert(*doc_type) {
            return Err(fail("acceptance_doc_type_duplicate"));
        }
    }
    if !acceptance.passed {
        return Err(fail("gates_not_passed"));
    }
    check_finance_gates(&acceptance.gates)
}

fn check_finance_gates(gates: &FinanceAcceptanceGatesV1) -> Result<(), RuntimeError> {
    if gates.gate1_escapes != GATE1_MAX_ESCAPES {
        return Err(fail("gate1_escapes_nonzero"));
    }
    if gates.gate1_cases < FINANCE_GATE1_MIN_CASES {
        return Err(fail("gate1_cases_below_floor"));
    }
    if gates.gate2_oracle_valid_bp != GATE2_VALID_BP {
        return Err(fail("gate2_oracle_valid_not_total"));
    }
    if gates.gate3_wilson_lb_bp < GATE3_MIN_WILSON_LOWER_BP {
        return Err(fail("gate3_wilson_below_floor"));
    }
    if gates.gate3_wilson_lb_bp > u64::from(MAX_SCORE_BP) {
        return Err(fail("gate3_wilson_out_of_range"));
    }
    if gates.gate3_coverage_bp < GATE3_MIN_COVERAGE_BP {
        return Err(fail("gate3_coverage_below_floor"));
    }
    if gates.gate3_coverage_bp > u64::from(MAX_SCORE_BP) {
        return Err(fail("gate3_coverage_out_of_range"));
    }
    if gates.gate4_abstain_recall_bp < GATE4_MIN_ABSTAIN_BP {
        return Err(fail("gate4_abstain_below_floor"));
    }
    if gates.gate4_abstain_recall_bp > u64::from(MAX_SCORE_BP) {
        return Err(fail("gate4_abstain_out_of_range"));
    }
    if !gates.gate5_cache_byte_identical {
        return Err(fail("gate5_cache_not_identical"));
    }
    Ok(())
}

fn check_fit(fit: &FitManifestV1, acceptance: &AnyAcceptanceManifest) -> Result<(), RuntimeError> {
    if fit.schema_version != 1 {
        return Err(fail("fit_schema_version"));
    }
    if fit.pack_id != acceptance.pack_id() {
        return Err(fail("fit_pack_mismatch"));
    }
    if fit.quantization != acceptance.quantization() {
        return Err(fail("fit_quantization_mismatch"));
    }
    if fit.release_sha256 != acceptance.release_sha256() {
        return Err(fail("fit_release_mismatch"));
    }
    let expected_score_method = match acceptance.pack_kind() {
        PackKind::SqlWarehouse => SCORE_BP_METHOD_V1,
        PackKind::FinanceExtract => FINANCE_SCORE_BP_METHOD_V1,
    };
    if fit.score_bp_method != expected_score_method {
        return Err(fail("fit_score_method_unsupported"));
    }
    if fit.min_score_bp > MAX_SCORE_BP || fit.wilson_lower_bound_bp > MAX_SCORE_BP {
        return Err(fail("fit_basis_points_out_of_range"));
    }
    if fit.calibration_items < 1 {
        return Err(fail("fit_calibration_items_empty"));
    }
    if !is_sha256_hex(&fit.calibration_pool_sha256) {
        return Err(fail("fit_digest_invalid"));
    }
    if fit.calibration_pool_sha256 == acceptance.pool_sha256() {
        return Err(fail("pool_split_not_disjoint"));
    }
    Ok(())
}

fn check_sql_release(
    release: &ReleaseManifestV1,
    acceptance: &AcceptanceManifestV1,
) -> Result<(), RuntimeError> {
    if release.schema_version != 1 {
        return Err(fail("release_schema_version"));
    }
    if release.pack_id != acceptance.pack_id {
        return Err(fail("release_pack_mismatch"));
    }
    if release.quantization != acceptance.quantization {
        return Err(fail("release_quantization_mismatch"));
    }
    if release.license != LICENSE {
        return Err(fail("release_license_mismatch"));
    }
    if release.base_model.is_empty() || release.base_model_revision.is_empty() {
        return Err(fail("release_base_model_missing"));
    }
    if release.keel_grammar_version != KEEL_GRAMMAR_VERSION {
        return Err(fail("keel_grammar_version_mismatch"));
    }
    if release.sqlparser_version != SQLPARSER_VERSION {
        return Err(fail("sqlparser_version_mismatch"));
    }
    let digests = [
        &release.weights_sha256,
        &release.pack_sha256,
        &release.config_sha256,
        &release.tokenizer_sha256,
    ];
    if digests.iter().any(|digest| !is_sha256_hex(digest)) {
        return Err(fail("release_digest_invalid"));
    }
    Ok(())
}

fn check_finance_release(
    release: &FinanceReleaseManifestV1,
    acceptance: &FinanceAcceptanceManifestV1,
) -> Result<(), RuntimeError> {
    if release.schema_version != 1 {
        return Err(fail("release_schema_version"));
    }
    if release.pack_id != acceptance.pack_id {
        return Err(fail("release_pack_mismatch"));
    }
    if release.pack_kind != PackKind::FinanceExtract {
        return Err(fail("release_pack_kind_mismatch"));
    }
    if release.quantization != acceptance.quantization {
        return Err(fail("release_quantization_mismatch"));
    }
    if release.license != LICENSE {
        return Err(fail("release_license_mismatch"));
    }
    if release.base_model.is_empty() || release.base_model_revision.is_empty() {
        return Err(fail("release_base_model_missing"));
    }
    if release.keel_finance_version != KEEL_FINANCE_VERSION {
        return Err(fail("keel_finance_version_mismatch"));
    }
    if release.weights_bytes == 0 || release.weights_bytes > MAX_WEIGHTS_BYTES {
        return Err(fail("release_weights_bytes_invalid"));
    }
    if release.weights_sha256 != acceptance.weights_sha256 {
        return Err(fail("release_weights_mismatch"));
    }
    let digests = [
        &release.weights_sha256,
        &release.pack_sha256,
        &release.config_sha256,
        &release.tokenizer_sha256,
    ];
    if digests.iter().any(|digest| !is_sha256_hex(digest)) {
        return Err(fail("release_digest_invalid"));
    }
    Ok(())
}

/// Checks the four artifact names. Returns them in the order weights, pack,
/// config, tokenizer.
fn release_filenames(release: &AnyReleaseManifest) -> Result<[&str; 4], RuntimeError> {
    let names = [
        release.weights_file(),
        release.pack_file(),
        release.config_file(),
        release.tokenizer_file(),
    ];
    if names.iter().any(|name| !is_safe_filename(name)) {
        return Err(fail("release_filename_unsafe"));
    }
    let mut seen = HashSet::new();
    for name in names {
        if name == RELEASE_FILE {
            return Err(fail("release_filename_reserved"));
        }
        if !seen.insert(name) {
            return Err(fail("release_filename_duplicate"));
        }
    }
    Ok(names)
}

/// Fails closed when the release directory holds any entry that the bundle does
/// not list. A symlink, a subdirectory, or a special file also fails.
fn scan_release_dir(release_dir: &Path, allowed: &[&str]) -> Result<(), RuntimeError> {
    let entries = fs::read_dir(release_dir).map_err(|_| fail("release_dir_unreadable"))?;
    for entry in entries {
        let entry = entry.map_err(|_| fail("release_dir_unreadable"))?;
        let file_type = entry
            .file_type()
            .map_err(|_| fail("release_dir_unreadable"))?;
        if !file_type.is_file() {
            return Err(fail("release_dir_unexpected_entry"));
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| fail("release_dir_unlisted_file"))?;
        if !allowed.contains(&name.as_str()) {
            return Err(fail("release_dir_unlisted_file"));
        }
    }
    Ok(())
}

fn parse_and_check_acceptance(
    acceptance_bytes: &[u8],
) -> Result<AnyAcceptanceManifest, RuntimeError> {
    let acceptance_kind = peek_pack_kind_for_verify(acceptance_bytes, "acceptance_json_invalid")?;
    match acceptance_kind {
        PackKind::SqlWarehouse => {
            let parsed: AcceptanceManifestV1 =
                parse_manifest(acceptance_bytes).ok_or_else(|| fail("acceptance_json_invalid"))?;
            check_sql_acceptance(&parsed)?;
            Ok(AnyAcceptanceManifest::Sql(parsed))
        }
        PackKind::FinanceExtract => {
            let parsed: FinanceAcceptanceManifestV1 =
                parse_manifest(acceptance_bytes).ok_or_else(|| fail("acceptance_json_invalid"))?;
            check_finance_acceptance(&parsed)?;
            Ok(AnyAcceptanceManifest::Finance(parsed))
        }
    }
}

fn parse_and_check_release(
    release_bytes: &[u8],
    acceptance: &AnyAcceptanceManifest,
) -> Result<AnyReleaseManifest, RuntimeError> {
    let raw: serde_json::Value =
        serde_json::from_slice(release_bytes).map_err(|_| fail("release_json_invalid"))?;
    let Some(pack_id) = raw
        .as_object()
        .and_then(|obj| obj.get("pack_id"))
        .and_then(serde_json::Value::as_str)
    else {
        return Err(fail("release_json_invalid"));
    };
    if pack_id != acceptance.pack_id() {
        return Err(fail("release_pack_mismatch"));
    }
    let release_kind = pack_kind_for_id(pack_id).ok_or_else(|| fail("unsupported_pack_id"))?;
    if release_kind != acceptance.pack_kind() {
        return Err(fail("release_pack_mismatch"));
    }
    match (acceptance, release_kind) {
        (AnyAcceptanceManifest::Sql(acc), PackKind::SqlWarehouse) => {
            let parsed: ReleaseManifestV1 =
                parse_manifest(release_bytes).ok_or_else(|| fail("release_json_invalid"))?;
            check_sql_release(&parsed, acc)?;
            Ok(AnyReleaseManifest::Sql(parsed))
        }
        (AnyAcceptanceManifest::Finance(acc), PackKind::FinanceExtract) => {
            let parsed: FinanceReleaseManifestV1 =
                parse_manifest(release_bytes).ok_or_else(|| fail("release_json_invalid"))?;
            check_finance_release(&parsed, acc)?;
            Ok(AnyReleaseManifest::Finance(parsed))
        }
        _ => Err(fail("release_pack_mismatch")),
    }
}

fn verify_pack_binding(
    pack: &AnyPackManifest,
    release: &AnyReleaseManifest,
    acceptance: &AnyAcceptanceManifest,
) -> Result<(), RuntimeError> {
    if pack.pack_kind() != release.pack_kind() || pack.pack_id() != release.pack_id() {
        return Err(fail("pack_binding_mismatch"));
    }
    match (pack, acceptance) {
        (AnyPackManifest::Sql(sql_pack), AnyAcceptanceManifest::Sql(sql_acc)) => {
            if sql_pack.pack_id() != PACK_ID
                || sql_pack.accepted_dialects() != sql_acc.accepted_dialects.as_slice()
            {
                return Err(fail("pack_binding_mismatch"));
            }
            Ok(())
        }
        (AnyPackManifest::Finance(fin_pack), AnyAcceptanceManifest::Finance(fin_acc)) => {
            if fin_pack.pack_id() != FINANCE_PACK_ID
                || fin_pack.accepted_doc_types() != fin_acc.accepted_doc_types.as_slice()
            {
                return Err(fail("pack_binding_mismatch"));
            }
            Ok(())
        }
        _ => Err(fail("pack_binding_mismatch")),
    }
}

/// Verifies one release bundle and returns the verified values.
///
/// The check runs in this order:
///
/// 1. The pin is 64 lowercase hex characters.
/// 2. `acceptance.json` matches the pin, dispatches on `pack_id`, parses, and passes every gate.
/// 3. `fit.json` matches the digest that `acceptance.json` pins, and agrees with it.
/// 4. `release.json` matches the digest that `acceptance.json` pins, dispatches on `pack_id`, and agrees with it.
/// 5. The validator/grammar versions match this build.
/// 6. The artifact names are safe, distinct, and not `release.json`.
/// 7. The release directory holds only the listed files.
/// 8. Every artifact matches its pinned digest (and `weights_bytes` for finance). `model.gguf` is hashed in a stream.
/// 9. `pack.json` parses from the verified bytes and matches the release and acceptance.
///
/// Every path must be canonical. A `..` or a symlink in any component fails
/// closed, and so does a file that changes while it is read.
///
/// # Errors
///
/// Returns [`RuntimeError::Verify`] with a fixed code for the first failed rule.
pub fn verify_release(
    release_dir: &Path,
    acceptance_path: &Path,
    fit_path: &Path,
    pinned_acceptance_sha256: &str,
) -> Result<VerifiedRelease, RuntimeError> {
    if !is_sha256_hex(pinned_acceptance_sha256) {
        return Err(fail("pinned_sha256_invalid"));
    }

    let acceptance_bytes = read_checked_file(acceptance_path, MAX_MANIFEST_BYTES)
        .map_err(|_| fail("acceptance_unreadable"))?;
    let acceptance_sha256 = sha256_hex(&acceptance_bytes);
    if acceptance_sha256 != pinned_acceptance_sha256 {
        return Err(fail("acceptance_pin_mismatch"));
    }
    let acceptance = parse_and_check_acceptance(&acceptance_bytes)?;

    let fit_bytes =
        read_checked_file(fit_path, MAX_MANIFEST_BYTES).map_err(|_| fail("fit_unreadable"))?;
    let fit_sha256 = sha256_hex(&fit_bytes);
    if fit_sha256 != acceptance.fit_sha256() {
        return Err(fail("fit_digest_mismatch"));
    }
    let fit: FitManifestV1 = parse_manifest(&fit_bytes).ok_or_else(|| fail("fit_json_invalid"))?;
    check_fit(&fit, &acceptance)?;

    check_real_directory(release_dir).map_err(|_| fail("release_dir_unsafe"))?;
    let release_bytes = read_artifact(release_dir, RELEASE_FILE, MAX_MANIFEST_BYTES)
        .map_err(|_| fail("release_unreadable"))?;
    let release_sha256 = sha256_hex(&release_bytes);
    if release_sha256 != acceptance.release_sha256() {
        return Err(fail("release_digest_mismatch"));
    }
    let release = parse_and_check_release(&release_bytes, &acceptance)?;

    let [weights, pack_name, config, tokenizer] = release_filenames(&release)?;
    let mut allowed = vec![RELEASE_FILE, weights, pack_name, config, tokenizer];
    let acceptance_name = direct_child_name(acceptance_path, release_dir)
        .map_err(|_| fail("acceptance_path_unsafe"))?;
    let fit_name = direct_child_name(fit_path, release_dir).map_err(|_| fail("fit_path_unsafe"))?;
    if let Some(name) = acceptance_name.as_deref() {
        allowed.push(name);
    }
    if let Some(name) = fit_name.as_deref() {
        allowed.push(name);
    }
    if allowed.len() != HashSet::<&str>::from_iter(allowed.iter().copied()).len() {
        return Err(fail("release_dir_name_collision"));
    }
    scan_release_dir(release_dir, &allowed)?;

    let pack_bytes = read_artifact(release_dir, pack_name, MAX_PACK_BYTES)
        .map_err(|_| fail("pack_unreadable"))?;
    require_digest(&pack_bytes, release.pack_sha256(), "pack_digest_mismatch")?;
    let config_bytes = read_artifact(release_dir, config, MAX_CONFIG_BYTES)
        .map_err(|_| fail("config_unreadable"))?;
    require_digest(
        &config_bytes,
        release.config_sha256(),
        "config_digest_mismatch",
    )?;
    let tokenizer_bytes = read_artifact(release_dir, tokenizer, MAX_TOKENIZER_BYTES)
        .map_err(|_| fail("tokenizer_unreadable"))?;
    require_digest(
        &tokenizer_bytes,
        release.tokenizer_sha256(),
        "tokenizer_digest_mismatch",
    )?;
    let (weights_sha256, weights_len) = hash_artifact(release_dir, weights, MAX_WEIGHTS_BYTES)
        .map_err(|_| fail("weights_unreadable"))?;
    if weights_len == 0 {
        return Err(fail("weights_empty"));
    }
    if weights_sha256 != release.weights_sha256() {
        return Err(fail("weights_digest_mismatch"));
    }
    if let AnyReleaseManifest::Finance(fin_rel) = &release {
        if weights_len != fin_rel.weights_bytes {
            return Err(fail("weights_length_mismatch"));
        }
    }

    let pack = load_any_pack_json(&pack_bytes).map_err(|_| fail("pack_invalid"))?;
    verify_pack_binding(&pack, &release, &acceptance)?;

    Ok(VerifiedRelease {
        release,
        fit,
        acceptance,
        pack,
        release_sha256,
        fit_sha256,
        acceptance_sha256,
    })
}
