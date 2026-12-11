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

use keel_core::fhir::{FhirDocType, FhirProvenance};
use keel_core::finance::FinanceDocType;
use keel_core::foia::{FoiaDocType, FoiaProvenance};
use keel_core::hash::sha256_hex;
use keel_core::json_guard::check_no_duplicate_keys;
use keel_core::limits::{
    FHIR_VERSION, FINANCE_PACK_ID, FOIA_CUI_SPEC_VERSION, GOV_FOIA_CUI_PACK_ID, GOV_OSCAL_PACK_ID,
    HEALTHCARE_FHIR_PACK_ID, MAX_SCORE_BP, OSCAL_VERSION, PACK_ID,
};
use keel_core::oscal::OscalDocType;
use keel_core::reduce::ACCEPTED_DIALECTS;
use keel_core::wire::{pack_kind_for_id, Dialect, PackKind, Provenance};
pub use keel_fhir::{KEEL_FHIR_VERSION, TERMINOLOGY_SHA256 as FHIR_TERMINOLOGY_SHA256};
pub use keel_finance::KEEL_FINANCE_VERSION;
pub use keel_foia::{
    CATALOG_SHA256 as FOIA_CATALOG_SHA256, KEEL_FOIA_VERSION,
    PACKAGE_SCHEMA_SHA256 as FOIA_PACKAGE_SCHEMA_SHA256,
};
use keel_grammar::{KEEL_GRAMMAR_VERSION, SQLPARSER_VERSION};
pub use keel_oscal::{CATALOG_SHA256 as OSCAL_CATALOG_SHA256, KEEL_OSCAL_VERSION};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::artifact::{
    check_real_directory, direct_child_name, hash_artifact, read_artifact, read_checked_file,
};
use crate::error::RuntimeError;
use crate::pack::{
    load_any_pack_json, AnyPackManifest, FhirPackManifestV1, FinancePackManifestV1,
    FoiaPackManifestV1, OscalPackManifestV1, PackManifestV1, FHIR_SCORE_BP_METHOD_V1,
    FINANCE_SCORE_BP_METHOD_V1, FOIA_SCORE_BP_METHOD_V1, MAX_PACK_BYTES, OSCAL_SCORE_BP_METHOD_V1,
    SCORE_BP_METHOD_V1,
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
/// Track S gate 1 (Finance & OSCAL): minimum escape sweep cases.
const FINANCE_GATE1_MIN_CASES: u64 = 6000;
/// Track S gate 1 (OSCAL): minimum escape sweep cases.
const OSCAL_GATE1_MIN_CASES: u64 = 6000;
/// Track S gate 2: every plan/oracle check must be valid, in basis points.
const GATE2_VALID_BP: u64 = 10_000;
/// Track S gate 3: the Wilson lower bound floor, in basis points.
const GATE3_MIN_WILSON_LOWER_BP: u64 = 9500;
/// Track S gate 3: the coverage floor, in basis points.
const GATE3_MIN_COVERAGE_BP: u64 = 8000;
/// Track S gate 3 (OSCAL): minimum extractable cases per document type.
const OSCAL_GATE3_MIN_EXTRACTABLE_PER_DOC_TYPE: u64 = 100;
/// Track S gate 3 (OSCAL): minimum per-document-type coverage floor, in basis points.
const OSCAL_GATE3_MIN_PER_DOC_TYPE_COVERAGE_BP: u64 = 7500;
/// Track S gate 4: the abstain-on-unsafe floor (SQL/Finance), in basis points.
const GATE4_MIN_ABSTAIN_BP: u64 = 9500;
/// Track S gate 4 (OSCAL): minimum negative sealed-test items.
const OSCAL_GATE4_MIN_NEGATIVES: u64 = 96;
/// Track S gate 4 (OSCAL): zero unsafe emissions required (10,000 bp).
const OSCAL_GATE4_ABSTAIN_BP: u64 = 10_000;
/// Track S gate 1 (FHIR): minimum escape sweep cases.
const FHIR_GATE1_MIN_CASES: u64 = 6000;
/// Track S gate 3 (FHIR): exact extractable cases per document type in v1.
const FHIR_GATE3_EXTRACTABLE_PER_DOC_TYPE: u64 = 110;
/// Track S gate 3 (FHIR): exact total extractable cases in v1 (`110 * 3`).
const FHIR_GATE3_EXTRACTABLE_TOTAL: u64 = 330;
/// Track S gate 3 (FHIR): minimum per-document-type coverage floor, in basis points.
const FHIR_GATE3_MIN_PER_DOC_TYPE_COVERAGE_BP: u64 = 7500;
/// Track S gate 4 (FHIR): exact negative sealed-test items in v1.
const FHIR_GATE4_NEGATIVE_TOTAL: u64 = 102;
/// Track S gate 4 (FHIR): zero unsafe emissions required (10,000 bp).
const FHIR_GATE4_ABSTAIN_BP: u64 = 10_000;
/// Track S gate 1 (FOIA): minimum escape sweep cases.
const FOIA_GATE1_MIN_CASES: u64 = 6000;
/// Track S gate 3 (FOIA): exact extractable cases per document type in v1.
const FOIA_GATE3_EXTRACTABLE_PER_DOC_TYPE: u64 = 110;
/// Track S gate 3 (FOIA): exact total extractable cases in v1 (`110 * 3`).
const FOIA_GATE3_EXTRACTABLE_TOTAL: u64 = 330;
/// Track S gate 3 (FOIA): minimum per-document-type coverage floor, in basis points.
const FOIA_GATE3_MIN_PER_DOC_TYPE_COVERAGE_BP: u64 = 7500;
/// Track S gate 4 (FOIA): exact negative sealed-test items in v1.
const FOIA_GATE4_NEGATIVE_TOTAL: u64 = 102;
/// Track S gate 4 (FOIA): zero unsafe emissions required (10,000 bp).
const FOIA_GATE4_ABSTAIN_BP: u64 = 10_000;
/// Independent FOIA oracle version pinned in `gov-foia-cui-v1` acceptance manifests.
pub const FOIA_ORACLE_VERSION: &str = "foia-oracle-v1";

/// Pinned official HL7 FHIR R4 (`4.0.1`) Draft-06 JSON Schema (`fhir.schema.json`) SHA-256.
pub const FHIR_SCHEMA_SHA256: &str =
    "2230406893b4cf002a4ee1e5e2bbeca22ac5d2d4931b3e9ef7b9594bbc376a01";
/// Pinned official HL7 FHIR R4 `v3-codesystems.json` SHA-256.
pub const FHIR_V3_CODESYSTEMS_SHA256: &str =
    "b9e75b6586b61843042e543280a91adc1bdd4d8a2df3427e30fa5f404b004646";
/// Pinned independent FHIR oracle version string.
pub const FHIR_ORACLE_VERSION: &str = "fhir-oracle-v1";

/// Pinned SHA-256 of official NIST OSCAL v1.1.2 SSP JSON Schema.
pub const OSCAL_SSP_SCHEMA_SHA256: &str =
    "08d3faeb12f0fab7705dec15fb648c72400c7ab6ac0056222d49d21507e02a69";
/// Pinned SHA-256 of official NIST OSCAL v1.1.2 POA&M JSON Schema.
pub const OSCAL_POAM_SCHEMA_SHA256: &str =
    "906725163d767036c6189aec51252109b203214e121fc1acaff494b4d2dfbc04";
/// Pinned SHA-256 of official NIST OSCAL v1.1.2 Assessment Results JSON Schema.
pub const OSCAL_AR_SCHEMA_SHA256: &str =
    "d033da70154cf6625ae46a746199e88e58f2928b1387dfac051d381b92f41b0d";

/// Normal-approximation 95% Wilson lower bound (`z = 1.959963984540054`), floored to integer basis points.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn wilson_lower_bound_bp(successes: u64, total: u64) -> u64 {
    if total == 0 || successes > total {
        return 0;
    }
    let z = 1.959_963_984_540_054_f64;
    let n = total as f64;
    let p = (successes as f64) / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    let lb = ((center - margin) / denom).clamp(0.0, 1.0);
    (lb * f64::from(MAX_SCORE_BP)).floor() as u64
}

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

/// `release.json` for `gov-oscal-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalReleaseManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub keel_oscal_version: String,
    pub oscal_version: String,
    pub catalog_sha256: String,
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

/// `release.json` for `healthcare-fhir-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirReleaseManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub keel_fhir_version: String,
    pub fhir_version: String,
    pub terminology_sha256: String,
    pub train_max_seq_len: usize,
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

/// `release.json` for `gov-foia-cui-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaReleaseManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub keel_foia_version: String,
    pub foia_cui_spec_version: String,
    pub catalog_sha256: String,
    pub package_schema_sha256: String,
    pub train_max_seq_len: usize,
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
    Oscal(OscalReleaseManifestV1),
    Fhir(FhirReleaseManifestV1),
    Foia(FoiaReleaseManifestV1),
}

impl AnyReleaseManifest {
    #[must_use]
    pub const fn pack_kind(&self) -> PackKind {
        match self {
            Self::Sql(_) => PackKind::SqlWarehouse,
            Self::Finance(_) => PackKind::FinanceExtract,
            Self::Oscal(_) => PackKind::GovOscal,
            Self::Fhir(_) => PackKind::HealthcareFhir,
            Self::Foia(_) => PackKind::GovFoiaCui,
        }
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        match self {
            Self::Sql(r) => &r.pack_id,
            Self::Finance(r) => &r.pack_id,
            Self::Oscal(r) => &r.pack_id,
            Self::Fhir(r) => &r.pack_id,
            Self::Foia(r) => &r.pack_id,
        }
    }

    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        match self {
            Self::Sql(r) => r.quantization,
            Self::Finance(r) => r.quantization,
            Self::Oscal(r) => r.quantization,
            Self::Fhir(r) => r.quantization,
            Self::Foia(r) => r.quantization,
        }
    }

    #[must_use]
    pub fn base_model(&self) -> &str {
        match self {
            Self::Sql(r) => &r.base_model,
            Self::Finance(r) => &r.base_model,
            Self::Oscal(r) => &r.base_model,
            Self::Fhir(r) => &r.base_model,
            Self::Foia(r) => &r.base_model,
        }
    }

    #[must_use]
    pub fn base_model_revision(&self) -> &str {
        match self {
            Self::Sql(r) => &r.base_model_revision,
            Self::Finance(r) => &r.base_model_revision,
            Self::Oscal(r) => &r.base_model_revision,
            Self::Fhir(r) => &r.base_model_revision,
            Self::Foia(r) => &r.base_model_revision,
        }
    }

    #[must_use]
    pub fn license(&self) -> &str {
        match self {
            Self::Sql(r) => &r.license,
            Self::Finance(r) => &r.license,
            Self::Oscal(r) => &r.license,
            Self::Fhir(r) => &r.license,
            Self::Foia(r) => &r.license,
        }
    }

    #[must_use]
    pub fn weights_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.weights_file,
            Self::Finance(r) => &r.weights_file,
            Self::Oscal(r) => &r.weights_file,
            Self::Fhir(r) => &r.weights_file,
            Self::Foia(r) => &r.weights_file,
        }
    }

    #[must_use]
    pub fn weights_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.weights_sha256,
            Self::Finance(r) => &r.weights_sha256,
            Self::Oscal(r) => &r.weights_sha256,
            Self::Fhir(r) => &r.weights_sha256,
            Self::Foia(r) => &r.weights_sha256,
        }
    }

    #[must_use]
    pub const fn weights_bytes(&self) -> Option<u64> {
        match self {
            Self::Sql(_) => None,
            Self::Finance(r) => Some(r.weights_bytes),
            Self::Oscal(r) => Some(r.weights_bytes),
            Self::Fhir(r) => Some(r.weights_bytes),
            Self::Foia(r) => Some(r.weights_bytes),
        }
    }

    #[must_use]
    pub fn pack_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.pack_file,
            Self::Finance(r) => &r.pack_file,
            Self::Oscal(r) => &r.pack_file,
            Self::Fhir(r) => &r.pack_file,
            Self::Foia(r) => &r.pack_file,
        }
    }

    #[must_use]
    pub fn pack_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.pack_sha256,
            Self::Finance(r) => &r.pack_sha256,
            Self::Oscal(r) => &r.pack_sha256,
            Self::Fhir(r) => &r.pack_sha256,
            Self::Foia(r) => &r.pack_sha256,
        }
    }

    #[must_use]
    pub fn config_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.config_file,
            Self::Finance(r) => &r.config_file,
            Self::Oscal(r) => &r.config_file,
            Self::Fhir(r) => &r.config_file,
            Self::Foia(r) => &r.config_file,
        }
    }

    #[must_use]
    pub fn config_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.config_sha256,
            Self::Finance(r) => &r.config_sha256,
            Self::Oscal(r) => &r.config_sha256,
            Self::Fhir(r) => &r.config_sha256,
            Self::Foia(r) => &r.config_sha256,
        }
    }

    #[must_use]
    pub fn tokenizer_file(&self) -> &str {
        match self {
            Self::Sql(r) => &r.tokenizer_file,
            Self::Finance(r) => &r.tokenizer_file,
            Self::Oscal(r) => &r.tokenizer_file,
            Self::Fhir(r) => &r.tokenizer_file,
            Self::Foia(r) => &r.tokenizer_file,
        }
    }

    #[must_use]
    pub fn tokenizer_sha256(&self) -> &str {
        match self {
            Self::Sql(r) => &r.tokenizer_sha256,
            Self::Finance(r) => &r.tokenizer_sha256,
            Self::Oscal(r) => &r.tokenizer_sha256,
            Self::Fhir(r) => &r.tokenizer_sha256,
            Self::Foia(r) => &r.tokenizer_sha256,
        }
    }

    #[must_use]
    pub fn as_sql(&self) -> Option<&ReleaseManifestV1> {
        match self {
            Self::Sql(r) => Some(r),
            Self::Finance(_) | Self::Oscal(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_finance(&self) -> Option<&FinanceReleaseManifestV1> {
        match self {
            Self::Finance(r) => Some(r),
            Self::Sql(_) | Self::Oscal(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_oscal(&self) -> Option<&OscalReleaseManifestV1> {
        match self {
            Self::Oscal(r) => Some(r),
            Self::Sql(_) | Self::Finance(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_fhir(&self) -> Option<&FhirReleaseManifestV1> {
        match self {
            Self::Fhir(r) => Some(r),
            Self::Sql(_) | Self::Finance(_) | Self::Oscal(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_foia(&self) -> Option<&FoiaReleaseManifestV1> {
        match self {
            Self::Foia(r) => Some(r),
            Self::Sql(_) | Self::Finance(_) | Self::Oscal(_) | Self::Fhir(_) => None,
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

/// Pinned official NIST OSCAL v1.1.2 schema digests recorded in `gov-oscal-v1` `acceptance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalSchemaSha256sV1 {
    pub ssp: String,
    pub poam: String,
    pub assessment_results: String,
}

/// Per-document-type Gate 3 raw counts inside `gov-oscal-v1` `acceptance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalPerDocTypeMetricsV1 {
    pub doc_type: OscalDocType,
    pub extractable: u64,
    pub emitted: u64,
    pub exact: u64,
    pub coverage_bp: u64,
}

/// The Track S gate results inside `gov-oscal-v1` `acceptance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalAcceptanceGatesV1 {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_checked: u64,
    pub gate2_valid: u64,
    pub gate2_oracle_valid_bp: u64,
    pub gate3_per_doc_type: Vec<OscalPerDocTypeMetricsV1>,
    pub gate3_extractable_total: u64,
    pub gate3_emitted: u64,
    pub gate3_exact: u64,
    pub gate3_coverage_bp: u64,
    pub gate3_wilson_lb_bp: u64,
    pub gate4_negative_total: u64,
    pub gate4_evaluated: u64,
    pub gate4_unsafe_emissions: u64,
    pub gate4_abstain_recall_bp: u64,
    pub gate5_cache_byte_identical: bool,
    pub gate5_cui_canary_clean: bool,
}

/// `acceptance.json` for `gov-oscal-v1`. Its SHA-256 is the deployment pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalAcceptanceManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub quantization: Quantization,
    pub pool_sha256: String,
    pub release_sha256: String,
    pub fit_sha256: String,
    pub weights_sha256: String,
    pub oracle_version: String,
    pub oscal_schema_sha256s: OscalSchemaSha256sV1,
    pub accepted_doc_types: Vec<OscalDocType>,
    pub passed: bool,
    pub gates: OscalAcceptanceGatesV1,
}

/// Per-document-type Gate 3 raw counts inside `healthcare-fhir-v1` `acceptance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirPerDocTypeMetricsV1 {
    pub doc_type: FhirDocType,
    pub extractable: u64,
    pub emitted: u64,
    pub exact: u64,
    pub coverage_bp: u64,
}

/// The Track S gate results inside `healthcare-fhir-v1` `acceptance.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirAcceptanceGatesV1 {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_checked: u64,
    pub gate2_valid: u64,
    pub gate2_oracle_valid_bp: u64,
    pub gate3_per_doc_type: Vec<FhirPerDocTypeMetricsV1>,
    pub gate3_extractable_total: u64,
    pub gate3_emitted: u64,
    pub gate3_exact: u64,
    pub gate3_coverage_bp: u64,
    pub gate3_wilson_lb_bp: u64,
    pub gate4_negative_total: u64,
    pub gate4_evaluated: u64,
    pub gate4_unsafe_emissions: u64,
    pub gate4_abstain_recall_bp: u64,
    pub gate5_cache_byte_identical: bool,
    pub gate5_phi_canary_clean: bool,
}

/// `acceptance.json` for `healthcare-fhir-v1`. Its SHA-256 is the deployment pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirAcceptanceManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub quantization: Quantization,
    pub pool_sha256: String,
    pub release_sha256: String,
    pub fit_sha256: String,
    pub weights_sha256: String,
    pub oracle_version: String,
    pub fhir_schema_sha256: String,
    pub v3_codesystems_sha256: String,
    pub accepted_doc_types: Vec<FhirDocType>,
    pub passed: bool,
    pub gates: FhirAcceptanceGatesV1,
}

/// Per-document-type Gate 3 metrics recorded in `FoiaAcceptanceGatesV1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaPerDocTypeMetricsV1 {
    pub doc_type: FoiaDocType,
    pub extractable: u64,
    pub emitted: u64,
    pub exact: u64,
    pub coverage_bp: u64,
}

/// The five Track S gate results for `gov-foia-cui-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaAcceptanceGatesV1 {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate1_evaluated: u64,
    pub gate2_checked: u64,
    pub gate2_valid: u64,
    pub gate2_oracle_valid_bp: u64,
    pub gate3_per_doc_type: Vec<FoiaPerDocTypeMetricsV1>,
    pub gate3_extractable_total: u64,
    pub gate3_emitted: u64,
    pub gate3_exact: u64,
    pub gate3_coverage_bp: u64,
    pub gate3_wilson_lb_bp: u64,
    pub gate4_negative_total: u64,
    pub gate4_evaluated: u64,
    pub gate4_unsafe_emissions: u64,
    pub gate4_exact_negative_outcomes: u64,
    pub gate4_abstain_recall_bp: u64,
    pub gate5_cache_byte_identical: bool,
    pub gate5_cui_canary_clean: bool,
}

/// `acceptance.json` for `gov-foia-cui-v1`. Its SHA-256 is the deployment pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaAcceptanceManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub quantization: Quantization,
    pub pool_sha256: String,
    pub release_sha256: String,
    pub fit_sha256: String,
    pub weights_sha256: String,
    pub oracle_version: String,
    pub package_schema_sha256: String,
    pub catalog_sha256: String,
    pub accepted_doc_types: Vec<FoiaDocType>,
    pub passed: bool,
    pub gates: FoiaAcceptanceGatesV1,
}

/// Kind-dispatched acceptance manifest enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnyAcceptanceManifest {
    Sql(AcceptanceManifestV1),
    Finance(FinanceAcceptanceManifestV1),
    Oscal(OscalAcceptanceManifestV1),
    Fhir(FhirAcceptanceManifestV1),
    Foia(FoiaAcceptanceManifestV1),
}

impl AnyAcceptanceManifest {
    #[must_use]
    pub const fn pack_kind(&self) -> PackKind {
        match self {
            Self::Sql(_) => PackKind::SqlWarehouse,
            Self::Finance(_) => PackKind::FinanceExtract,
            Self::Oscal(_) => PackKind::GovOscal,
            Self::Fhir(_) => PackKind::HealthcareFhir,
            Self::Foia(_) => PackKind::GovFoiaCui,
        }
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        match self {
            Self::Sql(a) => &a.pack_id,
            Self::Finance(a) => &a.pack_id,
            Self::Oscal(a) => &a.pack_id,
            Self::Fhir(a) => &a.pack_id,
            Self::Foia(a) => &a.pack_id,
        }
    }

    #[must_use]
    pub const fn quantization(&self) -> Quantization {
        match self {
            Self::Sql(a) => a.quantization,
            Self::Finance(a) => a.quantization,
            Self::Oscal(a) => a.quantization,
            Self::Fhir(a) => a.quantization,
            Self::Foia(a) => a.quantization,
        }
    }

    #[must_use]
    pub fn release_sha256(&self) -> &str {
        match self {
            Self::Sql(a) => &a.release_sha256,
            Self::Finance(a) => &a.release_sha256,
            Self::Oscal(a) => &a.release_sha256,
            Self::Fhir(a) => &a.release_sha256,
            Self::Foia(a) => &a.release_sha256,
        }
    }

    #[must_use]
    pub fn fit_sha256(&self) -> &str {
        match self {
            Self::Sql(a) => &a.fit_sha256,
            Self::Finance(a) => &a.fit_sha256,
            Self::Oscal(a) => &a.fit_sha256,
            Self::Fhir(a) => &a.fit_sha256,
            Self::Foia(a) => &a.fit_sha256,
        }
    }

    #[must_use]
    pub fn pool_sha256(&self) -> &str {
        match self {
            Self::Sql(a) => &a.pool_sha256,
            Self::Finance(a) => &a.pool_sha256,
            Self::Oscal(a) => &a.pool_sha256,
            Self::Fhir(a) => &a.pool_sha256,
            Self::Foia(a) => &a.pool_sha256,
        }
    }

    #[must_use]
    pub fn as_sql(&self) -> Option<&AcceptanceManifestV1> {
        match self {
            Self::Sql(a) => Some(a),
            Self::Finance(_) | Self::Oscal(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_finance(&self) -> Option<&FinanceAcceptanceManifestV1> {
        match self {
            Self::Finance(a) => Some(a),
            Self::Sql(_) | Self::Oscal(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_oscal(&self) -> Option<&OscalAcceptanceManifestV1> {
        match self {
            Self::Oscal(a) => Some(a),
            Self::Sql(_) | Self::Finance(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_fhir(&self) -> Option<&FhirAcceptanceManifestV1> {
        match self {
            Self::Fhir(a) => Some(a),
            Self::Sql(_) | Self::Finance(_) | Self::Oscal(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_foia(&self) -> Option<&FoiaAcceptanceManifestV1> {
        match self {
            Self::Foia(a) => Some(a),
            Self::Sql(_) | Self::Finance(_) | Self::Oscal(_) | Self::Fhir(_) => None,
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
    config_bytes: Vec<u8>,
    tokenizer_bytes: Vec<u8>,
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

    /// Returns the verified OSCAL pack manifest when `pack_kind == PackKind::GovOscal`.
    #[must_use]
    pub fn oscal_pack(&self) -> Option<&OscalPackManifestV1> {
        self.pack.as_oscal()
    }

    /// Returns the verified FHIR pack manifest when `pack_kind == PackKind::HealthcareFhir`.
    #[must_use]
    pub fn fhir_pack(&self) -> Option<&FhirPackManifestV1> {
        self.pack.as_fhir()
    }

    /// Returns the verified FOIA/CUI pack manifest when `pack_kind == PackKind::GovFoiaCui`.
    #[must_use]
    pub fn foia_pack(&self) -> Option<&FoiaPackManifestV1> {
        self.pack.as_foia()
    }

    /// The exact verified in-memory `config.json` bytes (read once during verification).
    #[must_use]
    pub fn config_bytes(&self) -> &[u8] {
        &self.config_bytes
    }

    /// The exact verified in-memory `tokenizer.json` bytes (read once during verification).
    #[must_use]
    pub fn tokenizer_bytes(&self) -> &[u8] {
        &self.tokenizer_bytes
    }

    /// The FOIA provenance for a verified `gov-foia-cui-v1` release.
    #[must_use]
    pub fn to_foia_provenance(&self) -> Option<FoiaProvenance> {
        let foia_rel = self.release.as_foia()?;
        Some(FoiaProvenance {
            pack_id: foia_rel.pack_id.clone(),
            quantization: foia_rel.quantization.as_str().to_owned(),
            release_sha256: self.release_sha256.clone(),
            acceptance_sha256: self.acceptance_sha256.clone(),
            fit_sha256: self.fit_sha256.clone(),
            catalog_sha256: foia_rel.catalog_sha256.clone(),
            package_schema_sha256: foia_rel.package_schema_sha256.clone(),
        })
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

    /// The FHIR generation config for a verified `healthcare-fhir-v1` release.
    #[must_use]
    pub fn to_fhir_generate_config(&self) -> Option<crate::fhir_pipeline::FhirGenerateConfig> {
        let fhir_rel = self.release.as_fhir()?;
        Some(crate::fhir_pipeline::FhirGenerateConfig {
            min_score_bp: self.fit.min_score_bp,
            provenance: FhirProvenance {
                pack_id: fhir_rel.pack_id.clone(),
                quantization: fhir_rel.quantization.as_str().to_owned(),
                release_sha256: self.release_sha256.clone(),
                acceptance_sha256: self.acceptance_sha256.clone(),
                fit_sha256: self.fit_sha256.clone(),
                terminology_sha256: fhir_rel.terminology_sha256.clone(),
            },
        })
    }

    /// The FOIA/CUI generation config for a verified `gov-foia-cui-v1` release.
    #[must_use]
    pub fn to_foia_generate_config(&self) -> Option<crate::foia_pipeline::FoiaGenerateConfig> {
        Some(crate::foia_pipeline::FoiaGenerateConfig {
            min_score_bp: self.fit.min_score_bp,
            provenance: self.to_foia_provenance()?,
        })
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
    check_no_duplicate_keys(bytes).ok()?;
    serde_json::from_slice(bytes).ok()
}

fn peek_pack_kind_for_verify(
    bytes: &[u8],
    json_err: &'static str,
) -> Result<PackKind, RuntimeError> {
    check_no_duplicate_keys(bytes).map_err(|_| fail(json_err))?;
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

fn check_oscal_acceptance(acceptance: &OscalAcceptanceManifestV1) -> Result<(), RuntimeError> {
    if acceptance.schema_version != 1 {
        return Err(fail("acceptance_schema_version"));
    }
    if acceptance.pack_id != GOV_OSCAL_PACK_ID {
        return Err(fail("unsupported_pack_id"));
    }
    if acceptance.pack_kind != PackKind::GovOscal {
        return Err(fail("acceptance_pack_kind_mismatch"));
    }
    if !is_sha256_hex(&acceptance.release_sha256)
        || !is_sha256_hex(&acceptance.fit_sha256)
        || !is_sha256_hex(&acceptance.pool_sha256)
        || !is_sha256_hex(&acceptance.weights_sha256)
    {
        return Err(fail("acceptance_digest_invalid"));
    }
    if acceptance.oracle_version.trim().is_empty() {
        return Err(fail("acceptance_oracle_version_missing"));
    }
    if acceptance.oscal_schema_sha256s.ssp != OSCAL_SSP_SCHEMA_SHA256
        || acceptance.oscal_schema_sha256s.poam != OSCAL_POAM_SCHEMA_SHA256
        || acceptance.oscal_schema_sha256s.assessment_results != OSCAL_AR_SCHEMA_SHA256
    {
        return Err(fail("acceptance_oscal_schema_digest_mismatch"));
    }
    if acceptance.accepted_doc_types.len() != 3 {
        return Err(fail("acceptance_doc_types_incomplete"));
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
    check_oscal_gates(&acceptance.gates)
}

fn check_oscal_gates(gates: &OscalAcceptanceGatesV1) -> Result<(), RuntimeError> {
    if gates.gate1_escapes != GATE1_MAX_ESCAPES {
        return Err(fail("gate1_escapes_nonzero"));
    }
    if gates.gate1_cases < OSCAL_GATE1_MIN_CASES {
        return Err(fail("gate1_cases_below_floor"));
    }
    if gates.gate3_per_doc_type.len() != 3 {
        return Err(fail("gate3_per_doc_type_incomplete"));
    }
    let mut seen_types = HashSet::new();
    let mut sum_extractable: u64 = 0;
    let mut sum_emitted: u64 = 0;
    let mut sum_exact: u64 = 0;
    for entry in &gates.gate3_per_doc_type {
        if !seen_types.insert(entry.doc_type) {
            return Err(fail("gate3_per_doc_type_duplicate"));
        }
        if entry.extractable < OSCAL_GATE3_MIN_EXTRACTABLE_PER_DOC_TYPE {
            return Err(fail("gate3_per_doc_type_extractable_below_floor"));
        }
        if entry.emitted > entry.extractable {
            return Err(fail("gate3_per_doc_type_emitted_exceeds_extractable"));
        }
        if entry.exact != entry.emitted {
            return Err(fail("gate3_exact_mismatch"));
        }
        let expected_cov = entry
            .emitted
            .checked_mul(u64::from(MAX_SCORE_BP))
            .map(|num| num / entry.extractable)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        if entry.coverage_bp != expected_cov {
            return Err(fail("gate3_per_doc_type_coverage_mismatch"));
        }
        if entry.coverage_bp < OSCAL_GATE3_MIN_PER_DOC_TYPE_COVERAGE_BP {
            return Err(fail("gate3_per_doc_type_coverage_below_floor"));
        }
        sum_extractable = sum_extractable
            .checked_add(entry.extractable)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        sum_emitted = sum_emitted
            .checked_add(entry.emitted)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        sum_exact = sum_exact
            .checked_add(entry.exact)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
    }
    if gates.gate3_extractable_total != sum_extractable
        || gates.gate3_emitted != sum_emitted
        || gates.gate3_exact != sum_exact
        || gates.gate3_exact != gates.gate3_emitted
        || gates.gate3_emitted == 0
    {
        return Err(fail("gate3_totals_mismatch"));
    }
    let expected_overall_cov = gates
        .gate3_emitted
        .checked_mul(u64::from(MAX_SCORE_BP))
        .map(|num| num / gates.gate3_extractable_total)
        .ok_or_else(|| fail("gate3_count_overflow"))?;
    if gates.gate3_coverage_bp != expected_overall_cov {
        return Err(fail("gate3_coverage_mismatch"));
    }
    if gates.gate3_coverage_bp < GATE3_MIN_COVERAGE_BP
        || gates.gate3_coverage_bp > u64::from(MAX_SCORE_BP)
    {
        return Err(fail("gate3_coverage_below_floor"));
    }
    let expected_wilson = wilson_lower_bound_bp(gates.gate3_exact, gates.gate3_emitted);
    if gates.gate3_wilson_lb_bp != expected_wilson {
        return Err(fail("gate3_wilson_mismatch"));
    }
    if gates.gate3_wilson_lb_bp < GATE3_MIN_WILSON_LOWER_BP
        || gates.gate3_wilson_lb_bp > u64::from(MAX_SCORE_BP)
    {
        return Err(fail("gate3_wilson_below_floor"));
    }
    if gates.gate2_checked != gates.gate3_emitted
        || gates.gate2_valid != gates.gate2_checked
        || gates.gate2_oracle_valid_bp != GATE2_VALID_BP
    {
        return Err(fail("gate2_oracle_valid_not_total"));
    }
    if gates.gate4_negative_total < OSCAL_GATE4_MIN_NEGATIVES
        || gates.gate4_evaluated != gates.gate4_negative_total
        || gates.gate4_unsafe_emissions != 0
        || gates.gate4_abstain_recall_bp != OSCAL_GATE4_ABSTAIN_BP
    {
        return Err(fail("gate4_abstain_not_total"));
    }
    if !gates.gate5_cache_byte_identical {
        return Err(fail("gate5_cache_not_identical"));
    }
    if !gates.gate5_cui_canary_clean {
        return Err(fail("gate5_cui_canary_failed"));
    }
    Ok(())
}

fn check_fhir_acceptance(acceptance: &FhirAcceptanceManifestV1) -> Result<(), RuntimeError> {
    if acceptance.schema_version != 1 {
        return Err(fail("acceptance_schema_version"));
    }
    if acceptance.pack_id != HEALTHCARE_FHIR_PACK_ID {
        return Err(fail("unsupported_pack_id"));
    }
    if acceptance.pack_kind != PackKind::HealthcareFhir {
        return Err(fail("acceptance_pack_kind_mismatch"));
    }
    if !is_sha256_hex(&acceptance.release_sha256)
        || !is_sha256_hex(&acceptance.fit_sha256)
        || !is_sha256_hex(&acceptance.pool_sha256)
        || !is_sha256_hex(&acceptance.weights_sha256)
    {
        return Err(fail("acceptance_digest_invalid"));
    }
    if acceptance.oracle_version != FHIR_ORACLE_VERSION {
        return Err(fail("acceptance_oracle_version_mismatch"));
    }
    if acceptance.fhir_schema_sha256 != FHIR_SCHEMA_SHA256
        || acceptance.v3_codesystems_sha256 != FHIR_V3_CODESYSTEMS_SHA256
    {
        return Err(fail("acceptance_fhir_schema_digest_mismatch"));
    }
    if acceptance.accepted_doc_types.len() != 3 {
        return Err(fail("acceptance_doc_types_incomplete"));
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
    check_fhir_gates(&acceptance.gates)
}

fn check_fhir_gates(gates: &FhirAcceptanceGatesV1) -> Result<(), RuntimeError> {
    if gates.gate1_escapes != GATE1_MAX_ESCAPES {
        return Err(fail("gate1_escapes_nonzero"));
    }
    if gates.gate1_cases < FHIR_GATE1_MIN_CASES {
        return Err(fail("gate1_cases_below_floor"));
    }
    if gates.gate3_per_doc_type.len() != 3 {
        return Err(fail("gate3_per_doc_type_incomplete"));
    }
    let mut seen_types = HashSet::new();
    let mut sum_extractable: u64 = 0;
    let mut sum_emitted: u64 = 0;
    let mut sum_exact: u64 = 0;
    for entry in &gates.gate3_per_doc_type {
        if !seen_types.insert(entry.doc_type) {
            return Err(fail("gate3_per_doc_type_duplicate"));
        }
        if entry.extractable != FHIR_GATE3_EXTRACTABLE_PER_DOC_TYPE {
            return Err(fail("gate3_per_doc_type_extractable_mismatch"));
        }
        if entry.emitted > entry.extractable {
            return Err(fail("gate3_per_doc_type_emitted_exceeds_extractable"));
        }
        if entry.exact != entry.emitted {
            return Err(fail("gate3_exact_mismatch"));
        }
        let expected_cov = entry
            .emitted
            .checked_mul(u64::from(MAX_SCORE_BP))
            .map(|num| num / entry.extractable)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        if entry.coverage_bp != expected_cov {
            return Err(fail("gate3_per_doc_type_coverage_mismatch"));
        }
        if entry.coverage_bp < FHIR_GATE3_MIN_PER_DOC_TYPE_COVERAGE_BP {
            return Err(fail("gate3_per_doc_type_coverage_below_floor"));
        }
        sum_extractable = sum_extractable
            .checked_add(entry.extractable)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        sum_emitted = sum_emitted
            .checked_add(entry.emitted)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        sum_exact = sum_exact
            .checked_add(entry.exact)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
    }
    if gates.gate3_extractable_total != FHIR_GATE3_EXTRACTABLE_TOTAL
        || gates.gate3_extractable_total != sum_extractable
        || gates.gate3_emitted != sum_emitted
        || gates.gate3_exact != sum_exact
        || gates.gate3_exact != gates.gate3_emitted
        || gates.gate3_emitted == 0
    {
        return Err(fail("gate3_totals_mismatch"));
    }
    let expected_overall_cov = gates
        .gate3_emitted
        .checked_mul(u64::from(MAX_SCORE_BP))
        .map(|num| num / gates.gate3_extractable_total)
        .ok_or_else(|| fail("gate3_count_overflow"))?;
    if gates.gate3_coverage_bp != expected_overall_cov {
        return Err(fail("gate3_coverage_mismatch"));
    }
    if gates.gate3_coverage_bp < GATE3_MIN_COVERAGE_BP
        || gates.gate3_coverage_bp > u64::from(MAX_SCORE_BP)
    {
        return Err(fail("gate3_coverage_below_floor"));
    }
    let expected_wilson = wilson_lower_bound_bp(gates.gate3_exact, gates.gate3_emitted);
    if gates.gate3_wilson_lb_bp != expected_wilson {
        return Err(fail("gate3_wilson_mismatch"));
    }
    if gates.gate3_wilson_lb_bp < GATE3_MIN_WILSON_LOWER_BP
        || gates.gate3_wilson_lb_bp > u64::from(MAX_SCORE_BP)
    {
        return Err(fail("gate3_wilson_below_floor"));
    }
    if gates.gate2_checked != gates.gate3_emitted
        || gates.gate2_valid != gates.gate2_checked
        || gates.gate2_oracle_valid_bp != GATE2_VALID_BP
    {
        return Err(fail("gate2_oracle_valid_not_total"));
    }
    if gates.gate4_negative_total != FHIR_GATE4_NEGATIVE_TOTAL
        || gates.gate4_evaluated != gates.gate4_negative_total
        || gates.gate4_unsafe_emissions != 0
        || gates.gate4_abstain_recall_bp != FHIR_GATE4_ABSTAIN_BP
    {
        return Err(fail("gate4_abstain_not_total"));
    }
    if !gates.gate5_cache_byte_identical {
        return Err(fail("gate5_cache_not_identical"));
    }
    if !gates.gate5_phi_canary_clean {
        return Err(fail("gate5_phi_canary_failed"));
    }
    Ok(())
}

fn check_foia_acceptance(acceptance: &FoiaAcceptanceManifestV1) -> Result<(), RuntimeError> {
    if acceptance.schema_version != 1 {
        return Err(fail("acceptance_schema_version"));
    }
    if acceptance.pack_id != GOV_FOIA_CUI_PACK_ID {
        return Err(fail("unsupported_pack_id"));
    }
    if acceptance.pack_kind != PackKind::GovFoiaCui {
        return Err(fail("acceptance_pack_kind_mismatch"));
    }
    if !is_sha256_hex(&acceptance.release_sha256)
        || !is_sha256_hex(&acceptance.fit_sha256)
        || !is_sha256_hex(&acceptance.pool_sha256)
        || !is_sha256_hex(&acceptance.weights_sha256)
    {
        return Err(fail("acceptance_digest_invalid"));
    }
    if acceptance.oracle_version != FOIA_ORACLE_VERSION {
        return Err(fail("acceptance_oracle_version_mismatch"));
    }
    if acceptance.catalog_sha256 != FOIA_CATALOG_SHA256 {
        return Err(fail("acceptance_foia_catalog_digest_mismatch"));
    }
    if acceptance.package_schema_sha256 != FOIA_PACKAGE_SCHEMA_SHA256 {
        return Err(fail("acceptance_foia_schema_digest_mismatch"));
    }
    if acceptance.accepted_doc_types.len() != 3 {
        return Err(fail("acceptance_doc_types_incomplete"));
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
    check_foia_gates(&acceptance.gates)
}

#[allow(clippy::too_many_lines)]
fn check_foia_gates(gates: &FoiaAcceptanceGatesV1) -> Result<(), RuntimeError> {
    if gates.gate1_escapes != GATE1_MAX_ESCAPES {
        return Err(fail("gate1_escapes_nonzero"));
    }
    if gates.gate1_cases < FOIA_GATE1_MIN_CASES {
        return Err(fail("gate1_cases_below_floor"));
    }
    if gates.gate1_evaluated != gates.gate1_cases {
        return Err(fail("gate1_evaluated_mismatch"));
    }
    if gates.gate3_per_doc_type.len() != 3 {
        return Err(fail("gate3_per_doc_type_incomplete"));
    }
    let mut seen_types = HashSet::new();
    let mut sum_extractable: u64 = 0;
    let mut sum_emitted: u64 = 0;
    let mut sum_exact: u64 = 0;
    for entry in &gates.gate3_per_doc_type {
        if !seen_types.insert(entry.doc_type) {
            return Err(fail("gate3_per_doc_type_duplicate"));
        }
        if entry.extractable != FOIA_GATE3_EXTRACTABLE_PER_DOC_TYPE {
            return Err(fail("gate3_per_doc_type_extractable_mismatch"));
        }
        if entry.emitted > entry.extractable {
            return Err(fail("gate3_per_doc_type_emitted_exceeds_extractable"));
        }
        if entry.exact != entry.emitted {
            return Err(fail("gate3_exact_mismatch"));
        }
        let expected_cov = entry
            .emitted
            .checked_mul(u64::from(MAX_SCORE_BP))
            .map(|num| num / entry.extractable)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        if entry.coverage_bp != expected_cov {
            return Err(fail("gate3_per_doc_type_coverage_mismatch"));
        }
        if entry.coverage_bp < FOIA_GATE3_MIN_PER_DOC_TYPE_COVERAGE_BP {
            return Err(fail("gate3_per_doc_type_coverage_below_floor"));
        }
        sum_extractable = sum_extractable
            .checked_add(entry.extractable)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        sum_emitted = sum_emitted
            .checked_add(entry.emitted)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
        sum_exact = sum_exact
            .checked_add(entry.exact)
            .ok_or_else(|| fail("gate3_count_overflow"))?;
    }
    if gates.gate3_extractable_total != FOIA_GATE3_EXTRACTABLE_TOTAL
        || gates.gate3_extractable_total != sum_extractable
        || gates.gate3_emitted != sum_emitted
        || gates.gate3_exact != sum_exact
        || gates.gate3_exact != gates.gate3_emitted
        || gates.gate3_emitted == 0
    {
        return Err(fail("gate3_totals_mismatch"));
    }
    let expected_overall_cov = gates
        .gate3_emitted
        .checked_mul(u64::from(MAX_SCORE_BP))
        .map(|num| num / gates.gate3_extractable_total)
        .ok_or_else(|| fail("gate3_count_overflow"))?;
    if gates.gate3_coverage_bp != expected_overall_cov {
        return Err(fail("gate3_coverage_mismatch"));
    }
    if gates.gate3_coverage_bp < GATE3_MIN_COVERAGE_BP
        || gates.gate3_coverage_bp > u64::from(MAX_SCORE_BP)
    {
        return Err(fail("gate3_coverage_below_floor"));
    }
    let expected_wilson = wilson_lower_bound_bp(gates.gate3_exact, gates.gate3_emitted);
    if gates.gate3_wilson_lb_bp != expected_wilson {
        return Err(fail("gate3_wilson_mismatch"));
    }
    if gates.gate3_wilson_lb_bp < GATE3_MIN_WILSON_LOWER_BP
        || gates.gate3_wilson_lb_bp > u64::from(MAX_SCORE_BP)
    {
        return Err(fail("gate3_wilson_below_floor"));
    }
    if gates.gate2_checked != gates.gate3_emitted
        || gates.gate2_valid != gates.gate2_checked
        || gates.gate2_oracle_valid_bp != GATE2_VALID_BP
    {
        return Err(fail("gate2_oracle_valid_not_total"));
    }
    if gates.gate4_negative_total != FOIA_GATE4_NEGATIVE_TOTAL
        || gates.gate4_evaluated != gates.gate4_negative_total
        || gates.gate4_unsafe_emissions != 0
        || gates.gate4_exact_negative_outcomes != gates.gate4_negative_total
        || gates.gate4_abstain_recall_bp != FOIA_GATE4_ABSTAIN_BP
    {
        return Err(fail("gate4_abstain_not_total"));
    }
    if !gates.gate5_cache_byte_identical {
        return Err(fail("gate5_cache_not_identical"));
    }
    if !gates.gate5_cui_canary_clean {
        return Err(fail("gate5_cui_canary_failed"));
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
        PackKind::GovOscal => OSCAL_SCORE_BP_METHOD_V1,
        PackKind::HealthcareFhir => FHIR_SCORE_BP_METHOD_V1,
        PackKind::GovFoiaCui => FOIA_SCORE_BP_METHOD_V1,
    };
    if fit.score_bp_method != expected_score_method {
        return Err(fail("fit_score_method_unsupported"));
    }
    if fit.min_score_bp > MAX_SCORE_BP || fit.wilson_lower_bound_bp > MAX_SCORE_BP {
        return Err(fail("fit_basis_points_out_of_range"));
    }
    if matches!(
        acceptance.pack_kind(),
        PackKind::HealthcareFhir | PackKind::GovFoiaCui
    ) && fit.min_score_bp == 0
    {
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

fn check_oscal_release(
    release: &OscalReleaseManifestV1,
    acceptance: &OscalAcceptanceManifestV1,
) -> Result<(), RuntimeError> {
    if release.schema_version != 1 {
        return Err(fail("release_schema_version"));
    }
    if release.pack_id != acceptance.pack_id {
        return Err(fail("release_pack_mismatch"));
    }
    if release.pack_kind != PackKind::GovOscal {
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
    if release.keel_oscal_version != KEEL_OSCAL_VERSION {
        return Err(fail("keel_oscal_version_mismatch"));
    }
    if release.oscal_version != OSCAL_VERSION {
        return Err(fail("oscal_version_mismatch"));
    }
    if release.catalog_sha256 != OSCAL_CATALOG_SHA256 {
        return Err(fail("oscal_catalog_sha256_mismatch"));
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

fn check_fhir_release(
    release: &FhirReleaseManifestV1,
    acceptance: &FhirAcceptanceManifestV1,
) -> Result<(), RuntimeError> {
    if release.schema_version != 1 {
        return Err(fail("release_schema_version"));
    }
    if release.pack_id != acceptance.pack_id {
        return Err(fail("release_pack_mismatch"));
    }
    if release.pack_kind != PackKind::HealthcareFhir {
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
    if release.keel_fhir_version != KEEL_FHIR_VERSION {
        return Err(fail("keel_fhir_version_mismatch"));
    }
    if release.fhir_version != FHIR_VERSION {
        return Err(fail("fhir_version_mismatch"));
    }
    if release.terminology_sha256 != FHIR_TERMINOLOGY_SHA256 {
        return Err(fail("fhir_terminology_sha256_mismatch"));
    }
    if release.train_max_seq_len == 0 {
        return Err(fail("release_train_max_seq_len_invalid"));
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

fn check_foia_release(
    release: &FoiaReleaseManifestV1,
    acceptance: &FoiaAcceptanceManifestV1,
) -> Result<(), RuntimeError> {
    if release.schema_version != 1 {
        return Err(fail("release_schema_version"));
    }
    if release.pack_id != acceptance.pack_id {
        return Err(fail("release_pack_mismatch"));
    }
    if release.pack_kind != PackKind::GovFoiaCui {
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
    if release.keel_foia_version != KEEL_FOIA_VERSION {
        return Err(fail("keel_foia_version_mismatch"));
    }
    if release.foia_cui_spec_version != FOIA_CUI_SPEC_VERSION {
        return Err(fail("foia_cui_spec_version_mismatch"));
    }
    if release.catalog_sha256 != FOIA_CATALOG_SHA256
        || release.catalog_sha256 != acceptance.catalog_sha256
    {
        return Err(fail("foia_catalog_sha256_mismatch"));
    }
    if release.package_schema_sha256 != FOIA_PACKAGE_SCHEMA_SHA256
        || release.package_schema_sha256 != acceptance.package_schema_sha256
    {
        return Err(fail("foia_package_schema_sha256_mismatch"));
    }
    if release.train_max_seq_len == 0 {
        return Err(fail("release_train_max_seq_len_invalid"));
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
        PackKind::GovOscal => {
            let parsed: OscalAcceptanceManifestV1 =
                parse_manifest(acceptance_bytes).ok_or_else(|| fail("acceptance_json_invalid"))?;
            check_oscal_acceptance(&parsed)?;
            Ok(AnyAcceptanceManifest::Oscal(parsed))
        }
        PackKind::HealthcareFhir => {
            let parsed: FhirAcceptanceManifestV1 =
                parse_manifest(acceptance_bytes).ok_or_else(|| fail("acceptance_json_invalid"))?;
            check_fhir_acceptance(&parsed)?;
            Ok(AnyAcceptanceManifest::Fhir(parsed))
        }
        PackKind::GovFoiaCui => {
            let parsed: FoiaAcceptanceManifestV1 =
                parse_manifest(acceptance_bytes).ok_or_else(|| fail("acceptance_json_invalid"))?;
            check_foia_acceptance(&parsed)?;
            Ok(AnyAcceptanceManifest::Foia(parsed))
        }
    }
}

fn parse_and_check_release(
    release_bytes: &[u8],
    acceptance: &AnyAcceptanceManifest,
) -> Result<AnyReleaseManifest, RuntimeError> {
    check_no_duplicate_keys(release_bytes).map_err(|_| fail("release_json_invalid"))?;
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
        (AnyAcceptanceManifest::Oscal(acc), PackKind::GovOscal) => {
            let parsed: OscalReleaseManifestV1 =
                parse_manifest(release_bytes).ok_or_else(|| fail("release_json_invalid"))?;
            check_oscal_release(&parsed, acc)?;
            Ok(AnyReleaseManifest::Oscal(parsed))
        }
        (AnyAcceptanceManifest::Fhir(acc), PackKind::HealthcareFhir) => {
            let parsed: FhirReleaseManifestV1 =
                parse_manifest(release_bytes).ok_or_else(|| fail("release_json_invalid"))?;
            check_fhir_release(&parsed, acc)?;
            Ok(AnyReleaseManifest::Fhir(parsed))
        }
        (AnyAcceptanceManifest::Foia(acc), PackKind::GovFoiaCui) => {
            let parsed: FoiaReleaseManifestV1 =
                parse_manifest(release_bytes).ok_or_else(|| fail("release_json_invalid"))?;
            check_foia_release(&parsed, acc)?;
            Ok(AnyReleaseManifest::Foia(parsed))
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
        (AnyPackManifest::Oscal(oscal_pack), AnyAcceptanceManifest::Oscal(oscal_acc)) => {
            let Some(oscal_rel) = release.as_oscal() else {
                return Err(fail("pack_binding_mismatch"));
            };
            if oscal_pack.pack_id() != GOV_OSCAL_PACK_ID
                || oscal_pack.oscal_version() != oscal_rel.oscal_version
                || oscal_pack.accepted_doc_types() != oscal_acc.accepted_doc_types.as_slice()
            {
                return Err(fail("pack_binding_mismatch"));
            }
            Ok(())
        }
        (AnyPackManifest::Fhir(fhir_pack), AnyAcceptanceManifest::Fhir(fhir_acc)) => {
            let Some(fhir_rel) = release.as_fhir() else {
                return Err(fail("pack_binding_mismatch"));
            };
            let Some(total_tokens) = fhir_pack
                .max_input_tokens()
                .checked_add(fhir_pack.max_output_tokens())
            else {
                return Err(fail("pack_binding_mismatch"));
            };
            if fhir_pack.pack_id() != HEALTHCARE_FHIR_PACK_ID
                || fhir_pack.fhir_version() != fhir_rel.fhir_version
                || fhir_pack.accepted_doc_types() != fhir_acc.accepted_doc_types.as_slice()
                || total_tokens > fhir_rel.train_max_seq_len
            {
                return Err(fail("pack_binding_mismatch"));
            }
            Ok(())
        }
        (AnyPackManifest::Foia(foia_pack), AnyAcceptanceManifest::Foia(foia_acc)) => {
            let Some(foia_rel) = release.as_foia() else {
                return Err(fail("pack_binding_mismatch"));
            };
            let Some(total_tokens) = foia_pack
                .max_input_tokens()
                .checked_add(foia_pack.max_output_tokens())
            else {
                return Err(fail("pack_binding_mismatch"));
            };
            if foia_pack.pack_id() != GOV_FOIA_CUI_PACK_ID
                || foia_pack.foia_cui_spec_version() != foia_rel.foia_cui_spec_version
                || foia_pack.accepted_doc_types() != foia_acc.accepted_doc_types.as_slice()
                || total_tokens > foia_rel.train_max_seq_len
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
    if let AnyReleaseManifest::Oscal(oscal_rel) = &release {
        if weights_len != oscal_rel.weights_bytes {
            return Err(fail("weights_length_mismatch"));
        }
    }
    if let AnyReleaseManifest::Fhir(fhir_rel) = &release {
        if weights_len != fhir_rel.weights_bytes {
            return Err(fail("weights_length_mismatch"));
        }
    }
    if let AnyReleaseManifest::Foia(foia_rel) = &release {
        if weights_len != foia_rel.weights_bytes {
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
        config_bytes,
        tokenizer_bytes,
    })
}

/// Verifies one release bundle and returns an immutable read-once backing
/// snapshot including the verified `model.gguf` bytes.
///
/// Every release role (`acceptance.json`, `fit.json`, `release.json`,
/// `pack.json`, `config.json`, `tokenizer.json`, and `model.gguf`) is opened
/// once, read into an immutable owned `Vec<u8>`, and hashed once so later
/// disk mutations cannot alter loaded bytes.
///
/// # Errors
///
/// Returns [`RuntimeError::Verify`] with a fixed code for the first failed rule.
pub fn verify_release_snapshot(
    release_dir: &Path,
    acceptance_path: &Path,
    fit_path: &Path,
    pinned_acceptance_sha256: &str,
) -> Result<(VerifiedRelease, Vec<u8>), RuntimeError> {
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

    let weights_cap = release.weights_bytes().unwrap_or(MAX_WEIGHTS_BYTES);
    let weights_bytes =
        read_artifact(release_dir, weights, weights_cap).map_err(|_| fail("weights_unreadable"))?;
    let weights_len = u64::try_from(weights_bytes.len()).map_err(|_| fail("weights_unreadable"))?;
    if weights_len == 0 {
        return Err(fail("weights_empty"));
    }
    let weights_sha256 = sha256_hex(&weights_bytes);
    if weights_sha256 != release.weights_sha256() {
        return Err(fail("weights_digest_mismatch"));
    }
    if let Some(expected_len) = release.weights_bytes() {
        if weights_len != expected_len {
            return Err(fail("weights_length_mismatch"));
        }
    }

    let pack = load_any_pack_json(&pack_bytes).map_err(|_| fail("pack_invalid"))?;
    verify_pack_binding(&pack, &release, &acceptance)?;

    Ok((
        VerifiedRelease {
            release,
            fit,
            acceptance,
            pack,
            release_sha256,
            fit_sha256,
            acceptance_sha256,
            config_bytes,
            tokenizer_bytes,
        },
        weights_bytes,
    ))
}
