//! Phase 0 wire and policy types.
//!
//! Every request and policy type rejects unknown fields. Field names and
//! enum values match `schemas/*.schema.json`.

use serde::{Deserialize, Serialize};

use crate::fhir::KeelFhirPolicyV1;
use crate::finance::KeelFinancePolicyV1;
use crate::foia::KeelFoiaPolicyV1;
use crate::limits::{
    FINANCE_PACK_ID, GOV_FOIA_CUI_PACK_ID, GOV_OSCAL_PACK_ID, HEALTHCARE_FHIR_PACK_ID, PACK_ID,
};
use crate::oscal::KeelOscalPolicyV1;

/// Closed set of vertical pack kinds supported by Keel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackKind {
    SqlWarehouse,
    FinanceExtract,
    GovOscal,
    HealthcareFhir,
    GovFoiaCui,
}

impl PackKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SqlWarehouse => "sql_warehouse",
            Self::FinanceExtract => "finance_extract",
            Self::GovOscal => "gov_oscal",
            Self::HealthcareFhir => "healthcare_fhir",
            Self::GovFoiaCui => "gov_foia_cui",
        }
    }
}

/// Closed lookup from `pack_id` to [`PackKind`]. Unknown IDs return `None`.
#[must_use]
pub fn pack_kind_for_id(pack_id: &str) -> Option<PackKind> {
    match pack_id {
        PACK_ID => Some(PackKind::SqlWarehouse),
        FINANCE_PACK_ID => Some(PackKind::FinanceExtract),
        GOV_OSCAL_PACK_ID => Some(PackKind::GovOscal),
        HEALTHCARE_FHIR_PACK_ID => Some(PackKind::HealthcareFhir),
        GOV_FOIA_CUI_PACK_ID => Some(PackKind::GovFoiaCui),
        _ => None,
    }
}

/// Kind-tagged deployment policy held by the service.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeelPolicy {
    Sql(KeelPolicyV1),
    Finance(KeelFinancePolicyV1),
    Oscal(KeelOscalPolicyV1),
    Fhir(KeelFhirPolicyV1),
    Foia(KeelFoiaPolicyV1),
}

impl KeelPolicy {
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
}

/// The closed `dialect` wire enum. Unknown strings fail to deserialize.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dialect {
    DuckDb,
    Postgres,
    Snowflake,
    Bigquery,
    Databricks,
}

impl Dialect {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DuckDb => "duckdb",
            Self::Postgres => "postgres",
            Self::Snowflake => "snowflake",
            Self::Bigquery => "bigquery",
            Self::Databricks => "databricks",
        }
    }
}

/// One explicit `(table, column)` pair. `table` must have at least two parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnRef {
    pub table: Vec<String>,
    pub column: String,
}

/// Deployment-trusted policy. An absent `(table, column)` pair means deny.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelPolicyV1 {
    pub schema_version: u32,
    pub allowed_columns: Vec<ColumnRef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnSpec {
    pub name: String,
    #[serde(rename = "type")]
    pub column_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enum_values: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableSpec {
    pub parts: Vec<String>,
    pub columns: Vec<ColumnSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaSpec {
    pub tables: Vec<TableSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RbacAllowlist {
    pub allowed_tables: Vec<Vec<String>>,
    pub denied_columns: Vec<ColumnRef>,
}

/// `POST /v1/keel/sql` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelSqlRequestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub dialect: Dialect,
    pub question: String,
    pub as_of: String,
    pub timezone: String,
    pub schema: SchemaSpec,
    pub rbac_allowlist: RbacAllowlist,
}

/// `POST /v1/keel/validate` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelValidateRequestV1 {
    pub schema_version: u32,
    pub dialect: Dialect,
    pub sql: String,
    pub schema: SchemaSpec,
    pub rbac_allowlist: RbacAllowlist,
}

/// Closed `AbstainReasonCode` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainReasonCode {
    AmbiguousQuestion,
    MissingColumn,
    MissingTable,
    LowConfidence,
    ModelOutputMalformed,
}

impl AbstainReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AmbiguousQuestion => "ambiguous_question",
            Self::MissingColumn => "missing_column",
            Self::MissingTable => "missing_table",
            Self::LowConfidence => "low_confidence",
            Self::ModelOutputMalformed => "model_output_malformed",
        }
    }
}

/// Closed `RefuseReasonCode` enum. Emitted only by deterministic validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefuseReasonCode {
    DialectUnsupported,
    ParseError,
    MultiStatement,
    NonQueryStatement,
    UnsupportedConstruct,
    RecursiveCteForbidden,
    WildcardForbidden,
    NaturalJoinForbidden,
    UnauthorizedTable,
    UnauthorizedColumn,
    UnresolvedColumn,
    AmbiguousColumn,
    DisallowedFunction,
    ResourceLimitExceeded,
    CanonicalizationFailed,
}

impl RefuseReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DialectUnsupported => "dialect_unsupported",
            Self::ParseError => "parse_error",
            Self::MultiStatement => "multi_statement",
            Self::NonQueryStatement => "non_query_statement",
            Self::UnsupportedConstruct => "unsupported_construct",
            Self::RecursiveCteForbidden => "recursive_cte_forbidden",
            Self::WildcardForbidden => "wildcard_forbidden",
            Self::NaturalJoinForbidden => "natural_join_forbidden",
            Self::UnauthorizedTable => "unauthorized_table",
            Self::UnauthorizedColumn => "unauthorized_column",
            Self::UnresolvedColumn => "unresolved_column",
            Self::AmbiguousColumn => "ambiguous_column",
            Self::DisallowedFunction => "disallowed_function",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
            Self::CanonicalizationFailed => "canonicalization_failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)] // Four flags are fixed by the Phase 0 wire contract.
pub struct Verification {
    pub ast_valid: bool,
    pub read_only_verified: bool,
    pub rbac_verified: bool,
    pub canonical_round_trip: bool,
    pub referenced_tables: Vec<Vec<String>>,
    pub referenced_columns: Vec<ColumnRef>,
}

/// Provenance pins. Phase 0 has no release artifacts, so both hashes are `null`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub pack_id: String,
    pub weights_sha256: Option<String>,
    pub acceptance_sha256: Option<String>,
}

/// `KeelSqlResponseV1`, tagged by `status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum KeelSqlResponseV1 {
    Sql {
        schema_version: u32,
        dialect: Dialect,
        sql: String,
        verification: Verification,
        score_bp: u16,
        provenance: Provenance,
    },
    Abstain {
        schema_version: u32,
        dialect: Dialect,
        reason_code: AbstainReasonCode,
        score_bp: u16,
        provenance: Provenance,
    },
    Refuse {
        schema_version: u32,
        dialect: Dialect,
        reason_code: RefuseReasonCode,
        provenance: Provenance,
    },
}

impl KeelSqlResponseV1 {
    /// Returns the value for the `x-keel-status` response header.
    #[must_use]
    pub const fn status_str(&self) -> &'static str {
        match self {
            Self::Sql { .. } => "sql",
            Self::Abstain { .. } => "abstain",
            Self::Refuse { .. } => "refuse",
        }
    }
}
