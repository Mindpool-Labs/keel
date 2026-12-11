//! Wire bounds and fixed Phase 0 identifiers.

/// Maximum request body size in bytes (`64 KiB`).
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
/// Maximum number of tables in `request.schema`.
pub const MAX_TABLES: usize = 64;
/// Maximum number of columns per table in `request.schema`.
pub const MAX_COLUMNS_PER_TABLE: usize = 256;
/// Maximum candidate SQL length in bytes (`16 KiB`).
pub const MAX_SQL_BYTES: usize = 16 * 1024;
/// The only wire `schema_version` accepted in Phase 0.
pub const SCHEMA_VERSION: u32 = 1;
/// The `sql-warehouse-v1` pack identifier.
pub const PACK_ID: &str = "sql-warehouse-v1";
/// The `finance-extract-v1` pack identifier.
pub const FINANCE_PACK_ID: &str = "finance-extract-v1";
/// The `gov-oscal-v1` pack identifier.
pub const GOV_OSCAL_PACK_ID: &str = "gov-oscal-v1";
/// Pinned NIST OSCAL specification version for `gov-oscal-v1`.
pub const OSCAL_VERSION: &str = "1.1.2";
/// Pinned NIST SP 800-53 catalog identifier for `gov-oscal-v1`.
pub const OSCAL_CATALOG_ID: &str = "nist-800-53-rev5.1.1+u4";
/// The `healthcare-fhir-v1` pack identifier.
pub const HEALTHCARE_FHIR_PACK_ID: &str = "healthcare-fhir-v1";
/// Pinned HL7 FHIR specification version for `healthcare-fhir-v1`.
pub const FHIR_VERSION: &str = "4.0.1";
/// Pinned clinical terminology catalog identifier for `healthcare-fhir-v1`.
pub const FHIR_TERMINOLOGY_ID: &str = "keel-uscdi-core-v1";
/// The `gov-foia-cui-v1` pack identifier.
pub const GOV_FOIA_CUI_PACK_ID: &str = "gov-foia-cui-v1";
/// Pinned FOIA/CUI specification version for `gov-foia-cui-v1`.
pub const FOIA_CUI_SPEC_VERSION: &str = "32-cfr-2002-foia-v1";
/// Pinned FOIA/CUI catalog identifier for `gov-foia-cui-v1`.
pub const FOIA_CUI_CATALOG_ID: &str = "keel-foia-cui-core-v1";
/// Upper bound for `score_bp` (basis points).
pub const MAX_SCORE_BP: u16 = 10_000;

/// Checks the candidate SQL length against [`MAX_SQL_BYTES`].
///
/// # Errors
///
/// Returns an error when `sql` is longer than the bound.
pub fn check_sql_bytes(sql: &str) -> Result<(), crate::error::CoreError> {
    if sql.len() > MAX_SQL_BYTES {
        return Err(crate::error::CoreError::new("sql_too_large"));
    }
    Ok(())
}
