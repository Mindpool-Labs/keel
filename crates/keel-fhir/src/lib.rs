//! Deterministic, zero-float, zero-panic HL7 FHIR R4 (`4.0.1`) clinical validator
//! for Keel `healthcare-fhir-v1`.
//!
//! - Stage 0 ([`json_shape`]): strict JSON envelope gate returning content-free
//!   [`Stage0Error`]s.
//! - Stage A ([`validate::pre_validate_fhir_document`]): policy, ASCII guard,
//!   direct-identifier denylist, closed structural grammar, and every
//!   terminology, unit, route, dose, bound, flag, status, and temporal check.
//! - Stage B1 ([`validate::validate_fhir_extraction`]) and Stage B2
//!   ([`validate::validate_model_fhir_output`]): exact span and value binding,
//!   then deterministic `UUIDv5` FHIR R4 `Bundle` synthesis and self-check.

#![forbid(unsafe_code)]
#![deny(
    clippy::float_arithmetic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

pub mod date;
pub mod decimal;
pub mod doc_parse;
pub mod enums;
pub mod fhir_bundle;
pub mod identifier_guard;
pub mod json_shape;
pub mod span_resolve;
pub mod terminology_data;
pub mod validate;

pub use date::{
    check_date_order, parse_canonical_date, parse_grounded_date, parse_utc_timestamp,
    GregorianDate, UtcTimestamp,
};
pub use decimal::{
    check_interpretation, check_lab_value_bounds, check_nominal_daily_dose, check_reference_range,
    check_single_dose, expected_interpretation, parse_decimal_cell, FhirDecimal, FhirDecimalError,
    FHIR_DECIMAL_SCALE,
};
pub use doc_parse::{
    match_unit, parse_fhir_document, shape_of, split_document_lines, DocLine, ParsedFhirDocument,
    MAX_CELL_BYTES,
};
pub use enums::{
    is_valid_list_id, is_valid_order_id, is_valid_panel_id, normalize_enum_cell,
    parse_canonical_period, parse_frequency_cell, parse_patient_ref, parse_period_cell,
    ClinicalStatus, InterpretationFlag, ObservationStatus, OrderIntent, OrderStatus, PeriodUnit,
    Route, TimingPeriod, VerificationStatus,
};
pub use fhir_bundle::{
    encode_name_tuple, format_uuid, is_canonical_uuid_v5, keel_fhir_uuid_v5, parse_uuid, sha1,
    synthesize_fhir_bundle, uuid_v5_bytes, verify_fhir_bundle, KEEL_FHIR_UUIDV5_NAMESPACE,
    KEEL_FHIR_UUIDV5_NAMESPACE_STR,
};
pub use identifier_guard::{
    check_document_characters, has_forbidden_label, has_identifier_pattern,
    scan_direct_identifiers, FORBIDDEN_IDENTIFIER_LABELS,
};
pub use json_shape::{
    is_object_only_shape, json_nesting_depth, parse_fhir_extract_request,
    parse_fhir_validate_request, parse_model_fhir_output, Stage0Error, Stage0ExtractRequest,
    Stage0ValidateRequest, LIST_FIELDS, MAX_JSON_DEPTH,
};
pub use span_resolve::{
    bind_submitted, flatten_extraction, resolve_model_extraction, resolve_unique_span,
    ModelAbstainReason, ModelConditionRow, ModelFhirExtraction, ModelFhirOutput,
    ModelGroundedField, ModelLabResultPanel, ModelLabResultRow, ModelMedicationOrder,
    ModelMedicationRow, ModelProblemList, SubmittedField, SubmittedRecord, SubmittedSpan,
};
pub use terminology_data::{
    is_non_billable_icd10, is_retired_rxnorm, lookup_icd10, lookup_loinc, lookup_rxnorm,
    Icd10Entry, LoincEntry, RxNormEntry, ACTIVE_ICD10_CODES, ACTIVE_LOINC_CODES,
    ACTIVE_RXNORM_CODES, NON_BILLABLE_ICD10_HEADERS, RETIRED_RXNORM_CODES, TERMINOLOGY_SHA256,
};
pub use validate::{
    pre_validate_fhir_document, validate_fhir_extraction, validate_fhir_request,
    validate_model_fhir_output, FhirEffectivePolicy, FhirPolicyError, FhirVerifiedExtraction,
    ModelFhirOutcome, ValidatedFhirDocument,
};

/// Pinned crate version embedded in `release.json` and checked by `verify_release`.
pub const KEEL_FHIR_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Hard ceiling on `max_document_bytes` (pack and policy).
pub const MAX_DOCUMENT_BYTES: usize = 4096;

/// Hard ceiling on `max_items_per_section` (pack and policy).
pub const MAX_ITEMS_PER_SECTION: usize = 4;
