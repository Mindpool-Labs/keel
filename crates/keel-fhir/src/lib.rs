//! Deterministic, zero-float, zero-panic HL7 FHIR R4 (`4.0.1`) clinical validator
//! for Keel `healthcare-fhir-v1`.

#![forbid(unsafe_code)]
#![deny(
    clippy::float_arithmetic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

pub mod terminology_data;

pub use terminology_data::{
    is_non_billable_icd10, is_retired_rxnorm, lookup_icd10, lookup_loinc, lookup_rxnorm,
    Icd10Entry, LoincEntry, RxNormEntry, ACTIVE_ICD10_CODES, ACTIVE_LOINC_CODES,
    ACTIVE_RXNORM_CODES, NON_BILLABLE_ICD10_HEADERS, RETIRED_RXNORM_CODES, TERMINOLOGY_SHA256,
};

/// Pinned crate version embedded in `release.json` and checked by `verify_release`.
pub const KEEL_FHIR_VERSION: &str = env!("CARGO_PKG_VERSION");
