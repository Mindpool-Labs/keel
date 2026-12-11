//! Deterministic FOIA (5 U.S.C. 552(b)) exemption, NARA CUI (32 CFR Part 2002)
//! marking, and line-level redaction-boundary validator for `gov-foia-cui-v1`.
//!
//! Pure safe Rust, zero panics, zero floating-point types or arithmetic.

#![forbid(unsafe_code)]
#![deny(
    clippy::float_arithmetic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

pub mod catalog_data;

pub use catalog_data::{
    is_valid_agency_code, is_valid_nara_ldc, lookup_cui_category, lookup_foia_exemption,
    CuiCategoryEntry, FoiaExemptionEntry, CATALOG_SHA256, CUI_CATEGORIES, FEDERAL_AGENCIES,
    FOIA_EXEMPTIONS, NARA_LDCS, PACKAGE_SCHEMA_SHA256,
};

/// Pinned `keel-foia` validator crate version recorded in release manifests.
pub const KEEL_FOIA_VERSION: &str = "0.1.0";
