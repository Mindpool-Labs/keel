//! Deterministic FOIA (5 U.S.C. 552(b)) exemption, NARA CUI (32 CFR Part 2002)
//! marking, and line-level redaction-boundary validator for `gov-foia-cui-v1`.
//!
//! Pure safe Rust, zero panics, zero floating-point types or arithmetic.
//!
//! - Stage 0 ([`json_shape`]): strict JSON envelope gate returning content-free
//!   [`Stage0Error`]s.
//! - Stage A ([`validate::pre_validate_foia_document`]): policy, ASCII guard,
//!   classified-marking guard, raw-PII guard, closed structural grammar, and
//!   every scalar, row, cross-row, and document-level FOIA/CUI invariant.
//! - Stage B1 ([`validate::validate_foia_extraction`]) and Stage B2
//!   ([`validate::validate_model_foia_output`]): exact span and value binding,
//!   then deterministic `UUIDv5` `FoiaCuiTriagePackageV1` synthesis and
//!   self-check.

#![forbid(unsafe_code)]
#![deny(
    clippy::float_arithmetic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

pub mod banner;
pub mod catalog_data;
pub mod classified_guard;
pub mod date;
pub mod doc_parse;
pub mod enums;
pub mod json_shape;
pub mod pii_guard;
pub mod span_resolve;
pub mod triage_package;
pub mod validate;

pub use banner::{ldc_set_is_exclusive, parse_banner, BannerCategory, ParsedBanner};
pub use catalog_data::{
    is_valid_agency_code, is_valid_nara_ldc, lookup_cui_category, lookup_foia_exemption,
    CuiCategoryEntry, FoiaExemptionEntry, CATALOG_SHA256, CUI_CATEGORIES, FEDERAL_AGENCIES,
    FOIA_EXEMPTIONS, NARA_LDCS, PACKAGE_SCHEMA_SHA256,
};
pub use classified_guard::{check_classified_markings, has_classified_marking};
pub use date::{check_date_order, parse_canonical_date, parse_grounded_date, GregorianDate};
pub use doc_parse::{
    check_document_characters, parse_foia_document, section_for, shape_of, split_document_lines,
    DocLine, ParsedFoiaDocument, SectionSpec, MAX_CELL_BYTES, NONE_SENTINEL,
};
pub use enums::{
    is_valid_case_id, is_valid_document_id, is_valid_item_id, is_valid_portion_id,
    is_valid_record_id, is_valid_segment_id, normalize_enum_cell, parse_line_number,
    parse_page_ref, Action, AuthorityType, BoundaryClarity, DesignationLevel, Disposition,
    OverallDisposition, PageRef, PiiClass, RedactionAction, SegregabilityStatus,
};
pub use json_shape::{
    is_object_only_shape, json_nesting_depth, parse_foia_extract_request,
    parse_foia_validate_request, parse_model_foia_output, Stage0Error, Stage0ExtractRequest,
    Stage0ValidateRequest, LIST_FIELDS, MAX_JSON_DEPTH,
};
pub use pii_guard::{check_raw_pii, has_forbidden_label, has_pii_pattern, FORBIDDEN_PII_LABELS};
pub use span_resolve::{
    bind_submitted, classify_span, flatten_extraction, resolve_model_extraction,
    resolve_unique_span, ModelAbstainReason, ModelBoundaryRow, ModelBoundaryTriage,
    ModelExemptionReview, ModelFoiaExtraction, ModelFoiaOutput, ModelGroundedField,
    ModelMarkingRow, ModelMarkingTriage, ModelRedactionRow, SubmittedField, SubmittedRecord,
    SubmittedSpan,
};
pub use triage_package::{
    encode_name_tuple, format_uuid, is_canonical_uuid_v5, keel_foia_uuid_v5, parse_uuid, sha1,
    synthesize_triage_package, to_hex, uuid_v5_bytes, verify_triage_package,
    KEEL_FOIA_UUIDV5_NAMESPACE, KEEL_FOIA_UUIDV5_NAMESPACE_STR, PACKAGE_SCHEMA_VERSION,
};
pub use validate::{
    pre_validate_foia_document, refuse_response, validate_foia_extraction, validate_foia_request,
    validate_model_foia_output, FoiaEffectivePolicy, FoiaPolicyError, FoiaVerifiedExtraction,
    ModelFoiaOutcome, ValidatedFoiaDocument,
};

/// Pinned `keel-foia` validator crate version recorded in release manifests.
pub const KEEL_FOIA_VERSION: &str = "0.1.0";

/// Hard ceiling on `max_document_bytes` (pack and policy).
pub const MAX_DOCUMENT_BYTES: usize = 4096;

/// Hard ceiling on `max_items_per_section` (pack and policy).
pub const MAX_ITEMS_PER_SECTION: usize = 4;
