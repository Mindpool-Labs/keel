//! Wire, policy, extraction, and canonical triage-package contracts for
//! `gov-foia-cui-v1` (FOIA 5 U.S.C. 552(b) and NARA CUI 32 CFR Part 2002).
//!
//! Every wire request, policy, extraction, and triage-package type uses
//! `#[serde(deny_unknown_fields)]` and fixed field order for canonical
//! deterministic compact JSON serialization.

use serde::{Deserialize, Serialize};

use crate::finance::{GroundedDate, GroundedText};
use crate::wire::PackKind;

/// Fixed authority framework identifier emitted in every `FoiaCuiTriagePackageV1`.
pub const FOIA_AUTHORITY_FRAMEWORK_V1: &str = "5-usc-552-32-cfr-2002";

/// Supported single-artifact FOIA/CUI triage document types in `gov-foia-cui-v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoiaDocType {
    FoiaExemptionReview,
    CuiMarkingTriage,
    RedactionBoundaryTriage,
}

impl FoiaDocType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FoiaExemptionReview => "foia_exemption_review",
            Self::CuiMarkingTriage => "cui_marking_triage",
            Self::RedactionBoundaryTriage => "redaction_boundary_triage",
        }
    }
}

/// Closed PII/classified-guard policy for `gov-foia-cui-v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoiaPiiFloorPolicy {
    StrictNoRawPiiNoClassified,
}

impl FoiaPiiFloorPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictNoRawPiiNoClassified => "strict_no_raw_pii_no_classified",
        }
    }
}

/// Deployment-trusted policy for `gov-foia-cui-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFoiaPolicyV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub allowed_doc_types: Vec<FoiaDocType>,
    pub pii_floor_policy: FoiaPiiFloorPolicy,
    pub max_document_bytes: usize,
    pub max_items_per_section: usize,
}

/// `POST /v1/keel/foia/extract` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFoiaExtractRequestV1 {
    pub schema_version: u32,
    pub doc_type: FoiaDocType,
    pub document_text: String,
}

/// `POST /v1/keel/foia/validate` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFoiaValidateRequestV1 {
    pub schema_version: u32,
    pub doc_type: FoiaDocType,
    pub document_text: String,
    pub extraction: FoiaExtractionV1,
}

/// One grounded FOIA redaction row (`Redactions` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaRedactionRow {
    pub item_id: GroundedText,
    pub exemption_code: GroundedText,
    pub cui_category: GroundedText,
    pub pii_class: GroundedText,
    pub action: GroundedText,
    pub page_ref: GroundedText,
}

/// Extracted payload for `doc_type == "foia_exemption_review"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaExemptionReviewExtraction {
    pub case_id: GroundedText,
    pub document_id: GroundedText,
    pub agency_code: GroundedText,
    pub review_date: GroundedDate,
    pub overall_disposition: GroundedText,
    pub redactions: Vec<FoiaRedactionRow>,
}

/// One grounded NARA CUI marking row (`Markings` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CuiMarkingRow {
    pub portion_id: GroundedText,
    pub cui_category: GroundedText,
    pub authority_type: GroundedText,
    pub ldc: GroundedText,
    pub redaction_action: GroundedText,
}

/// Extracted payload for `doc_type == "cui_marking_triage"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CuiMarkingTriageExtraction {
    pub record_id: GroundedText,
    pub agency_code: GroundedText,
    pub designation_level: GroundedText,
    pub banner_marking: GroundedText,
    pub review_date: GroundedDate,
    pub decontrol_date: GroundedDate,
    pub markings: Vec<CuiMarkingRow>,
}

/// One grounded redaction-boundary row (`Boundaries` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedactionBoundaryRow {
    pub segment_id: GroundedText,
    pub start_line: GroundedText,
    pub end_line: GroundedText,
    pub exemption_code: GroundedText,
    pub boundary_clarity: GroundedText,
    pub disposition: GroundedText,
}

/// Extracted payload for `doc_type == "redaction_boundary_triage"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedactionBoundaryTriageExtraction {
    pub case_id: GroundedText,
    pub document_id: GroundedText,
    pub agency_code: GroundedText,
    pub review_date: GroundedDate,
    pub segregability_status: GroundedText,
    pub boundaries: Vec<RedactionBoundaryRow>,
}

/// Verified extraction payload, untagged by variant key (`doc_type` on the
/// enclosing request/response selects the exact required variant).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FoiaExtractionV1 {
    FoiaExemptionReview(FoiaExemptionReviewExtraction),
    CuiMarkingTriage(CuiMarkingTriageExtraction),
    RedactionBoundaryTriage(RedactionBoundaryTriageExtraction),
}

impl FoiaExtractionV1 {
    #[must_use]
    pub const fn doc_type(&self) -> FoiaDocType {
        match self {
            Self::FoiaExemptionReview(_) => FoiaDocType::FoiaExemptionReview,
            Self::CuiMarkingTriage(_) => FoiaDocType::CuiMarkingTriage,
            Self::RedactionBoundaryTriage(_) => FoiaDocType::RedactionBoundaryTriage,
        }
    }
}

// ---------------------------------------------------------------------------
// Canonical Triage Package (`FoiaCuiTriagePackageV1`, Fixed Field Order)
// ---------------------------------------------------------------------------

/// One synthesized FOIA exemption review entry in `FoiaCuiTriagePackageV1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaRedactionPackageEntry {
    pub entry_id: String,
    pub item_id: String,
    pub exemption_code: String,
    pub exemption_title: String,
    pub cui_category: String,
    pub cui_category_name: Option<String>,
    pub pii_class: String,
    pub action: String,
    pub page_ref: String,
}

/// Canonical triage package for `doc_type == "foia_exemption_review"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaExemptionReviewPackage {
    pub package_schema_version: u32,
    pub package_id: String,
    pub record_type: String,
    pub authority_framework: String,
    pub case_id: String,
    pub document_id: String,
    pub agency_code: String,
    pub review_date: String,
    pub overall_disposition: String,
    pub entries: Vec<FoiaRedactionPackageEntry>,
}

/// One synthesized NARA CUI marking entry in `FoiaCuiTriagePackageV1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CuiMarkingPackageEntry {
    pub entry_id: String,
    pub portion_id: String,
    pub cui_category: String,
    pub cui_category_name: String,
    pub authority_type: String,
    pub ldc: String,
    pub redaction_action: String,
}

/// Canonical triage package for `doc_type == "cui_marking_triage"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CuiMarkingTriagePackage {
    pub package_schema_version: u32,
    pub package_id: String,
    pub record_type: String,
    pub authority_framework: String,
    pub record_id: String,
    pub agency_code: String,
    pub designation_level: String,
    pub banner_marking: String,
    pub review_date: String,
    pub decontrol_date: String,
    pub entries: Vec<CuiMarkingPackageEntry>,
}

/// One synthesized redaction-boundary entry in `FoiaCuiTriagePackageV1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedactionBoundaryPackageEntry {
    pub entry_id: String,
    pub segment_id: String,
    pub start_line: u32,
    pub end_line: u32,
    pub exemption_code: String,
    pub exemption_title: Option<String>,
    pub boundary_clarity: String,
    pub disposition: String,
}

/// Canonical triage package for `doc_type == "redaction_boundary_triage"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedactionBoundaryTriagePackage {
    pub package_schema_version: u32,
    pub package_id: String,
    pub record_type: String,
    pub authority_framework: String,
    pub case_id: String,
    pub document_id: String,
    pub agency_code: String,
    pub review_date: String,
    pub segregability_status: String,
    pub entries: Vec<RedactionBoundaryPackageEntry>,
}

/// Canonical synthesized FOIA/CUI triage package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FoiaCuiTriagePackageV1 {
    FoiaExemptionReview(FoiaExemptionReviewPackage),
    CuiMarkingTriage(CuiMarkingTriagePackage),
    RedactionBoundaryTriage(RedactionBoundaryTriagePackage),
}

// ---------------------------------------------------------------------------
// Response Contract (`KeelFoiaResponseV1`) & Disjoint Reason Codes
// ---------------------------------------------------------------------------

/// Verification summary emitted on `status == "extract"`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaVerification {
    pub schema_valid: bool,
    pub classified_guard_passed: bool,
    pub raw_pii_guard_passed: bool,
    pub privacy_exemption_floor_passed: bool,
    pub catalog_verified: bool,
    pub banner_consistent: bool,
    pub boundaries_non_overlapping: bool,
    pub ambiguity_escalated: bool,
    pub enums_grounded: bool,
    pub spans_grounded: bool,
    pub rows_bound: bool,
    pub dates_ordered: bool,
    pub package_valid: bool,
    pub field_count: usize,
    pub item_count: usize,
}

/// Verified startup provenance attached to every `gov-foia-cui-v1` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaProvenance {
    pub pack_id: String,
    pub quantization: String,
    pub release_sha256: String,
    pub acceptance_sha256: String,
    pub fit_sha256: String,
    pub catalog_sha256: String,
    pub package_schema_sha256: String,
}

/// Closed abstain reason codes for `gov-foia-cui-v1` (strictly model-stage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoiaAbstainReasonCode {
    LowConfidence,
    ModelOutputMalformed,
    ModelAbstained,
}

impl FoiaAbstainReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LowConfidence => "low_confidence",
            Self::ModelOutputMalformed => "model_output_malformed",
            Self::ModelAbstained => "model_abstained",
        }
    }
}

/// Closed refuse reason codes for `gov-foia-cui-v1` (post-Stage-0 deterministic
/// input, guard, policy, span, or FOIA/CUI invariant failures).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoiaRefuseReasonCode {
    UnsupportedDocumentType,
    UnsupportedLayout,
    ClassifiedMarkingDetected,
    RawPiiDetected,
    InvalidCaseId,
    InvalidDocumentId,
    InvalidRecordId,
    InvalidItemId,
    DuplicateItemId,
    UnknownAgencyCode,
    InvalidExemptionCode,
    UnknownCuiCategory,
    UnknownLdc,
    InvalidCuiBanner,
    CuiBannerMismatch,
    CuiAuthorityConflict,
    ExemptionCuiConflict,
    PiiFloorViolation,
    InvalidPageRef,
    InvalidLineRange,
    OverlappingRedactionBoundary,
    AmbiguousBoundaryUnhandled,
    DispositionConflict,
    InvalidEnum,
    InvalidDate,
    DateOrderInvalid,
    SpanOutOfBounds,
    SpanMismatch,
    SpanAmbiguous,
    SpanReuse,
    RowBindingFailed,
    MultiRecordUnsupported,
    ResourceLimitExceeded,
}

impl FoiaRefuseReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedDocumentType => "unsupported_document_type",
            Self::UnsupportedLayout => "unsupported_layout",
            Self::ClassifiedMarkingDetected => "classified_marking_detected",
            Self::RawPiiDetected => "raw_pii_detected",
            Self::InvalidCaseId => "invalid_case_id",
            Self::InvalidDocumentId => "invalid_document_id",
            Self::InvalidRecordId => "invalid_record_id",
            Self::InvalidItemId => "invalid_item_id",
            Self::DuplicateItemId => "duplicate_item_id",
            Self::UnknownAgencyCode => "unknown_agency_code",
            Self::InvalidExemptionCode => "invalid_exemption_code",
            Self::UnknownCuiCategory => "unknown_cui_category",
            Self::UnknownLdc => "unknown_ldc",
            Self::InvalidCuiBanner => "invalid_cui_banner",
            Self::CuiBannerMismatch => "cui_banner_mismatch",
            Self::CuiAuthorityConflict => "cui_authority_conflict",
            Self::ExemptionCuiConflict => "exemption_cui_conflict",
            Self::PiiFloorViolation => "pii_floor_violation",
            Self::InvalidPageRef => "invalid_page_ref",
            Self::InvalidLineRange => "invalid_line_range",
            Self::OverlappingRedactionBoundary => "overlapping_redaction_boundary",
            Self::AmbiguousBoundaryUnhandled => "ambiguous_boundary_unhandled",
            Self::DispositionConflict => "disposition_conflict",
            Self::InvalidEnum => "invalid_enum",
            Self::InvalidDate => "invalid_date",
            Self::DateOrderInvalid => "date_order_invalid",
            Self::SpanOutOfBounds => "span_out_of_bounds",
            Self::SpanMismatch => "span_mismatch",
            Self::SpanAmbiguous => "span_ambiguous",
            Self::SpanReuse => "span_reuse",
            Self::RowBindingFailed => "row_binding_failed",
            Self::MultiRecordUnsupported => "multi_record_unsupported",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
        }
    }
}

/// Wire response for `POST /v1/keel/foia/{extract,validate}` and MCP
/// `keel_{extract,validate}_foia`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum KeelFoiaResponseV1 {
    Extract {
        schema_version: u32,
        doc_type: FoiaDocType,
        extraction: FoiaExtractionV1,
        triage_package: FoiaCuiTriagePackageV1,
        verification: FoiaVerification,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_bp: Option<u16>,
        provenance: FoiaProvenance,
    },
    Abstain {
        schema_version: u32,
        doc_type: FoiaDocType,
        reason_code: FoiaAbstainReasonCode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_bp: Option<u16>,
        provenance: FoiaProvenance,
    },
    Refuse {
        schema_version: u32,
        doc_type: FoiaDocType,
        reason_code: FoiaRefuseReasonCode,
        provenance: FoiaProvenance,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::ByteSpan;

    #[test]
    fn foia_extraction_round_trips_untagged_without_doc_type_key(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let extraction = FoiaExtractionV1::FoiaExemptionReview(FoiaExemptionReviewExtraction {
            case_id: GroundedText {
                value: "FOIA-2026-0001".to_owned(),
                span: ByteSpan { start: 9, end: 23 },
            },
            document_id: GroundedText {
                value: "DOC-000123".to_owned(),
                span: ByteSpan { start: 37, end: 47 },
            },
            agency_code: GroundedText {
                value: "DOD".to_owned(),
                span: ByteSpan { start: 61, end: 64 },
            },
            review_date: GroundedDate {
                value: "2026-03-03".to_owned(),
                span: ByteSpan { start: 78, end: 88 },
            },
            overall_disposition: GroundedText {
                value: "partial_release".to_owned(),
                span: ByteSpan {
                    start: 110,
                    end: 125,
                },
            },
            redactions: vec![FoiaRedactionRow {
                item_id: GroundedText {
                    value: "RED-001".to_owned(),
                    span: ByteSpan {
                        start: 150,
                        end: 157,
                    },
                },
                exemption_code: GroundedText {
                    value: "(b)(6)".to_owned(),
                    span: ByteSpan {
                        start: 160,
                        end: 166,
                    },
                },
                cui_category: GroundedText {
                    value: "PRVCY".to_owned(),
                    span: ByteSpan {
                        start: 169,
                        end: 174,
                    },
                },
                pii_class: GroundedText {
                    value: "email".to_owned(),
                    span: ByteSpan {
                        start: 177,
                        end: 182,
                    },
                },
                action: GroundedText {
                    value: "redact".to_owned(),
                    span: ByteSpan {
                        start: 185,
                        end: 191,
                    },
                },
                page_ref: GroundedText {
                    value: "p.1".to_owned(),
                    span: ByteSpan {
                        start: 194,
                        end: 197,
                    },
                },
            }],
        });

        let json = serde_json::to_string(&extraction)?;
        assert!(!json.contains("\"doc_type\""));
        let decoded: FoiaExtractionV1 = serde_json::from_str(&json)?;
        assert_eq!(decoded, extraction);
        assert_eq!(decoded.doc_type(), FoiaDocType::FoiaExemptionReview);
        Ok(())
    }

    #[test]
    fn triage_package_emits_explicit_null_for_none_names() -> Result<(), Box<dyn std::error::Error>>
    {
        let pkg = FoiaCuiTriagePackageV1::FoiaExemptionReview(FoiaExemptionReviewPackage {
            package_schema_version: 1,
            package_id: "7e2a94c1-6b18-5f0d-9c3a-41d8e5f2b609".to_owned(),
            record_type: "foia_exemption_review".to_owned(),
            authority_framework: FOIA_AUTHORITY_FRAMEWORK_V1.to_owned(),
            case_id: "FOIA-2026-0001".to_owned(),
            document_id: "DOC-000123".to_owned(),
            agency_code: "DOD".to_owned(),
            review_date: "2026-03-03".to_owned(),
            overall_disposition: "full_withhold".to_owned(),
            entries: vec![FoiaRedactionPackageEntry {
                entry_id: "7e2a94c1-6b18-5f0d-9c3a-41d8e5f2b609".to_owned(),
                item_id: "RED-001".to_owned(),
                exemption_code: "(b)(1)".to_owned(),
                exemption_title: "Classified National Defense or Foreign Policy Information"
                    .to_owned(),
                cui_category: "NONE".to_owned(),
                cui_category_name: None,
                pii_class: "none".to_owned(),
                action: "withhold".to_owned(),
                page_ref: "p.1".to_owned(),
            }],
        });
        let json = serde_json::to_string(&pkg)?;
        assert!(json.contains("\"cui_category_name\":null"));
        Ok(())
    }
}
