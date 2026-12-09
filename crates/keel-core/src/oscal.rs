//! Wire, policy, extraction, and OSCAL 1.1.2 fragment contracts for `gov-oscal-v1`.
//!
//! Every struct uses `#[serde(deny_unknown_fields)]` with fixed field order for
//! canonical deterministic JSON serialization (Gate 5 cold/warm byte-identity).

use serde::{Deserialize, Serialize};

use crate::finance::{GroundedDate, GroundedText};
use crate::span::ByteSpan;
use crate::wire::{PackKind, Provenance};

/// Supported single-artifact NIST compliance document types in `gov-oscal-v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OscalDocType {
    SspControlImplementation,
    PoamItem,
    AssessmentFinding,
}

impl OscalDocType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SspControlImplementation => "ssp_control_implementation",
            Self::PoamItem => "poam_item",
            Self::AssessmentFinding => "assessment_finding",
        }
    }
}

/// Closed OSCAL 1.1.2 `implementation-status` vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImplementationStatus {
    #[serde(rename = "implemented")]
    Implemented,
    #[serde(rename = "partially-implemented")]
    PartiallyImplemented,
    #[serde(rename = "planned")]
    Planned,
    #[serde(rename = "alternative")]
    Alternative,
    #[serde(rename = "not-applicable")]
    NotApplicable,
}

impl ImplementationStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Implemented => "implemented",
            Self::PartiallyImplemented => "partially-implemented",
            Self::Planned => "planned",
            Self::Alternative => "alternative",
            Self::NotApplicable => "not-applicable",
        }
    }
}

/// Closed OSCAL 1.1.2 `control-origination` vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlOrigination {
    #[serde(rename = "sp-corporate")]
    SpCorporate,
    #[serde(rename = "sp-system")]
    SpSystem,
    #[serde(rename = "customer-configured")]
    CustomerConfigured,
    #[serde(rename = "customer-provided")]
    CustomerProvided,
    #[serde(rename = "inherited")]
    Inherited,
}

impl ControlOrigination {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SpCorporate => "sp-corporate",
            Self::SpSystem => "sp-system",
            Self::CustomerConfigured => "customer-configured",
            Self::CustomerProvided => "customer-provided",
            Self::Inherited => "inherited",
        }
    }
}

/// Closed `risk_level` vocabulary (Low / Moderate / High only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RiskLevel {
    Low,
    Moderate,
    High,
}

impl RiskLevel {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Moderate => "moderate",
            Self::High => "high",
        }
    }
}

/// Closed OSCAL 1.1.2 `risk.status` vocabulary for `poam_item`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PoamStatus {
    #[serde(rename = "open")]
    Open,
    #[serde(rename = "investigating")]
    Investigating,
    #[serde(rename = "remediating")]
    Remediating,
    #[serde(rename = "deviation-requested")]
    DeviationRequested,
    #[serde(rename = "deviation-approved")]
    DeviationApproved,
    #[serde(rename = "closed")]
    Closed,
}

impl PoamStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Investigating => "investigating",
            Self::Remediating => "remediating",
            Self::DeviationRequested => "deviation-requested",
            Self::DeviationApproved => "deviation-approved",
            Self::Closed => "closed",
        }
    }
}

/// Closed OSCAL 1.1.2 `objective-status.state` vocabulary for `assessment_finding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FindingStatus {
    #[serde(rename = "satisfied")]
    Satisfied,
    #[serde(rename = "not-satisfied")]
    NotSatisfied,
}

impl FindingStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Satisfied => "satisfied",
            Self::NotSatisfied => "not-satisfied",
        }
    }
}

/// Closed OSCAL 1.1.2 uppercase `observation.methods` vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssessmentMethod {
    #[serde(rename = "EXAMINE")]
    Examine,
    #[serde(rename = "INTERVIEW")]
    Interview,
    #[serde(rename = "TEST")]
    Test,
}

impl AssessmentMethod {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Examine => "EXAMINE",
            Self::Interview => "INTERVIEW",
            Self::Test => "TEST",
        }
    }
}

/// A grounded UTC timestamp field whose `value` is in canonical `YYYY-MM-DDTHH:MM:SSZ` form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedUtcTimestamp {
    pub value: String,
    pub span: ByteSpan,
}

/// Deployment-trusted policy for `gov-oscal-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelOscalPolicyV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub allowed_doc_types: Vec<OscalDocType>,
    pub allowed_control_families: Vec<String>,
    pub max_document_bytes: usize,
    pub max_items_per_section: usize,
}

/// `POST /v1/keel/oscal/extract` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelOscalExtractRequestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub doc_type: OscalDocType,
    pub document_text: String,
}

/// `POST /v1/keel/oscal/validate` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelOscalValidateRequestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub doc_type: OscalDocType,
    pub document_text: String,
    pub extraction: OscalExtraction,
}

/// One grounded SSP statement row (`Statements` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SspStatement {
    pub statement_id: GroundedText,
    pub description: GroundedText,
}

/// One grounded SSP evidence reference row (`Evidence` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SspEvidenceRef {
    pub title: GroundedText,
    pub artifact_ref: GroundedText,
}

/// Extracted payload for `doc_type == "ssp_control_implementation"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SspControlImplementationExtraction {
    pub system_name: GroundedText,
    pub control_id: GroundedText,
    pub implementation_status: GroundedText,
    pub control_origination: GroundedText,
    pub responsible_role: GroundedText,
    pub last_reviewed_date: GroundedDate,
    pub statements: Vec<SspStatement>,
    pub evidence_refs: Vec<SspEvidenceRef>,
}

/// One grounded POA&M milestone row (`Milestones` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoamMilestone {
    pub description: GroundedText,
    pub target_date: GroundedDate,
}

/// Extracted payload for `doc_type == "poam_item"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoamItemExtraction {
    pub system_name: GroundedText,
    pub poam_id: GroundedText,
    pub control_id: GroundedText,
    pub weakness_title: GroundedText,
    pub risk_level: GroundedText,
    pub poam_status: GroundedText,
    pub detected_date: GroundedDate,
    pub scheduled_completion_date: GroundedDate,
    pub remediation_owner: GroundedText,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_completion_date: Option<GroundedDate>,
    pub milestones: Vec<PoamMilestone>,
}

/// One grounded assessment observation row (`Observations` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentObservation {
    pub observation_id: GroundedText,
    pub collected_at: GroundedUtcTimestamp,
    pub description: GroundedText,
    pub evidence_ref: GroundedText,
}

/// Extracted payload for `doc_type == "assessment_finding"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentFindingExtraction {
    pub system_name: GroundedText,
    pub finding_id: GroundedText,
    pub control_id: GroundedText,
    pub objective_id: GroundedText,
    pub finding_status: GroundedText,
    pub assessment_method: GroundedText,
    pub assessor_role: GroundedText,
    pub observations: Vec<AssessmentObservation>,
}

/// Verified extraction payload, internally tagged by `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "doc_type", rename_all = "snake_case")]
pub enum OscalExtraction {
    SspControlImplementation(SspControlImplementationExtraction),
    PoamItem(PoamItemExtraction),
    AssessmentFinding(AssessmentFindingExtraction),
}

impl OscalExtraction {
    #[must_use]
    pub const fn doc_type(&self) -> OscalDocType {
        match self {
            Self::SspControlImplementation(_) => OscalDocType::SspControlImplementation,
            Self::PoamItem(_) => OscalDocType::PoamItem,
            Self::AssessmentFinding(_) => OscalDocType::AssessmentFinding,
        }
    }
}

// ---------------------------------------------------------------------------
// Closed OSCAL 1.1.2 Fragment Synthesis Types
// ---------------------------------------------------------------------------

/// OSCAL 1.1.2 `property` object (`oscal-metadata:property`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalProp {
    pub name: String,
    pub ns: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    pub value: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remarks: Option<String>,
}

/// OSCAL 1.1.2 SSP `statement` object (`oscal-ssp:statement`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalSspStatement {
    #[serde(rename = "statement-id")]
    pub statement_id: String,
    pub uuid: String,
    pub remarks: String,
}

/// OSCAL 1.1.2 SSP `implemented-requirement` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalImplementedRequirement {
    pub uuid: String,
    #[serde(rename = "control-id")]
    pub control_id: String,
    pub props: Vec<OscalProp>,
    pub statements: Vec<OscalSspStatement>,
}

/// Closed Keel wrapper for `ssp_control_implementation`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SspOscalFragment {
    #[serde(rename = "implemented-requirement")]
    pub implemented_requirement: OscalImplementedRequirement,
}

/// OSCAL 1.1.2 POA&M `related-risks` item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalRelatedRisk {
    #[serde(rename = "risk-uuid")]
    pub risk_uuid: String,
}

/// OSCAL 1.1.2 `poam-item` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalPoamItem {
    pub uuid: String,
    pub title: String,
    pub description: String,
    pub props: Vec<OscalProp>,
    #[serde(rename = "related-risks")]
    pub related_risks: Vec<OscalRelatedRisk>,
}

/// OSCAL 1.1.2 POA&M `risk` object (`oscal-assessment-common:risk`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalRisk {
    pub uuid: String,
    pub title: String,
    pub description: String,
    pub statement: String,
    pub status: PoamStatus,
    pub props: Vec<OscalProp>,
}

/// Closed Keel wrapper for `poam_item`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoamOscalFragment {
    #[serde(rename = "poam-item")]
    pub poam_item: OscalPoamItem,
    pub risk: OscalRisk,
}

/// OSCAL 1.1.2 finding `target.status` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalFindingTargetStatus {
    pub state: FindingStatus,
}

/// OSCAL 1.1.2 `finding-target` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalFindingTarget {
    #[serde(rename = "type")]
    pub target_type: String,
    #[serde(rename = "target-id")]
    pub target_id: String,
    pub status: OscalFindingTargetStatus,
}

/// OSCAL 1.1.2 `related-observations` item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalRelatedObservation {
    #[serde(rename = "observation-uuid")]
    pub observation_uuid: String,
}

/// OSCAL 1.1.2 `finding` object (`oscal-assessment-common:finding`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalFinding {
    pub uuid: String,
    pub title: String,
    pub description: String,
    pub props: Vec<OscalProp>,
    pub target: OscalFindingTarget,
    #[serde(rename = "related-observations")]
    pub related_observations: Vec<OscalRelatedObservation>,
}

/// OSCAL 1.1.2 `relevant-evidence` item (text description only; never `href`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalRelevantEvidence {
    pub description: String,
}

/// OSCAL 1.1.2 `observation` object (`oscal-assessment-common:observation`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalObservation {
    pub uuid: String,
    pub description: String,
    pub methods: Vec<AssessmentMethod>,
    pub collected: String,
    pub props: Vec<OscalProp>,
    #[serde(rename = "relevant-evidence")]
    pub relevant_evidence: Vec<OscalRelevantEvidence>,
}

/// Closed Keel wrapper for `assessment_finding`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentOscalFragment {
    pub finding: OscalFinding,
    pub observations: Vec<OscalObservation>,
}

/// Closed Keel `oscal_fragment` wrapper enum (each variant has disjoint top-level keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OscalFragment {
    Ssp(SspOscalFragment),
    Poam(PoamOscalFragment),
    Assessment(AssessmentOscalFragment),
}

// ---------------------------------------------------------------------------
// Verification Summary, Reason Codes & Response Envelope
// ---------------------------------------------------------------------------

/// Deterministic verification summary attached to `extract` responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)] // Seven flags are fixed by the gov-oscal-v1 wire contract.
pub struct OscalVerification {
    pub schema_valid: bool,
    pub catalog_verified: bool,
    pub enums_grounded: bool,
    pub spans_grounded: bool,
    pub rows_bound: bool,
    pub dates_ordered: bool,
    pub oscal_fragment_valid: bool,
    pub field_count: u32,
    pub item_count: u32,
}

/// Closed `OscalAbstainReasonCode` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OscalAbstainReasonCode {
    IncompleteDocument,
    InvalidControlId,
    WithdrawnControlId,
    AmbiguousStatus,
    AmbiguousDate,
    DateOrderInvalid,
    StatusDateMismatch,
    MultiRecordUnsupported,
    UnsupportedLayout,
    UnsupportedDocumentType,
    LowConfidence,
    ModelOutputMalformed,
}

impl OscalAbstainReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IncompleteDocument => "incomplete_document",
            Self::InvalidControlId => "invalid_control_id",
            Self::WithdrawnControlId => "withdrawn_control_id",
            Self::AmbiguousStatus => "ambiguous_status",
            Self::AmbiguousDate => "ambiguous_date",
            Self::DateOrderInvalid => "date_order_invalid",
            Self::StatusDateMismatch => "status_date_mismatch",
            Self::MultiRecordUnsupported => "multi_record_unsupported",
            Self::UnsupportedLayout => "unsupported_layout",
            Self::UnsupportedDocumentType => "unsupported_document_type",
            Self::LowConfidence => "low_confidence",
            Self::ModelOutputMalformed => "model_output_malformed",
        }
    }
}

/// Closed `OscalRefuseReasonCode` enum. Emitted only by deterministic validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OscalRefuseReasonCode {
    ParseError,
    SchemaViolation,
    DuplicateJsonKey,
    UnsupportedDocumentType,
    ControlFamilyNotAllowed,
    InvalidControlId,
    WithdrawnControlId,
    InvalidStatementId,
    InvalidObjectiveId,
    InvalidEnum,
    StatusGroundingMismatch,
    AmbiguousStatus,
    InvalidDate,
    InvalidTimestamp,
    DateOrderInvalid,
    StatusDateMismatch,
    InvalidArtifactRef,
    SpanOutOfBounds,
    SpanMismatch,
    SpanAmbiguous,
    SpanReuse,
    RowBindingFailed,
    MultiRecordUnsupported,
    ResourceLimitExceeded,
}

impl OscalRefuseReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParseError => "parse_error",
            Self::SchemaViolation => "schema_violation",
            Self::DuplicateJsonKey => "duplicate_json_key",
            Self::UnsupportedDocumentType => "unsupported_document_type",
            Self::ControlFamilyNotAllowed => "control_family_not_allowed",
            Self::InvalidControlId => "invalid_control_id",
            Self::WithdrawnControlId => "withdrawn_control_id",
            Self::InvalidStatementId => "invalid_statement_id",
            Self::InvalidObjectiveId => "invalid_objective_id",
            Self::InvalidEnum => "invalid_enum",
            Self::StatusGroundingMismatch => "status_grounding_mismatch",
            Self::AmbiguousStatus => "ambiguous_status",
            Self::InvalidDate => "invalid_date",
            Self::InvalidTimestamp => "invalid_timestamp",
            Self::DateOrderInvalid => "date_order_invalid",
            Self::StatusDateMismatch => "status_date_mismatch",
            Self::InvalidArtifactRef => "invalid_artifact_ref",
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

/// `KeelOscalResponseV1`, tagged by `status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum KeelOscalResponseV1 {
    Extract {
        schema_version: u32,
        doc_type: OscalDocType,
        oscal_version: String,
        extraction: Box<OscalExtraction>,
        oscal_fragment: Box<OscalFragment>,
        verification: OscalVerification,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_bp: Option<u16>,
        provenance: Provenance,
    },
    Abstain {
        schema_version: u32,
        doc_type: OscalDocType,
        reason_code: OscalAbstainReasonCode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score_bp: Option<u16>,
        provenance: Provenance,
    },
    Refuse {
        schema_version: u32,
        doc_type: OscalDocType,
        reason_code: OscalRefuseReasonCode,
        provenance: Provenance,
    },
}

impl KeelOscalResponseV1 {
    /// Returns the value for the `x-keel-status` response header.
    #[must_use]
    pub const fn status_str(&self) -> &'static str {
        match self {
            Self::Extract { .. } => "extract",
            Self::Abstain { .. } => "abstain",
            Self::Refuse { .. } => "refuse",
        }
    }
}
