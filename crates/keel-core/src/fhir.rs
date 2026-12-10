//! Wire, policy, extraction, zero-float decimal, and HL7 FHIR R4 (`4.0.1`) Bundle
//! contracts for `healthcare-fhir-v1`.
//!
//! Every wire request and policy type uses `#[serde(deny_unknown_fields)]` and fixed
//! field order for canonical deterministic compact JSON serialization.
//!
//! Numeric values inside wire extraction requests (`KeelFhirValidateRequestV1`) are
//! strictly JSON strings (`GroundedDecimal`, `GroundedPeriod`, `GroundedText`).
//! Numeric values inside synthesized HL7 FHIR R4 `Bundle` output use [`FhirDecimal`],
//! which stores validated fixed-point `i128` + exact source digits (`lexeme`) and
//! serializes directly to a JSON number token via `serde_json::value::RawValue` with
//! zero floating-point conversion.

use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;
use thiserror::Error;

use crate::finance::{GroundedDate, GroundedDecimal, GroundedText};
use crate::oscal::GroundedUtcTimestamp;
use crate::span::ByteSpan;
use crate::wire::PackKind;

/// Fixed-point decimal scale (`10^4`, supporting `0..=4` fractional digits).
pub const FHIR_DECIMAL_SCALE: i128 = 10_000;

/// Supported single-artifact clinical document types in `healthcare-fhir-v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FhirDocType {
    LabResultPanel,
    MedicationOrder,
    ProblemList,
}

impl FhirDocType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LabResultPanel => "lab_result_panel",
            Self::MedicationOrder => "medication_order",
            Self::ProblemList => "problem_list",
        }
    }
}

/// Closed identifier handling policy for `healthcare-fhir-v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentifierPolicy {
    StrictNoDirectIdentifiers,
}

impl IdentifierPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictNoDirectIdentifiers => "strict_no_direct_identifiers",
        }
    }
}

/// Deployment-trusted policy for `healthcare-fhir-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFhirPolicyV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub allowed_doc_types: Vec<FhirDocType>,
    pub identifier_policy: IdentifierPolicy,
    pub max_document_bytes: usize,
    pub max_items_per_section: usize,
}

/// `POST /v1/keel/fhir/extract` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFhirExtractRequestV1 {
    pub schema_version: u32,
    pub doc_type: FhirDocType,
    pub document_text: String,
}

/// `POST /v1/keel/fhir/validate` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFhirValidateRequestV1 {
    pub schema_version: u32,
    pub doc_type: FhirDocType,
    pub document_text: String,
    pub extraction: FhirExtractionV1,
}

/// A single grounded timing period cell (`"<N> <unit>"`, e.g. `"1 d"`, `"8 h"`, `"1 wk"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedPeriod {
    pub value: String,
    pub span: ByteSpan,
}

/// One grounded laboratory result row (`Results` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabResultRow {
    pub loinc_code: GroundedText,
    pub value: GroundedDecimal,
    pub unit: GroundedText,
    pub ref_low: GroundedDecimal,
    pub ref_high: GroundedDecimal,
    pub flag: GroundedText,
}

/// Extracted payload for `doc_type == "lab_result_panel"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabResultPanelExtraction {
    pub patient_ref: GroundedText,
    pub panel_id: GroundedText,
    pub collected_at: GroundedUtcTimestamp,
    pub observation_status: GroundedText,
    pub results: Vec<LabResultRow>,
}

/// One grounded medication row (`Medications` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MedicationRow {
    pub rxnorm_code: GroundedText,
    pub dose: GroundedDecimal,
    pub unit: GroundedText,
    pub route: GroundedText,
    pub frequency: GroundedText,
    pub period: GroundedPeriod,
}

/// Extracted payload for `doc_type == "medication_order"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MedicationOrderExtraction {
    pub patient_ref: GroundedText,
    pub order_id: GroundedText,
    pub authored_on: GroundedDate,
    pub order_status: GroundedText,
    pub order_intent: GroundedText,
    pub medications: Vec<MedicationRow>,
}

/// One grounded problem-list condition row (`Conditions` section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionRow {
    pub icd10_code: GroundedText,
    pub clinical_status: GroundedText,
    pub verification_status: GroundedText,
    pub onset_date: GroundedDate,
}

/// Extracted payload for `doc_type == "problem_list"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProblemListExtraction {
    pub patient_ref: GroundedText,
    pub list_id: GroundedText,
    pub recorded_date: GroundedDate,
    pub conditions: Vec<ConditionRow>,
}

/// Verified extraction payload, internally tagged by `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "doc_type", rename_all = "snake_case")]
pub enum FhirExtractionV1 {
    LabResultPanel(LabResultPanelExtraction),
    MedicationOrder(MedicationOrderExtraction),
    ProblemList(ProblemListExtraction),
}

impl FhirExtractionV1 {
    #[must_use]
    pub const fn doc_type(&self) -> FhirDocType {
        match self {
            Self::LabResultPanel(_) => FhirDocType::LabResultPanel,
            Self::MedicationOrder(_) => FhirDocType::MedicationOrder,
            Self::ProblemList(_) => FhirDocType::ProblemList,
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Float Fixed-Point FHIR Decimal (`FhirDecimal`)
// ---------------------------------------------------------------------------

/// Error returned by [`FhirDecimal::parse_str`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum FhirDecimalError {
    /// Input does not match `^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$`.
    #[error("invalid FHIR decimal lexeme")]
    InvalidSyntax,
    /// Checked `i128` arithmetic overflowed.
    #[error("FHIR decimal arithmetic overflow")]
    Overflow,
}

/// Exact non-negative fixed-point decimal for FHIR R4 JSON number output.
///
/// Stores private `{ scaled: i128, lexeme: String }` validated against
/// `^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$`. Preserves exact source digits
/// (e.g., `"12.0"` serializes as JSON number `12.0`, `"13.4"` as `13.4`) with
/// zero IEEE-754 floating-point conversions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FhirDecimal {
    scaled: i128,
    lexeme: String,
}

impl FhirDecimal {
    /// Parses a validated ASCII decimal string (`^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$`).
    ///
    /// # Errors
    ///
    /// Returns [`FhirDecimalError::InvalidSyntax`] when the input violates the
    /// exact decimal grammar.
    pub fn parse_str(input: &str) -> Result<Self, FhirDecimalError> {
        let bytes = input.as_bytes();
        if bytes.is_empty() {
            return Err(FhirDecimalError::InvalidSyntax);
        }

        let (int_bytes, frac_bytes) = match bytes.iter().position(|b| *b == b'.') {
            Some(dot_idx) => {
                let int_part = bytes
                    .get(..dot_idx)
                    .ok_or(FhirDecimalError::InvalidSyntax)?;
                let frac_part = bytes
                    .get(dot_idx.checked_add(1).ok_or(FhirDecimalError::Overflow)?..)
                    .ok_or(FhirDecimalError::InvalidSyntax)?;
                if frac_part.is_empty() || frac_part.len() > 4 {
                    return Err(FhirDecimalError::InvalidSyntax);
                }
                (int_part, frac_part)
            }
            None => (bytes, &[][..]),
        };

        if int_bytes.is_empty() || int_bytes.len() > 7 {
            return Err(FhirDecimalError::InvalidSyntax);
        }
        if int_bytes.len() > 1 && int_bytes.first() == Some(&b'0') {
            return Err(FhirDecimalError::InvalidSyntax);
        }

        let mut int_val: i128 = 0;
        for &b in int_bytes {
            if !b.is_ascii_digit() {
                return Err(FhirDecimalError::InvalidSyntax);
            }
            let digit = i128::from(b.wrapping_sub(b'0'));
            int_val = int_val
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit))
                .ok_or(FhirDecimalError::Overflow)?;
        }

        let mut frac_val: i128 = 0;
        for &b in frac_bytes {
            if !b.is_ascii_digit() {
                return Err(FhirDecimalError::InvalidSyntax);
            }
            let digit = i128::from(b.wrapping_sub(b'0'));
            frac_val = frac_val
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit))
                .ok_or(FhirDecimalError::Overflow)?;
        }
        let pad_digits = 4usize
            .checked_sub(frac_bytes.len())
            .ok_or(FhirDecimalError::InvalidSyntax)?;
        for _ in 0..pad_digits {
            frac_val = frac_val.checked_mul(10).ok_or(FhirDecimalError::Overflow)?;
        }

        let scaled = int_val
            .checked_mul(FHIR_DECIMAL_SCALE)
            .and_then(|v| v.checked_add(frac_val))
            .ok_or(FhirDecimalError::Overflow)?;

        Ok(Self {
            scaled,
            lexeme: input.to_owned(),
        })
    }

    /// Exact integer value scaled by `10_000`.
    #[must_use]
    pub const fn scaled(&self) -> i128 {
        self.scaled
    }

    /// Exact validated ASCII decimal spelling preserved for FHIR R4 output.
    #[must_use]
    pub fn lexeme(&self) -> &str {
        &self.lexeme
    }
}

impl Serialize for FhirDecimal {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let raw = RawValue::from_string(self.lexeme.clone())
            .map_err(|_| serde::ser::Error::custom("invalid FhirDecimal lexeme"))?;
        raw.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for FhirDecimal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        Self::parse_str(raw.get()).map_err(de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// Official HL7 FHIR R4 (`4.0.1`) Bundle & Resource Structs (Fixed Field Order)
// ---------------------------------------------------------------------------

/// Official HL7 FHIR R4 `Coding` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirCoding {
    pub system: String,
    pub code: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<String>,
}

/// Official HL7 FHIR R4 `CodeableConcept` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirCodeableConcept {
    pub coding: Vec<FhirCoding>,
}

/// Official HL7 FHIR R4 `Reference` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirReference {
    pub reference: String,
}

/// Official HL7 FHIR R4 `Quantity` object (`value` serialized as exact JSON number).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirQuantity {
    pub value: FhirDecimal,
    pub unit: String,
    pub system: String,
    pub code: String,
}

/// Official HL7 FHIR R4 `Observation.referenceRange` element.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirReferenceRange {
    pub low: FhirQuantity,
    pub high: FhirQuantity,
}

/// Official HL7 FHIR R4 `Observation` resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirObservation {
    #[serde(rename = "resourceType")]
    pub resource_type: String,
    pub id: String,
    pub status: String,
    pub category: Vec<FhirCodeableConcept>,
    pub code: FhirCodeableConcept,
    pub subject: FhirReference,
    #[serde(rename = "effectiveDateTime")]
    pub effective_date_time: String,
    #[serde(rename = "valueQuantity")]
    pub value_quantity: FhirQuantity,
    pub interpretation: Vec<FhirCodeableConcept>,
    #[serde(rename = "referenceRange")]
    pub reference_range: Vec<FhirReferenceRange>,
}

/// Official HL7 FHIR R4 `Timing.repeat` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirTimingRepeat {
    pub frequency: u8,
    pub period: u8,
    #[serde(rename = "periodUnit")]
    pub period_unit: String,
}

/// Official HL7 FHIR R4 `Timing` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirTiming {
    pub repeat: FhirTimingRepeat,
}

/// Official HL7 FHIR R4 `Dosage.doseAndRate` element.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirDoseAndRate {
    #[serde(rename = "doseQuantity")]
    pub dose_quantity: FhirQuantity,
}

/// Official HL7 FHIR R4 `Dosage` element for `MedicationRequest.dosageInstruction`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirDosageInstruction {
    pub route: FhirCodeableConcept,
    pub timing: FhirTiming,
    #[serde(rename = "doseAndRate")]
    pub dose_and_rate: Vec<FhirDoseAndRate>,
}

/// Official HL7 FHIR R4 `MedicationRequest` resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirMedicationRequest {
    #[serde(rename = "resourceType")]
    pub resource_type: String,
    pub id: String,
    pub status: String,
    pub intent: String,
    #[serde(rename = "medicationCodeableConcept")]
    pub medication_codeable_concept: FhirCodeableConcept,
    pub subject: FhirReference,
    #[serde(rename = "authoredOn")]
    pub authored_on: String,
    #[serde(rename = "dosageInstruction")]
    pub dosage_instruction: Vec<FhirDosageInstruction>,
}

/// Official HL7 FHIR R4 `Condition` resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirCondition {
    #[serde(rename = "resourceType")]
    pub resource_type: String,
    pub id: String,
    #[serde(rename = "clinicalStatus")]
    pub clinical_status: FhirCodeableConcept,
    #[serde(rename = "verificationStatus")]
    pub verification_status: FhirCodeableConcept,
    pub category: Vec<FhirCodeableConcept>,
    pub code: FhirCodeableConcept,
    pub subject: FhirReference,
    #[serde(rename = "onsetDateTime")]
    pub onset_date_time: String,
    #[serde(rename = "recordedDate")]
    pub recorded_date: String,
}

/// Closed set of HL7 FHIR R4 resource types synthesized by `healthcare-fhir-v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FhirResource {
    Observation(FhirObservation),
    MedicationRequest(FhirMedicationRequest),
    Condition(FhirCondition),
}

impl Serialize for FhirResource {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Observation(obs) => obs.serialize(serializer),
            Self::MedicationRequest(med) => med.serialize(serializer),
            Self::Condition(cond) => cond.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for FhirResource {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct PeekResourceType {
            #[serde(rename = "resourceType")]
            resource_type: String,
        }
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        let peek: PeekResourceType = serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
        match peek.resource_type.as_str() {
            "Observation" => {
                let obs: FhirObservation =
                    serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
                Ok(Self::Observation(obs))
            }
            "MedicationRequest" => {
                let med: FhirMedicationRequest =
                    serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
                Ok(Self::MedicationRequest(med))
            }
            "Condition" => {
                let cond: FhirCondition =
                    serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
                Ok(Self::Condition(cond))
            }
            _ => Err(de::Error::custom("unsupported FHIR resourceType")),
        }
    }
}

/// Official HL7 FHIR R4 `Bundle.entry` element.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirBundleEntry {
    #[serde(rename = "fullUrl")]
    pub full_url: String,
    pub resource: FhirResource,
}

/// Official HL7 FHIR R4 `Bundle` (`type: "collection"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirBundle {
    #[serde(rename = "resourceType")]
    pub resource_type: String,
    pub id: String,
    #[serde(rename = "type")]
    pub bundle_type: String,
    pub entry: Vec<FhirBundleEntry>,
}

// ---------------------------------------------------------------------------
// Verification Summary, Provenance, Reason Codes & Response Envelope
// ---------------------------------------------------------------------------

/// Deterministic verification summary attached to `extract` responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)] // Fixed by the healthcare-fhir-v1 wire contract.
pub struct FhirVerification {
    pub schema_valid: bool,
    pub identifier_scan_passed: bool,
    pub terminology_verified: bool,
    pub units_verified: bool,
    pub bounds_verified: bool,
    pub source_interval_consistent: bool,
    pub enums_grounded: bool,
    pub spans_grounded: bool,
    pub rows_bound: bool,
    pub dates_ordered: bool,
    pub fhir_bundle_valid: bool,
    pub field_count: u32,
    pub item_count: u32,
}

/// Release-only provenance attached to every `KeelFhirResponseV1`. Zero caller data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirProvenance {
    pub pack_id: String,
    pub quantization: String,
    pub release_sha256: String,
    pub acceptance_sha256: String,
    pub fit_sha256: String,
    pub terminology_sha256: String,
}

/// Disjoint model-stage abstain reason codes (`status == "abstain"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FhirAbstainReasonCode {
    LowConfidence,
    ModelOutputMalformed,
    ModelAbstained,
}

impl FhirAbstainReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LowConfidence => "low_confidence",
            Self::ModelOutputMalformed => "model_output_malformed",
            Self::ModelAbstained => "model_abstained",
        }
    }
}

/// Disjoint post-Stage-0 deterministic refusal reason codes (`status == "refuse"`).
///
/// Stage 0 transport/envelope/JSON failures return a transport error and are
/// intentionally excluded from this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FhirRefuseReasonCode {
    UnsupportedDocumentType,
    UnsupportedLayout,
    IdentifierDetected,
    InvalidPatientRef,
    InvalidRecordId,
    UnknownTerminologyCode,
    RetiredTerminologyCode,
    NonBillableIcd10Code,
    DuplicateTerminologyCode,
    InvalidDecimal,
    UnitMismatch,
    RouteNotAllowed,
    InvalidFrequency,
    InvalidPeriod,
    ValueOutOfBounds,
    ReferenceRangeInvalid,
    InterpretationMismatch,
    DoseOutOfBounds,
    DailyDoseExceeded,
    EnteredInErrorStatus,
    ClinicalStatusConflict,
    InvalidEnum,
    InvalidDate,
    InvalidTimestamp,
    DateOrderInvalid,
    SpanOutOfBounds,
    SpanMismatch,
    SpanAmbiguous,
    SpanReuse,
    RowBindingFailed,
    MultiRecordUnsupported,
    ResourceLimitExceeded,
}

impl FhirRefuseReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedDocumentType => "unsupported_document_type",
            Self::UnsupportedLayout => "unsupported_layout",
            Self::IdentifierDetected => "identifier_detected",
            Self::InvalidPatientRef => "invalid_patient_ref",
            Self::InvalidRecordId => "invalid_record_id",
            Self::UnknownTerminologyCode => "unknown_terminology_code",
            Self::RetiredTerminologyCode => "retired_terminology_code",
            Self::NonBillableIcd10Code => "non_billable_icd10_code",
            Self::DuplicateTerminologyCode => "duplicate_terminology_code",
            Self::InvalidDecimal => "invalid_decimal",
            Self::UnitMismatch => "unit_mismatch",
            Self::RouteNotAllowed => "route_not_allowed",
            Self::InvalidFrequency => "invalid_frequency",
            Self::InvalidPeriod => "invalid_period",
            Self::ValueOutOfBounds => "value_out_of_bounds",
            Self::ReferenceRangeInvalid => "reference_range_invalid",
            Self::InterpretationMismatch => "interpretation_mismatch",
            Self::DoseOutOfBounds => "dose_out_of_bounds",
            Self::DailyDoseExceeded => "daily_dose_exceeded",
            Self::EnteredInErrorStatus => "entered_in_error_status",
            Self::ClinicalStatusConflict => "clinical_status_conflict",
            Self::InvalidEnum => "invalid_enum",
            Self::InvalidDate => "invalid_date",
            Self::InvalidTimestamp => "invalid_timestamp",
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

/// `KeelFhirResponseV1`, tagged by `status`.
///
/// Uses explicit custom serialization/deserialization without `serde` internal-tag
/// `Content` buffering so [`FhirDecimal`]'s `RawValue` JSON numbers serialize and
/// round-trip cleanly with zero `f64` conversions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeelFhirResponseV1 {
    Extract {
        schema_version: u32,
        doc_type: FhirDocType,
        fhir_version: String,
        extraction: Box<FhirExtractionV1>,
        fhir_bundle: Box<FhirBundle>,
        verification: FhirVerification,
        score_bp: Option<u16>,
        provenance: FhirProvenance,
    },
    Abstain {
        schema_version: u32,
        doc_type: FhirDocType,
        reason_code: FhirAbstainReasonCode,
        score_bp: Option<u16>,
        provenance: FhirProvenance,
    },
    Refuse {
        schema_version: u32,
        doc_type: FhirDocType,
        reason_code: FhirRefuseReasonCode,
        provenance: FhirProvenance,
    },
}

impl KeelFhirResponseV1 {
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

#[derive(Serialize)]
struct ExtractWireRef<'a> {
    status: &'static str,
    schema_version: u32,
    doc_type: FhirDocType,
    fhir_version: &'a str,
    extraction: &'a FhirExtractionV1,
    fhir_bundle: &'a FhirBundle,
    verification: &'a FhirVerification,
    #[serde(skip_serializing_if = "Option::is_none")]
    score_bp: Option<u16>,
    provenance: &'a FhirProvenance,
}

#[derive(Serialize)]
struct AbstainWireRef<'a> {
    status: &'static str,
    schema_version: u32,
    doc_type: FhirDocType,
    reason_code: FhirAbstainReasonCode,
    #[serde(skip_serializing_if = "Option::is_none")]
    score_bp: Option<u16>,
    provenance: &'a FhirProvenance,
}

#[derive(Serialize)]
struct RefuseWireRef<'a> {
    status: &'static str,
    schema_version: u32,
    doc_type: FhirDocType,
    reason_code: FhirRefuseReasonCode,
    provenance: &'a FhirProvenance,
}

impl Serialize for KeelFhirResponseV1 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Extract {
                schema_version,
                doc_type,
                fhir_version,
                extraction,
                fhir_bundle,
                verification,
                score_bp,
                provenance,
            } => ExtractWireRef {
                status: "extract",
                schema_version: *schema_version,
                doc_type: *doc_type,
                fhir_version,
                extraction,
                fhir_bundle,
                verification,
                score_bp: *score_bp,
                provenance,
            }
            .serialize(serializer),
            Self::Abstain {
                schema_version,
                doc_type,
                reason_code,
                score_bp,
                provenance,
            } => AbstainWireRef {
                status: "abstain",
                schema_version: *schema_version,
                doc_type: *doc_type,
                reason_code: *reason_code,
                score_bp: *score_bp,
                provenance,
            }
            .serialize(serializer),
            Self::Refuse {
                schema_version,
                doc_type,
                reason_code,
                provenance,
            } => RefuseWireRef {
                status: "refuse",
                schema_version: *schema_version,
                doc_type: *doc_type,
                reason_code: *reason_code,
                provenance,
            }
            .serialize(serializer),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtractWireOwned {
    #[allow(dead_code)]
    status: String,
    schema_version: u32,
    doc_type: FhirDocType,
    fhir_version: String,
    extraction: Box<FhirExtractionV1>,
    fhir_bundle: Box<FhirBundle>,
    verification: FhirVerification,
    #[serde(default)]
    score_bp: Option<u16>,
    provenance: FhirProvenance,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AbstainWireOwned {
    #[allow(dead_code)]
    status: String,
    schema_version: u32,
    doc_type: FhirDocType,
    reason_code: FhirAbstainReasonCode,
    #[serde(default)]
    score_bp: Option<u16>,
    provenance: FhirProvenance,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RefuseWireOwned {
    #[allow(dead_code)]
    status: String,
    schema_version: u32,
    doc_type: FhirDocType,
    reason_code: FhirRefuseReasonCode,
    provenance: FhirProvenance,
}

impl<'de> Deserialize<'de> for KeelFhirResponseV1 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct PeekStatus {
            status: String,
        }
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        let peek: PeekStatus = serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
        match peek.status.as_str() {
            "extract" => {
                let w: ExtractWireOwned =
                    serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
                Ok(Self::Extract {
                    schema_version: w.schema_version,
                    doc_type: w.doc_type,
                    fhir_version: w.fhir_version,
                    extraction: w.extraction,
                    fhir_bundle: w.fhir_bundle,
                    verification: w.verification,
                    score_bp: w.score_bp,
                    provenance: w.provenance,
                })
            }
            "abstain" => {
                let w: AbstainWireOwned =
                    serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
                Ok(Self::Abstain {
                    schema_version: w.schema_version,
                    doc_type: w.doc_type,
                    reason_code: w.reason_code,
                    score_bp: w.score_bp,
                    provenance: w.provenance,
                })
            }
            "refuse" => {
                let w: RefuseWireOwned =
                    serde_json::from_str(raw.get()).map_err(de::Error::custom)?;
                Ok(Self::Refuse {
                    schema_version: w.schema_version,
                    doc_type: w.doc_type,
                    reason_code: w.reason_code,
                    provenance: w.provenance,
                })
            }
            _ => Err(de::Error::custom("unsupported KeelFhirResponseV1 status")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn fhir_decimal_preserves_exact_lexeme_without_floats() -> TestResult {
        let d1 = FhirDecimal::parse_str("12.0")?;
        assert_eq!(d1.scaled(), 120_000);
        assert_eq!(d1.lexeme(), "12.0");
        let json1 = serde_json::to_string(&d1)?;
        assert_eq!(json1, "12.0");
        let rt1: FhirDecimal = serde_json::from_str(&json1)?;
        assert_eq!(rt1, d1);

        let d2 = FhirDecimal::parse_str("13.4000")?;
        assert_eq!(d2.scaled(), 134_000);
        assert_eq!(serde_json::to_string(&d2)?, "13.4000");

        let d3 = FhirDecimal::parse_str("0")?;
        assert_eq!(d3.scaled(), 0);
        assert_eq!(serde_json::to_string(&d3)?, "0");

        for bad in [
            "", "-1.0", "+1.0", "01", "00.5", ".5", "1.", "1.12345", "10000000", "1e2", "NaN",
            "\"12.0\"",
        ] {
            assert!(
                FhirDecimal::parse_str(bad).is_err(),
                "expected error for {bad}"
            );
        }
        Ok(())
    }

    fn sample_observation() -> Result<FhirObservation, FhirDecimalError> {
        Ok(FhirObservation {
            resource_type: "Observation".to_owned(),
            id: "11111111-1111-5111-8111-111111111111".to_owned(),
            status: "final".to_owned(),
            category: vec![FhirCodeableConcept {
                coding: vec![FhirCoding {
                    system: "http://terminology.hl7.org/CodeSystem/observation-category".to_owned(),
                    code: "laboratory".to_owned(),
                    display: None,
                }],
            }],
            code: FhirCodeableConcept {
                coding: vec![FhirCoding {
                    system: "http://loinc.org".to_owned(),
                    code: "718-7".to_owned(),
                    display: Some("Hemoglobin [Mass/volume] in Blood".to_owned()),
                }],
            },
            subject: FhirReference {
                reference: "Patient/PT-100001".to_owned(),
            },
            effective_date_time: "2026-01-15T08:30:00Z".to_owned(),
            value_quantity: FhirQuantity {
                value: FhirDecimal::parse_str("12.0")?,
                unit: "g/dL".to_owned(),
                system: "http://unitsofmeasure.org".to_owned(),
                code: "g/dL".to_owned(),
            },
            interpretation: vec![FhirCodeableConcept {
                coding: vec![FhirCoding {
                    system: "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation"
                        .to_owned(),
                    code: "N".to_owned(),
                    display: None,
                }],
            }],
            reference_range: vec![FhirReferenceRange {
                low: FhirQuantity {
                    value: FhirDecimal::parse_str("11.50")?,
                    unit: "g/dL".to_owned(),
                    system: "http://unitsofmeasure.org".to_owned(),
                    code: "g/dL".to_owned(),
                },
                high: FhirQuantity {
                    value: FhirDecimal::parse_str("15.5")?,
                    unit: "g/dL".to_owned(),
                    system: "http://unitsofmeasure.org".to_owned(),
                    code: "g/dL".to_owned(),
                },
            }],
        })
    }

    #[test]
    fn fhir_response_extract_roundtrips_with_exact_json_numbers() -> TestResult {
        let obs = sample_observation()?;
        let resp = KeelFhirResponseV1::Extract {
            schema_version: 1,
            doc_type: FhirDocType::LabResultPanel,
            fhir_version: "4.0.1".to_owned(),
            extraction: Box::new(FhirExtractionV1::LabResultPanel(LabResultPanelExtraction {
                patient_ref: GroundedText {
                    value: "Patient/PT-100001".to_owned(),
                    span: ByteSpan { start: 0, end: 17 },
                },
                panel_id: GroundedText {
                    value: "PNL-100001".to_owned(),
                    span: ByteSpan { start: 18, end: 28 },
                },
                collected_at: GroundedUtcTimestamp {
                    value: "2026-01-15T08:30:00Z".to_owned(),
                    span: ByteSpan { start: 29, end: 49 },
                },
                observation_status: GroundedText {
                    value: "final".to_owned(),
                    span: ByteSpan { start: 50, end: 55 },
                },
                results: vec![LabResultRow {
                    loinc_code: GroundedText {
                        value: "718-7".to_owned(),
                        span: ByteSpan { start: 56, end: 61 },
                    },
                    value: GroundedDecimal {
                        value: "12.0".to_owned(),
                        span: ByteSpan { start: 62, end: 66 },
                    },
                    unit: GroundedText {
                        value: "g/dL".to_owned(),
                        span: ByteSpan { start: 67, end: 71 },
                    },
                    ref_low: GroundedDecimal {
                        value: "11.50".to_owned(),
                        span: ByteSpan { start: 72, end: 77 },
                    },
                    ref_high: GroundedDecimal {
                        value: "15.5".to_owned(),
                        span: ByteSpan { start: 78, end: 82 },
                    },
                    flag: GroundedText {
                        value: "N".to_owned(),
                        span: ByteSpan { start: 83, end: 84 },
                    },
                }],
            })),
            fhir_bundle: Box::new(FhirBundle {
                resource_type: "Bundle".to_owned(),
                id: "22222222-2222-5222-8222-222222222222".to_owned(),
                bundle_type: "collection".to_owned(),
                entry: vec![FhirBundleEntry {
                    full_url: "urn:uuid:11111111-1111-5111-8111-111111111111".to_owned(),
                    resource: FhirResource::Observation(obs),
                }],
            }),
            verification: FhirVerification {
                schema_valid: true,
                identifier_scan_passed: true,
                terminology_verified: true,
                units_verified: true,
                bounds_verified: true,
                source_interval_consistent: true,
                enums_grounded: true,
                spans_grounded: true,
                rows_bound: true,
                dates_ordered: true,
                fhir_bundle_valid: true,
                field_count: 10,
                item_count: 1,
            },
            score_bp: Some(9800),
            provenance: FhirProvenance {
                pack_id: "healthcare-fhir-v1".to_owned(),
                quantization: "Q8_0".to_owned(),
                release_sha256: "a".repeat(64),
                acceptance_sha256: "b".repeat(64),
                fit_sha256: "c".repeat(64),
                terminology_sha256: "d".repeat(64),
            },
        };
        let encoded = serde_json::to_string(&resp)?;
        assert!(encoded.contains(r#""value":12.0,"unit":"g/dL""#));
        assert!(encoded.contains(r#""low":{"value":11.50,"unit":"g/dL""#));
        assert!(encoded.contains(r#""value":"12.0","span""#));
        let decoded: KeelFhirResponseV1 = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, resp);
        Ok(())
    }
}
