//! Deterministic `{value, anchor, quote}` -> `ByteSpan` resolver for model output (Spec 02 §1.3).
//!
//! - `anchor` is `1..=512` bytes and occurs exact count == 1 in `document_text`
//!   (overlapping occurrences count).
//! - `quote` is `1..=256` bytes and occurs exact count == 1 inside `anchor`.
//! - Total grounded fields per request are capped at [`MAX_FIELDS_PER_REQUEST`].
//!
//! The resolved `value` is copied verbatim. Canonical-value, catalog, and
//! span-equality checks happen afterwards in `validate`.

use keel_core::finance::{GroundedDate, GroundedText};
use keel_core::json_guard::{check_no_duplicate_keys, JsonGuardError};
use keel_core::oscal::{
    AssessmentFindingExtraction, AssessmentObservation, GroundedUtcTimestamp,
    OscalAbstainReasonCode, OscalDocType, OscalExtraction, OscalRefuseReasonCode,
    PoamItemExtraction, PoamMilestone, SspControlImplementationExtraction, SspEvidenceRef,
    SspStatement,
};
use keel_core::span::{ByteSpan, MAX_ANCHOR_BYTES, MAX_SPAN_BYTES};
use serde::{Deserialize, Serialize};

use crate::json_shape::is_object_only_shape;

type Code = OscalRefuseReasonCode;

/// Per-request cap on total grounded fields resolved from model output.
///
/// The largest well-formed payload is `assessment_finding` with 12
/// observations: `7 + 12 * 4 = 55` fields.
pub const MAX_FIELDS_PER_REQUEST: usize = 64;

/// One raw grounded field emitted by the model under `keel-oscal-json-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelGroundedField {
    pub value: String,
    pub anchor: String,
    pub quote: String,
}

/// Raw model SSP statement row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSspStatement {
    pub statement_id: ModelGroundedField,
    pub description: ModelGroundedField,
}

/// Raw model SSP evidence row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSspEvidenceRef {
    pub title: ModelGroundedField,
    pub artifact_ref: ModelGroundedField,
}

/// Raw model `ssp_control_implementation` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSspControlImplementation {
    pub system_name: ModelGroundedField,
    pub control_id: ModelGroundedField,
    pub implementation_status: ModelGroundedField,
    pub control_origination: ModelGroundedField,
    pub responsible_role: ModelGroundedField,
    pub last_reviewed_date: ModelGroundedField,
    pub statements: Vec<ModelSspStatement>,
    pub evidence_refs: Vec<ModelSspEvidenceRef>,
}

/// Raw model POA&M milestone row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPoamMilestone {
    pub description: ModelGroundedField,
    pub target_date: ModelGroundedField,
}

/// Raw model `poam_item` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPoamItem {
    pub system_name: ModelGroundedField,
    pub poam_id: ModelGroundedField,
    pub control_id: ModelGroundedField,
    pub weakness_title: ModelGroundedField,
    pub risk_level: ModelGroundedField,
    pub poam_status: ModelGroundedField,
    pub detected_date: ModelGroundedField,
    pub scheduled_completion_date: ModelGroundedField,
    pub remediation_owner: ModelGroundedField,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_completion_date: Option<ModelGroundedField>,
    pub milestones: Vec<ModelPoamMilestone>,
}

/// Raw model assessment observation row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelAssessmentObservation {
    pub observation_id: ModelGroundedField,
    pub collected_at: ModelGroundedField,
    pub description: ModelGroundedField,
    pub evidence_ref: ModelGroundedField,
}

/// Raw model `assessment_finding` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelAssessmentFinding {
    pub system_name: ModelGroundedField,
    pub finding_id: ModelGroundedField,
    pub control_id: ModelGroundedField,
    pub objective_id: ModelGroundedField,
    pub finding_status: ModelGroundedField,
    pub assessment_method: ModelGroundedField,
    pub assessor_role: ModelGroundedField,
    pub observations: Vec<ModelAssessmentObservation>,
}

/// Raw model extraction payload, internally tagged by `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)] // Short-lived per-request value; mirrors the wire shape.
#[serde(tag = "doc_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelOscalExtraction {
    SspControlImplementation(ModelSspControlImplementation),
    PoamItem(ModelPoamItem),
    AssessmentFinding(ModelAssessmentFinding),
}

impl ModelOscalExtraction {
    #[must_use]
    pub const fn doc_type(&self) -> OscalDocType {
        match self {
            Self::SspControlImplementation(_) => OscalDocType::SspControlImplementation,
            Self::PoamItem(_) => OscalDocType::PoamItem,
            Self::AssessmentFinding(_) => OscalDocType::AssessmentFinding,
        }
    }
}

/// Raw top-level JSON object emitted by the model under `keel-oscal-json-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelOscalOutput {
    Extract {
        extraction: Box<ModelOscalExtraction>,
    },
    Abstain {
        reason_code: OscalAbstainReasonCode,
    },
}

/// Strictly parses raw model output bytes (duplicate keys and trailing bytes rejected).
///
/// # Errors
///
/// Returns `duplicate_json_key`, `parse_error` (syntax or trailing bytes), or
/// `schema_violation` (unknown, missing, or mistyped field, or a positional
/// array in place of an object). The pipeline maps every error to
/// `abstain(model_output_malformed)`.
pub fn parse_model_output(bytes: &[u8]) -> Result<ModelOscalOutput, Code> {
    check_no_duplicate_keys(bytes).map_err(|e| match e {
        JsonGuardError::DuplicateKey => Code::DuplicateJsonKey,
        JsonGuardError::MalformedJson => Code::ParseError,
    })?;
    let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|_| Code::ParseError)?;
    if !is_object_only_shape(&value) {
        return Err(Code::SchemaViolation);
    }
    serde_json::from_value(value).map_err(|_| Code::SchemaViolation)
}

/// Exact grounded-field count of a raw model extraction (checked arithmetic).
fn field_count(raw: &ModelOscalExtraction) -> Option<usize> {
    let rows =
        |len: usize, per_row: usize, fixed: usize| len.checked_mul(per_row)?.checked_add(fixed);
    match raw {
        ModelOscalExtraction::SspControlImplementation(m) => {
            rows(m.statements.len(), 2, 6)?.checked_add(m.evidence_refs.len().checked_mul(2)?)
        }
        ModelOscalExtraction::PoamItem(m) => rows(
            m.milestones.len(),
            2,
            if m.actual_completion_date.is_some() {
                10
            } else {
                9
            },
        ),
        ModelOscalExtraction::AssessmentFinding(m) => rows(m.observations.len(), 4, 7),
    }
}

/// Finds the unique byte offset of `needle` in `haystack`, rejecting both
/// 0 occurrences (`span_mismatch`) and >= 2 occurrences including overlaps
/// (`span_ambiguous`).
fn find_unique_occurrence(haystack: &str, needle: &str) -> Result<usize, Code> {
    let Some(first) = haystack.find(needle) else {
        return Err(Code::SpanMismatch);
    };
    let next_start = haystack
        .get(first..)
        .and_then(|tail| {
            tail.chars()
                .next()
                .map(|ch| first.saturating_add(ch.len_utf8()))
        })
        .unwrap_or(haystack.len());
    if haystack
        .get(next_start..)
        .is_some_and(|rest| rest.contains(needle))
    {
        return Err(Code::SpanAmbiguous);
    }
    Ok(first)
}

/// Resolves one `{anchor, quote}` pair into a unique [`ByteSpan`] inside `doc`.
///
/// # Errors
///
/// Returns `span_mismatch`, `span_ambiguous`, `span_out_of_bounds`, or
/// `resource_limit_exceeded`.
pub fn resolve_unique_span(doc: &str, anchor: &str, quote: &str) -> Result<ByteSpan, Code> {
    if anchor.is_empty() || quote.is_empty() {
        return Err(Code::SpanMismatch);
    }
    if anchor.len() > MAX_ANCHOR_BYTES || quote.len() > MAX_SPAN_BYTES {
        return Err(Code::ResourceLimitExceeded);
    }
    let anchor_pos = find_unique_occurrence(doc, anchor)?;
    let quote_rel = find_unique_occurrence(anchor, quote)?;
    let start = anchor_pos
        .checked_add(quote_rel)
        .ok_or(Code::SpanOutOfBounds)?;
    let end = start
        .checked_add(quote.len())
        .ok_or(Code::SpanOutOfBounds)?;
    Ok(ByteSpan {
        start: u32::try_from(start).map_err(|_| Code::SpanOutOfBounds)?,
        end: u32::try_from(end).map_err(|_| Code::SpanOutOfBounds)?,
    })
}

struct Resolver<'d> {
    doc: &'d str,
    count: usize,
}

impl Resolver<'_> {
    fn span(&mut self, f: &ModelGroundedField) -> Result<ByteSpan, Code> {
        self.count = self
            .count
            .checked_add(1)
            .ok_or(Code::ResourceLimitExceeded)?;
        if self.count > MAX_FIELDS_PER_REQUEST {
            return Err(Code::ResourceLimitExceeded);
        }
        resolve_unique_span(self.doc, &f.anchor, &f.quote)
    }

    fn text(&mut self, f: &ModelGroundedField) -> Result<GroundedText, Code> {
        Ok(GroundedText {
            value: f.value.clone(),
            span: self.span(f)?,
        })
    }

    fn date(&mut self, f: &ModelGroundedField) -> Result<GroundedDate, Code> {
        Ok(GroundedDate {
            value: f.value.clone(),
            span: self.span(f)?,
        })
    }

    fn timestamp(&mut self, f: &ModelGroundedField) -> Result<GroundedUtcTimestamp, Code> {
        Ok(GroundedUtcTimestamp {
            value: f.value.clone(),
            span: self.span(f)?,
        })
    }

    fn ssp(
        &mut self,
        m: &ModelSspControlImplementation,
    ) -> Result<SspControlImplementationExtraction, Code> {
        let system_name = self.text(&m.system_name)?;
        let control_id = self.text(&m.control_id)?;
        let implementation_status = self.text(&m.implementation_status)?;
        let control_origination = self.text(&m.control_origination)?;
        let responsible_role = self.text(&m.responsible_role)?;
        let last_reviewed_date = self.date(&m.last_reviewed_date)?;
        let mut statements = Vec::with_capacity(m.statements.len());
        for s in &m.statements {
            statements.push(SspStatement {
                statement_id: self.text(&s.statement_id)?,
                description: self.text(&s.description)?,
            });
        }
        let mut evidence_refs = Vec::with_capacity(m.evidence_refs.len());
        for e in &m.evidence_refs {
            evidence_refs.push(SspEvidenceRef {
                title: self.text(&e.title)?,
                artifact_ref: self.text(&e.artifact_ref)?,
            });
        }
        Ok(SspControlImplementationExtraction {
            system_name,
            control_id,
            implementation_status,
            control_origination,
            responsible_role,
            last_reviewed_date,
            statements,
            evidence_refs,
        })
    }

    fn poam(&mut self, m: &ModelPoamItem) -> Result<PoamItemExtraction, Code> {
        let system_name = self.text(&m.system_name)?;
        let poam_id = self.text(&m.poam_id)?;
        let control_id = self.text(&m.control_id)?;
        let weakness_title = self.text(&m.weakness_title)?;
        let risk_level = self.text(&m.risk_level)?;
        let poam_status = self.text(&m.poam_status)?;
        let detected_date = self.date(&m.detected_date)?;
        let scheduled_completion_date = self.date(&m.scheduled_completion_date)?;
        let remediation_owner = self.text(&m.remediation_owner)?;
        let actual_completion_date = match &m.actual_completion_date {
            Some(f) => Some(self.date(f)?),
            None => None,
        };
        let mut milestones = Vec::with_capacity(m.milestones.len());
        for ms in &m.milestones {
            milestones.push(PoamMilestone {
                description: self.text(&ms.description)?,
                target_date: self.date(&ms.target_date)?,
            });
        }
        Ok(PoamItemExtraction {
            system_name,
            poam_id,
            control_id,
            weakness_title,
            risk_level,
            poam_status,
            detected_date,
            scheduled_completion_date,
            remediation_owner,
            actual_completion_date,
            milestones,
        })
    }

    fn assessment(
        &mut self,
        m: &ModelAssessmentFinding,
    ) -> Result<AssessmentFindingExtraction, Code> {
        let system_name = self.text(&m.system_name)?;
        let finding_id = self.text(&m.finding_id)?;
        let control_id = self.text(&m.control_id)?;
        let objective_id = self.text(&m.objective_id)?;
        let finding_status = self.text(&m.finding_status)?;
        let assessment_method = self.text(&m.assessment_method)?;
        let assessor_role = self.text(&m.assessor_role)?;
        let mut observations = Vec::with_capacity(m.observations.len());
        for o in &m.observations {
            observations.push(AssessmentObservation {
                observation_id: self.text(&o.observation_id)?,
                collected_at: self.timestamp(&o.collected_at)?,
                description: self.text(&o.description)?,
                evidence_ref: self.text(&o.evidence_ref)?,
            });
        }
        Ok(AssessmentFindingExtraction {
            system_name,
            finding_id,
            control_id,
            objective_id,
            finding_status,
            assessment_method,
            assessor_role,
            observations,
        })
    }
}

/// Resolves a raw [`ModelOscalExtraction`] into an [`OscalExtraction`] with exact
/// UTF-8 [`ByteSpan`]s, in source/struct field order.
///
/// # Errors
///
/// Returns `resource_limit_exceeded` before any allocation when the payload
/// holds more than [`MAX_FIELDS_PER_REQUEST`] grounded fields, else the
/// [`OscalRefuseReasonCode`] for the first missing, ambiguous, or oversized
/// anchor/quote pair.
pub fn resolve_model_extraction(
    doc: &str,
    raw: &ModelOscalExtraction,
) -> Result<OscalExtraction, Code> {
    if field_count(raw).is_none_or(|n| n > MAX_FIELDS_PER_REQUEST) {
        return Err(Code::ResourceLimitExceeded);
    }
    let mut r = Resolver { doc, count: 0 };
    Ok(match raw {
        ModelOscalExtraction::SspControlImplementation(m) => {
            OscalExtraction::SspControlImplementation(r.ssp(m)?)
        }
        ModelOscalExtraction::PoamItem(m) => OscalExtraction::PoamItem(r.poam(m)?),
        ModelOscalExtraction::AssessmentFinding(m) => {
            OscalExtraction::AssessmentFinding(r.assessment(m)?)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_anchor_and_quote_resolve_exactly() {
        let doc = "System: Alpha\nOwner: Alpha Team\n";
        assert_eq!(
            resolve_unique_span(doc, "System: Alpha", "Alpha"),
            Ok(ByteSpan { start: 8, end: 13 })
        );
        assert_eq!(
            resolve_unique_span(doc, "Alpha", "Alpha"),
            Err(Code::SpanAmbiguous)
        );
        assert_eq!(
            resolve_unique_span(doc, "Beta", "Beta"),
            Err(Code::SpanMismatch)
        );
        assert_eq!(resolve_unique_span(doc, "", "x"), Err(Code::SpanMismatch));
        assert_eq!(
            resolve_unique_span("aaa", "aa", "a"),
            Err(Code::SpanAmbiguous)
        );
        let big = "x".repeat(513);
        assert_eq!(
            resolve_unique_span(&big, &big, "x"),
            Err(Code::ResourceLimitExceeded)
        );
        let q = "y".repeat(257);
        assert_eq!(
            resolve_unique_span(&q, &q, &q),
            Err(Code::ResourceLimitExceeded)
        );
    }

    #[test]
    fn model_output_rejects_unknown_fields_and_duplicate_keys() {
        let abstain = br#"{"status":"abstain","reason_code":"unsupported_layout"}"#;
        assert_eq!(
            parse_model_output(abstain),
            Ok(ModelOscalOutput::Abstain {
                reason_code: OscalAbstainReasonCode::UnsupportedLayout
            })
        );
        let extra = br#"{"status":"abstain","reason_code":"unsupported_layout","x":1}"#;
        assert_eq!(parse_model_output(extra), Err(Code::SchemaViolation));
        let dup = br#"{"status":"abstain","reason_code":"unsupported_layout","status":"abstain"}"#;
        assert_eq!(parse_model_output(dup), Err(Code::DuplicateJsonKey));
        let f = r#"{"value":"v","anchor":"a","quote":"a"}"#;
        let extra_inner = format!(
            r#"{{"status":"extract","extraction":{{"doc_type":"poam_item","system_name":{f},"poam_id":{f},"control_id":{f},"weakness_title":{f},"risk_level":{f},"poam_status":{f},"detected_date":{f},"scheduled_completion_date":{f},"remediation_owner":{f},"milestones":[],"bogus":{f}}}}}"#
        );
        assert_eq!(
            parse_model_output(extra_inner.as_bytes()),
            Err(Code::SchemaViolation)
        );
        let ok_inner = extra_inner.replace(&format!(r#","bogus":{f}"#), "");
        assert!(parse_model_output(ok_inner.as_bytes()).is_ok());
        assert_eq!(parse_model_output(b"{} trailing"), Err(Code::ParseError));
        let extra_field = ok_inner.replace(r#""quote":"a"}"#, r#""quote":"a","x":1}"#);
        assert_eq!(
            parse_model_output(extra_field.as_bytes()),
            Err(Code::SchemaViolation)
        );
    }

    fn poam_output(field: &str, milestones: &str) -> String {
        format!(
            r#"{{"status":"extract","extraction":{{"doc_type":"poam_item","system_name":{field},"poam_id":{field},"control_id":{field},"weakness_title":{field},"risk_level":{field},"poam_status":{field},"detected_date":{field},"scheduled_completion_date":{field},"remediation_owner":{field},"milestones":{milestones}}}}}"#
        )
    }

    #[test]
    fn model_output_rejects_positional_arrays() {
        let f = r#"{"value":"v","anchor":"a","quote":"a"}"#;
        let ms = format!(r#"[{{"description":{f},"target_date":{f}}}]"#);
        assert!(parse_model_output(poam_output(f, &ms).as_bytes()).is_ok());

        let positional_field = r#"["v","a","a"]"#;
        assert_eq!(
            parse_model_output(poam_output(positional_field, &ms).as_bytes()),
            Err(Code::SchemaViolation)
        );
        let positional_row = format!("[[{f},{f}]]");
        assert_eq!(
            parse_model_output(poam_output(f, &positional_row).as_bytes()),
            Err(Code::SchemaViolation)
        );
        let positional_extraction = format!(
            r#"{{"status":"extract","extraction":["poam_item",{f},{f},{f},{f},{f},{f},{f},{f},{f},[]]}}"#
        );
        assert_eq!(
            parse_model_output(positional_extraction.as_bytes()),
            Err(Code::SchemaViolation)
        );
        assert_eq!(
            parse_model_output(br#"["abstain","unsupported_layout"]"#),
            Err(Code::SchemaViolation)
        );
    }

    #[test]
    fn field_budget_checked_before_resolution() {
        let f = r#"{"value":"v","anchor":"a","quote":"a"}"#;
        let row = format!(r#"{{"description":{f},"target_date":{f}}}"#);
        // 9 scalars + 2 * 27 = 63 fields: within budget, fails on span resolution.
        let within = format!("[{}]", vec![row.as_str(); 27].join(","));
        // 9 scalars + 2 * 28 = 65 fields: refused before any span is resolved.
        let over = format!("[{}]", vec![row.as_str(); 28].join(","));
        for (milestones, want) in [
            (within, Code::SpanMismatch),
            (over, Code::ResourceLimitExceeded),
        ] {
            let Ok(ModelOscalOutput::Extract { extraction }) =
                parse_model_output(poam_output(f, &milestones).as_bytes())
            else {
                unreachable!("well-formed model output must parse");
            };
            assert_eq!(resolve_model_extraction("zzz", &extraction), Err(want));
        }
    }
}
