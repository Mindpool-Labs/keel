//! Compact `{value, anchor, quote}` resolution and the shared Stage B binder (Spec 03 §1, §2.4).
//!
//! Model output (Stage B2) carries `{value, anchor, quote}` per grounded field:
//! - `anchor` is `1..=512` bytes and occurs exactly once in `document_text`
//!   (overlapping occurrences count);
//! - `quote` is `1..=256` bytes and occurs exactly once inside `anchor`.
//!
//! Zero occurrences yield `span_mismatch`; two or more yield `span_ambiguous`.
//! An empty or oversized `anchor`/`quote` cannot ground a cell and also yields
//! `span_mismatch`, which keeps the mismatch table closed.
//!
//! [`bind_submitted`] applies the exact §2.4 mismatch precedence to both the
//! direct `/validate` extraction (Stage B1) and the resolved model extraction
//! (Stage B2), over all fields at once:
//!
//! 1. any span with `start >= end` or `end > document_text.len()` -> `span_out_of_bounds`;
//! 2. any ambiguous anchor or quote (B2 only) -> `span_ambiguous`;
//! 3. any two resolved spans overlap -> `span_reuse`;
//! 4. row count differs, or a submitted row binds a cell of a different parsed
//!    row -> `row_binding_failed`;
//! 5. any unresolved field, span difference, or value difference -> `span_mismatch`.

use keel_core::fhir::{
    FhirDocType, FhirExtractionV1, FhirRefuseReasonCode, LabResultPanelExtraction,
    MedicationOrderExtraction, ProblemListExtraction,
};
use keel_core::span::{ByteSpan, MAX_ANCHOR_BYTES, MAX_SPAN_BYTES};
use std::fmt;

use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize};

type Code = FhirRefuseReasonCode;

// ---------------------------------------------------------------------------
// Model output wire types (`keel-fhir-json-v1`)
// ---------------------------------------------------------------------------

/// One raw grounded field emitted by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelGroundedField {
    pub value: String,
    pub anchor: String,
    pub quote: String,
}

/// Raw model `Results` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLabResultRow {
    pub loinc_code: ModelGroundedField,
    pub value: ModelGroundedField,
    pub unit: ModelGroundedField,
    pub ref_low: ModelGroundedField,
    pub ref_high: ModelGroundedField,
    pub flag: ModelGroundedField,
}

/// Raw model `lab_result_panel` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLabResultPanel {
    pub patient_ref: ModelGroundedField,
    pub panel_id: ModelGroundedField,
    pub collected_at: ModelGroundedField,
    pub observation_status: ModelGroundedField,
    pub results: Vec<ModelLabResultRow>,
}

/// Raw model `Medications` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelMedicationRow {
    pub rxnorm_code: ModelGroundedField,
    pub dose: ModelGroundedField,
    pub unit: ModelGroundedField,
    pub route: ModelGroundedField,
    pub frequency: ModelGroundedField,
    pub period: ModelGroundedField,
}

/// Raw model `medication_order` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelMedicationOrder {
    pub patient_ref: ModelGroundedField,
    pub order_id: ModelGroundedField,
    pub authored_on: ModelGroundedField,
    pub order_status: ModelGroundedField,
    pub order_intent: ModelGroundedField,
    pub medications: Vec<ModelMedicationRow>,
}

/// Raw model `Conditions` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConditionRow {
    pub icd10_code: ModelGroundedField,
    pub clinical_status: ModelGroundedField,
    pub verification_status: ModelGroundedField,
    pub onset_date: ModelGroundedField,
}

/// Raw model `problem_list` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelProblemList {
    pub patient_ref: ModelGroundedField,
    pub list_id: ModelGroundedField,
    pub recorded_date: ModelGroundedField,
    pub conditions: Vec<ModelConditionRow>,
}

/// Raw model extraction payload, internally tagged by `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "doc_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelFhirExtraction {
    LabResultPanel(ModelLabResultPanel),
    MedicationOrder(ModelMedicationOrder),
    ProblemList(ModelProblemList),
}

impl ModelFhirExtraction {
    #[must_use]
    pub const fn doc_type(&self) -> FhirDocType {
        match self {
            Self::LabResultPanel(_) => FhirDocType::LabResultPanel,
            Self::MedicationOrder(_) => FhirDocType::MedicationOrder,
            Self::ProblemList(_) => FhirDocType::ProblemList,
        }
    }
}

/// The only abstain reason a model may emit.
///
/// Decoding accepts only the JSON string `"model_abstained"`. The derived
/// unit-enum decoder would also accept `{"model_abstained":null}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAbstainReason {
    ModelAbstained,
}

impl<'de> Deserialize<'de> for ModelAbstainReason {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ReasonVisitor;

        impl Visitor<'_> for ReasonVisitor {
            type Value = ModelAbstainReason;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the string \"model_abstained\"")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v == "model_abstained" {
                    Ok(ModelAbstainReason::ModelAbstained)
                } else {
                    Err(E::invalid_value(
                        de::Unexpected::Other("reason_code"),
                        &self,
                    ))
                }
            }
        }

        deserializer.deserialize_str(ReasonVisitor)
    }
}

/// Raw top-level JSON object emitted by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelFhirOutput {
    Extract {
        extraction: Box<ModelFhirExtraction>,
    },
    Abstain {
        reason_code: ModelAbstainReason,
    },
}

// ---------------------------------------------------------------------------
// Unique anchor/quote resolution
// ---------------------------------------------------------------------------

/// Finds the unique byte offset of `needle` in `haystack`, counting overlapping
/// occurrences: `0` -> `span_mismatch`, `>= 2` -> `span_ambiguous`.
fn find_unique_occurrence(haystack: &str, needle: &str) -> Result<usize, Code> {
    let first = haystack.find(needle).ok_or(Code::SpanMismatch)?;
    let next_start = haystack
        .get(first..)
        .and_then(|tail| tail.chars().next())
        .map_or(haystack.len(), |ch| first.saturating_add(ch.len_utf8()));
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
/// Returns `span_mismatch` (empty, oversized, or absent) or `span_ambiguous`.
pub fn resolve_unique_span(doc: &str, anchor: &str, quote: &str) -> Result<ByteSpan, Code> {
    if anchor.is_empty()
        || quote.is_empty()
        || anchor.len() > MAX_ANCHOR_BYTES
        || quote.len() > MAX_SPAN_BYTES
    {
        return Err(Code::SpanMismatch);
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

// ---------------------------------------------------------------------------
// Flattened submissions and the shared binder
// ---------------------------------------------------------------------------

/// Resolution state of one submitted field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmittedSpan {
    /// A concrete span (direct `/validate`, or a uniquely resolved model field).
    Span(ByteSpan),
    /// Model anchor or quote occurred more than once.
    Ambiguous,
    /// Model anchor or quote did not ground (absent, empty, or oversized).
    Unresolved,
}

/// One submitted field in canonical flattening order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmittedField<'a> {
    pub value: &'a str,
    pub span: SubmittedSpan,
}

/// A submission flattened into scalars (struct order) and rows (column order).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubmittedRecord<'a> {
    pub scalars: Vec<SubmittedField<'a>>,
    pub rows: Vec<Vec<SubmittedField<'a>>>,
}

fn known(value: &str, span: ByteSpan) -> SubmittedField<'_> {
    SubmittedField {
        value,
        span: SubmittedSpan::Span(span),
    }
}

/// Flattens a typed extraction (direct `/validate` or the canonical parse).
#[must_use]
pub fn flatten_extraction(x: &FhirExtractionV1) -> SubmittedRecord<'_> {
    match x {
        FhirExtractionV1::LabResultPanel(l) => flatten_lab(l),
        FhirExtractionV1::MedicationOrder(m) => flatten_medication(m),
        FhirExtractionV1::ProblemList(p) => flatten_problem(p),
    }
}

fn flatten_lab(l: &LabResultPanelExtraction) -> SubmittedRecord<'_> {
    SubmittedRecord {
        scalars: vec![
            known(&l.patient_ref.value, l.patient_ref.span),
            known(&l.panel_id.value, l.panel_id.span),
            known(&l.collected_at.value, l.collected_at.span),
            known(&l.observation_status.value, l.observation_status.span),
        ],
        rows: l
            .results
            .iter()
            .map(|r| {
                vec![
                    known(&r.loinc_code.value, r.loinc_code.span),
                    known(&r.value.value, r.value.span),
                    known(&r.unit.value, r.unit.span),
                    known(&r.ref_low.value, r.ref_low.span),
                    known(&r.ref_high.value, r.ref_high.span),
                    known(&r.flag.value, r.flag.span),
                ]
            })
            .collect(),
    }
}

fn flatten_medication(m: &MedicationOrderExtraction) -> SubmittedRecord<'_> {
    SubmittedRecord {
        scalars: vec![
            known(&m.patient_ref.value, m.patient_ref.span),
            known(&m.order_id.value, m.order_id.span),
            known(&m.authored_on.value, m.authored_on.span),
            known(&m.order_status.value, m.order_status.span),
            known(&m.order_intent.value, m.order_intent.span),
        ],
        rows: m
            .medications
            .iter()
            .map(|r| {
                vec![
                    known(&r.rxnorm_code.value, r.rxnorm_code.span),
                    known(&r.dose.value, r.dose.span),
                    known(&r.unit.value, r.unit.span),
                    known(&r.route.value, r.route.span),
                    known(&r.frequency.value, r.frequency.span),
                    known(&r.period.value, r.period.span),
                ]
            })
            .collect(),
    }
}

fn flatten_problem(p: &ProblemListExtraction) -> SubmittedRecord<'_> {
    SubmittedRecord {
        scalars: vec![
            known(&p.patient_ref.value, p.patient_ref.span),
            known(&p.list_id.value, p.list_id.span),
            known(&p.recorded_date.value, p.recorded_date.span),
        ],
        rows: p
            .conditions
            .iter()
            .map(|r| {
                vec![
                    known(&r.icd10_code.value, r.icd10_code.span),
                    known(&r.clinical_status.value, r.clinical_status.span),
                    known(&r.verification_status.value, r.verification_status.span),
                    known(&r.onset_date.value, r.onset_date.span),
                ]
            })
            .collect(),
    }
}

fn resolve_field<'a>(doc: &str, f: &'a ModelGroundedField) -> SubmittedField<'a> {
    let span = match resolve_unique_span(doc, &f.anchor, &f.quote) {
        Ok(span) => SubmittedSpan::Span(span),
        Err(Code::SpanAmbiguous) => SubmittedSpan::Ambiguous,
        Err(_) => SubmittedSpan::Unresolved,
    };
    SubmittedField {
        value: &f.value,
        span,
    }
}

/// Resolves every model field against `doc` without failing early, so the
/// binder can apply the §2.4 precedence across all fields.
#[must_use]
pub fn resolve_model_extraction<'a>(
    doc: &str,
    raw: &'a ModelFhirExtraction,
) -> SubmittedRecord<'a> {
    let r = |f: &'a ModelGroundedField| resolve_field(doc, f);
    match raw {
        ModelFhirExtraction::LabResultPanel(l) => SubmittedRecord {
            scalars: vec![
                r(&l.patient_ref),
                r(&l.panel_id),
                r(&l.collected_at),
                r(&l.observation_status),
            ],
            rows: l
                .results
                .iter()
                .map(|x| {
                    vec![
                        r(&x.loinc_code),
                        r(&x.value),
                        r(&x.unit),
                        r(&x.ref_low),
                        r(&x.ref_high),
                        r(&x.flag),
                    ]
                })
                .collect(),
        },
        ModelFhirExtraction::MedicationOrder(m) => SubmittedRecord {
            scalars: vec![
                r(&m.patient_ref),
                r(&m.order_id),
                r(&m.authored_on),
                r(&m.order_status),
                r(&m.order_intent),
            ],
            rows: m
                .medications
                .iter()
                .map(|x| {
                    vec![
                        r(&x.rxnorm_code),
                        r(&x.dose),
                        r(&x.unit),
                        r(&x.route),
                        r(&x.frequency),
                        r(&x.period),
                    ]
                })
                .collect(),
        },
        ModelFhirExtraction::ProblemList(p) => SubmittedRecord {
            scalars: vec![r(&p.patient_ref), r(&p.list_id), r(&p.recorded_date)],
            rows: p
                .conditions
                .iter()
                .map(|x| {
                    vec![
                        r(&x.icd10_code),
                        r(&x.clinical_status),
                        r(&x.verification_status),
                        r(&x.onset_date),
                    ]
                })
                .collect(),
        },
    }
}

impl SubmittedRecord<'_> {
    fn fields(&self) -> impl Iterator<Item = &SubmittedField<'_>> {
        self.scalars.iter().chain(self.rows.iter().flatten())
    }
}

/// Applies the exact §2.4 Stage B mismatch precedence.
///
/// # Errors
///
/// Returns `span_out_of_bounds`, `span_ambiguous`, `span_reuse`,
/// `row_binding_failed`, or `span_mismatch`, in that precedence.
pub fn bind_submitted(
    doc: &str,
    parsed: &SubmittedRecord<'_>,
    submitted: &SubmittedRecord<'_>,
) -> Result<(), Code> {
    // 1. Bounds.
    let doc_len = doc.len();
    let mut spans: Vec<ByteSpan> = Vec::new();
    for field in submitted.fields() {
        if let SubmittedSpan::Span(span) = field.span {
            if span.start >= span.end || span.end as usize > doc_len {
                return Err(Code::SpanOutOfBounds);
            }
            spans.push(span);
        }
    }
    // 2. Ambiguity.
    if submitted
        .fields()
        .any(|f| f.span == SubmittedSpan::Ambiguous)
    {
        return Err(Code::SpanAmbiguous);
    }
    // 3. Global zero overlap.
    spans.sort_unstable();
    if spans.windows(2).any(|pair| match pair {
        [left, right] => left.overlaps(*right),
        _ => false,
    }) {
        return Err(Code::SpanReuse);
    }
    // 4. Row count and row order.
    if submitted.rows.len() != parsed.rows.len() || submitted.scalars.len() != parsed.scalars.len()
    {
        return Err(Code::RowBindingFailed);
    }
    for (i, row) in submitted.rows.iter().enumerate() {
        let misbound = row.iter().any(|f| match f.span {
            SubmittedSpan::Span(span) => parsed.rows.iter().enumerate().any(|(j, other)| {
                j != i && other.iter().any(|p| p.span == SubmittedSpan::Span(span))
            }),
            SubmittedSpan::Ambiguous | SubmittedSpan::Unresolved => false,
        });
        if misbound || row.len() != parsed.rows.get(i).map_or(0, Vec::len) {
            return Err(Code::RowBindingFailed);
        }
    }
    // 5. Exact span and canonical value equality.
    for (got, want) in submitted.fields().zip(parsed.fields()) {
        if got.span != want.span || got.value != want.value {
            return Err(Code::SpanMismatch);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_anchor_and_quote_resolve_exactly() {
        let doc = "Panel ID: PNL-123456\nStatus: final\n";
        assert_eq!(
            resolve_unique_span(doc, "PNL-123456", "PNL-123456"),
            Ok(ByteSpan { start: 10, end: 20 })
        );
        assert_eq!(
            resolve_unique_span(doc, "Status: final", "final"),
            Ok(ByteSpan { start: 29, end: 34 })
        );
        assert_eq!(resolve_unique_span(doc, "a", "a"), Err(Code::SpanAmbiguous));
        assert_eq!(
            resolve_unique_span(doc, "PNL-123456", "5"),
            Ok(ByteSpan { start: 18, end: 19 })
        );
        assert_eq!(
            resolve_unique_span(doc, "PNL-1234", "PNL-99"),
            Err(Code::SpanMismatch)
        );
        assert_eq!(
            resolve_unique_span(doc, "zz", "zz"),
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
            Err(Code::SpanMismatch)
        );
        let q = "y".repeat(257);
        assert_eq!(resolve_unique_span(&q, &q, &q), Err(Code::SpanMismatch));
        let q256 = "y".repeat(256);
        assert_eq!(
            resolve_unique_span(&q256, &q256, &q256),
            Ok(ByteSpan { start: 0, end: 256 })
        );
    }

    #[test]
    fn abstain_reason_accepts_only_the_string_form() {
        let ok: Result<ModelAbstainReason, _> = serde_json::from_str(r#""model_abstained""#);
        assert_eq!(ok.ok(), Some(ModelAbstainReason::ModelAbstained));
        for bad in [
            r#"{"model_abstained":null}"#,
            r#""low_confidence""#,
            "0",
            "null",
            r#"["model_abstained"]"#,
        ] {
            let got: Result<ModelAbstainReason, _> = serde_json::from_str(bad);
            assert!(got.is_err(), "{bad}");
            let value: Result<serde_json::Value, _> = serde_json::from_str(bad);
            let from_value = value.map(serde_json::from_value::<ModelAbstainReason>);
            assert!(matches!(from_value, Ok(Err(_))), "{bad}");
        }
    }

    fn field(value: &str, start: u32, end: u32) -> SubmittedField<'_> {
        known(value, ByteSpan { start, end })
    }

    #[test]
    fn binder_precedence_is_exact() {
        let doc = "0123456789abcdef";
        let parsed = SubmittedRecord {
            scalars: vec![field("a", 0, 2)],
            rows: vec![vec![field("b", 3, 5)], vec![field("c", 6, 8)]],
        };
        assert_eq!(bind_submitted(doc, &parsed, &parsed), Ok(()));

        let mut oob = parsed.clone();
        oob.scalars = vec![field("a", 0, 99)];
        oob.rows.truncate(1);
        assert_eq!(
            bind_submitted(doc, &parsed, &oob),
            Err(Code::SpanOutOfBounds)
        );

        let mut amb = parsed.clone();
        if let Some(row) = amb.rows.get_mut(0) {
            *row = vec![SubmittedField {
                value: "b",
                span: SubmittedSpan::Ambiguous,
            }];
        }
        amb.scalars = vec![field("a", 0, 4)];
        assert_eq!(bind_submitted(doc, &parsed, &amb), Err(Code::SpanAmbiguous));

        let mut reuse = parsed.clone();
        reuse.scalars = vec![field("a", 0, 4)];
        reuse.rows.truncate(1);
        assert_eq!(bind_submitted(doc, &parsed, &reuse), Err(Code::SpanReuse));

        let mut short = parsed.clone();
        short.rows.truncate(1);
        short.scalars = vec![field("zzz", 0, 2)];
        assert_eq!(
            bind_submitted(doc, &parsed, &short),
            Err(Code::RowBindingFailed)
        );

        let swapped = SubmittedRecord {
            scalars: vec![field("a", 0, 2)],
            rows: vec![vec![field("c", 6, 8)], vec![field("b", 3, 5)]],
        };
        assert_eq!(
            bind_submitted(doc, &parsed, &swapped),
            Err(Code::RowBindingFailed)
        );

        let mut wrong_value = parsed.clone();
        wrong_value.scalars = vec![field("A", 0, 2)];
        assert_eq!(
            bind_submitted(doc, &parsed, &wrong_value),
            Err(Code::SpanMismatch)
        );
        let mut wrong_span = parsed.clone();
        wrong_span.scalars = vec![field("a", 0, 1)];
        assert_eq!(
            bind_submitted(doc, &parsed, &wrong_span),
            Err(Code::SpanMismatch)
        );
        let mut unresolved = parsed.clone();
        unresolved.scalars = vec![SubmittedField {
            value: "a",
            span: SubmittedSpan::Unresolved,
        }];
        assert_eq!(
            bind_submitted(doc, &parsed, &unresolved),
            Err(Code::SpanMismatch)
        );
    }
}
