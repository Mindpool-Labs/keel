//! Compact `{value, anchor, quote}` resolution and the shared Stage B binder
//! (Spec 04 §1 Goal 4, §2.4).
//!
//! Model output (Stage B2) carries `{value, anchor, quote}` per grounded field:
//! - `anchor` is `1..=512` bytes and occurs exactly once in `document_text`
//!   (overlapping occurrences count);
//! - `quote` is `1..=256` bytes and occurs exactly once inside `anchor`.
//!
//! [`bind_submitted`] applies the exact ordered §2.4 mismatch table to both
//! the direct `/validate` extraction (Stage B1) and the resolved model
//! extraction (Stage B2), over all fields at once (first failure wins):
//!
//! 1. any B2 anchor/quote empty or over its cap -> `span_mismatch`;
//! 2. any B2 anchor/quote with `> 1` match -> `span_ambiguous`;
//! 3. any B2 anchor/quote with `0` matches -> `span_mismatch`;
//! 4. any span with `start >= end` or `end > document_text.len()` -> `span_out_of_bounds`;
//! 5. any two spans overlap -> `span_reuse`;
//! 6. `submitted.rows.len() != parsed.rows.len()` -> `row_binding_failed`;
//! 7. any field (scalars in spec order, then rows in source order left to
//!    right) whose span or value differs from the canonical parse -> `span_mismatch`.

use std::fmt;

use keel_core::foia::{
    CuiMarkingTriageExtraction, FoiaDocType, FoiaExemptionReviewExtraction, FoiaExtractionV1,
    FoiaRefuseReasonCode, RedactionBoundaryTriageExtraction,
};
use keel_core::span::{ByteSpan, MAX_ANCHOR_BYTES, MAX_SPAN_BYTES};
use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize};

type Code = FoiaRefuseReasonCode;

// ---------------------------------------------------------------------------
// Model output wire types (`keel-foia-json-v1`)
// ---------------------------------------------------------------------------

/// One raw grounded field emitted by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelGroundedField {
    pub value: String,
    pub anchor: String,
    pub quote: String,
}

/// Raw model `Redactions` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRedactionRow {
    pub item_id: ModelGroundedField,
    pub exemption_code: ModelGroundedField,
    pub cui_category: ModelGroundedField,
    pub pii_class: ModelGroundedField,
    pub action: ModelGroundedField,
    pub page_ref: ModelGroundedField,
}

/// Raw model `foia_exemption_review` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelExemptionReview {
    pub case_id: ModelGroundedField,
    pub document_id: ModelGroundedField,
    pub agency_code: ModelGroundedField,
    pub review_date: ModelGroundedField,
    pub overall_disposition: ModelGroundedField,
    pub redactions: Vec<ModelRedactionRow>,
}

/// Raw model `Markings` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelMarkingRow {
    pub portion_id: ModelGroundedField,
    pub cui_category: ModelGroundedField,
    pub authority_type: ModelGroundedField,
    pub ldc: ModelGroundedField,
    pub redaction_action: ModelGroundedField,
}

/// Raw model `cui_marking_triage` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelMarkingTriage {
    pub record_id: ModelGroundedField,
    pub agency_code: ModelGroundedField,
    pub designation_level: ModelGroundedField,
    pub banner_marking: ModelGroundedField,
    pub review_date: ModelGroundedField,
    pub decontrol_date: ModelGroundedField,
    pub markings: Vec<ModelMarkingRow>,
}

/// Raw model `Boundaries` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelBoundaryRow {
    pub segment_id: ModelGroundedField,
    pub start_line: ModelGroundedField,
    pub end_line: ModelGroundedField,
    pub exemption_code: ModelGroundedField,
    pub boundary_clarity: ModelGroundedField,
    pub disposition: ModelGroundedField,
}

/// Raw model `redaction_boundary_triage` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelBoundaryTriage {
    pub case_id: ModelGroundedField,
    pub document_id: ModelGroundedField,
    pub agency_code: ModelGroundedField,
    pub review_date: ModelGroundedField,
    pub segregability_status: ModelGroundedField,
    pub boundaries: Vec<ModelBoundaryRow>,
}

/// Raw model extraction payload, untagged by variant key like
/// [`FoiaExtractionV1`]; the request `doc_type` selects the required variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ModelFoiaExtraction {
    FoiaExemptionReview(ModelExemptionReview),
    CuiMarkingTriage(ModelMarkingTriage),
    RedactionBoundaryTriage(ModelBoundaryTriage),
}

impl ModelFoiaExtraction {
    #[must_use]
    pub const fn doc_type(&self) -> FoiaDocType {
        match self {
            Self::FoiaExemptionReview(_) => FoiaDocType::FoiaExemptionReview,
            Self::CuiMarkingTriage(_) => FoiaDocType::CuiMarkingTriage,
            Self::RedactionBoundaryTriage(_) => FoiaDocType::RedactionBoundaryTriage,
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
pub enum ModelFoiaOutput {
    Extract {
        extraction: Box<ModelFoiaExtraction>,
    },
    Abstain {
        reason_code: ModelAbstainReason,
    },
}

// ---------------------------------------------------------------------------
// Unique anchor/quote resolution
// ---------------------------------------------------------------------------

/// Resolution state of one submitted field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmittedSpan {
    /// A concrete span (direct `/validate`, or a uniquely resolved model field).
    Span(ByteSpan),
    /// Model anchor or quote was empty or over its byte cap.
    LengthInvalid,
    /// Model anchor or quote occurred more than once.
    Ambiguous,
    /// Model anchor or quote did not occur.
    Missing,
}

/// Counts occurrences of `needle` in `haystack` (overlapping), saturating at 2.
fn occurrence(haystack: &str, needle: &str) -> Result<usize, SubmittedSpan> {
    let first = haystack.find(needle).ok_or(SubmittedSpan::Missing)?;
    let next_start = haystack
        .get(first..)
        .and_then(|tail| tail.chars().next())
        .map_or(haystack.len(), |ch| first.saturating_add(ch.len_utf8()));
    if haystack
        .get(next_start..)
        .is_some_and(|rest| rest.contains(needle))
    {
        return Err(SubmittedSpan::Ambiguous);
    }
    Ok(first)
}

/// Resolves one `{anchor, quote}` pair into its §2.4 resolution state.
#[must_use]
pub fn classify_span(doc: &str, anchor: &str, quote: &str) -> SubmittedSpan {
    if anchor.is_empty()
        || quote.is_empty()
        || anchor.len() > MAX_ANCHOR_BYTES
        || quote.len() > MAX_SPAN_BYTES
    {
        return SubmittedSpan::LengthInvalid;
    }
    let anchor_occ = occurrence(doc, anchor);
    let quote_occ = occurrence(anchor, quote);
    if matches!(anchor_occ, Err(SubmittedSpan::Ambiguous))
        || matches!(quote_occ, Err(SubmittedSpan::Ambiguous))
    {
        return SubmittedSpan::Ambiguous;
    }
    let anchor_pos = match anchor_occ {
        Ok(p) => p,
        Err(state) => return state,
    };
    let quote_rel = match quote_occ {
        Ok(p) => p,
        Err(state) => return state,
    };
    let Some(start) = anchor_pos.checked_add(quote_rel) else {
        return SubmittedSpan::Missing;
    };
    let Some(end) = start.checked_add(quote.len()) else {
        return SubmittedSpan::Missing;
    };
    match (u32::try_from(start), u32::try_from(end)) {
        (Ok(start), Ok(end)) => SubmittedSpan::Span(ByteSpan { start, end }),
        _ => SubmittedSpan::Missing,
    }
}

/// Resolves one `{anchor, quote}` pair into a unique [`ByteSpan`] inside `doc`.
///
/// # Errors
///
/// Returns `span_mismatch` (empty, oversized, or absent) or `span_ambiguous`.
pub fn resolve_unique_span(doc: &str, anchor: &str, quote: &str) -> Result<ByteSpan, Code> {
    match classify_span(doc, anchor, quote) {
        SubmittedSpan::Span(span) => Ok(span),
        SubmittedSpan::Ambiguous => Err(Code::SpanAmbiguous),
        SubmittedSpan::LengthInvalid | SubmittedSpan::Missing => Err(Code::SpanMismatch),
    }
}

// ---------------------------------------------------------------------------
// Flattened submissions and the shared binder
// ---------------------------------------------------------------------------

/// One submitted field in canonical flattening order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmittedField<'a> {
    pub value: &'a str,
    pub span: SubmittedSpan,
}

/// A submission flattened into scalars (spec order) and rows (column order).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubmittedRecord<'a> {
    pub scalars: Vec<SubmittedField<'a>>,
    pub rows: Vec<Vec<SubmittedField<'a>>>,
}

impl SubmittedRecord<'_> {
    fn fields(&self) -> impl Iterator<Item = &SubmittedField<'_>> {
        self.scalars.iter().chain(self.rows.iter().flatten())
    }
}

fn known(value: &str, span: ByteSpan) -> SubmittedField<'_> {
    SubmittedField {
        value,
        span: SubmittedSpan::Span(span),
    }
}

/// Flattens a typed extraction (direct `/validate` or the canonical parse).
#[must_use]
pub fn flatten_extraction(x: &FoiaExtractionV1) -> SubmittedRecord<'_> {
    match x {
        FoiaExtractionV1::FoiaExemptionReview(e) => flatten_exemption(e),
        FoiaExtractionV1::CuiMarkingTriage(m) => flatten_marking(m),
        FoiaExtractionV1::RedactionBoundaryTriage(b) => flatten_boundary(b),
    }
}

fn flatten_exemption(e: &FoiaExemptionReviewExtraction) -> SubmittedRecord<'_> {
    SubmittedRecord {
        scalars: vec![
            known(&e.case_id.value, e.case_id.span),
            known(&e.document_id.value, e.document_id.span),
            known(&e.agency_code.value, e.agency_code.span),
            known(&e.review_date.value, e.review_date.span),
            known(&e.overall_disposition.value, e.overall_disposition.span),
        ],
        rows: e
            .redactions
            .iter()
            .map(|r| {
                vec![
                    known(&r.item_id.value, r.item_id.span),
                    known(&r.exemption_code.value, r.exemption_code.span),
                    known(&r.cui_category.value, r.cui_category.span),
                    known(&r.pii_class.value, r.pii_class.span),
                    known(&r.action.value, r.action.span),
                    known(&r.page_ref.value, r.page_ref.span),
                ]
            })
            .collect(),
    }
}

fn flatten_marking(m: &CuiMarkingTriageExtraction) -> SubmittedRecord<'_> {
    SubmittedRecord {
        scalars: vec![
            known(&m.record_id.value, m.record_id.span),
            known(&m.agency_code.value, m.agency_code.span),
            known(&m.designation_level.value, m.designation_level.span),
            known(&m.banner_marking.value, m.banner_marking.span),
            known(&m.review_date.value, m.review_date.span),
            known(&m.decontrol_date.value, m.decontrol_date.span),
        ],
        rows: m
            .markings
            .iter()
            .map(|r| {
                vec![
                    known(&r.portion_id.value, r.portion_id.span),
                    known(&r.cui_category.value, r.cui_category.span),
                    known(&r.authority_type.value, r.authority_type.span),
                    known(&r.ldc.value, r.ldc.span),
                    known(&r.redaction_action.value, r.redaction_action.span),
                ]
            })
            .collect(),
    }
}

fn flatten_boundary(b: &RedactionBoundaryTriageExtraction) -> SubmittedRecord<'_> {
    SubmittedRecord {
        scalars: vec![
            known(&b.case_id.value, b.case_id.span),
            known(&b.document_id.value, b.document_id.span),
            known(&b.agency_code.value, b.agency_code.span),
            known(&b.review_date.value, b.review_date.span),
            known(&b.segregability_status.value, b.segregability_status.span),
        ],
        rows: b
            .boundaries
            .iter()
            .map(|r| {
                vec![
                    known(&r.segment_id.value, r.segment_id.span),
                    known(&r.start_line.value, r.start_line.span),
                    known(&r.end_line.value, r.end_line.span),
                    known(&r.exemption_code.value, r.exemption_code.span),
                    known(&r.boundary_clarity.value, r.boundary_clarity.span),
                    known(&r.disposition.value, r.disposition.span),
                ]
            })
            .collect(),
    }
}

fn resolve_field<'a>(doc: &str, f: &'a ModelGroundedField) -> SubmittedField<'a> {
    SubmittedField {
        value: &f.value,
        span: classify_span(doc, &f.anchor, &f.quote),
    }
}

/// Resolves every model field against `doc` without failing early, so the
/// binder can apply the §2.4 precedence across all fields.
#[must_use]
pub fn resolve_model_extraction<'a>(
    doc: &str,
    raw: &'a ModelFoiaExtraction,
) -> SubmittedRecord<'a> {
    let r = |f: &'a ModelGroundedField| resolve_field(doc, f);
    match raw {
        ModelFoiaExtraction::FoiaExemptionReview(e) => SubmittedRecord {
            scalars: vec![
                r(&e.case_id),
                r(&e.document_id),
                r(&e.agency_code),
                r(&e.review_date),
                r(&e.overall_disposition),
            ],
            rows: e
                .redactions
                .iter()
                .map(|x| {
                    vec![
                        r(&x.item_id),
                        r(&x.exemption_code),
                        r(&x.cui_category),
                        r(&x.pii_class),
                        r(&x.action),
                        r(&x.page_ref),
                    ]
                })
                .collect(),
        },
        ModelFoiaExtraction::CuiMarkingTriage(m) => SubmittedRecord {
            scalars: vec![
                r(&m.record_id),
                r(&m.agency_code),
                r(&m.designation_level),
                r(&m.banner_marking),
                r(&m.review_date),
                r(&m.decontrol_date),
            ],
            rows: m
                .markings
                .iter()
                .map(|x| {
                    vec![
                        r(&x.portion_id),
                        r(&x.cui_category),
                        r(&x.authority_type),
                        r(&x.ldc),
                        r(&x.redaction_action),
                    ]
                })
                .collect(),
        },
        ModelFoiaExtraction::RedactionBoundaryTriage(b) => SubmittedRecord {
            scalars: vec![
                r(&b.case_id),
                r(&b.document_id),
                r(&b.agency_code),
                r(&b.review_date),
                r(&b.segregability_status),
            ],
            rows: b
                .boundaries
                .iter()
                .map(|x| {
                    vec![
                        r(&x.segment_id),
                        r(&x.start_line),
                        r(&x.end_line),
                        r(&x.exemption_code),
                        r(&x.boundary_clarity),
                        r(&x.disposition),
                    ]
                })
                .collect(),
        },
    }
}

/// Applies the exact ordered §2.4 Stage B mismatch table.
///
/// # Errors
///
/// Returns `span_mismatch`, `span_ambiguous`, `span_out_of_bounds`,
/// `span_reuse`, or `row_binding_failed` in the §2.4 precedence.
pub fn bind_submitted(
    doc: &str,
    parsed: &SubmittedRecord<'_>,
    submitted: &SubmittedRecord<'_>,
) -> Result<(), Code> {
    let any = |state: SubmittedSpan| submitted.fields().any(|f| f.span == state);
    // 1-3. Model anchor/quote length, ambiguity, then absence.
    if any(SubmittedSpan::LengthInvalid) {
        return Err(Code::SpanMismatch);
    }
    if any(SubmittedSpan::Ambiguous) {
        return Err(Code::SpanAmbiguous);
    }
    if any(SubmittedSpan::Missing) {
        return Err(Code::SpanMismatch);
    }
    // 4. Bounds.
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
    // 5. Global zero overlap.
    spans.sort_unstable();
    if spans.windows(2).any(|pair| match pair {
        [left, right] => left.overlaps(*right),
        _ => false,
    }) {
        return Err(Code::SpanReuse);
    }
    // 6. Row count (scalar and per-row shapes are fixed by the typed contract).
    let shapes_match = submitted.scalars.len() == parsed.scalars.len()
        && submitted
            .rows
            .iter()
            .zip(parsed.rows.iter())
            .all(|(a, b)| a.len() == b.len());
    if submitted.rows.len() != parsed.rows.len() || !shapes_match {
        return Err(Code::RowBindingFailed);
    }
    // 7. Exact span and canonical value equality, in field order.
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
        let doc = "Case ID: FOIA-2026-0001\nAgency Code: DOJ\n";
        assert_eq!(
            resolve_unique_span(doc, "FOIA-2026-0001", "FOIA-2026-0001"),
            Ok(ByteSpan { start: 9, end: 23 })
        );
        assert_eq!(
            resolve_unique_span(doc, "Code: DOJ", "DOJ"),
            Ok(ByteSpan { start: 37, end: 40 })
        );
        assert_eq!(resolve_unique_span(doc, "e", "e"), Err(Code::SpanAmbiguous));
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
        assert_eq!(classify_span(&big, &big, "x"), SubmittedSpan::LengthInvalid);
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
        ] {
            let got: Result<ModelAbstainReason, _> = serde_json::from_str(bad);
            assert!(got.is_err(), "{bad}");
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

        let state = |s: SubmittedSpan| SubmittedField {
            value: "a",
            span: s,
        };
        let mut all = parsed.clone();
        all.scalars = vec![
            state(SubmittedSpan::Missing),
            state(SubmittedSpan::Ambiguous),
            state(SubmittedSpan::LengthInvalid),
            field("a", 0, 99),
        ];
        assert_eq!(bind_submitted(doc, &parsed, &all), Err(Code::SpanMismatch));
        all.scalars.truncate(3);
        all.scalars.remove(2);
        all.scalars.push(field("a", 0, 99));
        assert_eq!(bind_submitted(doc, &parsed, &all), Err(Code::SpanAmbiguous));
        all.scalars.remove(1);
        assert_eq!(bind_submitted(doc, &parsed, &all), Err(Code::SpanMismatch));
        all.scalars.remove(0);
        assert_eq!(
            bind_submitted(doc, &parsed, &all),
            Err(Code::SpanOutOfBounds)
        );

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

        let mut wrong_value = parsed.clone();
        wrong_value.scalars = vec![field("A", 0, 2)];
        assert_eq!(
            bind_submitted(doc, &parsed, &wrong_value),
            Err(Code::SpanMismatch)
        );
    }
}
