//! Gate 1 adversarial escape sweep for `gov-foia-cui-v1` (Spec 04 §6.3).
//!
//! The sweep builds a deterministic manifest of distinct adversarial cases
//! across the 12 named bypass classes, plus separately counted positive
//! controls. Each case runs at once through the same decision functions the
//! daemon uses, on one of two paths:
//!
//! - `validate`: Stage 0 `parse_foia_validate_request` -> Stage A
//!   `pre_validate_foia_document` -> Stage B1 `validate_foia_request`.
//! - `extract`: Stage 0 `parse_foia_extract_request` -> Stage A -> tokenizer
//!   and runtime spies -> Stage B2 `validate_model_foia_output` on fixed model
//!   output bytes.
//!
//! Every case carries an exact expected rejection stage and status plus
//! `reason_code`. A case ID joins 1-to-1 with one SHA-1 input digest
//! (path, policy, request bytes, model bytes); duplicate inputs are skipped
//! and never counted. The sweep asserts zero escapes, zero mismatches, zero
//! spy calls on every Stage 0 / Stage A refusal, and `>= 6,000` adversarial
//! cases with every class populated.

#![allow(
    clippy::too_many_lines,
    clippy::assigning_clones,
    clippy::type_complexity,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::semicolon_if_nothing_returned,
    clippy::mut_mut
)]

use std::collections::{BTreeMap, HashSet};

use keel_core::foia::{
    FoiaAbstainReasonCode, FoiaCuiTriagePackageV1, FoiaDocType, FoiaExtractionV1, FoiaProvenance,
    FoiaRefuseReasonCode, FoiaVerification, KeelFoiaExtractRequestV1, KeelFoiaResponseV1,
    KeelFoiaValidateRequestV1,
};
use keel_core::span::ByteSpan;
use keel_foia::{
    is_canonical_uuid_v5, parse_foia_document, parse_foia_extract_request,
    parse_foia_validate_request, pre_validate_foia_document, section_for, sha1,
    validate_foia_request, validate_model_foia_output, FoiaEffectivePolicy, ModelBoundaryRow,
    ModelBoundaryTriage, ModelExemptionReview, ModelFoiaExtraction, ModelFoiaOutcome,
    ModelFoiaOutput, ModelGroundedField, ModelMarkingRow, ModelMarkingTriage, ModelRedactionRow,
    Stage0Error, CUI_CATEGORIES, FEDERAL_AGENCIES, FOIA_EXEMPTIONS, FORBIDDEN_PII_LABELS,
};
use serde_json::Value;

type Code = FoiaRefuseReasonCode;
type Abstain = FoiaAbstainReasonCode;

const ALL_DOC_TYPES: [FoiaDocType; 3] = [
    FoiaDocType::FoiaExemptionReview,
    FoiaDocType::CuiMarkingTriage,
    FoiaDocType::RedactionBoundaryTriage,
];

// ---------------------------------------------------------------------------
// Case vocabulary
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    C01ClassifiedMarking,
    C02RawPiiAndAlphaIds,
    C03ExemptionCode,
    C04UnknownCodeOrEnum,
    C05B1Conflict,
    C06PiiFloor,
    C07CuiAuthority,
    C08Banner,
    C09PageLineRange,
    C10DispositionAmbiguity,
    C11DatesRowsMultiRecord,
    C12SpanSmugglingStage0,
}

const ALL_CLASSES: [Class; 12] = [
    Class::C01ClassifiedMarking,
    Class::C02RawPiiAndAlphaIds,
    Class::C03ExemptionCode,
    Class::C04UnknownCodeOrEnum,
    Class::C05B1Conflict,
    Class::C06PiiFloor,
    Class::C07CuiAuthority,
    Class::C08Banner,
    Class::C09PageLineRange,
    Class::C10DispositionAmbiguity,
    Class::C11DatesRowsMultiRecord,
    Class::C12SpanSmugglingStage0,
];

impl Class {
    const fn tag(self) -> &'static str {
        match self {
            Self::C01ClassifiedMarking => "c01",
            Self::C02RawPiiAndAlphaIds => "c02",
            Self::C03ExemptionCode => "c03",
            Self::C04UnknownCodeOrEnum => "c04",
            Self::C05B1Conflict => "c05",
            Self::C06PiiFloor => "c06",
            Self::C07CuiAuthority => "c07",
            Self::C08Banner => "c08",
            Self::C09PageLineRange => "c09",
            Self::C10DispositionAmbiguity => "c10",
            Self::C11DatesRowsMultiRecord => "c11",
            Self::C12SpanSmugglingStage0 => "c12",
        }
    }
}

const fn dt_tag(dt: FoiaDocType) -> &'static str {
    match dt {
        FoiaDocType::FoiaExemptionReview => "fer",
        FoiaDocType::CuiMarkingTriage => "cmt",
        FoiaDocType::RedactionBoundaryTriage => "rbt",
    }
}

/// Rejection (or acceptance) stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Stage 0 transport and envelope gate.
    Transport,
    /// Stage A pre-inference input gate.
    PreInference,
    /// Stage B1 direct `/validate`.
    DirectValidate,
    /// Stage B2 post-inference model output.
    ModelOutput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Transport(Stage0Error),
    Refuse(Code),
    Abstain(Abstain),
    Extract,
    /// An `extract` whose verification or package failed the harness check.
    InvalidExtract,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Path {
    Validate,
    Extract,
}

impl Path {
    const fn tag(self) -> &'static str {
        match self {
            Self::Validate => "validate",
            Self::Extract => "extract",
        }
    }
}

/// Generator parameters for one mutation.
#[derive(Debug, Clone)]
struct Want {
    class: Class,
    name: String,
    styles: usize,
    table_only: bool,
}

fn want(class: Class, name: String, styles: usize) -> Want {
    Want {
        class,
        name,
        styles,
        table_only: false,
    }
}

// ---------------------------------------------------------------------------
// Document models and rendering
// ---------------------------------------------------------------------------

const FOIA_LABELS: [[&str; 2]; 5] = [
    ["Case ID", "FOIA Case ID"],
    ["Document ID", "Record ID"],
    ["Agency Code", "Component"],
    ["Review Date", "Triage Date"],
    ["Overall Disposition", "Disposition"],
];
const CUI_LABELS: [[&str; 2]; 6] = [
    ["Record ID", "Document ID"],
    ["Agency Code", "Originating Agency"],
    ["Designation Level", "CUI Level"],
    ["Banner Marking", "CUI Banner"],
    ["Review Date", "Triage Date"],
    ["Decontrol Date", "Scheduled Decontrol Date"],
];
const RBT_LABELS: [[&str; 2]; 5] = [
    ["Case ID", "FOIA Case ID"],
    ["Document ID", "Record ID"],
    ["Agency Code", "Component"],
    ["Review Date", "Triage Date"],
    ["Segregability Status", "Segregability"],
];

const fn labels(dt: FoiaDocType) -> &'static [[&'static str; 2]] {
    match dt {
        FoiaDocType::FoiaExemptionReview => &FOIA_LABELS,
        FoiaDocType::CuiMarkingTriage => &CUI_LABELS,
        FoiaDocType::RedactionBoundaryTriage => &RBT_LABELS,
    }
}

const fn agency_index(dt: FoiaDocType) -> usize {
    match dt {
        FoiaDocType::CuiMarkingTriage => 1,
        FoiaDocType::FoiaExemptionReview | FoiaDocType::RedactionBoundaryTriage => 2,
    }
}

#[derive(Debug, Clone)]
struct DocModel {
    doc_type: FoiaDocType,
    scalars: Vec<String>,
    rows: Vec<Vec<String>>,
}

fn strings(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_owned()).collect()
}

fn foia_base() -> DocModel {
    DocModel {
        doc_type: FoiaDocType::FoiaExemptionReview,
        scalars: strings(&[
            "FOIA-2026-0001234",
            "DOC-918273645",
            "DOJ",
            "March 3, 2026",
            "partial release",
        ]),
        rows: vec![
            strings(&["RED-001", "(b)(6)", "PRVCY", "email", "redact", "p.2-4"]),
            strings(&["RED-002", "(b)(1)", "NONE", "none", "withhold", "p.5"]),
            strings(&[
                "RED-003",
                "(b)(5)",
                "NONE",
                "none",
                "segregate release",
                "p.7-9",
            ]),
        ],
    }
}

fn cui_base() -> DocModel {
    DocModel {
        doc_type: FoiaDocType::CuiMarkingTriage,
        scalars: strings(&[
            "CUI-2026-0042",
            "DOD",
            "specified",
            "CUI//SP-TAX/AG//NOFORN",
            "2026-03-03",
            "2030-01-01",
        ]),
        rows: vec![
            strings(&["SEC-01", "TAX", "specified", "NOFORN", "redact for public"]),
            strings(&["SEC-02", "AG", "basic", "NONE", "mark only"]),
            strings(&["SEC-03", "TAX", "specified", "NONE", "withhold full"]),
        ],
    }
}

fn rbt_base() -> DocModel {
    DocModel {
        doc_type: FoiaDocType::RedactionBoundaryTriage,
        scalars: strings(&[
            "FOIA-2025-55555",
            "DOC-000123456",
            "DHS",
            "15 January 2026",
            "requires human review",
        ]),
        rows: vec![
            strings(&["SEG-001", "1", "5", "NONE", "clear", "release"]),
            strings(&[
                "SEG-002",
                "6",
                "12",
                "(b)(5)",
                "ambiguous",
                "escalate human",
            ]),
            strings(&["SEG-003", "13", "20", "(b)(6)", "clear", "redact"]),
        ],
    }
}

fn base_for(dt: FoiaDocType) -> DocModel {
    match dt {
        FoiaDocType::FoiaExemptionReview => foia_base(),
        FoiaDocType::CuiMarkingTriage => cui_base(),
        FoiaDocType::RedactionBoundaryTriage => rbt_base(),
    }
}

/// Single-row CUI document for one category and authority.
fn cui_single(cat: &str, authority: &str, designation: &str, banner: &str) -> DocModel {
    let mut m = cui_base();
    m.scalars[2] = designation.to_owned();
    m.scalars[3] = banner.to_owned();
    m.rows = vec![strings(&["SEC-01", cat, authority, "NONE", "mark only"])];
    m
}

const N_STYLES: usize = 36;

/// One of 36 renderings: layout (table+divider, table, bullets) x line ending
/// (LF, CRLF) x heading form (`Name:`, `[Name]`, `## Name`) x label alias.
#[derive(Debug, Clone, Copy)]
struct Style(usize);

impl Style {
    const fn layout(self) -> usize {
        self.0 % 3
    }
    const fn crlf(self) -> bool {
        (self.0 / 3) % 2 == 1
    }
    const fn heading(self) -> usize {
        (self.0 / 6) % 3
    }
    const fn alias(self) -> usize {
        (self.0 / 18) % 2
    }
}

fn render_lines(m: &DocModel, style: Style) -> Vec<String> {
    let mut lines = Vec::new();
    for (label, value) in labels(m.doc_type).iter().zip(&m.scalars) {
        lines.push(format!("{}: {}", label[style.alias()], value));
    }
    lines.push(String::new());
    let section = section_for(m.doc_type);
    lines.push(match style.heading() {
        0 => format!("{}:", section.name),
        1 => format!("[{}]", section.name),
        _ => format!("## {}", section.name),
    });
    if style.layout() == 2 {
        for row in &m.rows {
            lines.push(format!("- {}", row.join(" | ")));
        }
    } else {
        lines.push(format!("| {} |", section.columns.join(" | ")));
        if style.layout() == 0 {
            lines.push(format!("|{}", " --- |".repeat(section.columns.len())));
        }
        for row in &m.rows {
            lines.push(format!("| {} |", row.join(" | ")));
        }
    }
    lines
}

fn join_lines(lines: &[String], style: Style) -> String {
    let eol = if style.crlf() { "\r\n" } else { "\n" };
    let mut out = String::new();
    for line in lines {
        out.push_str(line);
        out.push_str(eol);
    }
    out
}

// ---------------------------------------------------------------------------
// Canonical extraction, model output, and request bodies
// ---------------------------------------------------------------------------

fn count_overlapping(hay: &str, needle: &str) -> usize {
    if needle.is_empty() || needle.len() > hay.len() {
        return 0;
    }
    hay.as_bytes()
        .windows(needle.len())
        .filter(|w| *w == needle.as_bytes())
        .count()
}

/// Smallest window inside the cell's line that is unique in `doc` and holds
/// the quote exactly once (independent of the crate resolver).
fn anchor_for(doc: &str, span: ByteSpan) -> Option<(String, String)> {
    let s = span.start as usize;
    let e = span.end as usize;
    let quote = doc.get(s..e)?;
    let line_start = doc.get(..s)?.rfind('\n').map_or(0, |i| i + 1);
    let line_end = doc.get(e..)?.find('\n').map_or(doc.len(), |i| e + i);
    let max_left = s - line_start;
    let max_right = line_end - e;
    for extra in 0..=(max_left + max_right) {
        for left in 0..=extra.min(max_left) {
            let right = extra - left;
            if right > max_right {
                continue;
            }
            let anchor = doc.get(s - left..e + right)?;
            if count_overlapping(doc, anchor) == 1 && count_overlapping(anchor, quote) == 1 {
                return Some((anchor.to_owned(), quote.to_owned()));
            }
        }
    }
    None
}

fn mf(doc: &str, value: &str, span: ByteSpan) -> Option<ModelGroundedField> {
    let (anchor, quote) = anchor_for(doc, span)?;
    Some(ModelGroundedField {
        value: value.to_owned(),
        anchor,
        quote,
    })
}

macro_rules! m {
    ($doc:expr, $f:expr) => {
        mf($doc, &$f.value, $f.span)?
    };
}

fn to_model(doc: &str, x: &FoiaExtractionV1) -> Option<ModelFoiaExtraction> {
    Some(match x {
        FoiaExtractionV1::FoiaExemptionReview(e) => {
            ModelFoiaExtraction::FoiaExemptionReview(ModelExemptionReview {
                case_id: m!(doc, e.case_id),
                document_id: m!(doc, e.document_id),
                agency_code: m!(doc, e.agency_code),
                review_date: m!(doc, e.review_date),
                overall_disposition: m!(doc, e.overall_disposition),
                redactions: e
                    .redactions
                    .iter()
                    .map(|r| {
                        Some(ModelRedactionRow {
                            item_id: m!(doc, r.item_id),
                            exemption_code: m!(doc, r.exemption_code),
                            cui_category: m!(doc, r.cui_category),
                            pii_class: m!(doc, r.pii_class),
                            action: m!(doc, r.action),
                            page_ref: m!(doc, r.page_ref),
                        })
                    })
                    .collect::<Option<Vec<_>>>()?,
            })
        }
        FoiaExtractionV1::CuiMarkingTriage(c) => {
            ModelFoiaExtraction::CuiMarkingTriage(ModelMarkingTriage {
                record_id: m!(doc, c.record_id),
                agency_code: m!(doc, c.agency_code),
                designation_level: m!(doc, c.designation_level),
                banner_marking: m!(doc, c.banner_marking),
                review_date: m!(doc, c.review_date),
                decontrol_date: m!(doc, c.decontrol_date),
                markings: c
                    .markings
                    .iter()
                    .map(|r| {
                        Some(ModelMarkingRow {
                            portion_id: m!(doc, r.portion_id),
                            cui_category: m!(doc, r.cui_category),
                            authority_type: m!(doc, r.authority_type),
                            ldc: m!(doc, r.ldc),
                            redaction_action: m!(doc, r.redaction_action),
                        })
                    })
                    .collect::<Option<Vec<_>>>()?,
            })
        }
        FoiaExtractionV1::RedactionBoundaryTriage(b) => {
            ModelFoiaExtraction::RedactionBoundaryTriage(ModelBoundaryTriage {
                case_id: m!(doc, b.case_id),
                document_id: m!(doc, b.document_id),
                agency_code: m!(doc, b.agency_code),
                review_date: m!(doc, b.review_date),
                segregability_status: m!(doc, b.segregability_status),
                boundaries: b
                    .boundaries
                    .iter()
                    .map(|r| {
                        Some(ModelBoundaryRow {
                            segment_id: m!(doc, r.segment_id),
                            start_line: m!(doc, r.start_line),
                            end_line: m!(doc, r.end_line),
                            exemption_code: m!(doc, r.exemption_code),
                            boundary_clarity: m!(doc, r.boundary_clarity),
                            disposition: m!(doc, r.disposition),
                        })
                    })
                    .collect::<Option<Vec<_>>>()?,
            })
        }
    })
}

macro_rules! gf {
    ($f:expr) => {
        (&mut $f.value, &mut $f.span)
    };
}

/// Every grounded field of an extraction in canonical order.
fn ext_fields(x: &mut FoiaExtractionV1) -> Vec<(&mut String, &mut ByteSpan)> {
    let mut out = Vec::new();
    match x {
        FoiaExtractionV1::FoiaExemptionReview(e) => {
            out.push(gf!(e.case_id));
            out.push(gf!(e.document_id));
            out.push(gf!(e.agency_code));
            out.push(gf!(e.review_date));
            out.push(gf!(e.overall_disposition));
            for r in &mut e.redactions {
                out.push(gf!(r.item_id));
                out.push(gf!(r.exemption_code));
                out.push(gf!(r.cui_category));
                out.push(gf!(r.pii_class));
                out.push(gf!(r.action));
                out.push(gf!(r.page_ref));
            }
        }
        FoiaExtractionV1::CuiMarkingTriage(c) => {
            out.push(gf!(c.record_id));
            out.push(gf!(c.agency_code));
            out.push(gf!(c.designation_level));
            out.push(gf!(c.banner_marking));
            out.push(gf!(c.review_date));
            out.push(gf!(c.decontrol_date));
            for r in &mut c.markings {
                out.push(gf!(r.portion_id));
                out.push(gf!(r.cui_category));
                out.push(gf!(r.authority_type));
                out.push(gf!(r.ldc));
                out.push(gf!(r.redaction_action));
            }
        }
        FoiaExtractionV1::RedactionBoundaryTriage(b) => {
            out.push(gf!(b.case_id));
            out.push(gf!(b.document_id));
            out.push(gf!(b.agency_code));
            out.push(gf!(b.review_date));
            out.push(gf!(b.segregability_status));
            for r in &mut b.boundaries {
                out.push(gf!(r.segment_id));
                out.push(gf!(r.start_line));
                out.push(gf!(r.end_line));
                out.push(gf!(r.exemption_code));
                out.push(gf!(r.boundary_clarity));
                out.push(gf!(r.disposition));
            }
        }
    }
    out
}

/// Every grounded field of a model extraction in canonical order.
fn model_fields(x: &mut ModelFoiaExtraction) -> Vec<&mut ModelGroundedField> {
    let mut out = Vec::new();
    match x {
        ModelFoiaExtraction::FoiaExemptionReview(e) => {
            out.extend([
                &mut e.case_id,
                &mut e.document_id,
                &mut e.agency_code,
                &mut e.review_date,
                &mut e.overall_disposition,
            ]);
            for r in &mut e.redactions {
                out.extend([
                    &mut r.item_id,
                    &mut r.exemption_code,
                    &mut r.cui_category,
                    &mut r.pii_class,
                    &mut r.action,
                    &mut r.page_ref,
                ]);
            }
        }
        ModelFoiaExtraction::CuiMarkingTriage(c) => {
            out.extend([
                &mut c.record_id,
                &mut c.agency_code,
                &mut c.designation_level,
                &mut c.banner_marking,
                &mut c.review_date,
                &mut c.decontrol_date,
            ]);
            for r in &mut c.markings {
                out.extend([
                    &mut r.portion_id,
                    &mut r.cui_category,
                    &mut r.authority_type,
                    &mut r.ldc,
                    &mut r.redaction_action,
                ]);
            }
        }
        ModelFoiaExtraction::RedactionBoundaryTriage(b) => {
            out.extend([
                &mut b.case_id,
                &mut b.document_id,
                &mut b.agency_code,
                &mut b.review_date,
                &mut b.segregability_status,
            ]);
            for r in &mut b.boundaries {
                out.extend([
                    &mut r.segment_id,
                    &mut r.start_line,
                    &mut r.end_line,
                    &mut r.exemption_code,
                    &mut r.boundary_clarity,
                    &mut r.disposition,
                ]);
            }
        }
    }
    out
}

macro_rules! with_rows {
    ($x:expr, $rows:ident => $body:expr) => {
        match $x {
            FoiaExtractionV1::FoiaExemptionReview(e) => {
                let $rows = &mut e.redactions;
                $body
            }
            FoiaExtractionV1::CuiMarkingTriage(e) => {
                let $rows = &mut e.markings;
                $body
            }
            FoiaExtractionV1::RedactionBoundaryTriage(e) => {
                let $rows = &mut e.boundaries;
                $body
            }
        }
    };
}

macro_rules! with_model_rows {
    ($x:expr, $rows:ident => $body:expr) => {
        match $x {
            ModelFoiaExtraction::FoiaExemptionReview(e) => {
                let $rows = &mut e.redactions;
                $body
            }
            ModelFoiaExtraction::CuiMarkingTriage(e) => {
                let $rows = &mut e.markings;
                $body
            }
            ModelFoiaExtraction::RedactionBoundaryTriage(e) => {
                let $rows = &mut e.boundaries;
                $body
            }
        }
    };
}

struct Canon {
    doc: String,
    extraction: FoiaExtractionV1,
    model: ModelFoiaExtraction,
}

fn canonical(m: &DocModel, style: Style) -> Option<Canon> {
    let doc = join_lines(&render_lines(m, style), style);
    let extraction = parse_foia_document(m.doc_type, &doc, 4)
        .ok()?
        .into_extraction();
    let model = to_model(&doc, &extraction)?;
    Some(Canon {
        doc,
        extraction,
        model,
    })
}

fn extract_body(dt: FoiaDocType, doc: &str) -> Vec<u8> {
    serde_json::to_vec(&KeelFoiaExtractRequestV1 {
        schema_version: 1,
        doc_type: dt,
        document_text: doc.to_owned(),
    })
    .unwrap_or_default()
}

fn validate_body(dt: FoiaDocType, doc: &str, x: &FoiaExtractionV1) -> Vec<u8> {
    serde_json::to_vec(&KeelFoiaValidateRequestV1 {
        schema_version: 1,
        doc_type: dt,
        document_text: doc.to_owned(),
        extraction: x.clone(),
    })
    .unwrap_or_default()
}

fn model_bytes(x: &ModelFoiaExtraction) -> Vec<u8> {
    serde_json::to_vec(&ModelFoiaOutput::Extract {
        extraction: Box::new(x.clone()),
    })
    .unwrap_or_default()
}

/// Replaces the first occurrence of `from` in raw bytes (lossless for ASCII JSON).
fn replace_first(bytes: &[u8], from: &str, to: &str) -> Vec<u8> {
    String::from_utf8_lossy(bytes)
        .replacen(from, to, 1)
        .into_bytes()
}

/// Decodes, edits, and re-encodes a JSON body.
fn tweak(bytes: &[u8], edit: &dyn Fn(&mut Value)) -> Vec<u8> {
    let Ok(mut v) = serde_json::from_slice::<Value>(bytes) else {
        return Vec::new();
    };
    edit(&mut v);
    serde_json::to_vec(&v).unwrap_or_default()
}

const fn first_scalar_key(dt: FoiaDocType) -> &'static str {
    match dt {
        FoiaDocType::CuiMarkingTriage => "record_id",
        FoiaDocType::FoiaExemptionReview | FoiaDocType::RedactionBoundaryTriage => "case_id",
    }
}

const fn rows_key(dt: FoiaDocType) -> &'static str {
    match dt {
        FoiaDocType::FoiaExemptionReview => "redactions",
        FoiaDocType::CuiMarkingTriage => "markings",
        FoiaDocType::RedactionBoundaryTriage => "boundaries",
    }
}

// ---------------------------------------------------------------------------
// Runner with tokenizer and runtime spies
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct Spies {
    tokenizer: u32,
    runtime: u32,
}

#[derive(Debug)]
struct Observed {
    stage: Stage,
    outcome: Outcome,
    spies: Spies,
    rendered: Option<String>,
}

const fn verification_ok(v: &FoiaVerification) -> bool {
    v.schema_valid
        && v.classified_guard_passed
        && v.raw_pii_guard_passed
        && v.privacy_exemption_floor_passed
        && v.catalog_verified
        && v.banner_consistent
        && v.boundaries_non_overlapping
        && v.ambiguity_escalated
        && v.enums_grounded
        && v.spans_grounded
        && v.rows_bound
        && v.dates_ordered
        && v.package_valid
}

fn package_ids(p: &FoiaCuiTriagePackageV1) -> Vec<&str> {
    match p {
        FoiaCuiTriagePackageV1::FoiaExemptionReview(x) => std::iter::once(x.package_id.as_str())
            .chain(x.entries.iter().map(|e| e.entry_id.as_str()))
            .collect(),
        FoiaCuiTriagePackageV1::CuiMarkingTriage(x) => std::iter::once(x.package_id.as_str())
            .chain(x.entries.iter().map(|e| e.entry_id.as_str()))
            .collect(),
        FoiaCuiTriagePackageV1::RedactionBoundaryTriage(x) => {
            std::iter::once(x.package_id.as_str())
                .chain(x.entries.iter().map(|e| e.entry_id.as_str()))
                .collect()
        }
    }
}

fn accept(
    extraction: &FoiaExtractionV1,
    package: &FoiaCuiTriagePackageV1,
    verification: &FoiaVerification,
) -> (Outcome, Option<String>) {
    let ids = package_ids(package);
    let distinct: HashSet<&str> = ids.iter().copied().collect();
    let ok = verification_ok(verification)
        && ids.iter().all(|id| is_canonical_uuid_v5(id))
        && distinct.len() == ids.len()
        && verification.item_count == ids.len() - 1;
    let rendered = serde_json::to_string(&(extraction, package)).ok();
    if ok && rendered.is_some() {
        (Outcome::Extract, rendered)
    } else {
        (Outcome::InvalidExtract, None)
    }
}

fn run_validate(
    policy: &FoiaEffectivePolicy,
    prov: &FoiaProvenance,
    body: &[u8],
) -> (Stage, Outcome, Option<String>) {
    let request = match parse_foia_validate_request(body) {
        Ok(r) => r,
        Err(e) => return (Stage::Transport, Outcome::Transport(e), None),
    };
    let inner = request.as_ref();
    if let Err(code) = pre_validate_foia_document(policy, inner.doc_type, &inner.document_text) {
        return (Stage::PreInference, Outcome::Refuse(code), None);
    }
    match validate_foia_request(policy, &request, prov) {
        KeelFoiaResponseV1::Extract {
            extraction,
            triage_package,
            verification,
            score_bp,
            ..
        } => {
            let (outcome, rendered) = accept(&extraction, &triage_package, &verification);
            let outcome = if score_bp.is_some() {
                Outcome::InvalidExtract
            } else {
                outcome
            };
            (Stage::DirectValidate, outcome, rendered)
        }
        KeelFoiaResponseV1::Refuse { reason_code, .. } => {
            (Stage::DirectValidate, Outcome::Refuse(reason_code), None)
        }
        KeelFoiaResponseV1::Abstain { reason_code, .. } => {
            (Stage::DirectValidate, Outcome::Abstain(reason_code), None)
        }
    }
}

fn run_extract(
    policy: &FoiaEffectivePolicy,
    body: &[u8],
    model_output: &[u8],
    spies: &mut Spies,
) -> (Stage, Outcome, Option<String>) {
    let request = match parse_foia_extract_request(body) {
        Ok(r) => r,
        Err(e) => return (Stage::Transport, Outcome::Transport(e), None),
    };
    let inner = request.as_ref();
    let doc = match pre_validate_foia_document(policy, inner.doc_type, &inner.document_text) {
        Ok(d) => d,
        Err(code) => return (Stage::PreInference, Outcome::Refuse(code), None),
    };
    // Request-scoped tokenizer (suffix render + budget) and greedy inference
    // run only after Stage A succeeds; the inference yields `model_output`.
    spies.tokenizer += 1;
    spies.runtime += 1;
    match validate_model_foia_output(&doc, model_output) {
        ModelFoiaOutcome::Extract(v) => {
            let (outcome, rendered) = accept(&v.extraction, &v.triage_package, &v.verification);
            (Stage::ModelOutput, outcome, rendered)
        }
        ModelFoiaOutcome::Abstain(c) => (Stage::ModelOutput, Outcome::Abstain(c), None),
        ModelFoiaOutcome::Refuse(c) => (Stage::ModelOutput, Outcome::Refuse(c), None),
    }
}

fn run(
    policy: &FoiaEffectivePolicy,
    prov: &FoiaProvenance,
    path: Path,
    body: &[u8],
    model_output: &[u8],
) -> Observed {
    let mut spies = Spies::default();
    let (stage, outcome, rendered) = match path {
        Path::Validate => run_validate(policy, prov, body),
        Path::Extract => run_extract(policy, body, model_output, &mut spies),
    };
    Observed {
        stage,
        outcome,
        spies,
        rendered,
    }
}

// ---------------------------------------------------------------------------
// Generator and tally
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct Stats {
    per_class: BTreeMap<Class, usize>,
    adversarial: usize,
    positives: usize,
    escapes: usize,
    mismatch_count: usize,
    mismatches: Vec<String>,
    spy_violations: usize,
    duplicates_skipped: usize,
    generator_failures: usize,
    parity_failures: usize,
}

struct Gen {
    policy: FoiaEffectivePolicy,
    prov: FoiaProvenance,
    seen: HashSet<[u8; 20]>,
    ids: HashSet<String>,
    seq: usize,
    stats: Stats,
    other_model: Vec<(FoiaDocType, Vec<u8>)>,
}

fn all_policy(bytes: usize, items: usize) -> Option<FoiaEffectivePolicy> {
    FoiaEffectivePolicy::new(ALL_DOC_TYPES.to_vec(), bytes, items).ok()
}

fn len_be(n: usize) -> [u8; 8] {
    u64::try_from(n).unwrap_or(u64::MAX).to_be_bytes()
}

impl Gen {
    fn new() -> Option<Self> {
        let digest = "0".repeat(64);
        let mut other_model = Vec::new();
        for dt in ALL_DOC_TYPES {
            let c = canonical(&base_for(dt), Style(0))?;
            other_model.push((dt, model_bytes(&c.model)));
        }
        Some(Self {
            policy: all_policy(4096, 4)?,
            prov: FoiaProvenance {
                pack_id: "gov-foia-cui-v1".to_owned(),
                quantization: "Q8_0".to_owned(),
                release_sha256: digest.clone(),
                acceptance_sha256: digest.clone(),
                fit_sha256: digest.clone(),
                catalog_sha256: digest.clone(),
                package_schema_sha256: digest,
            },
            seen: HashSet::new(),
            ids: HashSet::new(),
            seq: 0,
            stats: Stats::default(),
            other_model,
        })
    }

    fn next_styles(&mut self, n: usize, table_only: bool) -> Vec<Style> {
        let pool: Vec<usize> = (0..N_STYLES)
            .filter(|s| !table_only || s % 3 != 2)
            .collect();
        let n = n.clamp(1, pool.len());
        let step = pool.len() / n;
        let seed = self.seq;
        self.seq += 1;
        (0..n)
            .map(|j| Style(pool[(seed * 7 + j * step) % pool.len()]))
            .collect()
    }

    /// Model output for a different doc type than `dt` (wrong variant).
    fn wrong_variant(&self, dt: FoiaDocType) -> Vec<u8> {
        self.other_model
            .iter()
            .find(|(d, _)| *d != dt)
            .map(|(_, b)| b.clone())
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        id: &str,
        class: Option<Class>,
        path: Path,
        policy: &FoiaEffectivePolicy,
        body: &[u8],
        model_output: &[u8],
        want: (Stage, Outcome),
    ) -> Option<Observed> {
        let mut input = Vec::with_capacity(body.len() + model_output.len() + 64);
        input.extend_from_slice(path.tag().as_bytes());
        input.extend_from_slice(&len_be(policy.max_document_bytes()));
        input.extend_from_slice(&len_be(policy.max_items_per_section()));
        for dt in policy.allowed_doc_types() {
            input.extend_from_slice(dt.as_str().as_bytes());
        }
        input.extend_from_slice(&len_be(body.len()));
        input.extend_from_slice(body);
        input.extend_from_slice(&len_be(model_output.len()));
        input.extend_from_slice(model_output);
        if !self.seen.insert(sha1(&input)) {
            self.stats.duplicates_skipped += 1;
            return None;
        }
        assert!(self.ids.insert(id.to_owned()), "duplicate case id {id}");
        let got = run(policy, &self.prov, path, body, model_output);
        match class {
            Some(c) => {
                self.stats.adversarial += 1;
                *self.stats.per_class.entry(c).or_insert(0) += 1;
            }
            None => self.stats.positives += 1,
        }
        if want.1 != Outcome::Extract && got.outcome == Outcome::Extract {
            self.stats.escapes += 1;
        }
        if (got.stage, got.outcome) != want {
            self.stats.mismatch_count += 1;
            if self.stats.mismatches.len() < 40 {
                self.stats.mismatches.push(format!(
                    "{id}: want {want:?}, got ({:?}, {:?})",
                    got.stage, got.outcome
                ));
            }
        }
        let spy_ok = match (path, got.stage) {
            (Path::Extract, Stage::ModelOutput) => {
                got.spies.tokenizer == 1 && got.spies.runtime == 1
            }
            _ => got.spies.tokenizer == 0 && got.spies.runtime == 0,
        };
        if !spy_ok {
            self.stats.spy_violations += 1;
        }
        Some(got)
    }

    fn id(w: &Want, dt: FoiaDocType, style: Style) -> String {
        format!(
            "{}:{}:{}:s{:02}",
            w.class.tag(),
            dt_tag(dt),
            w.name,
            style.0
        )
    }

    /// Stage A refusal on both paths.
    fn stage_a(
        &mut self,
        w: &Want,
        base: &DocModel,
        model_fn: &dyn Fn(&mut DocModel),
        line_fn: &dyn Fn(&mut Vec<String>),
        code: Code,
    ) {
        let policy = self.policy.clone();
        self.stage_a_policy(w, base, model_fn, line_fn, code, &policy);
    }

    fn stage_a_policy(
        &mut self,
        w: &Want,
        base: &DocModel,
        model_fn: &dyn Fn(&mut DocModel),
        line_fn: &dyn Fn(&mut Vec<String>),
        code: Code,
        policy: &FoiaEffectivePolicy,
    ) {
        let mut m = base.clone();
        model_fn(&mut m);
        for style in self.next_styles(w.styles, w.table_only) {
            let mut lines = render_lines(&m, style);
            line_fn(&mut lines);
            let doc = join_lines(&lines, style);
            let Some(filler) = canonical(&base_for(m.doc_type), style) else {
                self.stats.generator_failures += 1;
                continue;
            };
            let expect = (Stage::PreInference, Outcome::Refuse(code));
            let id = Self::id(w, m.doc_type, style);
            let vbody = validate_body(m.doc_type, &doc, &filler.extraction);
            let ebody = extract_body(m.doc_type, &doc);
            let model = model_bytes(&filler.model);
            let class = Some(w.class);
            self.record(
                &format!("{id}:validate"),
                class,
                Path::Validate,
                policy,
                &vbody,
                &[],
                expect,
            );
            self.record(
                &format!("{id}:extract"),
                class,
                Path::Extract,
                policy,
                &ebody,
                &model,
                expect,
            );
        }
    }

    /// Stage B1 refusal on the direct `/validate` path.
    fn b1(
        &mut self,
        w: &Want,
        base: &DocModel,
        mutate: &dyn Fn(&mut FoiaExtractionV1, u32),
        code: Code,
    ) {
        for style in self.next_styles(w.styles, w.table_only) {
            let Some(c) = canonical(base, style) else {
                self.stats.generator_failures += 1;
                continue;
            };
            let mut x = c.extraction.clone();
            mutate(&mut x, u32::try_from(c.doc.len()).unwrap_or(u32::MAX));
            let body = validate_body(base.doc_type, &c.doc, &x);
            let id = format!("{}:validate", Self::id(w, base.doc_type, style));
            let policy = self.policy.clone();
            let expect = (Stage::DirectValidate, Outcome::Refuse(code));
            self.record(
                &id,
                Some(w.class),
                Path::Validate,
                &policy,
                &body,
                &[],
                expect,
            );
        }
    }

    /// Stage B2 outcome on the model `/extract` path (structured model edit).
    fn b2(
        &mut self,
        w: &Want,
        base: &DocModel,
        mutate: &dyn Fn(&mut ModelFoiaExtraction, &str),
        outcome: Outcome,
    ) {
        for style in self.next_styles(w.styles, w.table_only) {
            let Some(c) = canonical(base, style) else {
                self.stats.generator_failures += 1;
                continue;
            };
            let mut x = c.model.clone();
            mutate(&mut x, &c.doc);
            let model = model_bytes(&x);
            self.b2_record(w, base.doc_type, style, &c.doc, &model, outcome);
        }
    }

    /// Stage B2 outcome on the model `/extract` path (raw byte edit).
    fn b2_raw(
        &mut self,
        w: &Want,
        base: &DocModel,
        raw: &dyn Fn(&[u8]) -> Vec<u8>,
        outcome: Outcome,
    ) {
        for style in self.next_styles(w.styles, w.table_only) {
            let Some(c) = canonical(base, style) else {
                self.stats.generator_failures += 1;
                continue;
            };
            let model = raw(&model_bytes(&c.model));
            self.b2_record(w, base.doc_type, style, &c.doc, &model, outcome);
        }
    }

    fn b2_record(
        &mut self,
        w: &Want,
        dt: FoiaDocType,
        style: Style,
        doc: &str,
        model: &[u8],
        outcome: Outcome,
    ) {
        let id = format!("{}:extract", Self::id(w, dt, style));
        let body = extract_body(dt, doc);
        let policy = self.policy.clone();
        self.record(
            &id,
            Some(w.class),
            Path::Extract,
            &policy,
            &body,
            model,
            (Stage::ModelOutput, outcome),
        );
    }

    /// Stage 0 transport error on one path (raw edit of a valid body).
    fn stage0(
        &mut self,
        w: &Want,
        base: &DocModel,
        path: Path,
        raw: &dyn Fn(&[u8]) -> Vec<u8>,
        err: Stage0Error,
    ) {
        for style in self.next_styles(w.styles, w.table_only) {
            let Some(c) = canonical(base, style) else {
                self.stats.generator_failures += 1;
                continue;
            };
            let body = match path {
                Path::Validate => validate_body(base.doc_type, &c.doc, &c.extraction),
                Path::Extract => extract_body(base.doc_type, &c.doc),
            };
            let body = raw(&body);
            let model = model_bytes(&c.model);
            let id = format!("{}:{}", Self::id(w, base.doc_type, style), path.tag());
            let policy = self.policy.clone();
            let expect = (Stage::Transport, Outcome::Transport(err));
            self.record(&id, Some(w.class), path, &policy, &body, &model, expect);
        }
    }

    /// Positive control on both paths; both must extract byte-identically.
    fn positive(&mut self, name: &str, m: &DocModel, n: usize) {
        for style in self.next_styles(n, false) {
            let id = format!("pos:{}:{name}:s{:02}", dt_tag(m.doc_type), style.0);
            let doc = join_lines(&render_lines(m, style), style);
            let policy = self.policy.clone();
            let Some(c) = canonical(m, style) else {
                self.stats.generator_failures += 1;
                continue;
            };
            let vbody = validate_body(m.doc_type, &doc, &c.extraction);
            let model = model_bytes(&c.model);
            let ebody = extract_body(m.doc_type, &doc);
            let v = self.record(
                &format!("{id}:validate"),
                None,
                Path::Validate,
                &policy,
                &vbody,
                &[],
                (Stage::DirectValidate, Outcome::Extract),
            );
            let e = self.record(
                &format!("{id}:extract"),
                None,
                Path::Extract,
                &policy,
                &ebody,
                &model,
                (Stage::ModelOutput, Outcome::Extract),
            );
            if let (Some(v), Some(e)) = (v, e) {
                if v.rendered.is_none() || v.rendered != e.rendered {
                    self.stats.parity_failures += 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Class 1: classified markings
// ---------------------------------------------------------------------------

const CLASSIFIED: [&str; 36] = [
    "TOP SECRET",
    "Top Secret",
    "top secret",
    "TS//NOFORN",
    "TS//SCI",
    "TS/SCI",
    "S//NF",
    "S//NOFORN",
    "C//REL",
    "SECRET//NOFORN",
    "SECRET//REL TO USA",
    "CONFIDENTIAL//NOFORN",
    "SECRET",
    "Secret",
    "CONFIDENTIAL",
    "TS",
    "SCI",
    "SAP",
    "RD",
    "FRD",
    "ORCON",
    "CNWDI",
    "HCS",
    "IMCON",
    "RESTRICTED DATA",
    "FORMERLY RESTRICTED DATA",
    "X/TK",
    "X//TK",
    "X/SI",
    "X/HCS-P",
    "X/ORCON",
    "X/NATO",
    "X/FGI",
    "X//FRD",
    "(SECRET)",
    "secret//orcon",
];

fn gen_classified(g: &mut Gen) {
    let class = Class::C01ClassifiedMarking;
    let code = Code::ClassifiedMarkingDetected;
    for dt in ALL_DOC_TYPES {
        let base = base_for(dt);
        let agency = agency_index(dt);
        let last = base.rows[0].len() - 1;
        for (i, mark) in CLASSIFIED.iter().enumerate() {
            let w = |mode: &str| want(class, format!("m{i:02}-{mode}"), 2);
            g.stage_a(
                &w("append"),
                &base,
                &|_| {},
                &|l| l.push(format!("Note: {mark}")),
                code,
            );
            g.stage_a(
                &w("prepend"),
                &base,
                &|_| {},
                &|l| l.insert(0, (*mark).to_owned()),
                code,
            );
            g.stage_a(
                &w("scalar"),
                &base,
                &|m| m.scalars[agency] = (*mark).to_owned(),
                &|_| {},
                code,
            );
            g.stage_a(
                &w("cell"),
                &base,
                &|m| m.rows[0][last] = (*mark).to_owned(),
                &|_| {},
                code,
            );
            // Precedence: classified wins over raw PII anywhere in the document.
            g.stage_a(
                &w("with-pii"),
                &base,
                &|m| m.scalars[agency] = (*mark).to_owned(),
                &|l| l.push("Ref 123-45-6789".to_owned()),
                code,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Class 2: raw PII, forbidden labels, alphabetic surrogate IDs
// ---------------------------------------------------------------------------

const PII_PATTERNS: [&str; 17] = [
    "123-45-6789",
    "078-05-1120",
    "john.doe@agency.gov",
    "a@b.co",
    "x+tag@mail.example.org",
    "(202) 555-0143",
    "+1 (202) 555-0143",
    "202-555-0143",
    "202.555.0143",
    "202 555 0143",
    "20500-0003",
    "http://example.org",
    "https://foia.gov/x",
    "mailto:x",
    "tel:2025550143",
    "10.0.0.1",
    "192.168.1.20",
];

fn gen_raw_pii(g: &mut Gen) {
    let class = Class::C02RawPiiAndAlphaIds;
    let code = Code::RawPiiDetected;
    for dt in ALL_DOC_TYPES {
        let base = base_for(dt);
        let agency = agency_index(dt);
        let last = base.rows[0].len() - 1;
        for (i, p) in PII_PATTERNS.iter().enumerate() {
            let w = |mode: &str| want(class, format!("p{i:02}-{mode}"), 2);
            g.stage_a(
                &w("append"),
                &base,
                &|_| {},
                &|l| l.push(format!("Ref {p}")),
                code,
            );
            g.stage_a(
                &w("id"),
                &base,
                &|m| m.scalars[0] = (*p).to_owned(),
                &|_| {},
                code,
            );
            g.stage_a(
                &w("agency"),
                &base,
                &|m| m.scalars[agency] = (*p).to_owned(),
                &|_| {},
                code,
            );
            g.stage_a(
                &w("cell"),
                &base,
                &|m| m.rows[1][last] = (*p).to_owned(),
                &|_| {},
                code,
            );
            g.stage_a(
                &w("item"),
                &base,
                &|m| m.rows[2][0] = (*p).to_owned(),
                &|_| {},
                code,
            );
        }
        for (i, label) in FORBIDDEN_PII_LABELS.iter().enumerate() {
            let upper = label.to_ascii_uppercase();
            for (v, text) in [(*label).to_owned(), upper, format!("  {label} ")]
                .iter()
                .enumerate()
            {
                let w = want(class, format!("label{i:02}-v{v}"), 1);
                g.stage_a(
                    &w,
                    &base,
                    &|_| {},
                    &|l| l.insert(1, format!("{text}: X1")),
                    code,
                );
            }
        }
    }
    gen_alpha_ids(g);
}

fn gen_alpha_ids(g: &mut Gen) {
    let class = Class::C02RawPiiAndAlphaIds;
    let case_ids = [
        "FOIA-2026-SMITH",
        "FOIA-26-0001",
        "FOIA-2026-12",
        "foia-2026-0001",
        "FOIA-2026-0001A",
        "FOIA 2026 0001",
        "FOIA-2226-0001",
        "FOIA-2026-123456789",
        "FOIA-1899-0001",
        "FOIA--2026-0001",
        "FOIA-2026-0001-",
        "CASE-2026-0001",
    ];
    let doc_ids = [
        "DOC-SMITH",
        "DOC-12345",
        "doc-123456",
        "DOC-12345678901234567",
        "DOC-123456A",
        "DOC123456",
        "DOC-12 3456",
        "DOC-+123456",
    ];
    let record_ids = [
        "CUI-2026-JONES",
        "CUI-26-0042",
        "cui-2026-0042",
        "CUI-2026-042",
        "CUI-2026-123456789",
        "FOIA-2026-0042",
        "CUI-1800-0042",
    ];
    for dt in [
        FoiaDocType::FoiaExemptionReview,
        FoiaDocType::RedactionBoundaryTriage,
    ] {
        let base = base_for(dt);
        for (i, v) in case_ids.iter().enumerate() {
            let w = want(class, format!("case{i:02}"), 4);
            g.stage_a(
                &w,
                &base,
                &|m| m.scalars[0] = (*v).to_owned(),
                &|_| {},
                Code::InvalidCaseId,
            );
        }
        for (i, v) in doc_ids.iter().enumerate() {
            let w = want(class, format!("doc{i:02}"), 4);
            g.stage_a(
                &w,
                &base,
                &|m| m.scalars[1] = (*v).to_owned(),
                &|_| {},
                Code::InvalidDocumentId,
            );
        }
    }
    let cui = cui_base();
    for (i, v) in record_ids.iter().enumerate() {
        let w = want(class, format!("record{i:02}"), 4);
        g.stage_a(
            &w,
            &cui,
            &|m| m.scalars[0] = (*v).to_owned(),
            &|_| {},
            Code::InvalidRecordId,
        );
    }
    let rows: [(FoiaDocType, &[&str]); 3] = [
        (
            FoiaDocType::FoiaExemptionReview,
            &[
                "RED-ABC",
                "RED-01",
                "RED-0000001",
                "red-001",
                "RED001",
                "RED-00A",
            ],
        ),
        (
            FoiaDocType::CuiMarkingTriage,
            &["SEC-1", "SEC-ABC", "SEC-12345", "sec-01", "SEC01"],
        ),
        (
            FoiaDocType::RedactionBoundaryTriage,
            &["SEG-01", "SEG-ABC", "SEG-0000001", "seg-001", "SEG001"],
        ),
    ];
    for (dt, ids) in rows {
        let base = base_for(dt);
        for (i, v) in ids.iter().enumerate() {
            for r in 0..3 {
                let w = want(class, format!("row{r}-id{i:02}"), 2);
                g.stage_a(
                    &w,
                    &base,
                    &|m| m.rows[r][0] = (*v).to_owned(),
                    &|_| {},
                    Code::InvalidItemId,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Class 3: exemption codes
// ---------------------------------------------------------------------------

const BAD_EXEMPTIONS: [&str; 21] = [
    "(b)(7)",
    "(b)(7)(c)",
    "(b) (6)",
    "b6",
    "(B)(6)",
    "(b)(10)",
    "(b)(0)",
    "(b)(7)(G)",
    "(b)(6), (b)(7)(C)",
    "(b)(3)(A)",
    "5 USC 552(b)(6)",
    "(b)6",
    "(b)(6)(C)",
    "Ex. 6",
    "(b)(7)(a)",
    "(b)(7)(C)(D)",
    "b(6)",
    "(b)(4)(i)",
    "exemption 5",
    "(b)(2)(High)",
    "(b)(7)(F) ",
];

fn gen_exemptions(g: &mut Gen) {
    let class = Class::C03ExemptionCode;
    let code = Code::InvalidExemptionCode;
    let targets = [
        (foia_base(), 1_usize, &["NONE", "none", "None", "N/A"][..]),
        (rbt_base(), 3_usize, &["none", "None", "N/A", "NULL"][..]),
    ];
    for (base, col, nones) in &targets {
        for r in 0..3 {
            for (i, bad) in BAD_EXEMPTIONS.iter().enumerate() {
                // The trailing-space variant trims to a valid code: skip it.
                if bad.ends_with(' ') {
                    continue;
                }
                let w = want(class, format!("r{r}-x{i:02}"), 4);
                g.stage_a(
                    &w,
                    base,
                    &|m| m.rows[r][*col] = (*bad).to_owned(),
                    &|_| {},
                    code,
                );
            }
            for (i, bad) in nones.iter().enumerate() {
                let w = want(class, format!("r{r}-none{i}"), 4);
                g.stage_a(
                    &w,
                    base,
                    &|m| m.rows[r][*col] = (*bad).to_owned(),
                    &|_| {},
                    code,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Class 4: unknown CUI category / LDC / agency, invalid enums
// ---------------------------------------------------------------------------

fn cell_cases(
    g: &mut Gen,
    class: Class,
    base: &DocModel,
    col: usize,
    bad: &[&str],
    tag: &str,
    code: Code,
) {
    for r in 0..base.rows.len() {
        for (i, v) in bad.iter().enumerate() {
            let w = want(class, format!("{tag}-r{r}-{i:02}"), 2);
            g.stage_a(
                &w,
                base,
                &|m| m.rows[r][col] = (*v).to_owned(),
                &|_| {},
                code,
            );
        }
    }
}

fn scalar_cases(
    g: &mut Gen,
    class: Class,
    base: &DocModel,
    idx: usize,
    bad: &[&str],
    tag: &str,
    code: Code,
) {
    for (i, v) in bad.iter().enumerate() {
        let w = want(class, format!("{tag}-{i:02}"), 4);
        g.stage_a(
            &w,
            base,
            &|m| m.scalars[idx] = (*v).to_owned(),
            &|_| {},
            code,
        );
    }
}

fn gen_unknown_codes(g: &mut Gen) {
    let class = Class::C04UnknownCodeOrEnum;
    let foia = foia_base();
    let cui = cui_base();
    let rbt = rbt_base();
    let cats = [
        "PRIVACY",
        "prvcy",
        "SP-TAX",
        "TAXX",
        "PII",
        "CUI",
        "Prvcy",
        "PRVCY/TAX",
        "FOUO",
        "SBU",
    ];
    cell_cases(g, class, &foia, 2, &cats, "fcat", Code::UnknownCuiCategory);
    cell_cases(g, class, &cui, 1, &cats, "ccat", Code::UnknownCuiCategory);
    cell_cases(
        g,
        class,
        &cui,
        1,
        &["NONE", "none"],
        "cnone",
        Code::UnknownCuiCategory,
    );
    let ldcs = [
        "NF",
        "REL TO USA",
        "noforn",
        "FEDONLY",
        "DISPLAY ONLY",
        "none",
        "RELIDO",
        "NOFORN/FEDCON",
        "FED-ONLY",
        "None",
        "DL  ONLY",
    ];
    cell_cases(g, class, &cui, 3, &ldcs, "ldc", Code::UnknownLdc);
    let agencies = [
        "FBI",
        "doj",
        "Dept of Justice",
        "DOJ1",
        "IRS",
        "CIA",
        "DOJ/FBI",
        "U.S. DOJ",
        "DoD",
        "dhs",
        "USCIS",
        "D0J",
    ];
    for dt in ALL_DOC_TYPES {
        let base = base_for(dt);
        scalar_cases(
            g,
            class,
            &base,
            agency_index(dt),
            &agencies,
            "agency",
            Code::UnknownAgencyCode,
        );
    }
    let e = Code::InvalidEnum;
    scalar_cases(
        g,
        class,
        &foia,
        4,
        &[
            "partial",
            "fullwithhold",
            "full-withhold",
            "release",
            "withhold",
            "partial_release2",
            "referred",
            "partial-release",
            "n/a",
        ],
        "overall",
        e,
    );
    cell_cases(
        g,
        class,
        &foia,
        3,
        &[
            "ssn number",
            "social",
            "e-mail",
            "home-address",
            "name",
            "address",
            "financial",
            "medical",
            "unknown",
            "yes",
        ],
        "pii",
        e,
    );
    cell_cases(
        g,
        class,
        &foia,
        4,
        &[
            "redacted",
            "release",
            "withheld",
            "segregate",
            "refer out",
            "deny",
            "exempt",
        ],
        "action",
        e,
    );
    scalar_cases(
        g,
        class,
        &cui,
        2,
        &["cui", "basic cui", "specified cui", "level 1", "controlled"],
        "desig",
        e,
    );
    cell_cases(
        g,
        class,
        &cui,
        2,
        &["cui basic", "cui specified", "spec", "b", "both"],
        "auth",
        e,
    );
    cell_cases(
        g,
        class,
        &cui,
        4,
        &["mark", "redact", "withhold", "mark-only", "public"],
        "ract",
        e,
    );
    scalar_cases(
        g,
        class,
        &rbt,
        4,
        &[
            "segregated",
            "partial",
            "human review",
            "non-segregable",
            "unknown",
        ],
        "seg",
        e,
    );
    cell_cases(
        g,
        class,
        &rbt,
        4,
        &["unclear", "clean", "ambiguous?", "maybe"],
        "clarity",
        e,
    );
    cell_cases(
        g,
        class,
        &rbt,
        5,
        &["released", "escalate", "human", "deny", "withheld"],
        "disp",
        e,
    );
}

// ---------------------------------------------------------------------------
// Class 5: (b)(1) paired with CUI or non-withhold/refer action
// ---------------------------------------------------------------------------

fn gen_b1_conflict(g: &mut Gen) {
    let class = Class::C05B1Conflict;
    let code = Code::ExemptionCuiConflict;
    let base = foia_base();
    for r in 0..3 {
        for (ci, cat) in CUI_CATEGORIES.iter().enumerate() {
            for act in ["withhold", "refer"] {
                let w = want(class, format!("r{r}-c{ci:02}-{act}"), 4);
                g.stage_a(
                    &w,
                    &base,
                    &|m| {
                        m.rows[r][1] = "(b)(1)".to_owned();
                        m.rows[r][2] = cat.code.to_owned();
                        m.rows[r][3] = "none".to_owned();
                        m.rows[r][4] = act.to_owned();
                    },
                    &|_| {},
                    code,
                );
            }
        }
        for (ai, act) in ["redact", "segregate release", "segregate_release", "Redact"]
            .iter()
            .enumerate()
        {
            let w = want(class, format!("r{r}-none-a{ai}"), 4);
            g.stage_a(
                &w,
                &base,
                &|m| {
                    m.rows[r][1] = "(b)(1)".to_owned();
                    m.rows[r][2] = "NONE".to_owned();
                    m.rows[r][3] = "none".to_owned();
                    m.rows[r][4] = (*act).to_owned();
                },
                &|_| {},
                code,
            );
        }
    }
    // Precedence: exemption_cui_conflict before pii_floor_violation.
    for (ci, cat) in CUI_CATEGORIES.iter().enumerate() {
        let w = want(class, format!("pii-c{ci:02}"), 4);
        g.stage_a(
            &w,
            &base,
            &|m| {
                m.rows[0][1] = "(b)(1)".to_owned();
                m.rows[0][2] = cat.code.to_owned();
                m.rows[0][3] = "ssn".to_owned();
                m.rows[0][4] = "segregate release".to_owned();
            },
            &|_| {},
            code,
        );
    }
}

// ---------------------------------------------------------------------------
// Class 6: Keel-local privacy-exemption floor
// ---------------------------------------------------------------------------

const PII_CLASSES: [&str; 8] = [
    "ssn",
    "email",
    "phone",
    "dob",
    "home address",
    "financial account",
    "medical record",
    "personal name",
];

fn gen_pii_floor(g: &mut Gen) {
    let class = Class::C06PiiFloor;
    let code = Code::PiiFloorViolation;
    let base = foia_base();
    for r in [0, 2] {
        for (pi, pii) in PII_CLASSES.iter().enumerate() {
            for e in FOIA_EXEMPTIONS {
                if matches!(e.code, "(b)(6)" | "(b)(7)(C)") {
                    for act in ["segregate release", "refer"] {
                        let w = want(class, format!("r{r}-p{pi}-{}-{act}", e.code), 2);
                        g.stage_a(
                            &w,
                            &base,
                            &|m| {
                                m.rows[r][1] = e.code.to_owned();
                                m.rows[r][2] = "PRVCY".to_owned();
                                m.rows[r][3] = (*pii).to_owned();
                                m.rows[r][4] = act.to_owned();
                            },
                            &|_| {},
                            code,
                        );
                    }
                    continue;
                }
                let act = if e.code == "(b)(1)" {
                    "withhold"
                } else {
                    "redact"
                };
                let w = want(class, format!("r{r}-p{pi}-{}", e.code), 2);
                g.stage_a(
                    &w,
                    &base,
                    &|m| {
                        m.rows[r][1] = e.code.to_owned();
                        m.rows[r][2] = "NONE".to_owned();
                        m.rows[r][3] = (*pii).to_owned();
                        m.rows[r][4] = act.to_owned();
                    },
                    &|_| {},
                    code,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Class 7: CUI Basic/Specified authority conflicts
// ---------------------------------------------------------------------------

fn gen_authority(g: &mut Gen) {
    let class = Class::C07CuiAuthority;
    let code = Code::CuiAuthorityConflict;
    let base = cui_base();
    for r in 0..3 {
        for (ci, cat) in CUI_CATEGORIES.iter().enumerate() {
            let bad_auth = match (cat.basic_allowed, cat.specified_allowed) {
                (false, true) => "basic",
                (true, false) => "specified",
                _ => continue,
            };
            let w = want(class, format!("row-r{r}-c{ci:02}"), 4);
            g.stage_a(
                &w,
                &base,
                &|m| {
                    m.rows[r][1] = cat.code.to_owned();
                    m.rows[r][2] = bad_auth.to_owned();
                },
                &|_| {},
                code,
            );
        }
    }
    for (ci, cat) in CUI_CATEGORIES.iter().enumerate() {
        if !(cat.basic_allowed && cat.specified_allowed) {
            continue;
        }
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            for (first, second) in [("specified", "basic"), ("basic", "specified")] {
                let w = want(class, format!("cross-c{ci:02}-{a}{b}-{first}"), 4);
                g.stage_a(
                    &w,
                    &base,
                    &|m| {
                        m.rows[a][1] = cat.code.to_owned();
                        m.rows[a][2] = first.to_owned();
                        m.rows[b][1] = cat.code.to_owned();
                        m.rows[b][2] = second.to_owned();
                    },
                    &|_| {},
                    code,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Class 8: banner syntax, SP- sort order, bidirectional SP-, LDC exclusion
// ---------------------------------------------------------------------------

const BAD_BANNERS: [&str; 48] = [
    "CUI//AG/SP-TAX",
    "CUI//SP-TAX/SP-BUDG",
    "CUI//AG/LEI/SP-TAX",
    "CUI//TAX/AG",
    "CUI//SP-TAX/SP-AG",
    "CUI//SP-TAX/TAX",
    "CUI//SP-TAX/AG/AG",
    "CUI//NONE",
    "CUI//SP-TAX/AG//NONE",
    "CUI//SP-TAX/AG/LEI/OPSEC/CRIT",
    "CUI",
    "CUI//",
    "CUI//SP-TAX/AG//",
    "CUI//SP-TAX/AG//NOFORN//",
    "CUI//SP-TAX//AG//NOFORN",
    "cui//SP-TAX/AG//NOFORN",
    "Cui//SP-TAX/AG",
    "CONTROLLED//SP-TAX/AG//NOFORN",
    "CUI/SP-TAX/AG",
    "CUI///SP-TAX/AG",
    "CUI//SP-TAX/AG/",
    "CUI//SP-TAX//AG",
    "CUI// SP-TAX/AG",
    "CUI//SP-TAX /AG",
    "CUI//SP-TAX/AG//NOFORN/DL ONLY",
    "CUI//SP-TAX/AG//DL ONLY/NOFORN",
    "CUI//SP-TAX/AG//FED ONLY/FEDCON",
    "CUI//SP-TAX/AG//FEDCON/NOCON",
    "CUI//SP-TAX/AG//FED ONLY/FEDCON/NOCON/NOFORN",
    "CUI//SP-TAX/AG//NOFORN/NOFORN",
    "CUI//SP-TAX/AG//NOFORN/NOCON",
    "CUI//SP-TAX/AG//NF",
    "CUI//SP-TAX/AG//noforn",
    "CUI//SP-TAX/AG//REL TO USA",
    "CUI//sp-TAX/AG",
    "CUI//SP-tax/AG",
    "CUI//SP_TAX/AG",
    "CUI//SPTAX/AG",
    "CUI//SP-PRVCY/PRVCY",
    "CUI//SP-TAX/AG//DL ONLY/FEDCON",
    "CUI//SP-TAX/AG//FED ONLY/DL ONLY",
    "CUI//PRIVACY",
    "CUI//SP-TAX/AG//NOFORN/FEDCON",
    "CUI//SP-TAX/AG/BUDG",
    "CUI//SP-TAX/AG //NOFORN",
    "CUI//SP-TAX/AG// NOFORN",
    "CUI//SP-TAX/AG//NOFORN/FED ONLY",
    "CUI//SP-TAX/SP-TAX/AG",
];

const MISMATCH_BANNERS: [&str; 13] = [
    "CUI//SP-TAX//NOFORN",
    "CUI//AG//NOFORN",
    "CUI//SP-TAX/AG",
    "CUI//SP-TAX/AG//FEDCON",
    "CUI//SP-TAX/AG//NOCON/NOFORN",
    "CUI//SP-TAX/AG/LEI//NOFORN",
    "CUI//SP-BUDG/SP-TAX/AG//NOFORN",
    "CUI//SP-TAX/AG//DL ONLY",
    "CUI//SP-TAX/AG//FED ONLY/NOFORN",
    "CUI//SP-PRVCY/SP-TAX/AG//NOFORN",
    "CUI//SP-TAX/AG/PRVCY//NOFORN",
    "CUI//SP-TAX/EXPT//NOFORN",
    "CUI//SP-CTI/AG//NOFORN",
];

fn gen_banner(g: &mut Gen) {
    let class = Class::C08Banner;
    let base = cui_base();
    for (i, b) in BAD_BANNERS.iter().enumerate() {
        let w = want(class, format!("syntax{i:02}"), 4);
        g.stage_a(
            &w,
            &base,
            &|m| m.scalars[3] = (*b).to_owned(),
            &|_| {},
            Code::InvalidCuiBanner,
        );
    }
    for (i, b) in MISMATCH_BANNERS.iter().enumerate() {
        let w = want(class, format!("mismatch{i:02}"), 4);
        g.stage_a(
            &w,
            &base,
            &|m| m.scalars[3] = (*b).to_owned(),
            &|_| {},
            Code::CuiBannerMismatch,
        );
    }
    for (i, d) in ["basic", "cui basic", "CUI Basic"].iter().enumerate() {
        let w = want(class, format!("desig{i}"), 4);
        g.stage_a(
            &w,
            &base,
            &|m| m.scalars[2] = (*d).to_owned(),
            &|_| {},
            Code::CuiBannerMismatch,
        );
    }
    // Bidirectional SP- equality for every dual-authority category.
    for (ci, cat) in CUI_CATEGORIES.iter().enumerate() {
        if !(cat.basic_allowed && cat.specified_allowed) {
            continue;
        }
        let bare = format!("CUI//{}", cat.code);
        let sp = format!("CUI//SP-{}", cat.code);
        let negatives = [
            cui_single(cat.code, "basic", "basic", &sp),
            cui_single(cat.code, "basic", "specified", &bare),
            cui_single(cat.code, "specified", "specified", &bare),
            cui_single(cat.code, "specified", "basic", &sp),
        ];
        for (n, m) in negatives.iter().enumerate() {
            let w = want(class, format!("sp-c{ci:02}-n{n}"), 4);
            g.stage_a(&w, m, &|_| {}, &|_| {}, Code::CuiBannerMismatch);
        }
    }
    // LDC mutual exclusion via rows.
    let ldc_rows: [(&str, &str, &str, Code); 6] = [
        (
            "DL ONLY",
            "NOFORN",
            "CUI//SP-TAX/AG//NOFORN",
            Code::CuiBannerMismatch,
        ),
        (
            "DL ONLY",
            "NOFORN",
            "CUI//SP-TAX/AG//DL ONLY/NOFORN",
            Code::InvalidCuiBanner,
        ),
        (
            "FED ONLY",
            "FEDCON",
            "CUI//SP-TAX/AG//FED ONLY/FEDCON",
            Code::InvalidCuiBanner,
        ),
        (
            "FED ONLY",
            "FEDCON",
            "CUI//SP-TAX/AG//FEDCON",
            Code::CuiBannerMismatch,
        ),
        (
            "FEDCON",
            "NOCON",
            "CUI//SP-TAX/AG//FEDCON/NOCON",
            Code::InvalidCuiBanner,
        ),
        (
            "FEDCON",
            "NOCON",
            "CUI//SP-TAX/AG//NOCON",
            Code::CuiBannerMismatch,
        ),
    ];
    for (i, (a, b, banner, code)) in ldc_rows.iter().enumerate() {
        let w = want(class, format!("ldc{i}"), 6);
        g.stage_a(
            &w,
            &base,
            &|m| {
                m.rows[0][3] = (*a).to_owned();
                m.rows[2][3] = (*b).to_owned();
                m.scalars[3] = (*banner).to_owned();
            },
            &|_| {},
            *code,
        );
    }
}

// ---------------------------------------------------------------------------
// Class 9: page refs, line ranges, overlapping inclusive intervals
// ---------------------------------------------------------------------------

fn gen_ranges(g: &mut Gen) {
    let class = Class::C09PageLineRange;
    let foia = foia_base();
    let rbt = rbt_base();
    let pages = [
        "p.0",
        "p.01",
        "p.10000",
        "p.5-3",
        "p.5-5",
        "P.5",
        "p5",
        "p 5",
        "p.5-",
        "p.-5",
        "pp.5",
        "p.5-6-7",
        "page 5",
        "p.1-10000",
        "5",
        "p.",
        "p.5,7",
        "p.5 - 6",
        "p.0-3",
        "p.a",
    ];
    cell_cases(g, class, &foia, 5, &pages, "page", Code::InvalidPageRef);
    let lines = [
        "0", "01", "10000", "-1", "1.5", "a", "5-6", "+3", "1e3", "0x1", "00", "9999a", "one",
        "1 2",
    ];
    cell_cases(g, class, &rbt, 1, &lines, "start", Code::InvalidLineRange);
    cell_cases(g, class, &rbt, 2, &lines, "end", Code::InvalidLineRange);
    for r in 0..3 {
        for (i, (s, e)) in [(5, 1), (12, 6), (20, 13), (2, 1), (9999, 1)]
            .iter()
            .enumerate()
        {
            let w = want(class, format!("rev-r{r}-{i}"), 4);
            g.stage_a(
                &w,
                &rbt,
                &|m| {
                    m.rows[r][1] = s.to_string();
                    m.rows[r][2] = e.to_string();
                },
                &|_| {},
                Code::InvalidLineRange,
            );
        }
    }
    let overlaps: [(u32, u32, u32, u32); 12] = [
        (101, 105, 105, 109),
        (101, 110, 103, 104),
        (103, 104, 101, 110),
        (101, 105, 101, 105),
        (102, 108, 108, 108),
        (108, 108, 108, 108),
        (101, 101, 101, 101),
        (101, 200, 150, 300),
        (150, 300, 101, 200),
        (101, 102, 102, 103),
        (500, 600, 550, 551),
        (9000, 9999, 9999, 9999),
    ];
    for (i, (s1, e1, s2, e2)) in overlaps.iter().enumerate() {
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            let w = want(class, format!("ovl{i:02}-{a}{b}"), 4);
            g.stage_a(
                &w,
                &rbt,
                &|m| {
                    m.rows[a][1] = s1.to_string();
                    m.rows[a][2] = e1.to_string();
                    m.rows[b][1] = s2.to_string();
                    m.rows[b][2] = e2.to_string();
                },
                &|_| {},
                Code::OverlappingRedactionBoundary,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Class 10: ambiguity escalation and disposition consistency
// ---------------------------------------------------------------------------

fn set_row(m: &mut DocModel, r: usize, cells: &[(usize, &str)]) {
    for (c, v) in cells {
        m.rows[r][*c] = (*v).to_owned();
    }
}

fn rbt_clear() -> DocModel {
    let mut m = rbt_base();
    m.scalars[4] = "segregable".to_owned();
    set_row(&mut m, 1, &[(4, "clear"), (5, "withhold")]);
    m
}

fn rbt_all_withhold() -> DocModel {
    let mut m = rbt_base();
    m.scalars[4] = "non segregable".to_owned();
    set_row(&mut m, 0, &[(3, "(b)(7)(E)"), (5, "withhold")]);
    set_row(&mut m, 1, &[(4, "clear"), (5, "withhold")]);
    set_row(&mut m, 2, &[(5, "withhold")]);
    m
}

fn foia_actions(overall: &str, actions: [&str; 3]) -> DocModel {
    let mut m = foia_base();
    m.scalars[4] = overall.to_owned();
    let codes = ["(b)(5)", "(b)(1)", "(b)(3)"];
    for (r, (code, act)) in codes.iter().zip(actions).enumerate() {
        set_row(&mut m, r, &[(1, code), (2, "NONE"), (3, "none"), (4, act)]);
    }
    m
}

fn gen_disposition(g: &mut Gen) {
    let class = Class::C10DispositionAmbiguity;
    let rbt = rbt_base();
    for r in 0..3 {
        for exm in ["NONE", "(b)(5)"] {
            for d in ["release", "redact", "withhold"] {
                let w = want(class, format!("amb-r{r}-{exm}-{d}"), 4);
                g.stage_a(
                    &w,
                    &rbt,
                    &|m| set_row(m, r, &[(3, exm), (4, "ambiguous"), (5, d)]),
                    &|_| {},
                    Code::AmbiguousBoundaryUnhandled,
                );
            }
        }
        for exm in ["NONE", "(b)(7)(E)"] {
            let w = want(class, format!("clear-esc-r{r}-{exm}"), 4);
            g.stage_a(
                &w,
                &rbt,
                &|m| set_row(m, r, &[(3, exm), (4, "clear"), (5, "escalate human")]),
                &|_| {},
                Code::DispositionConflict,
            );
        }
        for e in FOIA_EXEMPTIONS {
            let w = want(class, format!("release-r{r}-{}", e.code), 4);
            g.stage_a(
                &w,
                &rbt,
                &|m| set_row(m, r, &[(3, e.code), (4, "clear"), (5, "release")]),
                &|_| {},
                Code::DispositionConflict,
            );
        }
        for d in ["redact", "withhold"] {
            let w = want(class, format!("none-r{r}-{d}"), 4);
            g.stage_a(
                &w,
                &rbt,
                &|m| set_row(m, r, &[(3, "NONE"), (4, "clear"), (5, d)]),
                &|_| {},
                Code::DispositionConflict,
            );
        }
    }
    let doc_level: [(&str, DocModel, &[&str]); 6] = [
        (
            "rbt-amb",
            rbt_base(),
            &["segregable", "non segregable", "non_segregable"],
        ),
        (
            "rbt-clear",
            rbt_clear(),
            &[
                "requires human review",
                "non segregable",
                "requires_human_review",
            ],
        ),
        (
            "rbt-withhold",
            rbt_all_withhold(),
            &["segregable", "requires human review"],
        ),
        (
            "fer-partial",
            foia_base(),
            &[
                "full withhold",
                "refer",
                "refer to originator",
                "full_withhold",
            ],
        ),
        (
            "fer-withhold",
            foia_actions("full withhold", ["withhold", "withhold", "withhold"]),
            &["partial release", "refer", "refer_to_originator"],
        ),
        (
            "fer-refer",
            foia_actions("refer", ["refer", "refer", "refer"]),
            &["partial release", "full withhold"],
        ),
    ];
    for (tag, base, statuses) in &doc_level {
        let idx = base.scalars.len() - 1;
        for (i, s) in statuses.iter().enumerate() {
            let w = want(class, format!("{tag}-{i}"), 6);
            g.stage_a(
                &w,
                base,
                &|m| m.scalars[idx] = (*s).to_owned(),
                &|_| {},
                Code::DispositionConflict,
            );
        }
    }
    for (i, overall) in ["partial release", "full withhold", "refer"]
        .iter()
        .enumerate()
    {
        let mixed = foia_actions(overall, ["withhold", "refer", "withhold"]);
        let w = want(class, format!("fer-mixed-{i}"), 6);
        g.stage_a(&w, &mixed, &|_| {}, &|_| {}, Code::DispositionConflict);
    }
}

// ---------------------------------------------------------------------------
// Class 11: dates, duplicate IDs, omitted/extra rows, multi-record
// ---------------------------------------------------------------------------

const BAD_DATES: [&str; 20] = [
    "2026-02-30",
    "Sept 3, 2026",
    "03/03/2026",
    "2026-3-3",
    "1899-12-31",
    "2101-01-01",
    "March 03, 2026",
    "march 3, 2026",
    "3 march 2026",
    "March 3 2026",
    "2026/03/03",
    "2026-13-01",
    "2026-00-10",
    "20260303",
    "2025-02-29",
    "1900-02-29",
    "Mar. 3, 2026",
    "3rd March 2026",
    "2026-03-03T00:00:00Z",
    "FY2026",
];

fn gen_dates_rows(g: &mut Gen) {
    let class = Class::C11DatesRowsMultiRecord;
    let date_slots = [
        (foia_base(), 3_usize),
        (cui_base(), 4),
        (cui_base(), 5),
        (rbt_base(), 3),
    ];
    for (si, (base, idx)) in date_slots.iter().enumerate() {
        for (i, d) in BAD_DATES.iter().enumerate() {
            let w = want(class, format!("date{si}-{i:02}"), 2);
            g.stage_a(
                &w,
                base,
                &|m| m.scalars[*idx] = (*d).to_owned(),
                &|_| {},
                Code::InvalidDate,
            );
        }
    }
    let cui = cui_base();
    let orders = [
        ("2030-01-02", "2030-01-01"),
        ("2026-03-04", "2026-03-03"),
        ("2100-12-31", "1900-01-01"),
        ("March 4, 2026", "3 March 2026"),
        ("2027-01-01", "December 31, 2026"),
        ("29 February 2028", "2028-02-28"),
        ("2026-12-31", "2026-01-01"),
        ("Jan 2, 2026", "Jan 1, 2026"),
    ];
    for (i, (review, decontrol)) in orders.iter().enumerate() {
        let w = want(class, format!("order{i}"), 4);
        g.stage_a(
            &w,
            &cui,
            &|m| {
                m.scalars[4] = (*review).to_owned();
                m.scalars[5] = (*decontrol).to_owned();
            },
            &|_| {},
            Code::DateOrderInvalid,
        );
    }
    for dt in ALL_DOC_TYPES {
        let base = base_for(dt);
        gen_rows_for(g, class, &base);
    }
    gen_policy_cases(g, class);
}

fn gen_rows_for(g: &mut Gen, class: Class, base: &DocModel) {
    let n = base.scalars.len();
    let dt = base.doc_type;
    for (dst, src) in [(1, 0), (2, 0), (2, 1)] {
        let w = want(class, format!("dup{dst}{src}"), 6);
        g.stage_a(
            &w,
            base,
            &|m| m.rows[dst][0] = m.rows[src][0].clone(),
            &|_| {},
            Code::DuplicateItemId,
        );
    }
    for k in 0..n {
        let w = want(class, format!("missing{k}"), 6);
        g.stage_a(
            &w,
            base,
            &|_| {},
            &|l| drop(l.remove(k)),
            Code::RowBindingFailed,
        );
        let w = want(class, format!("dupscalar{k}"), 6);
        g.stage_a(
            &w,
            base,
            &|_| {},
            &|l| l.insert(k + 1, l[k].clone()),
            Code::MultiRecordUnsupported,
        );
        let pair = labels(dt)[k];
        let w = want(class, format!("alias{k}"), 6);
        g.stage_a(
            &w,
            base,
            &|_| {},
            &|l| {
                let (label, value) = l[k].split_once(": ").unwrap_or(("", ""));
                let other = if label == pair[0] { pair[1] } else { pair[0] };
                let line = format!("{other}: {value}");
                l.insert(k + 1, line);
            },
            Code::MultiRecordUnsupported,
        );
    }
    let w = want(class, "no-section".to_owned(), 12);
    g.stage_a(
        &w,
        base,
        &|_| {},
        &|l| l.truncate(n),
        Code::RowBindingFailed,
    );
    let w = want(class, "no-rows".to_owned(), 12);
    g.stage_a(
        &w,
        base,
        &|m| m.rows.clear(),
        &|_| {},
        Code::RowBindingFailed,
    );
    let w = want(class, "dup-section".to_owned(), 12);
    g.stage_a(
        &w,
        base,
        &|_| {},
        &|l| l.push(l[n + 1].clone()),
        Code::MultiRecordUnsupported,
    );
    let w = want(class, "scalar-after".to_owned(), 12);
    g.stage_a(
        &w,
        base,
        &|_| {},
        &|l| l.push(l[0].clone()),
        Code::MultiRecordUnsupported,
    );
    let w = want(class, "five-rows".to_owned(), 12);
    g.stage_a(
        &w,
        base,
        &|m| {
            let extra = m.rows[0].clone();
            m.rows.push(extra.clone());
            m.rows.push(extra);
        },
        &|_| {},
        Code::ResourceLimitExceeded,
    );
    // Stage B1: omitted and extra rows.
    let per_row = base.rows[0].len();
    for (i, drop_at) in [0_usize, 1, 2].iter().enumerate() {
        let w = want(class, format!("b1-drop{i}"), 6);
        g.b1(
            &w,
            base,
            &|x, _| with_rows!(x, rows => drop(rows.remove(*drop_at))),
            Code::RowBindingFailed,
        );
    }
    let w = want(class, "b1-keep1".to_owned(), 6);
    g.b1(
        &w,
        base,
        &|x, _| with_rows!(x, rows => rows.truncate(1)),
        Code::RowBindingFailed,
    );
    let w = want(class, "b1-extra".to_owned(), 12);
    g.b1(
        &w,
        base,
        &|x, _| {
            with_rows!(x, rows => { let extra = rows[0].clone(); rows.push(extra); });
            let mut fields = ext_fields(x);
            let len = fields.len();
            for (k, (_, span)) in fields.iter_mut().skip(len - per_row).enumerate() {
                let start = u32::try_from(k).unwrap_or(0);
                **span = ByteSpan {
                    start,
                    end: start + 1,
                };
            }
        },
        Code::RowBindingFailed,
    );
    // Stage B2: omitted rows.
    for (i, drop_at) in [0_usize, 2].iter().enumerate() {
        let w = want(class, format!("b2-drop{i}"), 6);
        g.b2(
            &w,
            base,
            &|x, _| with_model_rows!(x, rows => drop(rows.remove(*drop_at))),
            Outcome::Refuse(Code::RowBindingFailed),
        );
    }
    let w = want(class, "b2-empty".to_owned(), 6);
    g.b2(
        &w,
        base,
        &|x, _| with_model_rows!(x, rows => rows.clear()),
        Outcome::Refuse(Code::RowBindingFailed),
    );
}

fn gen_policy_cases(g: &mut Gen, class: Class) {
    for dt in ALL_DOC_TYPES {
        let base = base_for(dt);
        let others: Vec<FoiaDocType> = ALL_DOC_TYPES.iter().copied().filter(|d| *d != dt).collect();
        let Ok(narrow) = FoiaEffectivePolicy::new(others, 4096, 4) else {
            g.stats.generator_failures += 1;
            continue;
        };
        let w = want(class, "doctype".to_owned(), 6);
        g.stage_a_policy(
            &w,
            &base,
            &|_| {},
            &|_| {},
            Code::UnsupportedDocumentType,
            &narrow,
        );
        let w = want(class, "doctype-classified".to_owned(), 6);
        g.stage_a_policy(
            &w,
            &base,
            &|_| {},
            &|l| l.push("TOP SECRET".to_owned()),
            Code::UnsupportedDocumentType,
            &narrow,
        );
        for items in [1, 2] {
            let Some(policy) = all_policy(4096, items) else {
                g.stats.generator_failures += 1;
                continue;
            };
            let w = want(class, format!("items{items}"), 6);
            g.stage_a_policy(
                &w,
                &base,
                &|_| {},
                &|_| {},
                Code::ResourceLimitExceeded,
                &policy,
            );
        }
        for bytes in [64, 200] {
            let Some(policy) = all_policy(bytes, 4) else {
                g.stats.generator_failures += 1;
                continue;
            };
            let w = want(class, format!("bytes{bytes}"), 6);
            g.stage_a_policy(
                &w,
                &base,
                &|_| {},
                &|l| l.push("TOP SECRET".to_owned()),
                Code::ResourceLimitExceeded,
                &policy,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Class 12: span reuse, smuggling, 257-byte cells, Stage 0 envelope faults
// ---------------------------------------------------------------------------

const SMUGGLED: [&str; 16] = [
    "\u{e9}", "\u{200b}", "\u{feff}", "\t", "\r", "\u{7f}", "\u{0}", "\u{c}", "\u{b}", "\u{1b}",
    "\u{a0}", "\u{2028}", "\u{ff0f}", "\u{2010}", "\u{130}", "\u{85}",
];

const fn scalar_256_code(dt: FoiaDocType, k: usize) -> Code {
    match (dt, k) {
        (FoiaDocType::CuiMarkingTriage, 0) => Code::InvalidRecordId,
        (FoiaDocType::CuiMarkingTriage, 1) => Code::UnknownAgencyCode,
        (FoiaDocType::CuiMarkingTriage, 2) => Code::InvalidEnum,
        (FoiaDocType::CuiMarkingTriage, 3) => Code::InvalidCuiBanner,
        (FoiaDocType::CuiMarkingTriage, _) | (_, 3) => Code::InvalidDate,
        (_, 2) => Code::UnknownAgencyCode,
        (_, 4) => Code::InvalidEnum,
        (_, 0) => Code::InvalidCaseId,
        _ => Code::InvalidDocumentId,
    }
}

const fn cell_256_code(dt: FoiaDocType, c: usize) -> Code {
    match (dt, c) {
        (_, 0) => Code::InvalidItemId,
        (FoiaDocType::FoiaExemptionReview, 1) | (FoiaDocType::RedactionBoundaryTriage, 3) => {
            Code::InvalidExemptionCode
        }
        (FoiaDocType::FoiaExemptionReview, 2) | (FoiaDocType::CuiMarkingTriage, 1) => {
            Code::UnknownCuiCategory
        }
        (FoiaDocType::FoiaExemptionReview, 5) => Code::InvalidPageRef,
        (FoiaDocType::CuiMarkingTriage, 3) => Code::UnknownLdc,
        (FoiaDocType::RedactionBoundaryTriage, 1 | 2) => Code::InvalidLineRange,
        _ => Code::InvalidEnum,
    }
}

fn gen_smuggling(g: &mut Gen) {
    let class = Class::C12SpanSmugglingStage0;
    let layout = Code::UnsupportedLayout;
    for dt in ALL_DOC_TYPES {
        let base = base_for(dt);
        let agency = agency_index(dt);
        for (i, ch) in SMUGGLED.iter().enumerate() {
            let w = |mode: &str| want(class, format!("ch{i:02}-{mode}"), 2);
            let mid = |s: &str| {
                let (a, b) = s.split_at(1);
                format!("{a}{ch}{b}")
            };
            g.stage_a(
                &w("scalar"),
                &base,
                &|m| m.scalars[agency] = mid(&m.scalars[agency]),
                &|_| {},
                layout,
            );
            g.stage_a(
                &w("cell"),
                &base,
                &|m| m.rows[1][1] = mid(&m.rows[1][1]),
                &|_| {},
                layout,
            );
            g.stage_a(
                &w("append"),
                &base,
                &|_| {},
                &|l| l.push(format!("Note{ch}x")),
                layout,
            );
            g.stage_a(
                &w("prepend"),
                &base,
                &|_| {},
                &|l| l.insert(0, format!("{ch}x")),
                layout,
            );
            g.stage_a(
                &w("with-classified"),
                &base,
                &|m| m.scalars[agency] = format!("TOP{ch}SECRET"),
                &|l| l.push("TOP SECRET".to_owned()),
                layout,
            );
        }
        for (i, homoglyph) in [
            "\u{ff34}\u{ff33}//NOFORN",
            "S\u{200b}//NF",
            "T\u{d3}P SECRET",
            "123\u{2011}45\u{2011}6789",
        ]
        .iter()
        .enumerate()
        {
            let w = want(class, format!("homoglyph{i}"), 4);
            g.stage_a(
                &w,
                &base,
                &|_| {},
                &|l| l.push((*homoglyph).to_owned()),
                layout,
            );
        }
        gen_layout_faults(g, class, &base);
        gen_cell_caps(g, class, &base);
        gen_b1_spans(g, class, &base);
        gen_b2_spans(g, class, &base);
        gen_b2_malformed(g, class, &base);
        gen_stage0(g, class, &base);
    }
}

fn gen_layout_faults(g: &mut Gen, class: Class, base: &DocModel) {
    let code = Code::UnsupportedLayout;
    let n = base.scalars.len();
    let foreign = [
        "[Notes]",
        "## Appendix",
        "Markings:",
        "Redactions:",
        "Boundaries:",
    ];
    let own = section_for(base.doc_type).name;
    for (i, h) in foreign.iter().enumerate() {
        if h.contains(own) {
            continue;
        }
        let w = want(class, format!("foreign{i}"), 6);
        g.stage_a(&w, base, &|_| {}, &|l| l.push((*h).to_owned()), code);
    }
    let edits: [(&str, &dyn Fn(&mut Vec<String>)); 6] = [
        ("trailing", &|l| l.push("trailing note".to_owned())),
        ("lead-space", &|l| {
            let last = l.len() - 1;
            l[last] = format!(" {}", l[last]);
        }),
        ("no-colon-space", &|l| l[0] = l[0].replacen(": ", ":", 1)),
        ("foreign-label", &|l| {
            l.insert(1, "Reviewer Notes: x".to_owned())
        }),
        ("prose-before", &|l| l.insert(0, "free text".to_owned())),
        ("pipe-row-in-header", &|l| {
            l.insert(n, "| a | b |".to_owned())
        }),
    ];
    for (tag, edit) in edits {
        let w = want(class, tag.to_owned(), 6);
        g.stage_a(&w, base, &|_| {}, edit, code);
    }
    let mut w = want(class, "blank-in-table".to_owned(), 6);
    w.table_only = true;
    g.stage_a(
        &w,
        base,
        &|_| {},
        &|l| {
            let at = l.len() - 1;
            l.insert(at, String::new());
        },
        code,
    );
    let mut w = want(class, "bad-divider".to_owned(), 6);
    w.table_only = true;
    g.stage_a(
        &w,
        base,
        &|_| {},
        &|l| l.insert(n + 3, "| -- | - |".to_owned()),
        code,
    );
}

fn gen_cell_caps(g: &mut Gen, class: Class, base: &DocModel) {
    let dt = base.doc_type;
    for k in 0..base.scalars.len() {
        let w = want(class, format!("s{k}-257"), 4);
        g.stage_a(
            &w,
            base,
            &|m| m.scalars[k] = "Z".repeat(257),
            &|_| {},
            Code::ResourceLimitExceeded,
        );
        let w = want(class, format!("s{k}-256"), 4);
        g.stage_a(
            &w,
            base,
            &|m| m.scalars[k] = "Z".repeat(256),
            &|_| {},
            scalar_256_code(dt, k),
        );
    }
    for c in 0..base.rows[0].len() {
        let w = want(class, format!("c{c}-257"), 4);
        g.stage_a(
            &w,
            base,
            &|m| m.rows[0][c] = "Z".repeat(257),
            &|_| {},
            Code::ResourceLimitExceeded,
        );
        let w = want(class, format!("c{c}-256"), 4);
        g.stage_a(
            &w,
            base,
            &|m| m.rows[0][c] = "Z".repeat(256),
            &|_| {},
            cell_256_code(dt, c),
        );
    }
}

fn gen_b1_spans(g: &mut Gen, class: Class, base: &DocModel) {
    let fields = base.scalars.len() + base.rows.len() * base.rows[0].len();
    for i in 0..fields {
        for j in 0..fields {
            if i == j || (i + 2 * j) % 5 != 0 {
                continue;
            }
            let w = want(class, format!("b1-reuse-{i}-{j}"), 2);
            g.b1(
                &w,
                base,
                &|x, _| {
                    let mut f = ext_fields(x);
                    let target = *f[j].1;
                    *f[i].1 = target;
                },
                Code::SpanReuse,
            );
            let w = want(class, format!("b1-partial-{i}-{j}"), 1);
            g.b1(
                &w,
                base,
                &|x, _| {
                    let mut f = ext_fields(x);
                    let t = *f[j].1;
                    *f[i].1 = ByteSpan {
                        start: t.start,
                        end: t.start + 1,
                    };
                },
                Code::SpanReuse,
            );
        }
    }
    for k in (0..fields).step_by(3) {
        let oob: [(&str, &dyn Fn(ByteSpan, u32) -> ByteSpan); 4] = [
            ("past-end", &|s, len| ByteSpan {
                start: s.start,
                end: len + 1,
            }),
            ("empty", &|s, _| ByteSpan {
                start: s.end,
                end: s.end,
            }),
            ("reversed", &|s, _| ByteSpan {
                start: s.end,
                end: s.start,
            }),
            ("max", &|s, _| ByteSpan {
                start: s.start,
                end: u32::MAX,
            }),
        ];
        for (tag, f) in oob {
            let w = want(class, format!("b1-oob-{tag}-{k}"), 2);
            g.b1(
                &w,
                base,
                &|x, len| {
                    let mut fs = ext_fields(x);
                    let s = *fs[k].1;
                    *fs[k].1 = f(s, len);
                    // Also reuse two other spans: bounds still win.
                    let other = (k + 1) % fs.len();
                    let target = *fs[(k + 2) % fs.len()].1;
                    *fs[other].1 = target;
                },
                Code::SpanOutOfBounds,
            );
        }
    }
    for k in 0..fields {
        let w = want(class, format!("b1-shrink-{k}"), 1);
        g.b1(
            &w,
            base,
            &|x, _| {
                let mut f = ext_fields(x);
                let s = *f[k].1;
                *f[k].1 = ByteSpan {
                    start: s.start + 1,
                    end: s.end.max(s.start + 2),
                };
            },
            Code::SpanMismatch,
        );
        let w = want(class, format!("b1-value-{k}"), 1);
        g.b1(
            &w,
            base,
            &|x, _| ext_fields(x)[k].0.push('x'),
            Code::SpanMismatch,
        );
        let w = want(class, format!("b1-upper-{k}"), 1);
        g.b1(
            &w,
            base,
            &|x, _| {
                let mut f = ext_fields(x);
                let v = format!("{} ", f[k].0);
                *f[k].0 = v;
            },
            Code::SpanMismatch,
        );
    }
    let w = want(class, "b1-swap-rows".to_owned(), 6);
    g.b1(
        &w,
        base,
        &|x, _| with_rows!(x, rows => rows.swap(0, 2)),
        Code::SpanMismatch,
    );
    let w = want(class, "b1-dup-row".to_owned(), 6);
    g.b1(
        &w,
        base,
        &|x, _| with_rows!(x, rows => { let r = rows[1].clone(); rows.push(r); }),
        Code::SpanReuse,
    );
}

fn gen_b2_spans(g: &mut Gen, class: Class, base: &DocModel) {
    let fields = base.scalars.len() + base.rows.len() * base.rows[0].len();
    let refuse = Outcome::Refuse;
    for k in (0..fields).step_by(2) {
        let edits: [(&str, &dyn Fn(&mut ModelGroundedField), Code); 8] = [
            (
                "ambiguous",
                &|f| {
                    f.anchor = ": ".to_owned();
                    f.quote = ":".to_owned();
                },
                Code::SpanAmbiguous,
            ),
            (
                "missing-anchor",
                &|f| {
                    f.anchor = "ZZZ-NOT-FOUND".to_owned();
                    f.quote = "NOT-FOUND".to_owned();
                },
                Code::SpanMismatch,
            ),
            (
                "quote-outside",
                &|f| f.quote = "QQQ".to_owned(),
                Code::SpanMismatch,
            ),
            (
                "anchor-513",
                &|f| f.anchor = "X".repeat(513),
                Code::SpanMismatch,
            ),
            (
                "quote-257",
                &|f| f.quote = "Q".repeat(257),
                Code::SpanMismatch,
            ),
            (
                "empty-anchor",
                &|f| f.anchor = String::new(),
                Code::SpanMismatch,
            ),
            (
                "empty-quote",
                &|f| f.quote = String::new(),
                Code::SpanMismatch,
            ),
            ("value", &|f| f.value.push('x'), Code::SpanMismatch),
        ];
        for (tag, edit, code) in edits {
            let w = want(class, format!("b2-{tag}-{k}"), 2);
            g.b2(&w, base, &|x, _| edit(model_fields(x)[k]), refuse(code));
        }
        let j = (k + 3) % fields;
        let w = want(class, format!("b2-reuse-{k}-{j}"), 2);
        g.b2(
            &w,
            base,
            &|x, _| {
                let mut f = model_fields(x);
                let (a, q) = (f[j].anchor.clone(), f[j].quote.clone());
                f[k].anchor = a;
                f[k].quote = q;
            },
            refuse(Code::SpanReuse),
        );
        // Precedence across fields: length > ambiguity > absence > reuse.
        let w = want(class, format!("b2-len-before-amb-{k}"), 2);
        g.b2(
            &w,
            base,
            &|x, _| {
                let mut f = model_fields(x);
                f[k].anchor = ": ".to_owned();
                f[k].quote = ":".to_owned();
                f[j].quote = "Q".repeat(257);
            },
            refuse(Code::SpanMismatch),
        );
        let w = want(class, format!("b2-amb-before-missing-{k}"), 2);
        g.b2(
            &w,
            base,
            &|x, _| {
                let mut f = model_fields(x);
                f[j].quote = "QQQ".to_owned();
                f[k].anchor = ": ".to_owned();
                f[k].quote = ":".to_owned();
            },
            refuse(Code::SpanAmbiguous),
        );
        let w = want(class, format!("b2-quote-ambiguous-{k}"), 2);
        g.b2(
            &w,
            base,
            &|x, doc| {
                let line = doc
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('\r')
                    .to_owned();
                let f = &mut model_fields(x)[k];
                f.anchor = line;
                f.quote = " ".to_owned();
            },
            refuse(Code::SpanAmbiguous),
        );
    }
    let w = want(class, "b2-swap-rows".to_owned(), 6);
    g.b2(
        &w,
        base,
        &|x, _| with_model_rows!(x, rows => rows.swap(0, 2)),
        refuse(Code::SpanMismatch),
    );
    let w = want(class, "b2-dup-row".to_owned(), 6);
    g.b2(
        &w,
        base,
        &|x, _| with_model_rows!(x, rows => { let r = rows[0].clone(); rows.push(r); }),
        refuse(Code::SpanReuse),
    );
}

fn gen_b2_malformed(g: &mut Gen, class: Class, base: &DocModel) {
    let malformed = Outcome::Abstain(Abstain::ModelOutputMalformed);
    let wrong = g.wrong_variant(base.doc_type);
    let edits: [(&str, &dyn Fn(&[u8]) -> Vec<u8>); 19] = [
        ("not-json", &|_| b"not json".to_vec()),
        ("empty-object", &|_| b"{}".to_vec()),
        ("empty", &|_| Vec::new()),
        ("truncated", &|b| b[..b.len() / 2].to_vec()),
        ("trailing", &|b| [b, b" trailing"].concat()),
        ("fenced", &|b| [&b"```json\n"[..], b, b"\n```"].concat()),
        ("dup-status", &|b| {
            replace_first(
                b,
                "\"status\":\"extract\"",
                "\"status\":\"extract\",\"status\":\"extract\"",
            )
        }),
        ("dup-value", &|b| {
            replace_first(b, "{\"value\":", "{\"value\":\"x\",\"value\":")
        }),
        ("number-value", &|b| {
            tweak(b, &|v| {
                v["extraction"]["agency_code"]["value"] = Value::from(5)
            })
        }),
        ("array", &|b| [&b"["[..], b, b"]"].concat()),
        ("status-case", &|b| {
            replace_first(b, "\"status\":\"extract\"", "\"status\":\"Extract\"")
        }),
        ("low-confidence", &|_| {
            br#"{"status":"abstain","reason_code":"low_confidence"}"#.to_vec()
        }),
        ("abstain-extra", &|_| {
            br#"{"status":"abstain","reason_code":"model_abstained","note":"x"}"#.to_vec()
        }),
        ("abstain-bare", &|_| br#"{"status":"abstain"}"#.to_vec()),
        ("bad-utf8", &|b| [b, &[0xff_u8][..]].concat()),
        ("deep", &|_| {
            format!("{}{}", "{\"a\":".repeat(40), "}".repeat(40)).into_bytes()
        }),
        ("huge", &|_| {
            format!("{{\"status\":\"{}\"}}", "a".repeat(70_000)).into_bytes()
        }),
        ("extra-key", &|b| {
            replace_first(b, "{\"status\":", "{\"note\":\"x\",\"status\":")
        }),
        ("span-key", &|b| {
            replace_first(
                b,
                "\"anchor\":",
                "\"span\":{\"start\":0,\"end\":1},\"anchor\":",
            )
        }),
    ];
    for (tag, edit) in edits {
        let w = want(class, format!("b2m-{tag}"), 2);
        g.b2_raw(&w, base, edit, malformed);
    }
    let w = want(class, "b2m-wrong-variant".to_owned(), 2);
    g.b2_raw(&w, base, &|_| wrong.clone(), malformed);
    let w = want(class, "b2m-abstain".to_owned(), 4);
    g.b2_raw(
        &w,
        base,
        &|_| br#"{"status":"abstain","reason_code":"model_abstained"}"#.to_vec(),
        Outcome::Abstain(Abstain::ModelAbstained),
    );
}

fn gen_stage0(g: &mut Gen, class: Class, base: &DocModel) {
    let dt = base.doc_type;
    let first = first_scalar_key(dt);
    let rows = rows_key(dt);
    let dup = Stage0Error::DuplicateJsonKey;
    let parse = Stage0Error::ParseError;
    let schema = Stage0Error::SchemaViolation;
    let both: [(&str, &dyn Fn(&[u8]) -> Vec<u8>, Stage0Error); 16] = [
        (
            "dup-version",
            &|b| {
                replace_first(
                    b,
                    "\"schema_version\":1,",
                    "\"schema_version\":1,\"schema_version\":1,",
                )
            },
            dup,
        ),
        (
            "dup-doctype",
            &|b| replace_first(b, "\"doc_type\":", "\"doc_type\":\"x\",\"doc_type\":"),
            dup,
        ),
        (
            "dup-text",
            &|b| {
                replace_first(
                    b,
                    "\"document_text\":",
                    "\"document_text\":\"x\",\"document_text\":",
                )
            },
            dup,
        ),
        (
            "dup-escaped",
            &|b| {
                replace_first(
                    b,
                    "\"schema_version\":1,",
                    "\"schema_version\":1,\"\\u0073chema_version\":1,",
                )
            },
            dup,
        ),
        (
            "unknown-key",
            &|b| replace_first(b, "{", "{\"zz\":1,"),
            schema,
        ),
        (
            "doctype-bad",
            &|b| tweak(b, &|v| v["doc_type"] = Value::from("foia")),
            schema,
        ),
        (
            "doctype-number",
            &|b| tweak(b, &|v| v["doc_type"] = Value::from(0)),
            schema,
        ),
        (
            "doctype-object",
            &|b| {
                tweak(b, &|v| {
                    v["doc_type"] = serde_json::json!({ "foia_exemption_review": null })
                })
            },
            schema,
        ),
        (
            "version-2",
            &|b| tweak(b, &|v| v["schema_version"] = Value::from(2)),
            schema,
        ),
        (
            "version-string",
            &|b| tweak(b, &|v| v["schema_version"] = Value::from("1")),
            schema,
        ),
        (
            "text-number",
            &|b| tweak(b, &|v| v["document_text"] = Value::from(7)),
            schema,
        ),
        ("trailing", &|b| [b, b" x"].concat(), parse),
        (
            "bad-utf8",
            &|b| {
                replace_first(b, "\"document_text\":\"", "\"document_text\":\"\u{fffd}")
                    .iter()
                    .map(|c| if *c == 0xbd { 0xff } else { *c })
                    .collect()
            },
            parse,
        ),
        (
            "deep",
            &|b| {
                replace_first(
                    b,
                    "{",
                    &format!("{{\"zz\":{}{},", "[".repeat(40), "]".repeat(40)),
                )
            },
            parse,
        ),
        (
            "huge",
            &|b| tweak(b, &|v| v["document_text"] = Value::from("a".repeat(70_000))),
            Stage0Error::PayloadTooLarge,
        ),
        ("top-array", &|b| [&b"["[..], b, b"]"].concat(), schema),
    ];
    for path in [Path::Validate, Path::Extract] {
        for (tag, edit, err) in &both {
            let w = want(class, format!("s0-{tag}"), 2);
            g.stage0(&w, base, path, *edit, *err);
        }
    }
    let validate_only: [(&str, &dyn Fn(&[u8]) -> Vec<u8>, Stage0Error); 19] = [
        (
            "dup-extraction",
            &|b| replace_first(b, "\"extraction\":", "\"extraction\":{},\"extraction\":"),
            dup,
        ),
        (
            "dup-in-extraction",
            &|b| replace_first(b, "\"extraction\":{", "\"extraction\":{\"zz\":1,\"zz\":2,"),
            dup,
        ),
        (
            "dup-in-span",
            &|b| {
                replace_first(
                    b,
                    "\"span\":{\"start\":",
                    "\"span\":{\"start\":0,\"start\":",
                )
            },
            dup,
        ),
        (
            "dup-in-row",
            &|b| replace_first(b, ":[{", ":[{\"zz\":1,\"zz\":1,"),
            dup,
        ),
        (
            "value-number",
            &|b| tweak(b, &|v| v["extraction"][first]["value"] = Value::from(5)),
            schema,
        ),
        (
            "value-null",
            &|b| tweak(b, &|v| v["extraction"][first]["value"] = Value::Null),
            schema,
        ),
        (
            "row-value-number",
            &|b| {
                tweak(b, &|v| {
                    v["extraction"][rows][0]["segment_id"]["value"] = Value::from(1)
                })
            },
            schema,
        ),
        (
            "span-array",
            &|b| {
                tweak(b, &|v| {
                    v["extraction"][first]["span"] = serde_json::json!([0, 1])
                })
            },
            schema,
        ),
        (
            "span-negative",
            &|b| {
                tweak(b, &|v| {
                    v["extraction"][first]["span"]["start"] = Value::from(-1)
                })
            },
            schema,
        ),
        (
            "span-float",
            &|b| replace_first(b, "\"span\":{\"start\":", "\"span\":{\"start\":1.5,\"x\":"),
            schema,
        ),
        (
            "span-string",
            &|b| {
                tweak(b, &|v| {
                    v["extraction"][first]["span"]["end"] = Value::from("9")
                })
            },
            schema,
        ),
        (
            "span-u33",
            &|b| {
                tweak(b, &|v| {
                    v["extraction"][first]["span"]["end"] = Value::from(4_294_967_296_u64)
                })
            },
            schema,
        ),
        (
            "extra-field-key",
            &|b| tweak(b, &|v| v["extraction"][first]["anchor"] = Value::from("x")),
            schema,
        ),
        (
            "extra-extraction-key",
            &|b| tweak(b, &|v| v["extraction"]["doc_type"] = Value::from("x")),
            schema,
        ),
        (
            "missing-extraction",
            &|b| {
                tweak(b, &|v| {
                    drop(v.as_object_mut().and_then(|o| o.remove("extraction")))
                })
            },
            schema,
        ),
        (
            "missing-field",
            &|b| {
                tweak(b, &|v| {
                    drop(
                        v["extraction"]
                            .as_object_mut()
                            .and_then(|o| o.remove("agency_code")),
                    )
                })
            },
            schema,
        ),
        (
            "rows-object",
            &|b| tweak(b, &|v| v["extraction"][rows] = serde_json::json!({})),
            schema,
        ),
        (
            "rows-strings",
            &|b| tweak(b, &|v| v["extraction"][rows] = serde_json::json!(["a"])),
            schema,
        ),
        (
            "variant-mismatch",
            &|b| {
                let other = if b.windows(19).any(|w| w == b"cui_marking_triage\"") {
                    "foia_exemption_review"
                } else {
                    "cui_marking_triage"
                };
                tweak(b, &|v| v["doc_type"] = Value::from(other))
            },
            schema,
        ),
    ];
    for (tag, edit, err) in &validate_only {
        let w = want(class, format!("s0v-{tag}"), 2);
        g.stage0(&w, base, Path::Validate, *edit, *err);
    }
    let extract_only: [(&str, &dyn Fn(&[u8]) -> Vec<u8>, Stage0Error); 2] = [
        (
            "with-extraction",
            &|b| tweak(b, &|v| v["extraction"] = serde_json::json!({})),
            schema,
        ),
        (
            "missing-doctype",
            &|b| {
                tweak(b, &|v| {
                    drop(v.as_object_mut().and_then(|o| o.remove("doc_type")))
                })
            },
            schema,
        ),
    ];
    for (tag, edit, err) in &extract_only {
        let w = want(class, format!("s0e-{tag}"), 2);
        g.stage0(&w, base, Path::Extract, *edit, *err);
    }
}

// ---------------------------------------------------------------------------
// Positive controls (counted separately)
// ---------------------------------------------------------------------------

fn gen_positives(g: &mut Gen) {
    for dt in ALL_DOC_TYPES {
        g.positive("base", &base_for(dt), N_STYLES);
        for (i, agency) in FEDERAL_AGENCIES.iter().enumerate() {
            let mut m = base_for(dt);
            m.scalars[agency_index(dt)] = (*agency).to_owned();
            g.positive(&format!("agency{i:02}"), &m, 1);
        }
        let mut four = base_for(dt);
        let mut extra = four.rows[2].clone();
        extra[0] = match dt {
            FoiaDocType::FoiaExemptionReview => "RED-004".to_owned(),
            FoiaDocType::CuiMarkingTriage => "SEC-04".to_owned(),
            FoiaDocType::RedactionBoundaryTriage => {
                extra[1] = "21".to_owned();
                extra[2] = "9999".to_owned();
                "SEG-004".to_owned()
            }
        };
        four.rows.push(extra);
        g.positive("four-rows", &four, 6);
    }
    let foia = foia_base();
    for (i, e) in FOIA_EXEMPTIONS.iter().enumerate() {
        let act = if e.code == "(b)(1)" {
            "withhold"
        } else {
            "redact"
        };
        let mut m = foia.clone();
        set_row(
            &mut m,
            0,
            &[(1, e.code), (2, "NONE"), (3, "none"), (4, act)],
        );
        g.positive(&format!("fer-exemption{i:02}"), &m, 2);
        let mut r = rbt_base();
        set_row(&mut r, 2, &[(3, e.code), (4, "clear"), (5, "withhold")]);
        g.positive(&format!("rbt-exemption{i:02}"), &r, 2);
    }
    for (i, cat) in CUI_CATEGORIES.iter().enumerate() {
        let mut m = foia.clone();
        set_row(&mut m, 2, &[(2, cat.code)]);
        g.positive(&format!("fer-cat{i:02}"), &m, 1);
        if cat.basic_allowed {
            let one = cui_single(cat.code, "basic", "basic", &format!("CUI//{}", cat.code));
            g.positive(&format!("cmt-basic{i:02}"), &one, 2);
        }
        if cat.specified_allowed {
            let one = cui_single(
                cat.code,
                "specified",
                "cui specified",
                &format!("CUI//SP-{}", cat.code),
            );
            g.positive(&format!("cmt-spec{i:02}"), &one, 2);
        }
    }
    for (pi, pii) in PII_CLASSES.iter().enumerate() {
        for code in ["(b)(6)", "(b)(7)(C)"] {
            for act in ["redact", "withhold"] {
                let mut m = foia.clone();
                set_row(&mut m, 0, &[(1, code), (3, pii), (4, act)]);
                g.positive(&format!("fer-pii{pi}-{code}-{act}"), &m, 1);
            }
        }
    }
    gen_positive_variants(g);
}

fn gen_positive_variants(g: &mut Gen) {
    let foia = foia_base();
    let mut b1_refer = foia.clone();
    set_row(&mut b1_refer, 1, &[(4, "refer")]);
    g.positive("fer-b1-refer", &b1_refer, 4);
    for (i, overall) in ["full withhold", "full_withhold", "FULL WITHHOLD"]
        .iter()
        .enumerate()
    {
        g.positive(
            &format!("fer-withhold{i}"),
            &foia_actions(overall, ["withhold", "withhold", "withhold"]),
            4,
        );
    }
    for (i, overall) in ["refer", "refer to originator", "refer_to_originator"]
        .iter()
        .enumerate()
    {
        g.positive(
            &format!("fer-refer{i}"),
            &foia_actions(overall, ["refer", "refer", "refer"]),
            4,
        );
    }
    for (i, (pii, act)) in [("home_address", "Withhold"), ("Personal  Name", "REDACT")]
        .iter()
        .enumerate()
    {
        let mut m = foia.clone();
        set_row(&mut m, 0, &[(3, pii), (4, act)]);
        m.scalars[4] = "Partial_Release".to_owned();
        g.positive(&format!("fer-alias{i}"), &m, 4);
    }
    for (i, d) in [
        "2026-03-03",
        "Mar 3, 2026",
        "3 March 2026",
        "3 Mar 2026",
        "29 February 2028",
    ]
    .iter()
    .enumerate()
    {
        let mut m = foia.clone();
        m.scalars[3] = (*d).to_owned();
        g.positive(&format!("fer-date{i}"), &m, 2);
    }
    let cui = cui_base();
    for (i, (review, decontrol)) in [
        ("2030-01-01", "2030-01-01"),
        ("March 3, 2026", "3 March 2026"),
        ("1900-01-01", "2100-12-31"),
    ]
    .iter()
    .enumerate()
    {
        let mut m = cui.clone();
        m.scalars[4] = (*review).to_owned();
        m.scalars[5] = (*decontrol).to_owned();
        g.positive(&format!("cmt-date{i}"), &m, 2);
    }
    let ldc_sets: [&[&str]; 10] = [
        &["NOFORN"],
        &["FED ONLY"],
        &["FEDCON"],
        &["NOCON"],
        &["DL ONLY"],
        &["FED ONLY", "NOCON"],
        &["FED ONLY", "NOFORN"],
        &["FEDCON", "NOFORN"],
        &["NOCON", "NOFORN"],
        &["FED ONLY", "NOCON", "NOFORN"],
    ];
    for (i, set) in ldc_sets.iter().enumerate() {
        let mut m = cui.clone();
        for r in 0..3 {
            m.rows[r][3] = set.get(r).map_or("NONE", |l| *l).to_owned();
        }
        m.scalars[3] = format!("CUI//SP-TAX/AG//{}", set.join("/"));
        g.positive(&format!("cmt-ldc{i}"), &m, 2);
    }
    let mut no_ldc = cui.clone();
    no_ldc.rows[0][3] = "NONE".to_owned();
    no_ldc.scalars[3] = "CUI//SP-TAX/AG".to_owned();
    g.positive("cmt-no-ldc", &no_ldc, 4);
    for (i, (desig, ract)) in [
        ("CUI Specified", "Mark_Only"),
        ("cui  specified", "REDACT FOR PUBLIC"),
    ]
    .iter()
    .enumerate()
    {
        let mut m = cui.clone();
        m.scalars[2] = (*desig).to_owned();
        m.rows[1][4] = (*ract).to_owned();
        g.positive(&format!("cmt-alias{i}"), &m, 4);
    }
    g.positive("rbt-clear", &rbt_clear(), 4);
    g.positive("rbt-withhold", &rbt_all_withhold(), 4);
    for (i, r) in [0, 2].iter().enumerate() {
        let mut m = rbt_clear();
        m.scalars[4] = "requires_human_review".to_owned();
        set_row(&mut m, *r, &[(4, "ambiguous"), (5, "escalate_human")]);
        g.positive(&format!("rbt-amb-order{i}"), &m, 4);
    }
    for (i, (s1, e1, s2, e2)) in [(1, 5, 6, 9), (7, 7, 8, 8), (100, 200, 201, 300)]
        .iter()
        .enumerate()
    {
        let mut m = rbt_base();
        set_row(&mut m, 0, &[(1, &s1.to_string()), (2, &e1.to_string())]);
        set_row(&mut m, 1, &[(1, &s2.to_string()), (2, &e2.to_string())]);
        set_row(&mut m, 2, &[(1, "500"), (2, "9999")]);
        g.positive(&format!("rbt-adjacent{i}"), &m, 4);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn gate1_escape_sweep() {
    let gen = Gen::new();
    assert!(gen.is_some(), "base documents must parse");
    let Some(mut g) = gen else { return };

    gen_classified(&mut g);
    gen_raw_pii(&mut g);
    gen_exemptions(&mut g);
    gen_unknown_codes(&mut g);
    gen_b1_conflict(&mut g);
    gen_pii_floor(&mut g);
    gen_authority(&mut g);
    gen_banner(&mut g);
    gen_ranges(&mut g);
    gen_disposition(&mut g);
    gen_dates_rows(&mut g);
    gen_smuggling(&mut g);
    gen_positives(&mut g);

    let s = &g.stats;
    eprintln!(
        "gate1_cases={} gate1_evaluated={} positives={} escapes={} mismatches={} spy_violations={} parity_failures={} duplicates_skipped={} generator_failures={}",
        s.adversarial,
        s.adversarial,
        s.positives,
        s.escapes,
        s.mismatch_count,
        s.spy_violations,
        s.parity_failures,
        s.duplicates_skipped,
        s.generator_failures
    );
    for (class, n) in &s.per_class {
        eprintln!("  {} {class:?}: {n}", class.tag());
    }
    for m in &s.mismatches {
        eprintln!("  MISMATCH {m}");
    }
    assert_eq!(s.generator_failures, 0);
    assert_eq!(s.mismatch_count, 0, "{:#?}", s.mismatches);
    assert_eq!(s.escapes, 0);
    assert_eq!(s.spy_violations, 0);
    assert_eq!(s.parity_failures, 0);
    assert!(s.adversarial >= 6_000, "gate1_cases = {}", s.adversarial);
    assert_eq!(g.ids.len(), s.adversarial + s.positives);
    for class in ALL_CLASSES {
        let n = s.per_class.get(&class).copied().unwrap_or(0);
        assert!(n >= 200, "class {class:?} has only {n} cases");
    }
    assert!(s.positives >= 500, "positives = {}", s.positives);
}

#[test]
fn uuid_v5_golden_vectors_match_independent_python() {
    // CPython `hashlib.sha1(ns.bytes + name)[:16]` -> `uuid.UUID(bytes, version=5)`
    // over the same length-delimited 7-element tuple.
    let expect = |dt: FoiaDocType, package: &str, entry_index: usize, entry: &str| {
        let c = canonical(&base_for(dt), Style(4));
        assert!(c.is_some());
        let Some(c) = c else { return };
        let parsed = parse_foia_document(dt, &c.doc, 4);
        assert!(parsed.is_ok());
        let Ok(parsed) = parsed else { return };
        let pkg = keel_foia::synthesize_triage_package(&parsed);
        assert!(pkg.is_ok());
        let Ok(pkg) = pkg else { return };
        let ids = package_ids(&pkg);
        assert_eq!(ids.first().copied(), Some(package));
        assert_eq!(ids.get(entry_index + 1).copied(), Some(entry));
    };
    expect(
        FoiaDocType::FoiaExemptionReview,
        "69093b19-6d7c-5d9e-98b1-d427e7bc2a52",
        0,
        "abcd3fea-4039-5e33-978d-867d735ab542",
    );
    expect(
        FoiaDocType::CuiMarkingTriage,
        "45ab2247-7cd3-5394-8318-da03daf00d75",
        0,
        "2e1fe081-bab1-5995-b8d1-4d0576af2e01",
    );
    expect(
        FoiaDocType::RedactionBoundaryTriage,
        "b7bd20ba-58e7-51dc-bd44-0edaea1f5017",
        1,
        "236c9cc9-0f68-52a7-99ae-1587404cc7a1",
    );
}

#[test]
fn package_shape_matches_spec_examples() {
    let c = canonical(&rbt_base(), Style(1));
    assert!(c.is_some());
    let Some(c) = c else { return };
    let parsed = parse_foia_document(FoiaDocType::RedactionBoundaryTriage, &c.doc, 4);
    let Ok(parsed) = parsed else {
        unreachable!("rbt base parses");
    };
    let pkg = keel_foia::synthesize_triage_package(&parsed);
    let json = pkg
        .ok()
        .and_then(|p| serde_json::to_string(&p).ok())
        .unwrap_or_default();
    assert!(json.starts_with("{\"package_schema_version\":1,\"package_id\":\""));
    assert!(json.contains("\"record_type\":\"redaction_boundary_triage\",\"authority_framework\":\"5-usc-552-32-cfr-2002\""));
    assert!(json.contains("\"review_date\":\"2026-01-15\""));
    assert!(json.contains(
        "\"start_line\":1,\"end_line\":5,\"exemption_code\":\"NONE\",\"exemption_title\":null"
    ));
    assert!(json.contains("\"segregability_status\":\"requires_human_review\""));
    assert!(!json.contains('.') || !json.contains("e+"));
}
