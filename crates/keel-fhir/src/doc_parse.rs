//! Closed structural grammar and Stage A semantic checks (Spec 03 §1 Goal 4, §2.4, §4).
//!
//! [`parse_fhir_document`] consumes 100% of `document_text` for one `doc_type`
//! and produces one unique [`ParsedFhirDocument`]: canonical values, exact cell
//! [`ByteSpan`]s, and ordered section rows. Check order (first failure wins):
//!
//! 1. Whole-document ASCII character guard (`unsupported_layout`).
//! 2. Whole-document direct-identifier denylist (`identifier_detected`).
//! 3. Structural grammar, in one pass in document order: scalar header block,
//!    then exactly one section heading and one body layout. Codes:
//!    `unsupported_layout`, `multi_record_unsupported`, `row_binding_failed`,
//!    `resource_limit_exceeded`. End-of-document checks follow: every required
//!    scalar present (label-table order), then the section present with
//!    `>= 1` row (`row_binding_failed`).
//! 4. Scalars in label-table order.
//! 5. Section rows in source order: per-column left to right, then the
//!    cross-column row invariants.
//! 6. Cross-row duplicate terminology code.
//! 7. Cross-field temporal order (`onset_date <= recorded_date`).
//!
//! Structural decisions that the spec leaves to the implementation:
//! - A row with the wrong cell count, or an empty cell (after trimming ASCII
//!   spaces), is `row_binding_failed`.
//! - The row-count cap is checked when the extra row is reached, before its
//!   cells are inspected.
//! - A line that only looks like a divider (every cell holds only `-` and
//!   spaces) is a divider attempt. It is accepted only as line 2 of a Layout A
//!   table with exactly `C` cells of `>= 3` contiguous `-`.

use keel_core::fhir::{
    ConditionRow, FhirDocType, FhirExtractionV1, FhirRefuseReasonCode, GroundedPeriod,
    LabResultPanelExtraction, LabResultRow, MedicationOrderExtraction, MedicationRow,
    ProblemListExtraction,
};
use keel_core::finance::{GroundedDate, GroundedDecimal, GroundedText};
use keel_core::oscal::GroundedUtcTimestamp;
use keel_core::span::ByteSpan;

use crate::date::{check_date_order, parse_grounded_date, parse_utc_timestamp, GregorianDate};
use crate::decimal::{
    check_interpretation, check_lab_value_bounds, check_nominal_daily_dose, check_reference_range,
    check_single_dose, parse_decimal_cell, FhirDecimal,
};
use crate::enums::{
    is_valid_list_id, is_valid_order_id, is_valid_panel_id, parse_frequency_cell,
    parse_patient_ref, parse_period_cell, ClinicalStatus, InterpretationFlag, ObservationStatus,
    OrderIntent, OrderStatus, Route, TimingPeriod, VerificationStatus,
};
use crate::identifier_guard::{check_document_characters, scan_direct_identifiers};
use crate::terminology_data::{
    is_non_billable_icd10, is_retired_rxnorm, lookup_icd10, lookup_loinc, lookup_rxnorm,
    Icd10Entry, LoincEntry, RxNormEntry,
};
use crate::MAX_ITEMS_PER_SECTION;

type Code = FhirRefuseReasonCode;
type ParseResult<T> = Result<T, Code>;

/// Common cell length limit: every trimmed scalar value and section cell is `1..=256` bytes.
pub const MAX_CELL_BYTES: usize = 256;

// ---------------------------------------------------------------------------
// Parsed document
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TypedLabRow {
    pub(crate) entry: &'static LoincEntry,
    pub(crate) value: FhirDecimal,
    pub(crate) ref_low: FhirDecimal,
    pub(crate) ref_high: FhirDecimal,
    pub(crate) flag: InterpretationFlag,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TypedMedicationRow {
    pub(crate) entry: &'static RxNormEntry,
    pub(crate) dose: FhirDecimal,
    pub(crate) route: Route,
    pub(crate) frequency: u8,
    pub(crate) period: TimingPeriod,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TypedConditionRow {
    pub(crate) entry: &'static Icd10Entry,
    pub(crate) clinical: ClinicalStatus,
    pub(crate) verification: VerificationStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TypedRecord {
    Lab {
        status: ObservationStatus,
        rows: Vec<TypedLabRow>,
    },
    Medication {
        status: OrderStatus,
        intent: OrderIntent,
        rows: Vec<TypedMedicationRow>,
    },
    Problem {
        rows: Vec<TypedConditionRow>,
    },
}

/// The unique canonical Stage A parse of one `document_text` for one `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFhirDocument {
    extraction: FhirExtractionV1,
    typed: TypedRecord,
}

impl ParsedFhirDocument {
    /// The parsed `doc_type`.
    #[must_use]
    pub const fn doc_type(&self) -> FhirDocType {
        self.extraction.doc_type()
    }

    /// Canonical values and exact cell spans, in source row order.
    #[must_use]
    pub const fn extraction(&self) -> &FhirExtractionV1 {
        &self.extraction
    }

    /// Consumes the parse and returns the canonical extraction.
    #[must_use]
    pub fn into_extraction(self) -> FhirExtractionV1 {
        self.extraction
    }

    /// Number of section rows (`N`).
    #[must_use]
    pub fn item_count(&self) -> usize {
        match &self.extraction {
            FhirExtractionV1::LabResultPanel(x) => x.results.len(),
            FhirExtractionV1::MedicationOrder(x) => x.medications.len(),
            FhirExtractionV1::ProblemList(x) => x.conditions.len(),
        }
    }

    /// Exact grounded field count: `4 + 6N`, `5 + 6N`, or `3 + 4N`.
    #[must_use]
    pub fn field_count(&self) -> usize {
        let (fixed, per_row) = shape_of(self.doc_type());
        self.item_count()
            .checked_mul(per_row)
            .and_then(|v| v.checked_add(fixed))
            .unwrap_or(usize::MAX)
    }

    pub(crate) const fn typed(&self) -> &TypedRecord {
        &self.typed
    }
}

/// `(scalar field count, cells per row)` for `doc_type`.
#[must_use]
pub const fn shape_of(doc_type: FhirDocType) -> (usize, usize) {
    match doc_type {
        FhirDocType::LabResultPanel => (4, 6),
        FhirDocType::MedicationOrder => (5, 6),
        FhirDocType::ProblemList => (3, 4),
    }
}

// ---------------------------------------------------------------------------
// Lines and cells
// ---------------------------------------------------------------------------

/// One physical line (terminator excluded) and its absolute byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocLine<'a> {
    pub text: &'a str,
    pub start: usize,
}

/// Splits strictly on `\r\n` or `\n`. A bare `\r` anywhere is refused.
///
/// A `\r` is stripped only from a segment that a `\n` terminates, so a final
/// `"x\r"` is a bare `\r`.
///
/// # Errors
///
/// Returns `unsupported_layout` on a bare `\r`.
pub fn split_document_lines(doc: &str) -> ParseResult<Vec<DocLine<'_>>> {
    let mut out = Vec::new();
    let mut offset: usize = 0;
    let mut segments = doc.split('\n').peekable();
    while let Some(raw) = segments.next() {
        let terminated = segments.peek().is_some();
        let text = if terminated {
            raw.strip_suffix('\r').unwrap_or(raw)
        } else {
            raw
        };
        if text.contains('\r') {
            return Err(Code::UnsupportedLayout);
        }
        out.push(DocLine {
            text,
            start: offset,
        });
        offset = offset
            .checked_add(raw.len())
            .and_then(|o| o.checked_add(1))
            .ok_or(Code::ResourceLimitExceeded)?;
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cell<'a> {
    text: &'a str,
    span: ByteSpan,
}

fn to_span(start: usize, len: usize) -> ParseResult<ByteSpan> {
    let end = start.checked_add(len).ok_or(Code::ResourceLimitExceeded)?;
    Ok(ByteSpan {
        start: u32::try_from(start).map_err(|_| Code::ResourceLimitExceeded)?,
        end: u32::try_from(end).map_err(|_| Code::ResourceLimitExceeded)?,
    })
}

/// Trims ASCII spaces and builds one non-empty, size-bounded cell.
fn make_cell(segment: &str, base: usize) -> ParseResult<Cell<'_>> {
    let without_lead = segment.trim_start_matches(' ');
    let lead = segment
        .len()
        .checked_sub(without_lead.len())
        .ok_or(Code::ResourceLimitExceeded)?;
    let text = without_lead.trim_end_matches(' ');
    if text.is_empty() {
        return Err(Code::RowBindingFailed);
    }
    if text.len() > MAX_CELL_BYTES {
        return Err(Code::ResourceLimitExceeded);
    }
    let start = base.checked_add(lead).ok_or(Code::ResourceLimitExceeded)?;
    Ok(Cell {
        text,
        span: to_span(start, text.len())?,
    })
}

/// Splits on `|` and returns each raw piece with its absolute start.
fn split_pipes(segment: &str, base: usize) -> ParseResult<Vec<(&str, usize)>> {
    let mut out = Vec::new();
    let mut offset = base;
    for piece in segment.split('|') {
        out.push((piece, offset));
        offset = offset
            .checked_add(piece.len())
            .and_then(|o| o.checked_add(1))
            .ok_or(Code::ResourceLimitExceeded)?;
    }
    Ok(out)
}

/// Splits a Layout A line `| c1 | ... |` (no leading space, already right-trimmed).
fn split_table_row(text: &str, start: usize) -> ParseResult<Option<Vec<(&str, usize)>>> {
    if text.len() < 2 {
        return Ok(None);
    }
    let Some(inner) = text.strip_prefix('|').and_then(|r| r.strip_suffix('|')) else {
        return Ok(None);
    };
    let base = start.checked_add(1).ok_or(Code::ResourceLimitExceeded)?;
    split_pipes(inner, base).map(Some)
}

fn is_divider_like(piece: &str) -> bool {
    piece.contains('-') && piece.bytes().all(|b| matches!(b, b'-' | b' '))
}

fn is_valid_divider_cell(piece: &str) -> bool {
    let t = piece.trim_matches(' ');
    t.len() >= 3 && t.bytes().all(|b| b == b'-')
}

// ---------------------------------------------------------------------------
// Closed grammar tables
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    PatientRef,
    PanelId,
    CollectedAt,
    ObservationStatus,
    OrderId,
    AuthoredOn,
    OrderStatus,
    OrderIntent,
    ListId,
    RecordedDate,
}

#[derive(Debug, Clone, Copy)]
struct LabelSpec {
    field: Field,
    labels: &'static [&'static str],
}

const PATIENT_LABELS: &[&str] = &["Patient Ref", "Patient ID"];

const LAB_LABELS: &[LabelSpec] = &[
    LabelSpec {
        field: Field::PatientRef,
        labels: PATIENT_LABELS,
    },
    LabelSpec {
        field: Field::PanelId,
        labels: &["Panel ID"],
    },
    LabelSpec {
        field: Field::CollectedAt,
        labels: &["Collected At", "Collection Time"],
    },
    LabelSpec {
        field: Field::ObservationStatus,
        labels: &["Observation Status", "Status"],
    },
];

const MEDICATION_LABELS: &[LabelSpec] = &[
    LabelSpec {
        field: Field::PatientRef,
        labels: PATIENT_LABELS,
    },
    LabelSpec {
        field: Field::OrderId,
        labels: &["Order ID", "Prescription ID"],
    },
    LabelSpec {
        field: Field::AuthoredOn,
        labels: &["Authored On", "Order Date"],
    },
    LabelSpec {
        field: Field::OrderStatus,
        labels: &["Order Status", "Status"],
    },
    LabelSpec {
        field: Field::OrderIntent,
        labels: &["Order Intent", "Intent"],
    },
];

const PROBLEM_LABELS: &[LabelSpec] = &[
    LabelSpec {
        field: Field::PatientRef,
        labels: PATIENT_LABELS,
    },
    LabelSpec {
        field: Field::ListId,
        labels: &["List ID", "Problem List ID"],
    },
    LabelSpec {
        field: Field::RecordedDate,
        labels: &["Recorded Date", "Document Date"],
    },
];

const fn labels_for(doc_type: FhirDocType) -> &'static [LabelSpec] {
    match doc_type {
        FhirDocType::LabResultPanel => LAB_LABELS,
        FhirDocType::MedicationOrder => MEDICATION_LABELS,
        FhirDocType::ProblemList => PROBLEM_LABELS,
    }
}

#[derive(Debug)]
struct SectionSpec {
    name: &'static str,
    columns: &'static [&'static str],
}

const RESULTS: SectionSpec = SectionSpec {
    name: "Results",
    columns: &["LOINC Code", "Value", "Unit", "Ref Low", "Ref High", "Flag"],
};
const MEDICATIONS: SectionSpec = SectionSpec {
    name: "Medications",
    columns: &[
        "RxNorm Code",
        "Dose",
        "Unit",
        "Route",
        "Frequency",
        "Period",
    ],
};
const CONDITIONS: SectionSpec = SectionSpec {
    name: "Conditions",
    columns: &[
        "ICD-10-CM Code",
        "Clinical Status",
        "Verification Status",
        "Onset Date",
    ],
};

const fn section_for(doc_type: FhirDocType) -> &'static SectionSpec {
    match doc_type {
        FhirDocType::LabResultPanel => &RESULTS,
        FhirDocType::MedicationOrder => &MEDICATIONS,
        FhirDocType::ProblemList => &CONDITIONS,
    }
}

const ALL_SECTION_NAMES: [&str; 3] = [RESULTS.name, MEDICATIONS.name, CONDITIONS.name];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Heading {
    Own,
    Foreign,
}

/// Classifies a trimmed line as a section heading.
///
/// `[<Name>]` and `## <Name>` are always headings (own or foreign). `<Name>:`
/// is a heading only when `<Name>` is one of the three closed section names;
/// any other `<Label>:` line falls through to scalar parsing.
fn classify_heading(trimmed: &str, own: &str) -> Option<Heading> {
    let classify = |name: &str| {
        if name.eq_ignore_ascii_case(own) {
            Heading::Own
        } else {
            Heading::Foreign
        }
    };
    if let Some(name) = trimmed.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        return Some(classify(name));
    }
    if let Some(name) = trimmed.strip_prefix("## ") {
        return Some(classify(name));
    }
    let name = trimmed.strip_suffix(':')?;
    ALL_SECTION_NAMES
        .iter()
        .any(|n| n.eq_ignore_ascii_case(name))
        .then(|| classify(name))
}

fn find_label(label: &str, specs: &[LabelSpec]) -> Option<Field> {
    specs
        .iter()
        .find(|s| s.labels.iter().any(|l| l.eq_ignore_ascii_case(label)))
        .map(|s| s.field)
}

// ---------------------------------------------------------------------------
// Structural parse
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Table,
    Bullets,
}

#[derive(Debug)]
struct Section<'a> {
    spec: &'static SectionSpec,
    layout: Option<Layout>,
    divider_allowed: bool,
    blank_in_table: bool,
    rows: Vec<Vec<Cell<'a>>>,
}

impl<'a> Section<'a> {
    const fn new(spec: &'static SectionSpec) -> Self {
        Self {
            spec,
            layout: None,
            divider_allowed: false,
            blank_in_table: false,
            rows: Vec::new(),
        }
    }

    fn note_blank(&mut self) {
        if self.layout == Some(Layout::Table) {
            self.blank_in_table = true;
        }
    }

    fn push_row(&mut self, pieces: &[(&'a str, usize)], max_items: usize) -> ParseResult<()> {
        if self.rows.len() >= max_items {
            return Err(Code::ResourceLimitExceeded);
        }
        if pieces.len() != self.spec.columns.len() {
            return Err(Code::RowBindingFailed);
        }
        let mut row = Vec::with_capacity(pieces.len());
        for (piece, base) in pieces {
            row.push(make_cell(piece, *base)?);
        }
        self.rows.push(row);
        Ok(())
    }

    fn push_bullet(&mut self, text: &'a str, start: usize, max_items: usize) -> ParseResult<()> {
        let rest = text.strip_prefix("- ").ok_or(Code::UnsupportedLayout)?;
        let base = start.checked_add(2).ok_or(Code::ResourceLimitExceeded)?;
        let pieces = split_pipes(rest, base)?;
        self.push_row(&pieces, max_items)
    }

    fn table_header(&mut self, text: &str, start: usize) -> ParseResult<()> {
        let pieces = split_table_row(text, start)?.ok_or(Code::UnsupportedLayout)?;
        let header_ok = pieces.len() == self.spec.columns.len()
            && pieces
                .iter()
                .zip(self.spec.columns.iter())
                .all(|((p, _), c)| p.trim_matches(' ').eq_ignore_ascii_case(c));
        if !header_ok {
            return Err(Code::UnsupportedLayout);
        }
        self.layout = Some(Layout::Table);
        self.divider_allowed = true;
        Ok(())
    }

    fn table_line(&mut self, text: &'a str, start: usize, max_items: usize) -> ParseResult<()> {
        if self.blank_in_table {
            return Err(Code::UnsupportedLayout);
        }
        let pieces = split_table_row(text, start)?.ok_or(Code::UnsupportedLayout)?;
        if pieces.iter().all(|(p, _)| is_divider_like(p)) {
            let valid = self.divider_allowed
                && pieces.len() == self.spec.columns.len()
                && pieces.iter().all(|(p, _)| is_valid_divider_cell(p));
            if !valid {
                return Err(Code::UnsupportedLayout);
            }
            self.divider_allowed = false;
            return Ok(());
        }
        self.divider_allowed = false;
        self.push_row(&pieces, max_items)
    }

    /// Consumes one non-blank, non-heading line. Returns `Ok(false)` when the
    /// line is neither a pipe-table line nor a bullet row.
    fn consume(&mut self, line: DocLine<'a>, max_items: usize) -> ParseResult<bool> {
        let text = line.text.trim_end_matches(' ');
        let body = text.trim_start_matches(' ');
        let is_table = body.starts_with('|');
        let is_bullet = body.starts_with("- ");
        if !is_table && !is_bullet {
            return Ok(false);
        }
        if body.len() != text.len() {
            return Err(Code::UnsupportedLayout);
        }
        match (self.layout, is_table) {
            (None, true) => self.table_header(text, line.start)?,
            (None, false) => {
                self.layout = Some(Layout::Bullets);
                self.push_bullet(text, line.start, max_items)?;
            }
            (Some(Layout::Table), true) => self.table_line(text, line.start, max_items)?,
            (Some(Layout::Bullets), false) => self.push_bullet(text, line.start, max_items)?,
            (Some(Layout::Table), false) | (Some(Layout::Bullets), true) => {
                return Err(Code::UnsupportedLayout);
            }
        }
        Ok(true)
    }
}

#[derive(Debug)]
struct RawDocument<'a> {
    scalars: Vec<(Field, Cell<'a>)>,
    rows: Vec<Vec<Cell<'a>>>,
}

impl<'a> RawDocument<'a> {
    fn scalar(&self, field: Field) -> ParseResult<Cell<'a>> {
        self.scalars
            .iter()
            .find(|(f, _)| *f == field)
            .map(|(_, c)| *c)
            .ok_or(Code::RowBindingFailed)
    }
}

fn parse_scalar_line<'a>(
    line: DocLine<'a>,
    specs: &[LabelSpec],
    scalars: &mut Vec<(Field, Cell<'a>)>,
) -> ParseResult<()> {
    let (label_part, value_part) = line.text.split_once(':').ok_or(Code::UnsupportedLayout)?;
    let field = find_label(label_part.trim_matches(' '), specs).ok_or(Code::UnsupportedLayout)?;
    if !value_part.starts_with(' ') {
        return Err(Code::UnsupportedLayout);
    }
    if scalars.iter().any(|(f, _)| *f == field) {
        return Err(Code::MultiRecordUnsupported);
    }
    let value_start = line
        .start
        .checked_add(label_part.len())
        .and_then(|o| o.checked_add(1))
        .ok_or(Code::ResourceLimitExceeded)?;
    scalars.push((field, make_cell(value_part, value_start)?));
    Ok(())
}

fn parse_structure<'a>(
    doc_type: FhirDocType,
    lines: &[DocLine<'a>],
    max_items: usize,
) -> ParseResult<RawDocument<'a>> {
    let specs = labels_for(doc_type);
    let spec = section_for(doc_type);
    let mut scalars: Vec<(Field, Cell<'a>)> = Vec::new();
    let mut section: Option<Section<'a>> = None;

    for line in lines {
        let trimmed = line.text.trim_matches(' ');
        if trimmed.is_empty() {
            if let Some(s) = section.as_mut() {
                s.note_blank();
            }
            continue;
        }
        match classify_heading(trimmed, spec.name) {
            Some(Heading::Own) => {
                if section.is_some() {
                    return Err(Code::MultiRecordUnsupported);
                }
                section = Some(Section::new(spec));
                continue;
            }
            Some(Heading::Foreign) => return Err(Code::UnsupportedLayout),
            None => {}
        }
        match section.as_mut() {
            None => parse_scalar_line(*line, specs, &mut scalars)?,
            Some(s) => {
                if !s.consume(*line, max_items)? {
                    let repeats_scalar = line
                        .text
                        .split_once(':')
                        .and_then(|(label, _)| find_label(label.trim_matches(' '), specs))
                        .is_some_and(|f| scalars.iter().any(|(g, _)| *g == f));
                    return Err(if repeats_scalar {
                        Code::MultiRecordUnsupported
                    } else {
                        Code::UnsupportedLayout
                    });
                }
            }
        }
    }

    for label in specs {
        if !scalars.iter().any(|(f, _)| *f == label.field) {
            return Err(Code::RowBindingFailed);
        }
    }
    let section = section.ok_or(Code::RowBindingFailed)?;
    if section.rows.is_empty() {
        return Err(Code::RowBindingFailed);
    }
    Ok(RawDocument {
        scalars,
        rows: section.rows,
    })
}

// ---------------------------------------------------------------------------
// Semantic checks
// ---------------------------------------------------------------------------

fn text(value: String, cell: Cell<'_>) -> GroundedText {
    GroundedText {
        value,
        span: cell.span,
    }
}

fn verbatim(cell: Cell<'_>) -> GroundedText {
    text(cell.text.to_owned(), cell)
}

fn decimal(value: &FhirDecimal, cell: Cell<'_>) -> GroundedDecimal {
    GroundedDecimal {
        value: value.lexeme().to_owned(),
        span: cell.span,
    }
}

fn date(value: GregorianDate, cell: Cell<'_>) -> GroundedDate {
    GroundedDate {
        value: value.to_iso_string(),
        span: cell.span,
    }
}

/// Matches a unit byte-for-byte against `{ucum_unit} ∪ unit_synonyms`.
///
/// # Errors
///
/// Returns `unit_mismatch` for any other spelling (including case-only variants).
pub fn match_unit(
    ucum_unit: &'static str,
    synonyms: &[&str],
    cell: &str,
) -> Result<&'static str, Code> {
    if cell == ucum_unit || synonyms.contains(&cell) {
        Ok(ucum_unit)
    } else {
        Err(Code::UnitMismatch)
    }
}

fn patient(raw: &RawDocument<'_>) -> ParseResult<GroundedText> {
    let cell = raw.scalar(Field::PatientRef)?;
    let canonical = parse_patient_ref(cell.text).ok_or(Code::InvalidPatientRef)?;
    Ok(text(canonical, cell))
}

fn record_id(
    raw: &RawDocument<'_>,
    field: Field,
    ok: fn(&str) -> bool,
) -> ParseResult<GroundedText> {
    let cell = raw.scalar(field)?;
    if !ok(cell.text) {
        return Err(Code::InvalidRecordId);
    }
    Ok(verbatim(cell))
}

fn grounded_date(
    raw: &RawDocument<'_>,
    field: Field,
) -> ParseResult<(GroundedDate, GregorianDate)> {
    let cell = raw.scalar(field)?;
    let d = parse_grounded_date(cell.text).ok_or(Code::InvalidDate)?;
    Ok((date(d, cell), d))
}

fn row_cells<'r, 'a, const N: usize>(row: &'r [Cell<'a>]) -> ParseResult<&'r [Cell<'a>; N]> {
    row.try_into().map_err(|_| Code::RowBindingFailed)
}

fn check_unique_codes<'s>(codes: impl IntoIterator<Item = &'s str>) -> ParseResult<()> {
    let mut seen: Vec<&str> = Vec::new();
    for code in codes {
        if seen.contains(&code) {
            return Err(Code::DuplicateTerminologyCode);
        }
        seen.push(code);
    }
    Ok(())
}

fn build_lab(raw: &RawDocument<'_>) -> ParseResult<ParsedFhirDocument> {
    let patient_ref = patient(raw)?;
    let panel_id = record_id(raw, Field::PanelId, is_valid_panel_id)?;
    let ts_cell = raw.scalar(Field::CollectedAt)?;
    let ts = parse_utc_timestamp(ts_cell.text).ok_or(Code::InvalidTimestamp)?;
    let status_cell = raw.scalar(Field::ObservationStatus)?;
    let status = ObservationStatus::parse_cell(status_cell.text).ok_or(Code::InvalidEnum)?;

    let mut results = Vec::with_capacity(raw.rows.len());
    let mut typed = Vec::with_capacity(raw.rows.len());
    for row in &raw.rows {
        let [c_code, c_value, c_unit, c_low, c_high, c_flag] = *row_cells::<6>(row)?;
        let entry = lookup_loinc(c_code.text).ok_or(Code::UnknownTerminologyCode)?;
        let value = parse_decimal_cell(c_value.text)?;
        let unit = match_unit(entry.ucum_unit, entry.unit_synonyms, c_unit.text)?;
        let ref_low = parse_decimal_cell(c_low.text)?;
        let ref_high = parse_decimal_cell(c_high.text)?;
        let flag = InterpretationFlag::parse_cell(c_flag.text).ok_or(Code::InvalidEnum)?;
        check_reference_range(entry, &ref_low, &ref_high)?;
        check_lab_value_bounds(entry, &value)?;
        check_interpretation(flag, &value, &ref_low, &ref_high)?;
        results.push(LabResultRow {
            loinc_code: verbatim(c_code),
            value: decimal(&value, c_value),
            unit: text(unit.to_owned(), c_unit),
            ref_low: decimal(&ref_low, c_low),
            ref_high: decimal(&ref_high, c_high),
            flag: text(flag.as_str().to_owned(), c_flag),
        });
        typed.push(TypedLabRow {
            entry,
            value,
            ref_low,
            ref_high,
            flag,
        });
    }
    check_unique_codes(typed.iter().map(|r| r.entry.code))?;

    Ok(ParsedFhirDocument {
        extraction: FhirExtractionV1::LabResultPanel(LabResultPanelExtraction {
            patient_ref,
            panel_id,
            collected_at: GroundedUtcTimestamp {
                value: ts.to_iso_string(),
                span: ts_cell.span,
            },
            observation_status: text(status.as_str().to_owned(), status_cell),
            results,
        }),
        typed: TypedRecord::Lab {
            status,
            rows: typed,
        },
    })
}

fn rxnorm_entry(code: &str) -> ParseResult<&'static RxNormEntry> {
    if is_retired_rxnorm(code) {
        return Err(Code::RetiredTerminologyCode);
    }
    lookup_rxnorm(code).ok_or(Code::UnknownTerminologyCode)
}

fn build_medication(raw: &RawDocument<'_>) -> ParseResult<ParsedFhirDocument> {
    let patient_ref = patient(raw)?;
    let order_id = record_id(raw, Field::OrderId, is_valid_order_id)?;
    let (authored_on, _) = grounded_date(raw, Field::AuthoredOn)?;
    let status_cell = raw.scalar(Field::OrderStatus)?;
    let status = OrderStatus::parse_cell(status_cell.text).ok_or(Code::InvalidEnum)?;
    let intent_cell = raw.scalar(Field::OrderIntent)?;
    let intent = OrderIntent::parse_cell(intent_cell.text).ok_or(Code::InvalidEnum)?;

    let mut medications = Vec::with_capacity(raw.rows.len());
    let mut typed = Vec::with_capacity(raw.rows.len());
    for row in &raw.rows {
        let [c_code, c_dose, c_unit, c_route, c_freq, c_period] = *row_cells::<6>(row)?;
        let entry = rxnorm_entry(c_code.text)?;
        let dose = parse_decimal_cell(c_dose.text)?;
        let unit = match_unit(entry.ucum_unit, entry.unit_synonyms, c_unit.text)?;
        let route = Route::parse_cell(c_route.text).ok_or(Code::InvalidEnum)?;
        if !route.is_allowed_in(entry.allowed_routes) {
            return Err(Code::RouteNotAllowed);
        }
        let frequency = parse_frequency_cell(c_freq.text).ok_or(Code::InvalidFrequency)?;
        let period = parse_period_cell(c_period.text).ok_or(Code::InvalidPeriod)?;
        check_single_dose(entry, &dose)?;
        check_nominal_daily_dose(entry, &dose, frequency, period)?;
        medications.push(MedicationRow {
            rxnorm_code: verbatim(c_code),
            dose: decimal(&dose, c_dose),
            unit: text(unit.to_owned(), c_unit),
            route: text(route.as_str().to_owned(), c_route),
            frequency: text(frequency.to_string(), c_freq),
            period: GroundedPeriod {
                value: period.canonical(),
                span: c_period.span,
            },
        });
        typed.push(TypedMedicationRow {
            entry,
            dose,
            route,
            frequency,
            period,
        });
    }
    check_unique_codes(typed.iter().map(|r| r.entry.code))?;

    Ok(ParsedFhirDocument {
        extraction: FhirExtractionV1::MedicationOrder(MedicationOrderExtraction {
            patient_ref,
            order_id,
            authored_on,
            order_status: text(status.as_str().to_owned(), status_cell),
            order_intent: text(intent.as_str().to_owned(), intent_cell),
            medications,
        }),
        typed: TypedRecord::Medication {
            status,
            intent,
            rows: typed,
        },
    })
}

fn icd10_entry(code: &str) -> ParseResult<&'static Icd10Entry> {
    if is_non_billable_icd10(code) {
        return Err(Code::NonBillableIcd10Code);
    }
    lookup_icd10(code).ok_or(Code::UnknownTerminologyCode)
}

fn build_problem(raw: &RawDocument<'_>) -> ParseResult<ParsedFhirDocument> {
    let patient_ref = patient(raw)?;
    let list_id = record_id(raw, Field::ListId, is_valid_list_id)?;
    let (recorded_date, recorded) = grounded_date(raw, Field::RecordedDate)?;

    let mut conditions = Vec::with_capacity(raw.rows.len());
    let mut typed = Vec::with_capacity(raw.rows.len());
    let mut onsets = Vec::with_capacity(raw.rows.len());
    for row in &raw.rows {
        let [c_code, c_clinical, c_verification, c_onset] = *row_cells::<4>(row)?;
        let entry = icd10_entry(c_code.text)?;
        let clinical = ClinicalStatus::parse_cell(c_clinical.text).ok_or(Code::InvalidEnum)?;
        let verification = VerificationStatus::parse_verification_cell(c_verification.text)?;
        let onset = parse_grounded_date(c_onset.text).ok_or(Code::InvalidDate)?;
        clinical.check_against(verification)?;
        conditions.push(ConditionRow {
            icd10_code: verbatim(c_code),
            clinical_status: text(clinical.as_str().to_owned(), c_clinical),
            verification_status: text(verification.as_str().to_owned(), c_verification),
            onset_date: date(onset, c_onset),
        });
        typed.push(TypedConditionRow {
            entry,
            clinical,
            verification,
        });
        onsets.push(onset);
    }
    check_unique_codes(typed.iter().map(|r| r.entry.code))?;
    for onset in onsets {
        check_date_order(onset, recorded)?;
    }

    Ok(ParsedFhirDocument {
        extraction: FhirExtractionV1::ProblemList(ProblemListExtraction {
            patient_ref,
            list_id,
            recorded_date,
            conditions,
        }),
        typed: TypedRecord::Problem { rows: typed },
    })
}

/// Runs the Stage A document gate (character guard through temporal order).
///
/// `max_items_per_section` is clamped to `1..=MAX_ITEMS_PER_SECTION`'s upper bound;
/// a value of `0` refuses every row as `resource_limit_exceeded`.
///
/// Policy checks (allowed doc types, document byte cap) run before this in
/// [`crate::validate::pre_validate_fhir_document`].
///
/// # Errors
///
/// Returns the exact [`FhirRefuseReasonCode`] of the first failed check.
pub fn parse_fhir_document(
    doc_type: FhirDocType,
    doc: &str,
    max_items_per_section: usize,
) -> ParseResult<ParsedFhirDocument> {
    check_document_characters(doc)?;
    scan_direct_identifiers(doc)?;
    let lines = split_document_lines(doc)?;
    let max_items = max_items_per_section.min(MAX_ITEMS_PER_SECTION);
    let raw = parse_structure(doc_type, &lines, max_items)?;
    match doc_type {
        FhirDocType::LabResultPanel => build_lab(&raw),
        FhirDocType::MedicationOrder => build_medication(&raw),
        FhirDocType::ProblemList => build_problem(&raw),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_refuses_every_bare_carriage_return() {
        assert_eq!(split_document_lines("x\r"), Err(Code::UnsupportedLayout));
        assert_eq!(split_document_lines("\r"), Err(Code::UnsupportedLayout));
        assert_eq!(
            split_document_lines("x\r\nz\r"),
            Err(Code::UnsupportedLayout)
        );
        assert_eq!(split_document_lines("x\ry\n"), Err(Code::UnsupportedLayout));
        assert_eq!(
            split_document_lines("x\r\n"),
            Ok(vec![
                DocLine {
                    text: "x",
                    start: 0
                },
                DocLine { text: "", start: 3 },
            ])
        );
        assert_eq!(
            split_document_lines("x\r\nz"),
            Ok(vec![
                DocLine {
                    text: "x",
                    start: 0
                },
                DocLine {
                    text: "z",
                    start: 3
                },
            ])
        );
        assert_eq!(
            split_document_lines("x"),
            Ok(vec![DocLine {
                text: "x",
                start: 0
            }])
        );
    }

    const LAB: &str = "Patient Ref: PT-100001\nPanel ID: PNL-200001\nCollected At: 2026-01-15T08:30:00Z\nStatus: Final\n\nResults:\n| LOINC Code | Value | Unit | Ref Low | Ref High | Flag |\n| --- | --- | --- | --- | --- | --- |\n| 718-7 | 13.4 | g/dL | 12.0 | 17.5 | N |\n";

    fn lab(doc: &str) -> ParseResult<ParsedFhirDocument> {
        parse_fhir_document(FhirDocType::LabResultPanel, doc, 4)
    }

    #[test]
    fn layout_a_parses_with_exact_spans_and_lexemes() {
        let parsed = lab(LAB);
        assert!(parsed.is_ok(), "{parsed:?}");
        let Ok(parsed) = parsed else { return };
        assert_eq!(parsed.field_count(), 10);
        assert_eq!(parsed.item_count(), 1);
        let FhirExtractionV1::LabResultPanel(x) = parsed.extraction() else {
            unreachable!("lab parse yields lab extraction");
        };
        assert_eq!(x.patient_ref.value, "Patient/PT-100001");
        assert_eq!(
            LAB.get(x.patient_ref.span.start as usize..x.patient_ref.span.end as usize),
            Some("PT-100001")
        );
        let row = x.results.first();
        assert_eq!(row.map(|r| r.value.value.as_str()), Some("13.4"));
        assert_eq!(row.map(|r| r.ref_low.value.as_str()), Some("12.0"));
        assert_eq!(x.observation_status.value, "final");
    }

    #[test]
    fn layout_b_and_heading_styles() {
        for heading in [
            "Results:",
            "[Results]",
            "## Results",
            "  results:  ",
            "[RESULTS]",
        ] {
            let doc = format!(
                "Patient ID: Patient/PT-100001\nPanel ID: PNL-200001\nCollection Time: 2026-01-15T08:30:00Z\nObservation Status: prelim\n{heading}\n- 718-7 | 13.4 | g/dL | 12.0 | 17.5 | normal\n\n- 2345-7 | 99 | mg/dL | 70 | 99 | n\n"
            );
            let parsed = lab(&doc);
            assert!(parsed.is_ok(), "{heading}: {parsed:?}");
        }
    }

    #[test]
    fn structural_refusals() {
        let cases: Vec<(String, Code)> = vec![
            (
                LAB.replace("Results:", "Medications:"),
                Code::UnsupportedLayout,
            ),
            (LAB.replace("Results:", "[Notes]"), Code::UnsupportedLayout),
            (
                LAB.replace("| --- | --- | --- | --- | --- | --- |\n", "\n"),
                Code::UnsupportedLayout,
            ),
            (LAB.replace("| 718-7", " | 718-7"), Code::UnsupportedLayout),
            (
                LAB.replace("| LOINC Code", "| LOINC"),
                Code::UnsupportedLayout,
            ),
            (LAB.replace("Status: Final\n", ""), Code::RowBindingFailed),
            (
                LAB.replace("Status: Final\n", "Status: Final\nStatus: Final\n"),
                Code::MultiRecordUnsupported,
            ),
            (
                LAB.replace("Status: Final\n", "Status:Final\n"),
                Code::UnsupportedLayout,
            ),
            (
                LAB.replace("Status: Final\n", "Lab Name Code: x\n"),
                Code::UnsupportedLayout,
            ),
            (format!("{LAB}Results:\n"), Code::MultiRecordUnsupported),
            (
                format!("{LAB}Patient Ref: PT-100002\n"),
                Code::MultiRecordUnsupported,
            ),
            (format!("{LAB}trailing\n"), Code::UnsupportedLayout),
            (
                format!("{LAB}- 718-7 | 1 | g/dL | 12 | 17 | L\n"),
                Code::UnsupportedLayout,
            ),
            (
                LAB.replace("| 718-7 | 13.4 | g/dL | 12.0 | 17.5 | N |\n", ""),
                Code::RowBindingFailed,
            ),
            (LAB.replace("| N |", "| N | x |"), Code::RowBindingFailed),
            (LAB.replace("| N |", "|  |"), Code::RowBindingFailed),
            (
                LAB.replace("| N |", &format!("| {} |", "N".repeat(257))),
                Code::ResourceLimitExceeded,
            ),
            (
                LAB.replace("PT-100001", &format!("PT-{}", "1".repeat(253))),
                Code::InvalidPatientRef,
            ),
            (
                LAB.replace("PT-100001", &format!("PT-{}", "1".repeat(254))),
                Code::ResourceLimitExceeded,
            ),
            (LAB.replace("Final", "Fin\u{e9}"), Code::UnsupportedLayout),
            (
                LAB.replace("Final\n", "Final\rx\n"),
                Code::UnsupportedLayout,
            ),
            (LAB.replace("Final", "Final\tx"), Code::UnsupportedLayout),
        ];
        for (doc, want) in cases {
            assert_eq!(lab(&doc).err(), Some(want), "{doc:?}");
        }
        let five_rows = format!(
            "{LAB}| 2345-7 | 90 | mg/dL | 70 | 99 | N |\n| 2160-0 | 1 | mg/dL | 0.6 | 1.3 | N |\n| 2951-2 | 140 | mmol/L | 135 | 145 | N |\n| 2823-3 | 4 | mmol/L | 3.5 | 5.1 | N |\n"
        );
        assert_eq!(lab(&five_rows).err(), Some(Code::ResourceLimitExceeded));
        assert_eq!(
            parse_fhir_document(FhirDocType::LabResultPanel, LAB, 0).err(),
            Some(Code::ResourceLimitExceeded)
        );
    }

    #[test]
    fn crlf_lines_keep_exact_spans() {
        let doc = LAB.replace('\n', "\r\n");
        let parsed = lab(&doc);
        assert!(parsed.is_ok(), "{parsed:?}");
        if let Ok(p) = parsed {
            let FhirExtractionV1::LabResultPanel(x) = p.extraction() else {
                unreachable!("lab parse yields lab extraction");
            };
            let s = x.collected_at.span;
            assert_eq!(
                doc.get(s.start as usize..s.end as usize),
                Some("2026-01-15T08:30:00Z")
            );
        }
    }
}
