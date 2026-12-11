//! Closed structural grammar and Stage A semantic checks (Spec 04 §1 Goal 4, §2.4, §4).
//!
//! [`parse_foia_document`] consumes 100% of `document_text` for one `doc_type`
//! and produces one unique [`ParsedFoiaDocument`]: canonical values, exact cell
//! [`ByteSpan`]s, and ordered section rows. Check order (first failure wins):
//!
//! 1. Whole-document ASCII character guard (`unsupported_layout`).
//! 2. Whole-document classified-marking guard (`classified_marking_detected`).
//! 3. Whole-document raw-PII guard (`raw_pii_detected`).
//! 4. Structural grammar, in one pass in document order: scalar header block,
//!    then exactly one section heading and one body layout. Codes:
//!    `unsupported_layout`, `multi_record_unsupported`, `row_binding_failed`,
//!    `resource_limit_exceeded`. End-of-document checks follow: every required
//!    scalar present (label-table order), then the section present with
//!    `>= 1` row (`row_binding_failed`).
//! 5. Scalars in the exact per-`doc_type` order.
//! 6. Section rows in source order: per-column left to right, then the
//!    cross-column row invariants.
//! 7. Cross-row uniqueness, authority agreement, and interval disjointness.
//! 8. Document-level cross-field checks.
//!
//! Structural decisions that the spec leaves to the implementation (identical
//! to `healthcare-fhir-v1`):
//! - A row with the wrong cell count, or an empty cell (after trimming ASCII
//!   spaces), is `row_binding_failed`. An empty scalar value is also
//!   `row_binding_failed`.
//! - The row-count cap is checked when the extra row is reached, before its
//!   cells are inspected.
//! - A line that only looks like a divider (every cell holds only `-` and
//!   spaces) is a divider attempt. It is accepted only as line 2 of a Layout A
//!   table with exactly `C` cells of `>= 3` contiguous `-`.

use keel_core::finance::{GroundedDate, GroundedText};
use keel_core::foia::{
    CuiMarkingRow, CuiMarkingTriageExtraction, FoiaDocType, FoiaExemptionReviewExtraction,
    FoiaExtractionV1, FoiaRedactionRow, FoiaRefuseReasonCode, RedactionBoundaryRow,
    RedactionBoundaryTriageExtraction,
};
use keel_core::span::ByteSpan;

use crate::banner::{ldc_set_is_exclusive, parse_banner, ParsedBanner};
use crate::catalog_data::{
    is_valid_agency_code, is_valid_nara_ldc, lookup_cui_category, lookup_foia_exemption,
    CuiCategoryEntry, FoiaExemptionEntry, NARA_LDCS,
};
use crate::classified_guard::check_classified_markings;
use crate::date::{check_date_order, parse_grounded_date, GregorianDate};
use crate::enums::{
    is_valid_case_id, is_valid_document_id, is_valid_item_id, is_valid_portion_id,
    is_valid_record_id, is_valid_segment_id, parse_line_number, parse_page_ref, Action,
    AuthorityType, BoundaryClarity, DesignationLevel, Disposition, OverallDisposition, PageRef,
    PiiClass, RedactionAction, SegregabilityStatus,
};
use crate::pii_guard::check_raw_pii;
use crate::MAX_ITEMS_PER_SECTION;

type Code = FoiaRefuseReasonCode;
type ParseResult<T> = Result<T, Code>;

/// Common cell length limit: every trimmed scalar value and section cell is `1..=256` bytes.
pub const MAX_CELL_BYTES: usize = 256;

/// Explicit sentinel for "no CUI category" / "no exemption" / "no LDC" cells.
pub const NONE_SENTINEL: &str = "NONE";

// ---------------------------------------------------------------------------
// Parsed document
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TypedRedactionRow {
    pub(crate) exemption: &'static FoiaExemptionEntry,
    pub(crate) cui: Option<&'static CuiCategoryEntry>,
    pub(crate) pii: PiiClass,
    pub(crate) action: Action,
    pub(crate) page: PageRef,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TypedMarkingRow {
    pub(crate) cui: &'static CuiCategoryEntry,
    pub(crate) authority: AuthorityType,
    pub(crate) ldc: Option<&'static str>,
    pub(crate) action: RedactionAction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TypedBoundaryRow {
    pub(crate) start_line: u32,
    pub(crate) end_line: u32,
    pub(crate) exemption: Option<&'static FoiaExemptionEntry>,
    pub(crate) clarity: BoundaryClarity,
    pub(crate) disposition: Disposition,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TypedRecord {
    Exemption {
        overall: OverallDisposition,
        rows: Vec<TypedRedactionRow>,
    },
    Marking {
        designation: DesignationLevel,
        banner: ParsedBanner,
        review: GregorianDate,
        decontrol: GregorianDate,
        rows: Vec<TypedMarkingRow>,
    },
    Boundary {
        status: SegregabilityStatus,
        rows: Vec<TypedBoundaryRow>,
    },
}

/// The unique canonical Stage A parse of one `document_text` for one `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFoiaDocument {
    extraction: FoiaExtractionV1,
    typed: TypedRecord,
}

impl ParsedFoiaDocument {
    /// The parsed `doc_type`.
    #[must_use]
    pub const fn doc_type(&self) -> FoiaDocType {
        self.extraction.doc_type()
    }

    /// Canonical values and exact cell spans, in source row order.
    #[must_use]
    pub const fn extraction(&self) -> &FoiaExtractionV1 {
        &self.extraction
    }

    /// Consumes the parse and returns the canonical extraction.
    #[must_use]
    pub fn into_extraction(self) -> FoiaExtractionV1 {
        self.extraction
    }

    /// Number of section rows (`N`).
    #[must_use]
    pub fn item_count(&self) -> usize {
        match &self.extraction {
            FoiaExtractionV1::FoiaExemptionReview(x) => x.redactions.len(),
            FoiaExtractionV1::CuiMarkingTriage(x) => x.markings.len(),
            FoiaExtractionV1::RedactionBoundaryTriage(x) => x.boundaries.len(),
        }
    }

    /// Exact grounded field count: `5 + 6N`, `6 + 5N`, or `5 + 6N`.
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
pub const fn shape_of(doc_type: FoiaDocType) -> (usize, usize) {
    match doc_type {
        FoiaDocType::FoiaExemptionReview | FoiaDocType::RedactionBoundaryTriage => (5, 6),
        FoiaDocType::CuiMarkingTriage => (6, 5),
    }
}

// ---------------------------------------------------------------------------
// Character guard, lines, and cells
// ---------------------------------------------------------------------------

/// Runs the whole-document ASCII character guard.
///
/// # Errors
///
/// Returns `unsupported_layout` on any byte outside printable ASCII
/// (`0x20..=0x7E`), `\n`, or a complete `\r\n` pair.
pub fn check_document_characters(doc: &str) -> ParseResult<()> {
    let bytes = doc.as_bytes();
    for (idx, byte) in bytes.iter().enumerate() {
        match byte {
            0x20..=0x7E | b'\n' => {}
            b'\r' => {
                let next = idx.checked_add(1).and_then(|n| bytes.get(n));
                if next != Some(&b'\n') {
                    return Err(Code::UnsupportedLayout);
                }
            }
            _ => return Err(Code::UnsupportedLayout),
        }
    }
    Ok(())
}

/// One physical line (terminator excluded) and its absolute byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocLine<'a> {
    pub text: &'a str,
    pub start: usize,
}

/// Splits strictly on `\r\n` or `\n`. A bare `\r` anywhere is refused.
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
    CaseId,
    DocumentId,
    RecordId,
    AgencyCode,
    ReviewDate,
    OverallDisposition,
    DesignationLevel,
    BannerMarking,
    DecontrolDate,
    SegregabilityStatus,
}

#[derive(Debug, Clone, Copy)]
struct LabelSpec {
    field: Field,
    labels: &'static [&'static str],
}

const fn spec(field: Field, labels: &'static [&'static str]) -> LabelSpec {
    LabelSpec { field, labels }
}

const CASE_ID: LabelSpec = spec(Field::CaseId, &["Case ID", "FOIA Case ID"]);
const DOCUMENT_ID: LabelSpec = spec(Field::DocumentId, &["Document ID", "Record ID"]);
const COMPONENT: LabelSpec = spec(Field::AgencyCode, &["Agency Code", "Component"]);
const REVIEW_DATE: LabelSpec = spec(Field::ReviewDate, &["Review Date", "Triage Date"]);

const EXEMPTION_LABELS: &[LabelSpec] = &[
    CASE_ID,
    DOCUMENT_ID,
    COMPONENT,
    REVIEW_DATE,
    spec(
        Field::OverallDisposition,
        &["Overall Disposition", "Disposition"],
    ),
];

const MARKING_LABELS: &[LabelSpec] = &[
    spec(Field::RecordId, &["Record ID", "Document ID"]),
    spec(Field::AgencyCode, &["Agency Code", "Originating Agency"]),
    spec(Field::DesignationLevel, &["Designation Level", "CUI Level"]),
    spec(Field::BannerMarking, &["Banner Marking", "CUI Banner"]),
    REVIEW_DATE,
    spec(
        Field::DecontrolDate,
        &["Decontrol Date", "Scheduled Decontrol Date"],
    ),
];

const BOUNDARY_LABELS: &[LabelSpec] = &[
    CASE_ID,
    DOCUMENT_ID,
    COMPONENT,
    REVIEW_DATE,
    spec(
        Field::SegregabilityStatus,
        &["Segregability Status", "Segregability"],
    ),
];

const fn labels_for(doc_type: FoiaDocType) -> &'static [LabelSpec] {
    match doc_type {
        FoiaDocType::FoiaExemptionReview => EXEMPTION_LABELS,
        FoiaDocType::CuiMarkingTriage => MARKING_LABELS,
        FoiaDocType::RedactionBoundaryTriage => BOUNDARY_LABELS,
    }
}

/// One closed section: heading name and exact Layout A column headers.
#[derive(Debug)]
pub struct SectionSpec {
    pub name: &'static str,
    pub columns: &'static [&'static str],
}

/// `foia_exemption_review` section.
pub const REDACTIONS: SectionSpec = SectionSpec {
    name: "Redactions",
    columns: &[
        "Item ID",
        "Exemption Code",
        "CUI Category",
        "PII Class",
        "Action",
        "Page Ref",
    ],
};

/// `cui_marking_triage` section.
pub const MARKINGS: SectionSpec = SectionSpec {
    name: "Markings",
    columns: &[
        "Portion ID",
        "CUI Category",
        "Authority Type",
        "Dissemination Control",
        "Redaction Action",
    ],
};

/// `redaction_boundary_triage` section.
pub const BOUNDARIES: SectionSpec = SectionSpec {
    name: "Boundaries",
    columns: &[
        "Segment ID",
        "Start Line",
        "End Line",
        "Exemption Code",
        "Boundary Clarity",
        "Disposition",
    ],
};

/// The closed section for `doc_type`.
#[must_use]
pub const fn section_for(doc_type: FoiaDocType) -> &'static SectionSpec {
    match doc_type {
        FoiaDocType::FoiaExemptionReview => &REDACTIONS,
        FoiaDocType::CuiMarkingTriage => &MARKINGS,
        FoiaDocType::RedactionBoundaryTriage => &BOUNDARIES,
    }
}

const ALL_SECTION_NAMES: [&str; 3] = [REDACTIONS.name, MARKINGS.name, BOUNDARIES.name];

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
    doc_type: FoiaDocType,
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
// Semantic helpers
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

fn date(value: GregorianDate, cell: Cell<'_>) -> GroundedDate {
    GroundedDate {
        value: value.to_iso_string(),
        span: cell.span,
    }
}

fn checked_id(
    raw: &RawDocument<'_>,
    field: Field,
    ok: fn(&str) -> bool,
    code: Code,
) -> ParseResult<GroundedText> {
    let cell = raw.scalar(field)?;
    if !ok(cell.text) {
        return Err(code);
    }
    Ok(verbatim(cell))
}

fn agency(raw: &RawDocument<'_>) -> ParseResult<GroundedText> {
    checked_id(
        raw,
        Field::AgencyCode,
        is_valid_agency_code,
        Code::UnknownAgencyCode,
    )
}

fn grounded_date(
    raw: &RawDocument<'_>,
    field: Field,
) -> ParseResult<(GroundedDate, GregorianDate)> {
    let cell = raw.scalar(field)?;
    let d = parse_grounded_date(cell.text).ok_or(Code::InvalidDate)?;
    Ok((date(d, cell), d))
}

fn scalar_enum<T: Copy>(
    raw: &RawDocument<'_>,
    field: Field,
    parse: fn(&str) -> Option<T>,
    as_str: fn(T) -> &'static str,
) -> ParseResult<(GroundedText, T)> {
    let cell = raw.scalar(field)?;
    let v = parse(cell.text).ok_or(Code::InvalidEnum)?;
    Ok((text(as_str(v).to_owned(), cell), v))
}

fn cell_enum<T: Copy>(
    cell: Cell<'_>,
    parse: fn(&str) -> Option<T>,
    as_str: fn(T) -> &'static str,
) -> ParseResult<(GroundedText, T)> {
    let v = parse(cell.text).ok_or(Code::InvalidEnum)?;
    Ok((text(as_str(v).to_owned(), cell), v))
}

fn row_cells<'r, 'a, const N: usize>(row: &'r [Cell<'a>]) -> ParseResult<&'r [Cell<'a>; N]> {
    row.try_into().map_err(|_| Code::RowBindingFailed)
}

fn check_unique_ids<'s>(ids: impl IntoIterator<Item = &'s str>) -> ParseResult<()> {
    let mut seen: Vec<&str> = Vec::new();
    for id in ids {
        if seen.contains(&id) {
            return Err(Code::DuplicateItemId);
        }
        seen.push(id);
    }
    Ok(())
}

/// Statutory exemption (`NONE` refused) for `foia_exemption_review`.
fn statutory_exemption(cell: &str) -> ParseResult<&'static FoiaExemptionEntry> {
    lookup_foia_exemption(cell).ok_or(Code::InvalidExemptionCode)
}

/// Statutory exemption or `NONE` for `redaction_boundary_triage`.
fn optional_exemption(cell: &str) -> ParseResult<Option<&'static FoiaExemptionEntry>> {
    if cell == NONE_SENTINEL {
        return Ok(None);
    }
    statutory_exemption(cell).map(Some)
}

// ---------------------------------------------------------------------------
// foia_exemption_review
// ---------------------------------------------------------------------------

/// Row `exemption_cui_conflict` then Keel-local `pii_floor_violation`.
fn check_redaction_row(row: &TypedRedactionRow) -> ParseResult<()> {
    if row.exemption.code == "(b)(1)"
        && (row.cui.is_some() || !matches!(row.action, Action::Withhold | Action::Refer))
    {
        return Err(Code::ExemptionCuiConflict);
    }
    if row.pii != PiiClass::None
        && (!matches!(row.exemption.code, "(b)(6)" | "(b)(7)(C)")
            || !matches!(row.action, Action::Redact | Action::Withhold))
    {
        return Err(Code::PiiFloorViolation);
    }
    Ok(())
}

/// Document `overall_disposition` consistency.
fn check_overall_disposition(
    overall: OverallDisposition,
    rows: &[TypedRedactionRow],
) -> ParseResult<()> {
    let ok = match overall {
        OverallDisposition::FullWithhold => rows.iter().all(|r| r.action == Action::Withhold),
        OverallDisposition::ReferToOriginator => rows.iter().all(|r| r.action == Action::Refer),
        OverallDisposition::PartialRelease => rows
            .iter()
            .any(|r| matches!(r.action, Action::Redact | Action::SegregateRelease)),
    };
    if ok {
        Ok(())
    } else {
        Err(Code::DispositionConflict)
    }
}

fn redaction_row(row: &[Cell<'_>]) -> ParseResult<(FoiaRedactionRow, TypedRedactionRow)> {
    let [c_item, c_exemption, c_cui, c_pii, c_action, c_page] = *row_cells::<6>(row)?;
    if !is_valid_item_id(c_item.text) {
        return Err(Code::InvalidItemId);
    }
    let exemption = statutory_exemption(c_exemption.text)?;
    let cui = if c_cui.text == NONE_SENTINEL {
        None
    } else {
        Some(lookup_cui_category(c_cui.text).ok_or(Code::UnknownCuiCategory)?)
    };
    let (pii_class, pii) = cell_enum(c_pii, PiiClass::parse_cell, PiiClass::as_str)?;
    let (action_text, action) = cell_enum(c_action, Action::parse_cell, Action::as_str)?;
    let page = parse_page_ref(c_page.text).ok_or(Code::InvalidPageRef)?;
    let typed = TypedRedactionRow {
        exemption,
        cui,
        pii,
        action,
        page,
    };
    check_redaction_row(&typed)?;
    let grounded = FoiaRedactionRow {
        item_id: verbatim(c_item),
        exemption_code: verbatim(c_exemption),
        cui_category: verbatim(c_cui),
        pii_class,
        action: action_text,
        page_ref: verbatim(c_page),
    };
    Ok((grounded, typed))
}

fn build_exemption(raw: &RawDocument<'_>) -> ParseResult<ParsedFoiaDocument> {
    let case_id = checked_id(raw, Field::CaseId, is_valid_case_id, Code::InvalidCaseId)?;
    let document_id = checked_id(
        raw,
        Field::DocumentId,
        is_valid_document_id,
        Code::InvalidDocumentId,
    )?;
    let agency_code = agency(raw)?;
    let (review_date, _) = grounded_date(raw, Field::ReviewDate)?;
    let (overall_disposition, overall) = scalar_enum(
        raw,
        Field::OverallDisposition,
        OverallDisposition::parse_cell,
        OverallDisposition::as_str,
    )?;

    let mut redactions = Vec::with_capacity(raw.rows.len());
    let mut typed = Vec::with_capacity(raw.rows.len());
    for row in &raw.rows {
        let (g, t) = redaction_row(row)?;
        redactions.push(g);
        typed.push(t);
    }
    check_unique_ids(redactions.iter().map(|r| r.item_id.value.as_str()))?;
    check_overall_disposition(overall, &typed)?;

    Ok(ParsedFoiaDocument {
        extraction: FoiaExtractionV1::FoiaExemptionReview(FoiaExemptionReviewExtraction {
            case_id,
            document_id,
            agency_code,
            review_date,
            overall_disposition,
            redactions,
        }),
        typed: TypedRecord::Exemption {
            overall,
            rows: typed,
        },
    })
}

// ---------------------------------------------------------------------------
// cui_marking_triage
// ---------------------------------------------------------------------------

const fn authority_allowed(entry: &CuiCategoryEntry, authority: AuthorityType) -> bool {
    match authority {
        AuthorityType::Basic => entry.basic_allowed,
        AuthorityType::Specified => entry.specified_allowed,
    }
}

fn static_ldc(cell: &str) -> ParseResult<Option<&'static str>> {
    if cell == NONE_SENTINEL {
        return Ok(None);
    }
    if !is_valid_nara_ldc(cell) {
        return Err(Code::UnknownLdc);
    }
    NARA_LDCS
        .iter()
        .copied()
        .find(|l| *l == cell)
        .map(Some)
        .ok_or(Code::UnknownLdc)
}

fn marking_row(row: &[Cell<'_>]) -> ParseResult<(CuiMarkingRow, TypedMarkingRow)> {
    let [c_portion, c_cui, c_authority, c_ldc, c_action] = *row_cells::<5>(row)?;
    if !is_valid_portion_id(c_portion.text) {
        return Err(Code::InvalidItemId);
    }
    let cui = lookup_cui_category(c_cui.text).ok_or(Code::UnknownCuiCategory)?;
    let (authority_text, authority) = cell_enum(
        c_authority,
        AuthorityType::parse_cell,
        AuthorityType::as_str,
    )?;
    let ldc = static_ldc(c_ldc.text)?;
    let (action_text, action) = cell_enum(
        c_action,
        RedactionAction::parse_cell,
        RedactionAction::as_str,
    )?;
    if !authority_allowed(cui, authority) {
        return Err(Code::CuiAuthorityConflict);
    }
    let grounded = CuiMarkingRow {
        portion_id: verbatim(c_portion),
        cui_category: verbatim(c_cui),
        authority_type: authority_text,
        ldc: verbatim(c_ldc),
        redaction_action: action_text,
    };
    Ok((
        grounded,
        TypedMarkingRow {
            cui,
            authority,
            ldc,
            action,
        },
    ))
}

/// Cross-row: rows sharing a `cui_category` share one `authority_type`.
fn check_authority_agreement(rows: &[TypedMarkingRow]) -> ParseResult<()> {
    for (i, a) in rows.iter().enumerate() {
        let conflict = rows
            .iter()
            .skip(i.saturating_add(1))
            .any(|b| b.cui.code == a.cui.code && b.authority != a.authority);
        if conflict {
            return Err(Code::CuiAuthorityConflict);
        }
    }
    Ok(())
}

/// Document `cui_banner_mismatch`: category set, bidirectional `SP-`,
/// designation level, and LDC set (with mutual exclusion).
fn check_banner_consistency(
    banner: &ParsedBanner,
    designation: DesignationLevel,
    rows: &[TypedMarkingRow],
) -> ParseResult<()> {
    let mismatch = Err(Code::CuiBannerMismatch);
    for row in rows {
        let Some(token) = banner
            .categories
            .iter()
            .find(|c| c.entry.code == row.cui.code)
        else {
            return mismatch;
        };
        if token.specified != (row.authority == AuthorityType::Specified) {
            return mismatch;
        }
    }
    if !banner
        .categories
        .iter()
        .all(|c| rows.iter().any(|r| r.cui.code == c.entry.code))
    {
        return mismatch;
    }
    let any_specified = rows.iter().any(|r| r.authority == AuthorityType::Specified);
    if (designation == DesignationLevel::Specified) != any_specified {
        return mismatch;
    }
    let mut row_ldcs: Vec<&str> = rows.iter().filter_map(|r| r.ldc).collect();
    row_ldcs.sort_unstable();
    row_ldcs.dedup();
    if row_ldcs != banner.ldcs || !ldc_set_is_exclusive(&row_ldcs) {
        return mismatch;
    }
    Ok(())
}

fn build_marking(raw: &RawDocument<'_>) -> ParseResult<ParsedFoiaDocument> {
    let record_id = checked_id(
        raw,
        Field::RecordId,
        is_valid_record_id,
        Code::InvalidRecordId,
    )?;
    let agency_code = agency(raw)?;
    let (designation_level, designation) = scalar_enum(
        raw,
        Field::DesignationLevel,
        DesignationLevel::parse_cell,
        DesignationLevel::as_str,
    )?;
    let banner_cell = raw.scalar(Field::BannerMarking)?;
    let banner = parse_banner(banner_cell.text)?;
    let (review_date, review) = grounded_date(raw, Field::ReviewDate)?;
    let (decontrol_date, decontrol) = grounded_date(raw, Field::DecontrolDate)?;

    let mut markings = Vec::with_capacity(raw.rows.len());
    let mut typed = Vec::with_capacity(raw.rows.len());
    for row in &raw.rows {
        let (g, t) = marking_row(row)?;
        markings.push(g);
        typed.push(t);
    }
    check_unique_ids(markings.iter().map(|r| r.portion_id.value.as_str()))?;
    check_authority_agreement(&typed)?;
    check_banner_consistency(&banner, designation, &typed)?;
    check_date_order(review, decontrol)?;

    Ok(ParsedFoiaDocument {
        extraction: FoiaExtractionV1::CuiMarkingTriage(CuiMarkingTriageExtraction {
            record_id,
            agency_code,
            designation_level,
            banner_marking: verbatim(banner_cell),
            review_date,
            decontrol_date,
            markings,
        }),
        typed: TypedRecord::Marking {
            designation,
            banner,
            review,
            decontrol,
            rows: typed,
        },
    })
}

// ---------------------------------------------------------------------------
// redaction_boundary_triage
// ---------------------------------------------------------------------------

fn line_cell(cell: Cell<'_>) -> ParseResult<(GroundedText, u32)> {
    let n = parse_line_number(cell.text).ok_or(Code::InvalidLineRange)?;
    Ok((text(n.to_string(), cell), n))
}

/// Row invariants: `start <= end`, ambiguity escalation, then clear-row
/// disposition rules.
fn check_boundary_row(row: &TypedBoundaryRow) -> ParseResult<()> {
    if row.start_line > row.end_line {
        return Err(Code::InvalidLineRange);
    }
    match row.clarity {
        BoundaryClarity::Ambiguous => {
            if row.disposition != Disposition::EscalateHuman {
                return Err(Code::AmbiguousBoundaryUnhandled);
            }
        }
        BoundaryClarity::Clear => {
            let ok = match row.disposition {
                Disposition::EscalateHuman => false,
                Disposition::Release => row.exemption.is_none(),
                Disposition::Redact | Disposition::Withhold => row.exemption.is_some(),
            };
            if !ok {
                return Err(Code::DispositionConflict);
            }
        }
    }
    Ok(())
}

/// Cross-row: inclusive `[s1, e1]` and `[s2, e2]` overlap iff `s1 <= e2 && s2 <= e1`.
fn check_disjoint_intervals(rows: &[TypedBoundaryRow]) -> ParseResult<()> {
    for (i, a) in rows.iter().enumerate() {
        let overlap = rows
            .iter()
            .skip(i.saturating_add(1))
            .any(|b| a.start_line <= b.end_line && b.start_line <= a.end_line);
        if overlap {
            return Err(Code::OverlappingRedactionBoundary);
        }
    }
    Ok(())
}

/// Document `segregability_status` consistency.
fn check_segregability(status: SegregabilityStatus, rows: &[TypedBoundaryRow]) -> ParseResult<()> {
    let any_ambiguous = rows.iter().any(|r| r.clarity == BoundaryClarity::Ambiguous);
    let all_withhold = rows.iter().all(|r| r.disposition == Disposition::Withhold);
    let ok = match status {
        SegregabilityStatus::RequiresHumanReview => any_ambiguous,
        SegregabilityStatus::NonSegregable => !any_ambiguous && all_withhold,
        SegregabilityStatus::Segregable => !any_ambiguous && !all_withhold,
    };
    if ok {
        Ok(())
    } else {
        Err(Code::DispositionConflict)
    }
}

fn boundary_row(row: &[Cell<'_>]) -> ParseResult<(RedactionBoundaryRow, TypedBoundaryRow)> {
    let [c_segment, c_from, c_to, c_exemption, c_clarity, c_disposition] = *row_cells::<6>(row)?;
    if !is_valid_segment_id(c_segment.text) {
        return Err(Code::InvalidItemId);
    }
    let (start_text, start_line) = line_cell(c_from)?;
    let (end_text, end_line) = line_cell(c_to)?;
    let exemption = optional_exemption(c_exemption.text)?;
    let (clarity_text, clarity) = cell_enum(
        c_clarity,
        BoundaryClarity::parse_cell,
        BoundaryClarity::as_str,
    )?;
    let (disposition_text, disposition) =
        cell_enum(c_disposition, Disposition::parse_cell, Disposition::as_str)?;
    let typed = TypedBoundaryRow {
        start_line,
        end_line,
        exemption,
        clarity,
        disposition,
    };
    check_boundary_row(&typed)?;
    let grounded = RedactionBoundaryRow {
        segment_id: verbatim(c_segment),
        start_line: start_text,
        end_line: end_text,
        exemption_code: verbatim(c_exemption),
        boundary_clarity: clarity_text,
        disposition: disposition_text,
    };
    Ok((grounded, typed))
}

fn build_boundary(raw: &RawDocument<'_>) -> ParseResult<ParsedFoiaDocument> {
    let case_id = checked_id(raw, Field::CaseId, is_valid_case_id, Code::InvalidCaseId)?;
    let document_id = checked_id(
        raw,
        Field::DocumentId,
        is_valid_document_id,
        Code::InvalidDocumentId,
    )?;
    let agency_code = agency(raw)?;
    let (review_date, _) = grounded_date(raw, Field::ReviewDate)?;
    let (segregability_status, status) = scalar_enum(
        raw,
        Field::SegregabilityStatus,
        SegregabilityStatus::parse_cell,
        SegregabilityStatus::as_str,
    )?;

    let mut boundaries = Vec::with_capacity(raw.rows.len());
    let mut typed = Vec::with_capacity(raw.rows.len());
    for row in &raw.rows {
        let (g, t) = boundary_row(row)?;
        boundaries.push(g);
        typed.push(t);
    }
    check_unique_ids(boundaries.iter().map(|r| r.segment_id.value.as_str()))?;
    check_disjoint_intervals(&typed)?;
    check_segregability(status, &typed)?;

    Ok(ParsedFoiaDocument {
        extraction: FoiaExtractionV1::RedactionBoundaryTriage(RedactionBoundaryTriageExtraction {
            case_id,
            document_id,
            agency_code,
            review_date,
            segregability_status,
            boundaries,
        }),
        typed: TypedRecord::Boundary {
            status,
            rows: typed,
        },
    })
}

/// Runs the Stage A document gate (character guard through document-level checks).
///
/// `max_items_per_section` is clamped to [`MAX_ITEMS_PER_SECTION`]; a value of
/// `0` refuses every row as `resource_limit_exceeded`.
///
/// Policy checks (allowed doc types, document byte cap) run before this in
/// [`crate::validate::pre_validate_foia_document`].
///
/// # Errors
///
/// Returns the exact [`FoiaRefuseReasonCode`] of the first failed check.
pub fn parse_foia_document(
    doc_type: FoiaDocType,
    doc: &str,
    max_items_per_section: usize,
) -> ParseResult<ParsedFoiaDocument> {
    check_document_characters(doc)?;
    check_classified_markings(doc)?;
    check_raw_pii(doc)?;
    let lines = split_document_lines(doc)?;
    let max_items = max_items_per_section.min(MAX_ITEMS_PER_SECTION);
    let raw = parse_structure(doc_type, &lines, max_items)?;
    match doc_type {
        FoiaDocType::FoiaExemptionReview => build_exemption(&raw),
        FoiaDocType::CuiMarkingTriage => build_marking(&raw),
        FoiaDocType::RedactionBoundaryTriage => build_boundary(&raw),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOIA: &str = "Case ID: FOIA-2026-0001234\nDocument ID: DOC-918273645\nAgency Code: DOJ\nReview Date: March 3, 2026\nOverall Disposition: partial release\n\nRedactions:\n| Item ID | Exemption Code | CUI Category | PII Class | Action | Page Ref |\n| --- | --- | --- | --- | --- | --- |\n| RED-001 | (b)(6) | PRVCY | email | redact | p.2-4 |\n| RED-002 | (b)(1) | NONE | none | withhold | p.5 |\n";

    #[test]
    fn layout_a_parses_with_exact_spans() {
        let parsed = parse_foia_document(FoiaDocType::FoiaExemptionReview, FOIA, 4);
        assert!(parsed.is_ok(), "{parsed:?}");
        let Ok(parsed) = parsed else { return };
        assert_eq!(parsed.field_count(), 17);
        assert_eq!(parsed.item_count(), 2);
        let FoiaExtractionV1::FoiaExemptionReview(x) = parsed.extraction() else {
            unreachable!("exemption parse yields exemption extraction");
        };
        assert_eq!(x.review_date.value, "2026-03-03");
        assert_eq!(
            FOIA.get(x.review_date.span.start as usize..x.review_date.span.end as usize),
            Some("March 3, 2026")
        );
        assert_eq!(x.overall_disposition.value, "partial_release");
    }

    #[test]
    fn crlf_keeps_exact_spans() {
        let doc = FOIA.replace('\n', "\r\n");
        let parsed = parse_foia_document(FoiaDocType::FoiaExemptionReview, &doc, 4);
        assert!(parsed.is_ok(), "{parsed:?}");
        if let Ok(p) = parsed {
            let FoiaExtractionV1::FoiaExemptionReview(x) = p.extraction() else {
                unreachable!("exemption parse yields exemption extraction");
            };
            let s = x.document_id.span;
            assert_eq!(
                doc.get(s.start as usize..s.end as usize),
                Some("DOC-918273645")
            );
        }
    }

    #[test]
    fn split_refuses_bare_carriage_return() {
        assert_eq!(split_document_lines("x\r"), Err(Code::UnsupportedLayout));
        assert_eq!(split_document_lines("x\ry\n"), Err(Code::UnsupportedLayout));
        assert!(split_document_lines("x\r\ny").is_ok());
    }
}
