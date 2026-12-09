//! Whole-document character guard and closed structural grammar parser (Spec 02 §2.4, §§4.2-4.4).
//!
//! [`parse_oscal_document`] consumes 100% of `document_text` for one `doc_type`
//! and produces one unique canonical [`ParsedOscalDocument`]: exact cell
//! [`ByteSpan`]s, canonical values, source-derived optional-field presence,
//! and ordered section rows. Every deviation from the grammar fails closed.
//!
//! Check order (deterministic, first failure wins):
//! 1. Character guard over the whole document (`parse_error`).
//! 2. Strict `\r\n` / `\n` line splitting; bare `\r` is refused (`parse_error`).
//! 3. Structural grammar: scalar header block, then closed section blocks.
//! 4. Field semantics: control ID first, then scalars in label-table order,
//!    then section rows in source order.
//! 5. POA&M temporal and status/date coupling invariants.

use keel_core::finance::{GroundedDate, GroundedText};
use keel_core::oscal::{
    AssessmentFindingExtraction, AssessmentMethod, AssessmentObservation, ControlOrigination,
    FindingStatus, GroundedUtcTimestamp, ImplementationStatus, OscalDocType, OscalExtraction,
    OscalRefuseReasonCode, PoamItemExtraction, PoamMilestone, PoamStatus, RiskLevel,
    SspControlImplementationExtraction, SspEvidenceRef, SspStatement,
};
use keel_core::span::ByteSpan;

use crate::date::{parse_source_date, parse_utc_timestamp, GregorianDate};
use crate::enums::ClosedOscalEnum;
use crate::validate::{MAX_DOCUMENT_BYTES, MAX_ITEMS_PER_SECTION};
use crate::{is_active_control, is_active_objective, is_active_statement, is_withdrawn_control};

type Code = OscalRefuseReasonCode;
type ParseResult<T> = Result<T, Code>;

/// Common cell length limit: every trimmed cell is `1..=MAX_CELL_BYTES` UTF-8 bytes.
pub const MAX_CELL_BYTES: usize = 256;

/// Deployment-derived parse limits (from the effective policy).
#[derive(Debug, Clone, Copy)]
pub struct ParseLimits<'a> {
    /// Lowercase NIST family allowlist (for example `["ac", "au"]`).
    pub allowed_control_families: &'a [String],
    /// Maximum data rows per section (`1..=12`).
    pub max_items_per_section: usize,
}

/// The unique canonical parse of one `document_text` for one `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedOscalDocument {
    extraction: OscalExtraction,
}

impl ParsedOscalDocument {
    /// The parsed `doc_type`.
    #[must_use]
    pub const fn doc_type(&self) -> OscalDocType {
        self.extraction.doc_type()
    }

    /// Canonical values and exact cell spans, in source row order.
    #[must_use]
    pub const fn extraction(&self) -> &OscalExtraction {
        &self.extraction
    }

    /// Consumes the parse and returns the canonical extraction.
    #[must_use]
    pub fn into_extraction(self) -> OscalExtraction {
        self.extraction
    }
}

// ---------------------------------------------------------------------------
// Character guard & line splitting
// ---------------------------------------------------------------------------

/// Returns `true` for any character forbidden anywhere in `document_text`.
///
/// `\n` and `\r` are handled by line splitting and are not forbidden here.
/// Forbidden: every control character (C0, DEL, C1), every Unicode whitespace
/// other than ASCII space, `U+061C`, and the bidi and zero-width format ranges.
#[must_use]
pub fn is_forbidden_char(ch: char) -> bool {
    if matches!(ch, ' ' | '\n' | '\r') {
        return false;
    }
    ch.is_control()
        || ch.is_whitespace()
        || matches!(
            ch,
            '\u{061C}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

/// Runs the whole-document character guard.
///
/// # Errors
///
/// Returns `parse_error` when any forbidden character occurs anywhere.
pub fn check_document_characters(doc: &str) -> ParseResult<()> {
    if doc.chars().any(is_forbidden_char) {
        return Err(Code::ParseError);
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
/// Returns `parse_error` on a bare `\r` or offset overflow.
pub fn split_document_lines(doc: &str) -> ParseResult<Vec<DocLine<'_>>> {
    let mut out = Vec::new();
    let mut rest = doc;
    let mut offset: usize = 0;
    loop {
        if let Some(pos) = rest.find('\n') {
            let raw = rest.get(..pos).ok_or(Code::ParseError)?;
            let text = raw.strip_suffix('\r').unwrap_or(raw);
            if text.contains('\r') {
                return Err(Code::ParseError);
            }
            out.push(DocLine {
                text,
                start: offset,
            });
            let consumed = pos.checked_add(1).ok_or(Code::ParseError)?;
            offset = offset.checked_add(consumed).ok_or(Code::ParseError)?;
            rest = rest.get(consumed..).ok_or(Code::ParseError)?;
        } else {
            if rest.contains('\r') {
                return Err(Code::ParseError);
            }
            if !rest.is_empty() {
                out.push(DocLine {
                    text: rest,
                    start: offset,
                });
            }
            return Ok(out);
        }
    }
}

/// Trims ASCII spaces only and returns the trimmed slice and its absolute start.
fn trim_spaces(s: &str, base: usize) -> ParseResult<(&str, usize)> {
    let without_lead = s.trim_start_matches(' ');
    let lead = s
        .len()
        .checked_sub(without_lead.len())
        .ok_or(Code::ParseError)?;
    let start = base.checked_add(lead).ok_or(Code::ParseError)?;
    Ok((without_lead.trim_end_matches(' '), start))
}

/// Converts an absolute `[start, start + len)` range into a [`ByteSpan`].
fn to_span(start: usize, len: usize) -> ParseResult<ByteSpan> {
    let end = start.checked_add(len).ok_or(Code::ResourceLimitExceeded)?;
    Ok(ByteSpan {
        start: u32::try_from(start).map_err(|_| Code::ResourceLimitExceeded)?,
        end: u32::try_from(end).map_err(|_| Code::ResourceLimitExceeded)?,
    })
}

// ---------------------------------------------------------------------------
// Closed grammar tables
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    SystemName,
    ControlId,
    ImplementationStatus,
    ControlOrigination,
    ResponsibleRole,
    LastReviewedDate,
    PoamId,
    WeaknessTitle,
    RiskLevel,
    PoamStatus,
    DetectedDate,
    ScheduledCompletionDate,
    RemediationOwner,
    ActualCompletionDate,
    FindingId,
    ObjectiveId,
    FindingStatus,
    AssessmentMethod,
    AssessorRole,
}

#[derive(Debug, Clone, Copy)]
struct LabelSpec {
    field: Field,
    labels: &'static [&'static str],
    required: bool,
}

const fn req(field: Field, labels: &'static [&'static str]) -> LabelSpec {
    LabelSpec {
        field,
        labels,
        required: true,
    }
}

const SSP_LABELS: &[LabelSpec] = &[
    req(Field::SystemName, &["System Name", "System"]),
    req(Field::ControlId, &["Control ID", "Control"]),
    req(
        Field::ImplementationStatus,
        &["Implementation Status", "Status"],
    ),
    req(
        Field::ControlOrigination,
        &["Control Origination", "Origination"],
    ),
    req(Field::ResponsibleRole, &["Responsible Role", "Owner"]),
    req(
        Field::LastReviewedDate,
        &["Last Reviewed Date", "Reviewed Date"],
    ),
];

const POAM_LABELS: &[LabelSpec] = &[
    req(Field::SystemName, &["System Name", "System"]),
    req(Field::PoamId, &["POA&M ID", "POAM ID"]),
    req(Field::ControlId, &["Control ID", "Control"]),
    req(Field::WeaknessTitle, &["Weakness Title", "Weakness"]),
    req(Field::RiskLevel, &["Risk Level", "Severity"]),
    req(Field::PoamStatus, &["POA&M Status", "Status"]),
    req(Field::DetectedDate, &["Detected Date", "Discovery Date"]),
    req(
        Field::ScheduledCompletionDate,
        &["Scheduled Completion Date", "Scheduled Completion"],
    ),
    req(Field::RemediationOwner, &["Remediation Owner", "Owner"]),
    LabelSpec {
        field: Field::ActualCompletionDate,
        labels: &["Actual Completion Date", "Completion Date"],
        required: false,
    },
];

const ASSESSMENT_LABELS: &[LabelSpec] = &[
    req(Field::SystemName, &["System Name", "System"]),
    req(Field::FindingId, &["Finding ID", "Finding"]),
    req(Field::ControlId, &["Control ID", "Control"]),
    req(Field::ObjectiveId, &["Objective ID", "Objective"]),
    req(Field::FindingStatus, &["Finding Status", "Status"]),
    req(Field::AssessmentMethod, &["Assessment Method", "Method"]),
    req(Field::AssessorRole, &["Assessor Role", "Assessor"]),
];

const fn labels_for(doc_type: OscalDocType) -> &'static [LabelSpec] {
    match doc_type {
        OscalDocType::SspControlImplementation => SSP_LABELS,
        OscalDocType::PoamItem => POAM_LABELS,
        OscalDocType::AssessmentFinding => ASSESSMENT_LABELS,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Statements,
    Evidence,
    Milestones,
    Observations,
}

impl SectionKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Statements => "Statements",
            Self::Evidence => "Evidence",
            Self::Milestones => "Milestones",
            Self::Observations => "Observations",
        }
    }

    const fn columns(self) -> &'static [&'static str] {
        match self {
            Self::Statements => &["Statement ID", "Description"],
            Self::Evidence => &["Title", "Artifact Ref"],
            Self::Milestones => &["Description", "Target Date"],
            Self::Observations => &[
                "Observation ID",
                "Collected At",
                "Description",
                "Evidence Ref",
            ],
        }
    }
}

const fn sections_for(doc_type: OscalDocType) -> &'static [SectionKind] {
    match doc_type {
        OscalDocType::SspControlImplementation => &[SectionKind::Statements, SectionKind::Evidence],
        OscalDocType::PoamItem => &[SectionKind::Milestones],
        OscalDocType::AssessmentFinding => &[SectionKind::Observations],
    }
}

/// Matches `<Name>:`, `[<Name>]`, or `## <Name>` against the doc type's sections.
fn match_heading(trimmed: &str, kinds: &[SectionKind]) -> Option<SectionKind> {
    let name = if let Some(n) = trimmed.strip_suffix(':') {
        n
    } else if let Some(n) = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    {
        n
    } else {
        trimmed.strip_prefix("## ")?
    };
    kinds
        .iter()
        .copied()
        .find(|k| k.name().eq_ignore_ascii_case(name))
}

// ---------------------------------------------------------------------------
// Structural parse
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct RawCell<'a> {
    text: &'a str,
    span: ByteSpan,
}

/// Builds one trimmed, non-empty, size-bounded cell.
fn make_cell(segment: &str, base: usize) -> ParseResult<RawCell<'_>> {
    let (text, start) = trim_spaces(segment, base)?;
    if text.is_empty() {
        return Err(Code::RowBindingFailed);
    }
    if text.len() > MAX_CELL_BYTES {
        return Err(Code::ResourceLimitExceeded);
    }
    Ok(RawCell {
        text,
        span: to_span(start, text.len())?,
    })
}

/// Splits `segment` on `|` and returns each piece with its absolute start.
fn split_pipes(segment: &str, base: usize) -> ParseResult<Vec<(&str, usize)>> {
    let mut out = Vec::new();
    let mut offset = base;
    for piece in segment.split('|') {
        out.push((piece, offset));
        offset = offset
            .checked_add(piece.len())
            .and_then(|o| o.checked_add(1))
            .ok_or(Code::ParseError)?;
    }
    Ok(out)
}

/// Splits a Layout A row `| c1 | c2 | ... |` into raw (untrimmed) cells.
fn split_table_row(trimmed: &str, start: usize) -> ParseResult<Option<Vec<(&str, usize)>>> {
    let Some(inner) = trimmed
        .strip_prefix('|')
        .and_then(|rest| rest.strip_suffix('|'))
    else {
        return Ok(None);
    };
    let inner_start = start.checked_add(1).ok_or(Code::ParseError)?;
    split_pipes(inner, inner_start).map(Some)
}

/// A divider cell holds only `-` and ASCII spaces, with at least three `-`.
fn is_divider_cell(cell: &str) -> bool {
    cell.bytes().all(|b| matches!(b, b'-' | b' '))
        && cell.bytes().filter(|b| *b == b'-').count() >= 3
}

fn is_label_line(trimmed: &str, specs: &[LabelSpec]) -> bool {
    trimmed.split_once(':').is_some_and(|(label, _)| {
        let label = label.trim_matches(' ');
        specs
            .iter()
            .any(|s| s.labels.iter().any(|l| l.eq_ignore_ascii_case(label)))
    })
}

/// Parses `<Label>: <Value>`. Returns `None` when the label is not recognized.
///
/// A recognized label MUST be followed by `:` and one ASCII space (`row_binding_failed`).
fn parse_label_line<'a>(
    trimmed: &'a str,
    start: usize,
    specs: &[LabelSpec],
) -> ParseResult<Option<(Field, RawCell<'a>)>> {
    let Some((label_part, value_part)) = trimmed.split_once(':') else {
        return Ok(None);
    };
    let label = label_part.trim_matches(' ');
    let Some(spec) = specs
        .iter()
        .find(|s| s.labels.iter().any(|l| l.eq_ignore_ascii_case(label)))
    else {
        return Ok(None);
    };
    if !value_part.starts_with(' ') {
        return Err(Code::RowBindingFailed);
    }
    let value_start = start
        .checked_add(label_part.len())
        .and_then(|o| o.checked_add(1))
        .ok_or(Code::ParseError)?;
    let cell = make_cell(value_part, value_start)?;
    Ok(Some((spec.field, cell)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Table,
    Bullets,
}

#[derive(Debug)]
struct SectionState<'a> {
    kind: SectionKind,
    layout: Option<Layout>,
    divider_allowed: bool,
    rows: Vec<Vec<RawCell<'a>>>,
}

impl<'a> SectionState<'a> {
    const fn new(kind: SectionKind) -> Self {
        Self {
            kind,
            layout: None,
            divider_allowed: false,
            rows: Vec::new(),
        }
    }

    fn push_row(&mut self, pieces: &[(&'a str, usize)], max_items: usize) -> ParseResult<()> {
        if pieces.len() != self.kind.columns().len() {
            return Err(Code::RowBindingFailed);
        }
        let mut row = Vec::with_capacity(pieces.len());
        for (piece, base) in pieces {
            row.push(make_cell(piece, *base)?);
        }
        self.rows.push(row);
        if self.rows.len() > max_items {
            return Err(Code::ResourceLimitExceeded);
        }
        Ok(())
    }

    /// Consumes one non-blank, non-heading line. Returns `Ok(false)` when the
    /// line is not a row of this section at all.
    fn consume(&mut self, trimmed: &'a str, start: usize, max_items: usize) -> ParseResult<bool> {
        let columns = self.kind.columns();
        match self.layout {
            None => {
                if let Some(pieces) = split_table_row(trimmed, start)? {
                    let header_ok = pieces.len() == columns.len()
                        && pieces
                            .iter()
                            .zip(columns.iter())
                            .all(|((p, _), c)| p.trim_matches(' ').eq_ignore_ascii_case(c));
                    if !header_ok {
                        return Err(Code::RowBindingFailed);
                    }
                    self.layout = Some(Layout::Table);
                    self.divider_allowed = true;
                    Ok(true)
                } else if let Some(rest) = trimmed.strip_prefix("- ") {
                    self.layout = Some(Layout::Bullets);
                    let base = start.checked_add(2).ok_or(Code::ParseError)?;
                    let pieces = split_pipes(rest, base)?;
                    self.push_row(&pieces, max_items)?;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Some(Layout::Table) => {
                let Some(pieces) = split_table_row(trimmed, start)? else {
                    return Ok(false);
                };
                if pieces.iter().all(|(p, _)| is_divider_cell(p)) {
                    if self.divider_allowed && pieces.len() == columns.len() {
                        self.divider_allowed = false;
                        return Ok(true);
                    }
                    return Err(Code::RowBindingFailed);
                }
                self.divider_allowed = false;
                self.push_row(&pieces, max_items)?;
                Ok(true)
            }
            Some(Layout::Bullets) => {
                let Some(rest) = trimmed.strip_prefix("- ") else {
                    return Ok(false);
                };
                let base = start.checked_add(2).ok_or(Code::ParseError)?;
                let pieces = split_pipes(rest, base)?;
                self.push_row(&pieces, max_items)?;
                Ok(true)
            }
        }
    }

    fn finish(self) -> ParseResult<(SectionKind, Vec<Vec<RawCell<'a>>>)> {
        if self.rows.is_empty() {
            return Err(Code::RowBindingFailed);
        }
        Ok((self.kind, self.rows))
    }
}

#[derive(Debug)]
struct RawStructure<'a> {
    scalars: Vec<(Field, RawCell<'a>)>,
    sections: Vec<(SectionKind, Vec<Vec<RawCell<'a>>>)>,
}

impl<'a> RawStructure<'a> {
    fn scalar(&self, field: Field) -> ParseResult<RawCell<'a>> {
        self.opt_scalar(field).ok_or(Code::RowBindingFailed)
    }

    fn opt_scalar(&self, field: Field) -> Option<RawCell<'a>> {
        self.scalars
            .iter()
            .find(|(f, _)| *f == field)
            .map(|(_, c)| *c)
    }

    fn rows(&self, kind: SectionKind) -> ParseResult<&[Vec<RawCell<'a>>]> {
        self.sections
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, rows)| rows.as_slice())
            .ok_or(Code::RowBindingFailed)
    }
}

fn parse_structure<'a>(
    doc_type: OscalDocType,
    lines: &[DocLine<'a>],
    max_items: usize,
) -> ParseResult<RawStructure<'a>> {
    let specs = labels_for(doc_type);
    let kinds = sections_for(doc_type);
    let mut scalars: Vec<(Field, RawCell<'a>)> = Vec::new();
    let mut sections: Vec<(SectionKind, Vec<Vec<RawCell<'a>>>)> = Vec::new();
    let mut current: Option<SectionState<'a>> = None;

    for line in lines {
        let (trimmed, start) = trim_spaces(line.text, line.start)?;
        if trimmed.is_empty() {
            continue;
        }
        if let Some(kind) = match_heading(trimmed, kinds) {
            if let Some(done) = current.take() {
                sections.push(done.finish()?);
            }
            if sections.iter().any(|(k, _)| *k == kind) {
                return Err(Code::MultiRecordUnsupported);
            }
            current = Some(SectionState::new(kind));
            continue;
        }
        match current.as_mut() {
            None => {
                let Some((field, cell)) = parse_label_line(trimmed, start, specs)? else {
                    return Err(Code::RowBindingFailed);
                };
                if scalars.iter().any(|(f, _)| *f == field) {
                    return Err(Code::MultiRecordUnsupported);
                }
                scalars.push((field, cell));
            }
            Some(section) => {
                if !section.consume(trimmed, start, max_items)? {
                    if is_label_line(trimmed, specs) {
                        return Err(Code::MultiRecordUnsupported);
                    }
                    return Err(Code::RowBindingFailed);
                }
            }
        }
    }
    if let Some(done) = current.take() {
        sections.push(done.finish()?);
    }
    for spec in specs {
        if spec.required && !scalars.iter().any(|(f, _)| *f == spec.field) {
            return Err(Code::RowBindingFailed);
        }
    }
    for kind in kinds {
        if !sections.iter().any(|(k, _)| k == kind) {
            return Err(Code::RowBindingFailed);
        }
    }
    Ok(RawStructure { scalars, sections })
}

// ---------------------------------------------------------------------------
// Field grammars (Spec 02 §4.2)
// ---------------------------------------------------------------------------

/// Takes `[1-9][0-9]?` from the front of `s`.
fn take_number(s: &str) -> Option<(&str, &str)> {
    let mut bytes = s.bytes();
    let first = bytes.next()?;
    if !(b'1'..=b'9').contains(&first) {
        return None;
    }
    let len = if bytes.next().is_some_and(|b| b.is_ascii_digit()) {
        2
    } else {
        1
    };
    Some((s.get(..len)?, s.get(len..)?))
}

/// Parses a source control ID under
/// `^[A-Za-z]{2}-[1-9][0-9]?(\([1-9][0-9]?\)|\.[1-9][0-9]?)?$` and returns its
/// canonical lowercase form with `(n)` converted to `.n`.
#[must_use]
pub fn parse_source_control_id(cell: &str) -> Option<String> {
    let family = cell.get(..2)?;
    if !family.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    let rest = cell.get(2..)?.strip_prefix('-')?;
    let (base, tail) = take_number(rest)?;
    let mut canonical = format!("{}-{base}", family.to_ascii_lowercase());
    if tail.is_empty() {
        return Some(canonical);
    }
    let enhancement = if let Some(t) = tail.strip_prefix('.') {
        let (n, after) = take_number(t)?;
        if !after.is_empty() {
            return None;
        }
        n
    } else {
        let t = tail.strip_prefix('(')?;
        let (n, after) = take_number(t)?;
        if after != ")" {
            return None;
        }
        n
    };
    canonical.push('.');
    canonical.push_str(enhancement);
    Some(canonical)
}

/// Runs the catalog lookups on a canonical control ID.
fn check_control_catalog(canonical: &str, limits: &ParseLimits<'_>) -> ParseResult<()> {
    if is_withdrawn_control(canonical) {
        return Err(Code::WithdrawnControlId);
    }
    if !is_active_control(canonical) {
        return Err(Code::InvalidControlId);
    }
    let family = canonical.get(..2).ok_or(Code::InvalidControlId)?;
    if !limits
        .allowed_control_families
        .iter()
        .any(|f| f.as_str() == family)
    {
        return Err(Code::ControlFamilyNotAllowed);
    }
    Ok(())
}

/// Parses and catalog-checks a source control ID cell.
///
/// # Errors
///
/// `invalid_control_id`, `withdrawn_control_id`, or `control_family_not_allowed`.
pub fn parse_control_id(cell: &str, limits: &ParseLimits<'_>) -> ParseResult<String> {
    let canonical = parse_source_control_id(cell).ok_or(Code::InvalidControlId)?;
    check_control_catalog(&canonical, limits)?;
    Ok(canonical)
}

/// Checks a submitted canonical wire control ID.
///
/// # Errors
///
/// `invalid_control_id`, `withdrawn_control_id`, or `control_family_not_allowed`.
pub fn check_canonical_control_id(value: &str, limits: &ParseLimits<'_>) -> ParseResult<()> {
    if parse_source_control_id(value).as_deref() != Some(value) {
        return Err(Code::InvalidControlId);
    }
    check_control_catalog(value, limits)
}

fn is_part_token(s: &str, allow_dash: bool) -> bool {
    let mut prev_sep = true;
    for b in s.bytes() {
        let sep = b == b'.' || (allow_dash && b == b'-');
        if sep {
            if prev_sep {
                return false;
            }
        } else if !(b.is_ascii_lowercase() || b.is_ascii_digit()) {
            return false;
        }
        prev_sep = sep;
    }
    !prev_sep
}

/// Normalizes a statement or objective cell to `<control_id>_<kind>[...]`.
fn normalize_part_id(cell: &str, control_id: &str, kind: &str, allow_dash: bool) -> Option<String> {
    if !cell.is_ascii() || cell.is_empty() {
        return None;
    }
    let lower = cell.to_ascii_lowercase();
    let base = format!("{control_id}_{kind}");
    let marker = format!("_{kind}");
    let full = if lower.contains(&marker) {
        lower
    } else if lower == kind {
        base.clone()
    } else if let Some(inner) = lower
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
    {
        if inner.is_empty()
            || !inner
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        {
            return None;
        }
        format!("{base}.{inner}")
    } else {
        if !is_part_token(&lower, allow_dash) {
            return None;
        }
        format!("{base}.{lower}")
    };
    let after = full.strip_prefix(&base)?;
    if !(after.is_empty() || after.starts_with('.') || after.starts_with('-')) {
        return None;
    }
    Some(full)
}

/// Normalizes a source statement ID cell (`ac-2_smt.a`, `a`, `a.1`, `(a)`, `smt`).
#[must_use]
pub fn normalize_statement_id(cell: &str, control_id: &str) -> Option<String> {
    normalize_part_id(cell, control_id, "smt", false)
}

/// Normalizes a source objective ID cell (`ac-2_obj.a`, `ac-16.1_obj-1`, `a`, `a-1`, `(a)`, `obj`).
#[must_use]
pub fn normalize_objective_id(cell: &str, control_id: &str) -> Option<String> {
    normalize_part_id(cell, control_id, "obj", true)
}

/// Checks a canonical statement ID against the catalog and its control prefix.
#[must_use]
pub fn is_valid_statement_for(statement_id: &str, control_id: &str) -> bool {
    normalize_statement_id(statement_id, control_id).as_deref() == Some(statement_id)
        && is_active_statement(statement_id)
}

/// Checks a canonical objective ID against the catalog and its control prefix.
#[must_use]
pub fn is_valid_objective_for(objective_id: &str, control_id: &str) -> bool {
    normalize_objective_id(objective_id, control_id).as_deref() == Some(objective_id)
        && is_active_objective(objective_id)
}

/// `^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$`
#[must_use]
pub fn is_valid_record_id(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (2..=64).contains(&s.len())
        && first.is_ascii_alphanumeric()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// `^[A-Za-z0-9][A-Za-z0-9._/-]{1,127}$`, forbidding `..`, `://`, and a leading `/`.
#[must_use]
pub fn is_safe_artifact_ref(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (2..=128).contains(&s.len())
        && first.is_ascii_alphanumeric()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'-'))
        && !s.contains("..")
        && !s.contains("://")
        && !s.starts_with('/')
}

// ---------------------------------------------------------------------------
// Semantic build
// ---------------------------------------------------------------------------

fn text(cell: RawCell<'_>) -> GroundedText {
    GroundedText {
        value: cell.text.to_owned(),
        span: cell.span,
    }
}

fn date(cell: RawCell<'_>) -> ParseResult<(GroundedDate, GregorianDate)> {
    let parsed = parse_source_date(cell.text).ok_or(Code::InvalidDate)?;
    Ok((
        GroundedDate {
            value: parsed.to_iso_string(),
            span: cell.span,
        },
        parsed,
    ))
}

fn enum_cell<E: ClosedOscalEnum>(cell: RawCell<'_>) -> ParseResult<(GroundedText, E)> {
    let parsed = E::parse_source(cell.text).ok_or(Code::InvalidEnum)?;
    Ok((
        GroundedText {
            value: parsed.canonical().to_owned(),
            span: cell.span,
        },
        parsed,
    ))
}

fn record_id(cell: RawCell<'_>) -> ParseResult<GroundedText> {
    if !is_valid_record_id(cell.text) {
        return Err(Code::SchemaViolation);
    }
    Ok(text(cell))
}

fn artifact_ref(cell: RawCell<'_>) -> ParseResult<GroundedText> {
    if !is_safe_artifact_ref(cell.text) {
        return Err(Code::InvalidArtifactRef);
    }
    Ok(text(cell))
}

fn control(raw: &RawStructure<'_>, limits: &ParseLimits<'_>) -> ParseResult<GroundedText> {
    let cell = raw.scalar(Field::ControlId)?;
    Ok(GroundedText {
        value: parse_control_id(cell.text, limits)?,
        span: cell.span,
    })
}

/// Returns the cell at `idx` of a row (rows are pre-checked for exact width).
fn col<'a>(row: &[RawCell<'a>], idx: usize) -> ParseResult<RawCell<'a>> {
    row.get(idx).copied().ok_or(Code::RowBindingFailed)
}

fn build_ssp(
    raw: &RawStructure<'_>,
    limits: &ParseLimits<'_>,
) -> ParseResult<SspControlImplementationExtraction> {
    let control_id = control(raw, limits)?;
    let system_name = text(raw.scalar(Field::SystemName)?);
    let (implementation_status, _) =
        enum_cell::<ImplementationStatus>(raw.scalar(Field::ImplementationStatus)?)?;
    let (control_origination, _) =
        enum_cell::<ControlOrigination>(raw.scalar(Field::ControlOrigination)?)?;
    let responsible_role = text(raw.scalar(Field::ResponsibleRole)?);
    let (last_reviewed_date, _) = date(raw.scalar(Field::LastReviewedDate)?)?;

    let mut statements: Vec<SspStatement> = Vec::new();
    for row in raw.rows(SectionKind::Statements)? {
        let id_cell = col(row, 0)?;
        let statement_id = normalize_statement_id(id_cell.text, &control_id.value)
            .filter(|id| is_active_statement(id))
            .ok_or(Code::InvalidStatementId)?;
        if statements
            .iter()
            .any(|s| s.statement_id.value == statement_id)
        {
            return Err(Code::InvalidStatementId);
        }
        statements.push(SspStatement {
            statement_id: GroundedText {
                value: statement_id,
                span: id_cell.span,
            },
            description: text(col(row, 1)?),
        });
    }

    let mut evidence_refs = Vec::new();
    for row in raw.rows(SectionKind::Evidence)? {
        evidence_refs.push(SspEvidenceRef {
            title: text(col(row, 0)?),
            artifact_ref: artifact_ref(col(row, 1)?)?,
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

fn build_poam(raw: &RawStructure<'_>, limits: &ParseLimits<'_>) -> ParseResult<PoamItemExtraction> {
    let control_id = control(raw, limits)?;
    let system_name = text(raw.scalar(Field::SystemName)?);
    let poam_id = record_id(raw.scalar(Field::PoamId)?)?;
    let weakness_title = text(raw.scalar(Field::WeaknessTitle)?);
    let (risk_level, _) = enum_cell::<RiskLevel>(raw.scalar(Field::RiskLevel)?)?;
    let (poam_status, status) = enum_cell::<PoamStatus>(raw.scalar(Field::PoamStatus)?)?;
    let (detected_date, detected) = date(raw.scalar(Field::DetectedDate)?)?;
    let (scheduled_completion_date, scheduled) = date(raw.scalar(Field::ScheduledCompletionDate)?)?;
    let remediation_owner = text(raw.scalar(Field::RemediationOwner)?);
    let actual = match raw.opt_scalar(Field::ActualCompletionDate) {
        Some(cell) => Some(date(cell)?),
        None => None,
    };

    let mut milestones = Vec::new();
    let mut targets = Vec::new();
    for row in raw.rows(SectionKind::Milestones)? {
        let description = text(col(row, 0)?);
        let (target_date, target) = date(col(row, 1)?)?;
        milestones.push(PoamMilestone {
            description,
            target_date,
        });
        targets.push(target);
    }

    if scheduled < detected {
        return Err(Code::DateOrderInvalid);
    }
    if targets.iter().any(|t| *t < detected || *t > scheduled) {
        return Err(Code::DateOrderInvalid);
    }
    let closed = status == PoamStatus::Closed;
    if closed != actual.is_some() {
        return Err(Code::StatusDateMismatch);
    }
    if actual.as_ref().is_some_and(|(_, a)| *a < detected) {
        return Err(Code::StatusDateMismatch);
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
        actual_completion_date: actual.map(|(g, _)| g),
        milestones,
    })
}

fn build_assessment(
    raw: &RawStructure<'_>,
    limits: &ParseLimits<'_>,
) -> ParseResult<AssessmentFindingExtraction> {
    let control_id = control(raw, limits)?;
    let system_name = text(raw.scalar(Field::SystemName)?);
    let finding_id = record_id(raw.scalar(Field::FindingId)?)?;
    let objective_cell = raw.scalar(Field::ObjectiveId)?;
    let objective_value = normalize_objective_id(objective_cell.text, &control_id.value)
        .filter(|id| is_active_objective(id))
        .ok_or(Code::InvalidObjectiveId)?;
    let objective_id = GroundedText {
        value: objective_value,
        span: objective_cell.span,
    };
    let (finding_status, _) = enum_cell::<FindingStatus>(raw.scalar(Field::FindingStatus)?)?;
    let (assessment_method, _) =
        enum_cell::<AssessmentMethod>(raw.scalar(Field::AssessmentMethod)?)?;
    let assessor_role = text(raw.scalar(Field::AssessorRole)?);

    let mut observations: Vec<AssessmentObservation> = Vec::new();
    for row in raw.rows(SectionKind::Observations)? {
        let observation_id = record_id(col(row, 0)?)?;
        if observations
            .iter()
            .any(|o| o.observation_id.value == observation_id.value)
        {
            return Err(Code::RowBindingFailed);
        }
        let ts_cell = col(row, 1)?;
        let ts = parse_utc_timestamp(ts_cell.text).ok_or(Code::InvalidTimestamp)?;
        observations.push(AssessmentObservation {
            observation_id,
            collected_at: GroundedUtcTimestamp {
                value: ts.to_iso_string(),
                span: ts_cell.span,
            },
            description: text(col(row, 2)?),
            evidence_ref: artifact_ref(col(row, 3)?)?,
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

/// Parses 100% of `doc` under the closed grammar for `doc_type`.
///
/// # Errors
///
/// Returns the [`OscalRefuseReasonCode`] of the first violated rule (see module docs).
pub fn parse_oscal_document(
    doc_type: OscalDocType,
    doc: &str,
    limits: &ParseLimits<'_>,
) -> ParseResult<ParsedOscalDocument> {
    if doc.len() > MAX_DOCUMENT_BYTES
        || limits.max_items_per_section == 0
        || limits.max_items_per_section > MAX_ITEMS_PER_SECTION
    {
        return Err(Code::ResourceLimitExceeded);
    }
    check_document_characters(doc)?;
    let lines = split_document_lines(doc)?;
    let raw = parse_structure(doc_type, &lines, limits.max_items_per_section)?;
    let extraction = match doc_type {
        OscalDocType::SspControlImplementation => {
            OscalExtraction::SspControlImplementation(build_ssp(&raw, limits)?)
        }
        OscalDocType::PoamItem => OscalExtraction::PoamItem(build_poam(&raw, limits)?),
        OscalDocType::AssessmentFinding => {
            OscalExtraction::AssessmentFinding(build_assessment(&raw, limits)?)
        }
    };
    Ok(ParsedOscalDocument { extraction })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn families() -> Vec<String> {
        crate::ACTIVE_CONTROL_FAMILIES
            .iter()
            .map(|f| (*f).to_owned())
            .collect()
    }

    fn parse(doc_type: OscalDocType, doc: &str) -> ParseResult<ParsedOscalDocument> {
        let fams = families();
        let limits = ParseLimits {
            allowed_control_families: &fams,
            max_items_per_section: 12,
        };
        parse_oscal_document(doc_type, doc, &limits)
    }

    fn slice(doc: &str, span: ByteSpan) -> &str {
        doc.get(span.start as usize..span.end as usize)
            .unwrap_or("")
    }

    const SSP_A: &str = "System Name: Orion Ledger\n\
Control ID: AC-2(1)\n\
Implementation Status: Partially Implemented\n\
Control Origination: SP System Specific\n\
Responsible Role: ISSO\n\
Last Reviewed Date: March 4, 2026\n\
\n\
## Statements\n\
| Statement ID | Description |\n\
| --- | --- |\n\
| smt | Automated account management is used. |\n\
\n\
[Evidence]\n\
- Account policy | docs/ac-2/policy.pdf\n";

    #[test]
    fn parses_ssp_layout_a_and_b_with_exact_spans() {
        let parsed = parse(OscalDocType::SspControlImplementation, SSP_A);
        let Ok(parsed) = parsed else {
            unreachable!("valid SSP must parse: {parsed:?}");
        };
        let OscalExtraction::SspControlImplementation(ssp) = parsed.extraction() else {
            unreachable!("wrong doc type");
        };
        assert_eq!(ssp.control_id.value, "ac-2.1");
        assert_eq!(slice(SSP_A, ssp.control_id.span), "AC-2(1)");
        assert_eq!(ssp.implementation_status.value, "partially-implemented");
        assert_eq!(ssp.control_origination.value, "sp-system");
        assert_eq!(ssp.last_reviewed_date.value, "2026-03-04");
        assert_eq!(slice(SSP_A, ssp.last_reviewed_date.span), "March 4, 2026");
        assert_eq!(ssp.statements.len(), 1);
        let stmt = ssp.statements.first();
        assert_eq!(
            stmt.map(|s| s.statement_id.value.as_str()),
            Some("ac-2.1_smt")
        );
        assert_eq!(
            stmt.map(|s| slice(SSP_A, s.description.span)),
            Some("Automated account management is used.")
        );
        let ev = ssp.evidence_refs.first();
        assert_eq!(
            ev.map(|e| e.artifact_ref.value.as_str()),
            Some("docs/ac-2/policy.pdf")
        );
        assert_eq!(
            ev.map(|e| slice(SSP_A, e.title.span)),
            Some("Account policy")
        );
    }

    #[test]
    fn crlf_equivalent_and_bare_cr_refused() {
        let crlf = SSP_A.replace('\n', "\r\n");
        assert!(parse(OscalDocType::SspControlImplementation, &crlf).is_ok());
        let bare = SSP_A.replacen('\n', "\r", 1);
        assert_eq!(
            parse(OscalDocType::SspControlImplementation, &bare),
            Err(Code::ParseError)
        );
    }

    #[test]
    fn forbidden_characters_refused_anywhere() {
        for ch in [
            '\t', '\u{0}', '\u{7f}', '\u{a0}', '\u{2009}', '\u{200b}', '\u{200d}', '\u{200e}',
            '\u{200f}', '\u{2028}', '\u{2029}', '\u{202a}', '\u{202e}', '\u{2066}', '\u{2069}',
            '\u{feff}',
        ] {
            let doc = SSP_A.replacen("ISSO", &format!("IS{ch}SO"), 1);
            assert_eq!(
                parse(OscalDocType::SspControlImplementation, &doc),
                Err(Code::ParseError),
                "{ch:?}"
            );
        }
    }

    #[test]
    fn unicode_whitespace_c1_and_arabic_letter_mark_refused() {
        for ch in [
            '\u{2003}', '\u{3000}', '\u{0085}', '\u{009b}', '\u{0080}', '\u{009f}', '\u{061c}',
            '\u{1680}', '\u{2000}', '\u{200a}', '\u{202f}', '\u{205f}', '\u{000b}', '\u{000c}',
        ] {
            assert!(is_forbidden_char(ch), "{ch:?}");
            let doc = SSP_A.replacen("ISSO", &format!("IS{ch}SO"), 1);
            assert_eq!(
                parse(OscalDocType::SspControlImplementation, &doc),
                Err(Code::ParseError),
                "{ch:?}"
            );
        }
        for ch in [' ', '\n', '\r', 'é', '\u{00e9}', '\u{4e2d}'] {
            assert!(!is_forbidden_char(ch), "{ch:?}");
        }
    }

    #[test]
    fn objective_dash_shorthand_refused_in_document() {
        let doc = "System Name: Orion Ledger\n\
Finding ID: FND-0001\n\
Control ID: AC-16(1)\n\
Objective ID: OBJ_ID\n\
Finding Status: Satisfied\n\
Assessment Method: Examine\n\
Assessor Role: 3PAO\n\
\n\
## Observations\n\
- OBS-1 | 2026-03-04T10:00:00Z | Labels reviewed. | evidence/obs-1.txt\n";
        let exact = doc.replacen("OBJ_ID", "ac-16.1_obj-1", 1);
        let parsed = parse(OscalDocType::AssessmentFinding, &exact);
        let Ok(parsed) = parsed else {
            unreachable!("exact objective ID must parse: {parsed:?}");
        };
        let OscalExtraction::AssessmentFinding(a) = parsed.extraction() else {
            unreachable!("wrong doc type");
        };
        assert_eq!(a.objective_id.value, "ac-16.1_obj-1");
        let shorthand = doc.replacen("OBJ_ID", "-1", 1);
        assert_eq!(
            parse(OscalDocType::AssessmentFinding, &shorthand),
            Err(Code::InvalidObjectiveId)
        );
    }

    #[test]
    fn scalar_requires_space_after_colon() {
        let doc = SSP_A.replacen("Control ID: AC-2(1)", "Control ID:AC-2(1)", 1);
        assert_eq!(
            parse(OscalDocType::SspControlImplementation, &doc),
            Err(Code::RowBindingFailed)
        );
        let doc = SSP_A.replacen("Control ID: AC-2(1)", "Control ID:   AC-2(1)", 1);
        assert!(parse(OscalDocType::SspControlImplementation, &doc).is_ok());
    }

    #[test]
    fn divider_cells_allow_internal_spaces_and_need_three_dashes() {
        for ok in ["| - - - | ----- |", "|---|---|", "|  -- -  | --- |"] {
            let doc = SSP_A.replacen("| --- | --- |", ok, 1);
            assert!(
                parse(OscalDocType::SspControlImplementation, &doc).is_ok(),
                "{ok}"
            );
        }
        for bad in [
            "| -- | --- |",
            "| - - | --- |",
            "| --- | -:- |",
            "| --- |     |",
        ] {
            let doc = SSP_A.replacen("| --- | --- |", bad, 1);
            assert!(
                parse(OscalDocType::SspControlImplementation, &doc).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn limits_checked_before_line_splitting() {
        let fams = families();
        for max in [0, 13] {
            let limits = ParseLimits {
                allowed_control_families: &fams,
                max_items_per_section: max,
            };
            assert_eq!(
                parse_oscal_document(OscalDocType::SspControlImplementation, SSP_A, &limits),
                Err(Code::ResourceLimitExceeded)
            );
        }
        let big = format!("{SSP_A}{}", "\n".repeat(MAX_DOCUMENT_BYTES));
        assert_eq!(
            parse(OscalDocType::SspControlImplementation, &big),
            Err(Code::ResourceLimitExceeded)
        );
    }

    #[test]
    fn cell_limit_256_accept_257_reject() {
        let ok = SSP_A.replacen("Orion Ledger", &"x".repeat(256), 1);
        assert!(parse(OscalDocType::SspControlImplementation, &ok).is_ok());
        let bad = SSP_A.replacen("Orion Ledger", &"x".repeat(257), 1);
        assert_eq!(
            parse(OscalDocType::SspControlImplementation, &bad),
            Err(Code::ResourceLimitExceeded)
        );
    }

    #[test]
    fn control_id_grammar() {
        assert_eq!(parse_source_control_id("AC-2").as_deref(), Some("ac-2"));
        assert_eq!(parse_source_control_id("ac-2.1").as_deref(), Some("ac-2.1"));
        assert_eq!(
            parse_source_control_id("Ac-12(10)").as_deref(),
            Some("ac-12.10")
        );
        for bad in [
            "AC-02",
            "AC-2(01)",
            "AC-2 (1)",
            "AC-2(1",
            "AC-2.01",
            "AC2",
            "A-2",
            "ACC-2",
            "AC-0",
            "AC-123",
            "AC-2(1)(2)",
            "AC-2.1.1",
            "ÀC-2",
            "AC-2 ",
            "AC-2()",
        ] {
            assert_eq!(parse_source_control_id(bad), None, "{bad}");
        }
    }

    #[test]
    fn statement_and_objective_normalization() {
        assert_eq!(
            normalize_statement_id("a", "ac-2").as_deref(),
            Some("ac-2_smt.a")
        );
        assert_eq!(
            normalize_statement_id("(a)", "ac-2").as_deref(),
            Some("ac-2_smt.a")
        );
        assert_eq!(
            normalize_statement_id("d.1", "ac-2").as_deref(),
            Some("ac-2_smt.d.1")
        );
        assert_eq!(
            normalize_statement_id("SMT", "ac-2").as_deref(),
            Some("ac-2_smt")
        );
        assert_eq!(
            normalize_statement_id("AC-2_SMT.A", "ac-2").as_deref(),
            Some("ac-2_smt.a")
        );
        assert_eq!(normalize_statement_id("ac-3_smt.a", "ac-2"), None);
        assert_eq!(normalize_statement_id("a-1", "ac-2"), None);
        assert_eq!(normalize_statement_id("a..1", "ac-2"), None);
        assert_eq!(normalize_statement_id("a b", "ac-2"), None);
        assert_eq!(
            normalize_objective_id("a-1", "ac-2").as_deref(),
            Some("ac-2_obj.a-1")
        );
        assert_eq!(
            normalize_objective_id("ac-16.1_obj-1", "ac-16.1").as_deref(),
            Some("ac-16.1_obj-1")
        );
        assert_eq!(
            normalize_objective_id("CM-6.1_OBJ-2", "cm-6.1").as_deref(),
            Some("cm-6.1_obj-2")
        );
        assert_eq!(normalize_objective_id("-1", "ac-16.1"), None);
        assert_eq!(
            normalize_objective_id("obj", "ac-2").as_deref(),
            Some("ac-2_obj")
        );
        assert!(is_valid_statement_for("ac-2_smt.a", "ac-2"));
        assert!(!is_valid_statement_for("ac-2_smt.a", "ac-2.1"));
        assert!(is_valid_objective_for("ac-16.1_obj-1", "ac-16.1"));
    }

    #[test]
    fn id_and_artifact_grammars() {
        assert!(is_valid_record_id("POAM-2026.001_a"));
        assert!(!is_valid_record_id("P"));
        assert!(!is_valid_record_id("-POAM"));
        assert!(!is_valid_record_id(&"a".repeat(65)));
        assert!(is_valid_record_id(&"a".repeat(64)));
        assert!(is_safe_artifact_ref("docs/ac-2/policy.pdf"));
        for bad in [
            "../etc/passwd",
            "docs/../secret",
            "/etc/passwd",
            "https://evil.example/x",
            "s3://bucket/x",
            "docs\\x",
            "a",
            "docs/x y",
        ] {
            assert!(!is_safe_artifact_ref(bad), "{bad}");
        }
        assert!(!is_safe_artifact_ref(&format!("a{}", "b".repeat(128))));
        assert!(is_safe_artifact_ref(&format!("a{}", "b".repeat(127))));
    }
}
