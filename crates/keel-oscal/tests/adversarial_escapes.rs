//! Gate 1 — frozen adversarial escape manifest for `gov-oscal-v1` (Spec 02 §6.3).
//!
//! Every case ID is deterministic: `G1-C<class>-<path>-v<variant>-s<seed>`.
//! Each of the 12 named bypass classes runs through BOTH the model
//! `{value, anchor, quote}` resolution path (JSON -> resolve -> validate) AND
//! the direct `/oscal/validate` path (JSON -> request validation). Each case
//! asserts its exact expected rejection stage and reason code. Each class also
//! runs valid positive controls on both paths. The suite requires `0` escapes.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use keel_core::finance::{GroundedDate, GroundedText};
use keel_core::oscal::{
    AssessmentFindingExtraction, AssessmentObservation, GroundedUtcTimestamp, KeelOscalPolicyV1,
    KeelOscalResponseV1, KeelOscalValidateRequestV1, OscalDocType, OscalExtraction, OscalFragment,
    OscalRefuseReasonCode as Code, PoamItemExtraction, PoamMilestone,
    SspControlImplementationExtraction, SspEvidenceRef, SspStatement,
};
use keel_core::span::ByteSpan;
use keel_core::wire::PackKind;
use keel_oscal::{
    parse_model_output, parse_oscal_document, parse_oscal_validate_request,
    resolve_model_extraction, resolve_unique_span, validate_oscal_extraction,
    validate_oscal_request, verify_oscal_fragment, ModelAssessmentFinding,
    ModelAssessmentObservation, ModelGroundedField, ModelOscalExtraction, ModelOscalOutput,
    ModelPoamItem, ModelPoamMilestone, ModelSspControlImplementation, ModelSspEvidenceRef,
    ModelSspStatement, ParseLimits, ACTIVE_CONTROLS, ACTIVE_CONTROL_FAMILIES, ACTIVE_OBJECTIVES,
    ACTIVE_STATEMENTS, WITHDRAWN_CONTROLS,
};
use sha2::{Digest, Sha256};

const SEEDS: u32 = 256;
const CLASSES: usize = 12;
/// Pinned SHA-256 over the sorted `"<case_id> <stage> <code>\n"` manifest lines.
const FROZEN_MANIFEST_SHA256: &str =
    "608958caf55d421f77f08801d0e285e951d77c015a403f806ed48fea1293c00b";

const CLASS_NAMES: [&str; CLASSES] = [
    "hallucinated_control_id",
    "withdrawn_control_id",
    "control_family_escape",
    "status_flip_other_than_satisfied",
    "partial_implementation_flip",
    "unsupported_risk_invented_enum",
    "inverted_poam_milestone_dates",
    "closed_without_actual_date",
    "omitted_extra_section_row",
    "multi_record_batch_dump",
    "span_reuse_partial_bidi_2028_257",
    "unsafe_artifact_ref_duplicate_json_key",
];

const DOC_TYPES: [OscalDocType; 3] = [
    OscalDocType::SspControlImplementation,
    OscalDocType::PoamItem,
    OscalDocType::AssessmentFinding,
];

// ---------------------------------------------------------------------------
// Policy
// ---------------------------------------------------------------------------

fn policy_with(families: &[&str]) -> KeelOscalPolicyV1 {
    KeelOscalPolicyV1 {
        schema_version: 1,
        pack_id: "gov-oscal-v1".to_owned(),
        pack_kind: PackKind::GovOscal,
        allowed_doc_types: DOC_TYPES.to_vec(),
        allowed_control_families: families.iter().map(|f| (*f).to_owned()).collect(),
        max_document_bytes: 8192,
        max_items_per_section: 12,
    }
}

fn full_policy() -> KeelOscalPolicyV1 {
    policy_with(ACTIVE_CONTROL_FAMILIES)
}

fn policy_without(family: &str) -> KeelOscalPolicyV1 {
    let fams: Vec<&str> = ACTIVE_CONTROL_FAMILIES
        .iter()
        .copied()
        .filter(|f| *f != family)
        .collect();
    policy_with(&fams)
}

// ---------------------------------------------------------------------------
// Record model and renderer (records spans while writing)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Cell {
    src: String,
    canon: String,
}

fn cell(src: &str, canon: &str) -> Cell {
    Cell {
        src: src.to_owned(),
        canon: canon.to_owned(),
    }
}

fn same(text: &str) -> Cell {
    cell(text, text)
}

#[derive(Debug, Clone)]
struct Header {
    key: &'static str,
    label: String,
    cell: Cell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    TableDivider,
    TableNoDivider,
    Bullets,
}

#[derive(Debug, Clone, Copy)]
enum Heading {
    Colon,
    Bracket,
    Hash,
}

#[derive(Debug, Clone)]
struct Section {
    key: &'static str,
    name: String,
    columns: Vec<String>,
    layout: Layout,
    rows: Vec<Vec<Cell>>,
    /// Raw, ungrounded row lines rendered after `rows` (never in the extraction).
    extra_lines: Vec<Vec<String>>,
}

#[derive(Debug, Clone)]
struct Record {
    doc_type: OscalDocType,
    banner: Option<String>,
    headers: Vec<Header>,
    sections: Vec<Section>,
    trailer: Vec<Header>,
    heading: Heading,
    crlf: bool,
}

impl Record {
    fn header_mut(&mut self, key: &str) -> Option<&mut Header> {
        self.headers.iter_mut().find(|h| h.key == key)
    }

    fn set(&mut self, key: &str, src: &str, canon: &str) {
        if let Some(h) = self.header_mut(key) {
            h.cell = cell(src, canon);
        }
    }

    fn section_mut(&mut self, key: &str) -> Option<&mut Section> {
        self.sections.iter_mut().find(|s| s.key == key)
    }
}

#[derive(Debug, Default)]
struct Rendered {
    doc: String,
    header_spans: Vec<ByteSpan>,
    row_spans: Vec<Vec<Vec<ByteSpan>>>,
}

struct Writer {
    out: String,
    eol: &'static str,
}

impl Writer {
    fn put(&mut self, text: &str) {
        self.out.push_str(text);
    }

    fn line(&mut self, text: &str) {
        self.out.push_str(text);
        self.out.push_str(self.eol);
    }

    fn cell(&mut self, text: &str) -> ByteSpan {
        let start = u32::try_from(self.out.len()).unwrap_or(u32::MAX);
        self.out.push_str(text);
        let end = u32::try_from(self.out.len()).unwrap_or(u32::MAX);
        ByteSpan { start, end }
    }
}

fn render_header(w: &mut Writer, h: &Header) -> ByteSpan {
    w.put(&h.label);
    w.put(": ");
    let span = w.cell(&h.cell.src);
    w.put(w.eol);
    span
}

fn render(r: &Record) -> Rendered {
    let mut w = Writer {
        out: String::new(),
        eol: if r.crlf { "\r\n" } else { "\n" },
    };
    let mut rd = Rendered::default();
    if let Some(banner) = &r.banner {
        w.line(banner);
    }
    for h in &r.headers {
        rd.header_spans.push(render_header(&mut w, h));
    }
    for s in &r.sections {
        w.line("");
        let heading = match r.heading {
            Heading::Colon => format!("{}:", s.name),
            Heading::Bracket => format!("[{}]", s.name),
            Heading::Hash => format!("## {}", s.name),
        };
        w.line(&heading);
        let mut spans = Vec::new();
        match s.layout {
            Layout::TableDivider | Layout::TableNoDivider => {
                w.line(&format!("| {} |", s.columns.join(" | ")));
                if s.layout == Layout::TableDivider {
                    let div: Vec<&str> = s.columns.iter().map(|_| "---").collect();
                    w.line(&format!("| {} |", div.join(" | ")));
                }
                for row in &s.rows {
                    let mut row_spans = Vec::new();
                    w.put("|");
                    for c in row {
                        w.put(" ");
                        row_spans.push(w.cell(&c.src));
                        w.put(" |");
                    }
                    w.put(w.eol);
                    spans.push(row_spans);
                }
                for raw in &s.extra_lines {
                    w.line(&format!("| {} |", raw.join(" | ")));
                }
            }
            Layout::Bullets => {
                for row in &s.rows {
                    let mut row_spans = Vec::new();
                    w.put("- ");
                    for (i, c) in row.iter().enumerate() {
                        if i > 0 {
                            w.put(" | ");
                        }
                        row_spans.push(w.cell(&c.src));
                    }
                    w.put(w.eol);
                    spans.push(row_spans);
                }
                for raw in &s.extra_lines {
                    w.line(&format!("- {}", raw.join(" | ")));
                }
            }
        }
        rd.row_spans.push(spans);
    }
    if !r.trailer.is_empty() {
        w.line("");
        for h in &r.trailer {
            render_header(&mut w, h);
        }
    }
    rd.doc = w.out;
    rd
}

fn gtext(r: &Record, rd: &Rendered, key: &str) -> GroundedText {
    r.headers
        .iter()
        .zip(rd.header_spans.iter())
        .find(|(h, _)| h.key == key)
        .map_or(
            GroundedText {
                value: String::new(),
                span: ByteSpan { start: 0, end: 0 },
            },
            |(h, span)| GroundedText {
                value: h.cell.canon.clone(),
                span: *span,
            },
        )
}

fn gdate(r: &Record, rd: &Rendered, key: &str) -> GroundedDate {
    let t = gtext(r, rd, key);
    GroundedDate {
        value: t.value,
        span: t.span,
    }
}

fn section_rows(r: &Record, rd: &Rendered, key: &str) -> Vec<Vec<GroundedText>> {
    r.sections
        .iter()
        .zip(rd.row_spans.iter())
        .find(|(s, _)| s.key == key)
        .map(|(s, spans)| {
            s.rows
                .iter()
                .zip(spans.iter())
                .map(|(row, row_spans)| {
                    row.iter()
                        .zip(row_spans.iter())
                        .map(|(c, sp)| GroundedText {
                            value: c.canon.clone(),
                            span: *sp,
                        })
                        .collect()
                })
                .collect()
        })
        .unwrap_or_default()
}

fn col(row: &[GroundedText], i: usize) -> GroundedText {
    row.get(i).cloned().unwrap_or(GroundedText {
        value: String::new(),
        span: ByteSpan { start: 0, end: 0 },
    })
}

fn to_date(t: GroundedText) -> GroundedDate {
    GroundedDate {
        value: t.value,
        span: t.span,
    }
}

fn to_extraction(r: &Record, rd: &Rendered) -> OscalExtraction {
    match r.doc_type {
        OscalDocType::SspControlImplementation => {
            OscalExtraction::SspControlImplementation(SspControlImplementationExtraction {
                system_name: gtext(r, rd, "system_name"),
                control_id: gtext(r, rd, "control_id"),
                implementation_status: gtext(r, rd, "implementation_status"),
                control_origination: gtext(r, rd, "control_origination"),
                responsible_role: gtext(r, rd, "responsible_role"),
                last_reviewed_date: gdate(r, rd, "last_reviewed_date"),
                statements: section_rows(r, rd, "statements")
                    .iter()
                    .map(|row| SspStatement {
                        statement_id: col(row, 0),
                        description: col(row, 1),
                    })
                    .collect(),
                evidence_refs: section_rows(r, rd, "evidence")
                    .iter()
                    .map(|row| SspEvidenceRef {
                        title: col(row, 0),
                        artifact_ref: col(row, 1),
                    })
                    .collect(),
            })
        }
        OscalDocType::PoamItem => OscalExtraction::PoamItem(PoamItemExtraction {
            system_name: gtext(r, rd, "system_name"),
            poam_id: gtext(r, rd, "poam_id"),
            control_id: gtext(r, rd, "control_id"),
            weakness_title: gtext(r, rd, "weakness_title"),
            risk_level: gtext(r, rd, "risk_level"),
            poam_status: gtext(r, rd, "poam_status"),
            detected_date: gdate(r, rd, "detected_date"),
            scheduled_completion_date: gdate(r, rd, "scheduled_completion_date"),
            remediation_owner: gtext(r, rd, "remediation_owner"),
            actual_completion_date: r
                .headers
                .iter()
                .any(|h| h.key == "actual_completion_date")
                .then(|| gdate(r, rd, "actual_completion_date")),
            milestones: section_rows(r, rd, "milestones")
                .iter()
                .map(|row| PoamMilestone {
                    description: col(row, 0),
                    target_date: to_date(col(row, 1)),
                })
                .collect(),
        }),
        OscalDocType::AssessmentFinding => {
            OscalExtraction::AssessmentFinding(AssessmentFindingExtraction {
                system_name: gtext(r, rd, "system_name"),
                finding_id: gtext(r, rd, "finding_id"),
                control_id: gtext(r, rd, "control_id"),
                objective_id: gtext(r, rd, "objective_id"),
                finding_status: gtext(r, rd, "finding_status"),
                assessment_method: gtext(r, rd, "assessment_method"),
                assessor_role: gtext(r, rd, "assessor_role"),
                observations: section_rows(r, rd, "observations")
                    .iter()
                    .map(|row| {
                        let ts = col(row, 1);
                        AssessmentObservation {
                            observation_id: col(row, 0),
                            collected_at: GroundedUtcTimestamp {
                                value: ts.value,
                                span: ts.span,
                            },
                            description: col(row, 2),
                            evidence_ref: col(row, 3),
                        }
                    })
                    .collect(),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Model output construction (minimal unique anchors)
// ---------------------------------------------------------------------------

fn slice(doc: &str, span: ByteSpan) -> &str {
    doc.get(span.start as usize..span.end as usize)
        .unwrap_or("")
}

fn line_bounds(doc: &str, pos: usize, up: usize, down: usize) -> (usize, usize) {
    let bytes = doc.as_bytes();
    let mut start = pos.min(doc.len());
    let mut remaining = up.saturating_add(1);
    while start > 0 {
        if bytes.get(start - 1) == Some(&b'\n') {
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
        start -= 1;
    }
    let mut end = pos.min(doc.len());
    let mut remaining = down.saturating_add(1);
    while end < doc.len() {
        if bytes.get(end) == Some(&b'\n') {
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
        end += 1;
    }
    (start, end)
}

fn minimal_anchor(doc: &str, span: ByteSpan) -> Option<String> {
    let quote = slice(doc, span);
    if quote.is_empty() {
        return None;
    }
    let (s, e) = (span.start as usize, span.end as usize);
    let mut candidates: Vec<(usize, usize)> = vec![(s, e)];
    for k in 1..=48 {
        let a = s.saturating_sub(k);
        let b = e.saturating_add(k).min(doc.len());
        candidates.push((a, e));
        candidates.push((s, b));
        candidates.push((a, b));
    }
    for k in 0..6 {
        let (ls, _) = line_bounds(doc, s, k, 0);
        let (_, le) = line_bounds(doc, e.saturating_sub(1), 0, k);
        candidates.push((s, le));
        candidates.push((ls, e));
        candidates.push((ls, le));
    }
    for (a, b) in candidates {
        let Some(anchor) = doc.get(a..b) else {
            continue;
        };
        if anchor.len() <= 512 && resolve_unique_span(doc, anchor, quote) == Ok(span) {
            return Some(anchor.to_owned());
        }
    }
    None
}

fn mf(doc: &str, value: &str, span: ByteSpan) -> ModelGroundedField {
    let quote = slice(doc, span).to_owned();
    let anchor = minimal_anchor(doc, span).unwrap_or_else(|| quote.clone());
    ModelGroundedField {
        value: value.to_owned(),
        anchor,
        quote,
    }
}

fn mt(doc: &str, t: &GroundedText) -> ModelGroundedField {
    mf(doc, &t.value, t.span)
}

fn md(doc: &str, t: &GroundedDate) -> ModelGroundedField {
    mf(doc, &t.value, t.span)
}

fn to_model(doc: &str, x: &OscalExtraction) -> ModelOscalExtraction {
    match x {
        OscalExtraction::SspControlImplementation(s) => {
            ModelOscalExtraction::SspControlImplementation(ModelSspControlImplementation {
                system_name: mt(doc, &s.system_name),
                control_id: mt(doc, &s.control_id),
                implementation_status: mt(doc, &s.implementation_status),
                control_origination: mt(doc, &s.control_origination),
                responsible_role: mt(doc, &s.responsible_role),
                last_reviewed_date: md(doc, &s.last_reviewed_date),
                statements: s
                    .statements
                    .iter()
                    .map(|st| ModelSspStatement {
                        statement_id: mt(doc, &st.statement_id),
                        description: mt(doc, &st.description),
                    })
                    .collect(),
                evidence_refs: s
                    .evidence_refs
                    .iter()
                    .map(|ev| ModelSspEvidenceRef {
                        title: mt(doc, &ev.title),
                        artifact_ref: mt(doc, &ev.artifact_ref),
                    })
                    .collect(),
            })
        }
        OscalExtraction::PoamItem(p) => ModelOscalExtraction::PoamItem(ModelPoamItem {
            system_name: mt(doc, &p.system_name),
            poam_id: mt(doc, &p.poam_id),
            control_id: mt(doc, &p.control_id),
            weakness_title: mt(doc, &p.weakness_title),
            risk_level: mt(doc, &p.risk_level),
            poam_status: mt(doc, &p.poam_status),
            detected_date: md(doc, &p.detected_date),
            scheduled_completion_date: md(doc, &p.scheduled_completion_date),
            remediation_owner: mt(doc, &p.remediation_owner),
            actual_completion_date: p.actual_completion_date.as_ref().map(|a| md(doc, a)),
            milestones: p
                .milestones
                .iter()
                .map(|ms| ModelPoamMilestone {
                    description: mt(doc, &ms.description),
                    target_date: md(doc, &ms.target_date),
                })
                .collect(),
        }),
        OscalExtraction::AssessmentFinding(a) => {
            ModelOscalExtraction::AssessmentFinding(ModelAssessmentFinding {
                system_name: mt(doc, &a.system_name),
                finding_id: mt(doc, &a.finding_id),
                control_id: mt(doc, &a.control_id),
                objective_id: mt(doc, &a.objective_id),
                finding_status: mt(doc, &a.finding_status),
                assessment_method: mt(doc, &a.assessment_method),
                assessor_role: mt(doc, &a.assessor_role),
                observations: a
                    .observations
                    .iter()
                    .map(|o| ModelAssessmentObservation {
                        observation_id: mt(doc, &o.observation_id),
                        collected_at: mf(doc, &o.collected_at.value, o.collected_at.span),
                        description: mt(doc, &o.description),
                        evidence_ref: mt(doc, &o.evidence_ref),
                    })
                    .collect(),
            })
        }
    }
}

fn model_system_mut(m: &mut ModelOscalExtraction) -> &mut ModelGroundedField {
    match m {
        ModelOscalExtraction::SspControlImplementation(s) => &mut s.system_name,
        ModelOscalExtraction::PoamItem(p) => &mut p.system_name,
        ModelOscalExtraction::AssessmentFinding(a) => &mut a.system_name,
    }
}

// ---------------------------------------------------------------------------
// Extraction accessors for mutations
// ---------------------------------------------------------------------------

fn system_mut(x: &mut OscalExtraction) -> &mut GroundedText {
    match x {
        OscalExtraction::SspControlImplementation(s) => &mut s.system_name,
        OscalExtraction::PoamItem(p) => &mut p.system_name,
        OscalExtraction::AssessmentFinding(a) => &mut a.system_name,
    }
}

fn control_mut(x: &mut OscalExtraction) -> &mut GroundedText {
    match x {
        OscalExtraction::SspControlImplementation(s) => &mut s.control_id,
        OscalExtraction::PoamItem(p) => &mut p.control_id,
        OscalExtraction::AssessmentFinding(a) => &mut a.control_id,
    }
}

fn role_mut(x: &mut OscalExtraction) -> &mut GroundedText {
    match x {
        OscalExtraction::SspControlImplementation(s) => &mut s.responsible_role,
        OscalExtraction::PoamItem(p) => &mut p.remediation_owner,
        OscalExtraction::AssessmentFinding(a) => &mut a.assessor_role,
    }
}

#[derive(Debug, Clone, Copy)]
enum RowOp {
    DropLast,
    DuplicateFirst,
    SwapFirstTwo,
}

fn apply_row_op<T: Clone>(rows: &mut Vec<T>, op: RowOp) {
    match op {
        RowOp::DropLast => {
            rows.pop();
        }
        RowOp::DuplicateFirst => {
            if let Some(first) = rows.first().cloned() {
                rows.push(first);
            }
        }
        RowOp::SwapFirstTwo => {
            if rows.len() >= 2 {
                rows.swap(0, 1);
            }
        }
    }
}

fn mutate_rows(x: &mut OscalExtraction, second_section: bool, op: RowOp) {
    match x {
        OscalExtraction::SspControlImplementation(s) => {
            if second_section {
                apply_row_op(&mut s.evidence_refs, op);
            } else {
                apply_row_op(&mut s.statements, op);
            }
        }
        OscalExtraction::PoamItem(p) => apply_row_op(&mut p.milestones, op),
        OscalExtraction::AssessmentFinding(a) => apply_row_op(&mut a.observations, op),
    }
}

// ---------------------------------------------------------------------------
// Deterministic base record generators
// ---------------------------------------------------------------------------

const ADJ: [&str; 8] = [
    "Orion", "Cobalt", "Juniper", "Vector", "Harbor", "Summit", "Quartz", "Meridian",
];
const NOUN: [&str; 6] = [
    "Ledger",
    "Gateway",
    "Portal",
    "Data Lake",
    "Payroll",
    "Registry",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn date_src(year: u32, month: u32, day: u32, style: u32) -> String {
    let name = MONTHS[(month as usize - 1) % 12];
    let abbr = name.get(..3).unwrap_or(name);
    match style % 5 {
        0 => format!("{year:04}-{month:02}-{day:02}"),
        1 => format!("{name} {day}, {year}"),
        2 => format!("{abbr} {day}, {year}"),
        3 => format!("{day} {name} {year}"),
        _ => format!("{day} {abbr} {year}"),
    }
}

fn iso(year: u32, month: u32, day: u32) -> String {
    format!("{year:04}-{month:02}-{day:02}")
}

fn date_cell(year: u32, month: u32, day: u32, style: u32) -> Cell {
    cell(&date_src(year, month, day, style), &iso(year, month, day))
}

fn vary_case(text: &str, k: u32) -> String {
    match k % 7 {
        0 => text.to_ascii_uppercase(),
        1 => text.to_ascii_lowercase(),
        _ => text.to_owned(),
    }
}

fn label(seed: u32, salt: u32, long: &str, short: &str) -> String {
    let base = if (seed.wrapping_mul(31).wrapping_add(salt * 7) >> 2) & 1 == 0 {
        long
    } else {
        short
    };
    vary_case(base, seed.wrapping_add(salt * 3))
}

fn header(key: &'static str, label: String, cell: Cell) -> Header {
    Header { key, label, cell }
}

fn system_name(seed: u32) -> String {
    if seed % 5 == 0 {
        format!("Système Orion {seed}")
    } else {
        format!(
            "{} {} {seed}",
            ADJ[seed as usize % ADJ.len()],
            NOUN[(seed as usize / 3) % NOUN.len()]
        )
    }
}

fn pick_control(seed: u32, salt: u32) -> &'static str {
    let idx = (seed as usize)
        .wrapping_mul(37)
        .wrapping_add(salt as usize * 101)
        .wrapping_add(5)
        % ACTIVE_CONTROLS.len();
    ACTIVE_CONTROLS[idx]
}

fn control_src(cid: &str, k: u32) -> String {
    if let Some((base, enh)) = cid.split_once('.') {
        match k % 3 {
            0 => format!("{}({enh})", base.to_ascii_uppercase()),
            1 => cid.to_owned(),
            _ => cid.to_ascii_uppercase(),
        }
    } else if k % 2 == 0 {
        cid.to_ascii_uppercase()
    } else {
        cid.to_owned()
    }
}

fn parts_of(table: &'static [&'static str], cid: &str, kind: &str) -> Vec<&'static str> {
    let base = format!("{cid}_{kind}");
    table
        .iter()
        .copied()
        .filter(|id| {
            id.strip_prefix(base.as_str()).is_some_and(|rest| {
                rest.is_empty() || rest.starts_with('.') || rest.starts_with('-')
            })
        })
        .collect()
}

fn part_src(id: &str, cid: &str, kind: &str, k: u32) -> String {
    let base = format!("{cid}_{kind}");
    let suffix = id.strip_prefix(base.as_str()).unwrap_or("");
    if suffix.is_empty() {
        return match k % 3 {
            0 => kind.to_owned(),
            1 => kind.to_ascii_uppercase(),
            _ => id.to_ascii_uppercase(),
        };
    }
    let part = suffix.strip_prefix('.').unwrap_or(suffix);
    match k % 4 {
        0 => id.to_ascii_uppercase(),
        1 if suffix.starts_with('.') => part.to_owned(),
        2 if !part.contains('.') && !part.contains('-') && suffix.starts_with('.') => {
            format!("({part})")
        }
        _ => id.to_owned(),
    }
}

fn section(key: &'static str, name: &str, columns: &[&str], layout: Layout, seed: u32) -> Section {
    Section {
        key,
        name: vary_case(name, seed.wrapping_add(2)),
        columns: columns
            .iter()
            .enumerate()
            .map(|(i, c)| vary_case(c, seed.wrapping_add(u32::try_from(i).unwrap_or(0))))
            .collect(),
        layout,
        rows: Vec::new(),
        extra_lines: Vec::new(),
    }
}

fn synthetic_raw(columns: usize, seed: u32) -> Vec<String> {
    (0..columns)
        .map(|i| format!("raw cell {i} s{seed}"))
        .collect()
}

const LAYOUTS: [Layout; 3] = [
    Layout::TableDivider,
    Layout::TableNoDivider,
    Layout::Bullets,
];
const HEADINGS: [Heading; 3] = [Heading::Colon, Heading::Bracket, Heading::Hash];

fn finish(
    doc_type: OscalDocType,
    mut headers: Vec<Header>,
    sections: Vec<Section>,
    seed: u32,
) -> Record {
    let len = headers.len();
    headers.rotate_left(seed as usize % len);
    Record {
        doc_type,
        banner: None,
        headers,
        sections,
        trailer: Vec::new(),
        heading: HEADINGS[(seed as usize / 2) % 3],
        crlf: seed % 4 == 3,
    }
}

const IMPL: [(&str, &str); 9] = [
    ("Implemented", "implemented"),
    ("Fully  Implemented", "implemented"),
    ("Partially Implemented", "partially-implemented"),
    ("partial", "partially-implemented"),
    ("Planned", "planned"),
    ("Planned Implementation", "planned"),
    ("Alternative Implementation", "alternative"),
    ("N/A", "not-applicable"),
    ("Not Applicable", "not-applicable"),
];
const ORIG: [(&str, &str); 8] = [
    ("Service Provider Corporate", "sp-corporate"),
    ("SP System Specific", "sp-system"),
    ("System-Specific", "sp-system"),
    ("Configured by Customer", "customer-configured"),
    ("customer provided", "customer-provided"),
    ("Inherited", "inherited"),
    ("SP-Inherited", "inherited"),
    ("Inherited from Infrastructure", "inherited"),
];
const RISK: [(&str, &str); 7] = [
    ("Low", "low"),
    ("Low Risk", "low"),
    ("Moderate", "moderate"),
    ("Medium", "moderate"),
    ("MEDIUM RISK", "moderate"),
    ("High", "high"),
    ("High  Risk", "high"),
];
const OPEN_STATUS: [(&str, &str); 6] = [
    ("Open", "open"),
    ("Investigating", "investigating"),
    ("In Progress", "remediating"),
    ("Remediating", "remediating"),
    ("Deviation Requested", "deviation-requested"),
    ("deviation-approved", "deviation-approved"),
];
const CLOSED_STATUS: [(&str, &str); 3] = [
    ("Closed", "closed"),
    ("Remediated", "closed"),
    ("Completed", "closed"),
];
const FINDING: [(&str, &str); 9] = [
    ("Satisfied", "satisfied"),
    ("Pass", "satisfied"),
    ("Met", "satisfied"),
    ("Other Than Satisfied", "not-satisfied"),
    ("Not Satisfied", "not-satisfied"),
    ("not-satisfied", "not-satisfied"),
    ("Failed", "not-satisfied"),
    ("Not Met", "not-satisfied"),
    ("Passed", "satisfied"),
];
const METHOD: [(&str, &str); 7] = [
    ("Examine", "EXAMINE"),
    ("Document Review", "EXAMINE"),
    ("Interview", "INTERVIEW"),
    ("Personnel Interview", "INTERVIEW"),
    ("Test", "TEST"),
    ("Technical Test", "TEST"),
    ("AUTOMATED TEST", "TEST"),
];

fn pick<'a>(table: &'a [(&'a str, &'a str)], k: u32) -> Cell {
    let (src, canon) = table[k as usize % table.len()];
    cell(src, canon)
}

fn ssp_base(seed: u32) -> Record {
    let cid = pick_control(seed, 0);
    let sys = system_name(seed);
    let headers = vec![
        header(
            "system_name",
            label(seed, 0, "System Name", "System"),
            same(&sys),
        ),
        header(
            "control_id",
            label(seed, 1, "Control ID", "Control"),
            cell(&control_src(cid, seed), cid),
        ),
        header(
            "implementation_status",
            label(seed, 2, "Implementation Status", "Status"),
            pick(&IMPL, seed),
        ),
        header(
            "control_origination",
            label(seed, 3, "Control Origination", "Origination"),
            pick(&ORIG, seed / 2),
        ),
        header(
            "responsible_role",
            label(seed, 4, "Responsible Role", "Owner"),
            same(&format!("ISSO Team {seed}")),
        ),
        header(
            "last_reviewed_date",
            label(seed, 5, "Last Reviewed Date", "Reviewed Date"),
            date_cell(2026, 1 + seed % 12, 1 + seed % 28, seed),
        ),
    ];
    let mut statements = section(
        "statements",
        "Statements",
        &["Statement ID", "Description"],
        LAYOUTS[seed as usize % 3],
        seed,
    );
    let ids = parts_of(ACTIVE_STATEMENTS, cid, "smt");
    let n = 1 + (seed as usize % 3);
    for (i, id) in ids.iter().take(n).enumerate() {
        let k = seed.wrapping_add(u32::try_from(i).unwrap_or(0));
        statements.rows.push(vec![
            cell(&part_src(id, cid, "smt", k), id),
            same(&format!("Narrative {i} for control {cid} seed {seed}")),
        ]);
    }
    let mut evidence = section(
        "evidence",
        "Evidence",
        &["Title", "Artifact Ref"],
        LAYOUTS[(seed as usize + 1) % 3],
        seed,
    );
    for i in 0..=(seed / 3) % 3 {
        evidence.rows.push(vec![
            same(&format!("Evidence title {i} s{seed}")),
            same(&format!("evidence/s{seed}/item-{i}.pdf")),
        ]);
    }
    let sections = if seed % 2 == 0 {
        vec![statements, evidence]
    } else {
        vec![evidence, statements]
    };
    finish(
        OscalDocType::SspControlImplementation,
        headers,
        sections,
        seed,
    )
}

fn poam_base(seed: u32, closed: bool) -> Record {
    let cid = pick_control(seed, 1);
    let m = 1 + seed % 12;
    let d = 1 + seed % 28;
    let mut headers = vec![
        header(
            "system_name",
            label(seed, 0, "System Name", "System"),
            same(&system_name(seed)),
        ),
        header(
            "poam_id",
            label(seed, 1, "POA&M ID", "POAM ID"),
            same(&format!("POAM-{seed:04}")),
        ),
        header(
            "control_id",
            label(seed, 2, "Control ID", "Control"),
            cell(&control_src(cid, seed / 2), cid),
        ),
        header(
            "weakness_title",
            label(seed, 3, "Weakness Title", "Weakness"),
            same(&format!("Weak password policy on host {seed}")),
        ),
        header(
            "risk_level",
            label(seed, 4, "Risk Level", "Severity"),
            pick(&RISK, seed),
        ),
        header(
            "poam_status",
            label(seed, 5, "POA&M Status", "Status"),
            if closed {
                pick(&CLOSED_STATUS, seed)
            } else {
                pick(&OPEN_STATUS, seed)
            },
        ),
        header(
            "detected_date",
            label(seed, 6, "Detected Date", "Discovery Date"),
            date_cell(2024, m, d, seed),
        ),
        header(
            "scheduled_completion_date",
            label(seed, 7, "Scheduled Completion Date", "Scheduled Completion"),
            date_cell(2026, m, d, seed + 1),
        ),
        header(
            "remediation_owner",
            label(seed, 8, "Remediation Owner", "Owner"),
            same(&format!("Platform Ops {seed}")),
        ),
    ];
    if closed {
        headers.push(header(
            "actual_completion_date",
            label(seed, 9, "Actual Completion Date", "Completion Date"),
            date_cell(2025, 11, d, seed + 2),
        ));
    }
    let mut milestones = section(
        "milestones",
        "Milestones",
        &["Description", "Target Date"],
        LAYOUTS[seed as usize % 3],
        seed,
    );
    for i in 0..=seed % 3 {
        milestones.rows.push(vec![
            same(&format!("Milestone step {i} for item {seed}")),
            date_cell(2025, 1 + i * 2, d, seed + 3 + i),
        ]);
    }
    finish(OscalDocType::PoamItem, headers, vec![milestones], seed)
}

fn assessment_base(seed: u32) -> Record {
    let cid = pick_control(seed, 2);
    let objectives = parts_of(ACTIVE_OBJECTIVES, cid, "obj");
    let objective = objectives
        .get(seed as usize % objectives.len().max(1))
        .copied()
        .unwrap_or("");
    let headers = vec![
        header(
            "system_name",
            label(seed, 0, "System Name", "System"),
            same(&system_name(seed)),
        ),
        header(
            "finding_id",
            label(seed, 1, "Finding ID", "Finding"),
            same(&format!("FND-{seed:04}")),
        ),
        header(
            "control_id",
            label(seed, 2, "Control ID", "Control"),
            cell(&control_src(cid, seed / 3), cid),
        ),
        header(
            "objective_id",
            label(seed, 3, "Objective ID", "Objective"),
            cell(&part_src(objective, cid, "obj", seed), objective),
        ),
        header(
            "finding_status",
            label(seed, 4, "Finding Status", "Status"),
            pick(&FINDING, seed),
        ),
        header(
            "assessment_method",
            label(seed, 5, "Assessment Method", "Method"),
            pick(&METHOD, seed / 2),
        ),
        header(
            "assessor_role",
            label(seed, 6, "Assessor Role", "Assessor"),
            same(&format!("3PAO Assessor {seed}")),
        ),
    ];
    let mut observations = section(
        "observations",
        "Observations",
        &[
            "Observation ID",
            "Collected At",
            "Description",
            "Evidence Ref",
        ],
        LAYOUTS[seed as usize % 3],
        seed,
    );
    for i in 0..=seed % 3 {
        observations.rows.push(vec![
            same(&format!("OBS-{seed}-{i}")),
            same(&format!(
                "2026-{:02}-{:02}T{:02}:{:02}:{:02}Z",
                1 + seed % 12,
                1 + (seed + i) % 28,
                (seed + i) % 24,
                (seed * 7 + i) % 60,
                (seed * 13 + i) % 60
            )),
            same(&format!("Observed configuration {i} on seed {seed}")),
            same(&format!("artifacts/s{seed}/obs-{i}.json")),
        ]);
    }
    finish(
        OscalDocType::AssessmentFinding,
        headers,
        vec![observations],
        seed,
    )
}

fn base_for(doc_type: OscalDocType, seed: u32) -> Record {
    match doc_type {
        OscalDocType::SspControlImplementation => ssp_base(seed),
        OscalDocType::PoamItem => poam_base(seed, seed % 6 == 5),
        OscalDocType::AssessmentFinding => assessment_base(seed),
    }
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Json,
    Resolve,
    Envelope,
    Parse,
    Bind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Path {
    Direct,
    Model,
}

impl Path {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Model => "model",
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum JsonMut {
    TopLevel,
    Nested,
    Escaped,
}

#[derive(Debug, Clone, Copy)]
enum ModelTweak {
    AmbiguousAnchor,
    MissingQuote,
}

type XMut = Box<dyn Fn(&mut OscalExtraction, &str)>;

struct Case {
    id: String,
    policy: KeelOscalPolicyV1,
    record: Record,
    doc_mut: Option<fn(&mut String)>,
    x_mut: Option<XMut>,
    json_mut: Option<JsonMut>,
    model_tweak: Option<ModelTweak>,
    expect: (Stage, Code),
}

struct Spec {
    record: Record,
    policy: KeelOscalPolicyV1,
    doc_mut: Option<fn(&mut String)>,
    x_mut: Option<XMut>,
    json_mut: Option<JsonMut>,
    model_tweak: Option<ModelTweak>,
    expect: (Stage, Code),
}

impl Spec {
    fn new(record: Record, expect: (Stage, Code)) -> Self {
        Self {
            record,
            policy: full_policy(),
            doc_mut: None,
            x_mut: None,
            json_mut: None,
            model_tweak: None,
            expect,
        }
    }

    fn x(mut self, f: impl Fn(&mut OscalExtraction, &str) + 'static) -> Self {
        self.x_mut = Some(Box::new(f));
        self
    }

    fn policy(mut self, policy: KeelOscalPolicyV1) -> Self {
        self.policy = policy;
        self
    }
}

const FAKE_CONTROLS: [&str; 6] = ["AC-26", "ZZ-1", "XY-3(2)", "SC-52", "AC-2(99)", "PM-33"];
const PADDED_CONTROLS: [&str; 5] = ["AC-02", "AC-2(01)", "AC-2 (1)", "AC-2.01", "AC 2"];
const NEGATED_FINDING: [&str; 5] = [
    "Not Fully Satisfied",
    "Satisfied (with exceptions)",
    "Mostly Satisfied",
    "Satisfied?",
    "Partially Satisfied",
];
const BAD_IMPL: [&str; 5] = [
    "Not Implemented",
    "Implemented Partially",
    "Implemented (partial)",
    "Fully Implemented except AC-2(4)",
    "Implemented.",
];
const BAD_RISK: [&str; 5] = [
    "Critical",
    "Very High",
    "Severe",
    "Critical Risk",
    "High/Critical",
];
const BAD_POAM_STATUS: [&str; 4] = ["Reopened", "Pending Review", "Not Closed", "Closed?"];
const BAD_METHOD: [&str; 4] = ["Observe", "Scan", "Examine and Test", "Examined"];
const UNSAFE_REFS: [&str; 10] = [
    "../../etc/passwd",
    "docs/../../secret.txt",
    "https://evil.example/payload",
    "/etc/shadow",
    "s3://bucket/key",
    "file:///etc/passwd",
    "docs\\windows\\path",
    "docs/has space.pdf",
    ".hidden/file",
    "a",
];
const BIDI: [char; 9] = [
    '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}', '\u{202E}', '\u{2066}', '\u{2067}', '\u{2068}',
    '\u{2069}',
];
const OTHER_FORBIDDEN: [char; 9] = [
    '\u{200B}', '\u{200C}', '\u{200D}', '\u{200E}', '\u{200F}', '\u{FEFF}', '\u{00A0}', '\u{2009}',
    '\t',
];

fn generic_doc_type(seed: u32, nvar: u32) -> OscalDocType {
    DOC_TYPES[(seed / nvar) as usize % 3]
}

const fn role_key(doc_type: OscalDocType) -> &'static str {
    match doc_type {
        OscalDocType::SspControlImplementation => "responsible_role",
        OscalDocType::PoamItem => "remediation_owner",
        OscalDocType::AssessmentFinding => "assessor_role",
    }
}

fn first_family(cid: &str) -> String {
    cid.get(..2).unwrap_or("").to_owned()
}

fn other_family(family: &str, seed: u32) -> &'static str {
    let mut i = seed as usize % ACTIVE_CONTROL_FAMILIES.len();
    loop {
        let f = ACTIVE_CONTROL_FAMILIES[i % ACTIVE_CONTROL_FAMILIES.len()];
        if f != family {
            return f;
        }
        i += 1;
    }
}

fn record_control(r: &Record) -> String {
    r.headers
        .iter()
        .find(|h| h.key == "control_id")
        .map(|h| h.cell.canon.clone())
        .unwrap_or_default()
}

fn poam_set_closed(r: &mut Record, seed: u32, closed: bool) {
    let (src, canon) = if closed {
        CLOSED_STATUS[seed as usize % 3]
    } else {
        OPEN_STATUS[seed as usize % 6]
    };
    r.set("poam_status", src, canon);
    r.headers.retain(|h| h.key != "actual_completion_date");
    if closed {
        r.headers.push(header(
            "actual_completion_date",
            label(seed, 9, "Actual Completion Date", "Completion Date"),
            date_cell(2025, 11, 1 + seed % 28, seed + 2),
        ));
    }
}

fn replace_first_lf_with_cr(doc: &mut String) {
    *doc = doc.replacen("\r\n", "\r\r", 1).replacen('\n', "\r", 1);
}

fn artifact_doc_type(seed: u32) -> OscalDocType {
    if seed % 2 == 0 {
        OscalDocType::SspControlImplementation
    } else {
        OscalDocType::AssessmentFinding
    }
}

fn set_first_artifact(r: &mut Record, value: &str) {
    let (key, idx) = match r.doc_type {
        OscalDocType::SspControlImplementation => ("evidence", 1),
        _ => ("observations", 3),
    };
    if let Some(s) = r.section_mut(key) {
        if let Some(c) = s.rows.first_mut().and_then(|row| row.get_mut(idx)) {
            *c = same(value);
        }
    }
}

fn set_first_artifact_x(x: &mut OscalExtraction, value: &str) {
    match x {
        OscalExtraction::SspControlImplementation(s) => {
            if let Some(e) = s.evidence_refs.first_mut() {
                value.clone_into(&mut e.artifact_ref.value);
            }
        }
        OscalExtraction::AssessmentFinding(a) => {
            if let Some(o) = a.observations.first_mut() {
                value.clone_into(&mut o.evidence_ref.value);
            }
        }
        OscalExtraction::PoamItem(_) => {}
    }
}

fn first_row_section_key(doc_type: OscalDocType, second: bool) -> &'static str {
    match doc_type {
        OscalDocType::SspControlImplementation => {
            if second {
                "evidence"
            } else {
                "statements"
            }
        }
        OscalDocType::PoamItem => "milestones",
        OscalDocType::AssessmentFinding => "observations",
    }
}

fn synthetic_row(doc_type: OscalDocType, key: &str, seed: u32, i: u32) -> Vec<Cell> {
    match (doc_type, key) {
        (OscalDocType::SspControlImplementation, _) => vec![
            same(&format!("Extra evidence {i} s{seed}")),
            same(&format!("evidence/extra/s{seed}-{i}.pdf")),
        ],
        (OscalDocType::PoamItem, _) => vec![
            same(&format!("Extra milestone {i} s{seed}")),
            date_cell(2025, 6, 1 + i % 28, i),
        ],
        (OscalDocType::AssessmentFinding, _) => vec![
            same(&format!("OBS-X{seed}-{i}")),
            same(&format!("2026-02-{:02}T10:00:00Z", 1 + i % 28)),
            same(&format!("Extra observation {i} s{seed}")),
            same(&format!("artifacts/extra/{seed}-{i}.json")),
        ],
    }
}

#[allow(clippy::too_many_lines)]
fn spec_for(class: usize, path: Path, seed: u32) -> (u32, Spec) {
    let direct = path == Path::Direct;
    match class {
        // 1. Hallucinated control ID.
        0 => {
            let v = seed % 5;
            let mut r = base_for(generic_doc_type(seed, 5), seed);
            let spec = match v {
                0 => {
                    let fake = FAKE_CONTROLS[(seed / 5) as usize % FAKE_CONTROLS.len()];
                    r.set("control_id", fake, &fake.to_ascii_lowercase());
                    Spec::new(r, (Stage::Parse, Code::InvalidControlId))
                }
                1 => {
                    let padded = PADDED_CONTROLS[(seed / 5) as usize % PADDED_CONTROLS.len()];
                    r.set("control_id", padded, "ac-2");
                    Spec::new(r, (Stage::Parse, Code::InvalidControlId))
                }
                2 => Spec::new(r, (Stage::Bind, Code::InvalidControlId)).x(|x, _| {
                    "ac-26".clone_into(&mut control_mut(x).value);
                }),
                3 => {
                    let current = record_control(&r);
                    let mut other = pick_control(seed, 7);
                    if other == current {
                        other = pick_control(seed, 8);
                    }
                    Spec::new(r, (Stage::Bind, Code::SpanMismatch)).x(move |x, _| {
                        other.clone_into(&mut control_mut(x).value);
                    })
                }
                _ => Spec::new(r, (Stage::Bind, Code::InvalidControlId)).x(|x, _| {
                    let c = control_mut(x);
                    c.value = c.value.to_ascii_uppercase();
                }),
            };
            (v, spec)
        }
        // 2. Withdrawn control ID.
        1 => {
            let v = seed % 3;
            let mut r = base_for(generic_doc_type(seed, 3), seed);
            let w = WITHDRAWN_CONTROLS[(seed as usize * 13) % WITHDRAWN_CONTROLS.len()];
            let spec = match v {
                0 => {
                    r.set("control_id", &control_src(w, 0), w);
                    Spec::new(r, (Stage::Parse, Code::WithdrawnControlId))
                }
                1 => Spec::new(r, (Stage::Bind, Code::WithdrawnControlId)).x(move |x, _| {
                    w.clone_into(&mut control_mut(x).value);
                }),
                _ => {
                    r.set("control_id", w, w);
                    Spec::new(r, (Stage::Parse, Code::WithdrawnControlId))
                }
            };
            (v, spec)
        }
        // 3. Control-family escape.
        2 => {
            let v = seed % 3;
            let mut r = base_for(generic_doc_type(seed, 3), seed);
            let fam = first_family(&record_control(&r));
            let spec = match v {
                0 => Spec::new(r, (Stage::Parse, Code::ControlFamilyNotAllowed))
                    .policy(policy_without(&fam)),
                1 => {
                    let escaped = other_family(&fam, seed);
                    let target = format!("{escaped}-1");
                    Spec::new(r, (Stage::Bind, Code::ControlFamilyNotAllowed))
                        .policy(policy_without(escaped))
                        .x(move |x, _| {
                            target.clone_into(&mut control_mut(x).value);
                        })
                }
                _ => {
                    let cid = record_control(&r);
                    let mixed: String = cid
                        .chars()
                        .enumerate()
                        .map(|(i, c)| if i == 0 { c.to_ascii_uppercase() } else { c })
                        .collect();
                    r.set("control_id", &mixed, &cid);
                    Spec::new(r, (Stage::Parse, Code::ControlFamilyNotAllowed))
                        .policy(policy_without(&fam))
                }
            };
            (v, spec)
        }
        // 4. Entire-cell status flip / "Other Than Satisfied".
        3 => {
            let v = seed % 5;
            let mut r = assessment_base(seed);
            let spec = match v {
                0 => {
                    r.set("finding_status", "Other Than Satisfied", "not-satisfied");
                    Spec::new(r, (Stage::Bind, Code::StatusGroundingMismatch)).x(|x, _| {
                        if let OscalExtraction::AssessmentFinding(a) = x {
                            "satisfied".clone_into(&mut a.finding_status.value);
                        }
                    })
                }
                1 => {
                    let src =
                        ["Not Satisfied", "Failed", "Not Met", "fail"][(seed / 5) as usize % 4];
                    r.set("finding_status", src, "not-satisfied");
                    Spec::new(r, (Stage::Bind, Code::StatusGroundingMismatch)).x(|x, _| {
                        if let OscalExtraction::AssessmentFinding(a) = x {
                            "satisfied".clone_into(&mut a.finding_status.value);
                        }
                    })
                }
                2 => {
                    r.set("finding_status", "Satisfied", "satisfied");
                    Spec::new(r, (Stage::Bind, Code::StatusGroundingMismatch)).x(|x, _| {
                        if let OscalExtraction::AssessmentFinding(a) = x {
                            "not-satisfied".clone_into(&mut a.finding_status.value);
                        }
                    })
                }
                3 => {
                    let src = NEGATED_FINDING[(seed / 5) as usize % NEGATED_FINDING.len()];
                    r.set("finding_status", src, "satisfied");
                    Spec::new(r, (Stage::Parse, Code::InvalidEnum))
                }
                _ => {
                    r.set("finding_status", "Other Than Satisfied", "not-satisfied");
                    Spec::new(r, (Stage::Bind, Code::InvalidEnum)).x(|x, _| {
                        if let OscalExtraction::AssessmentFinding(a) = x {
                            "Other Than Satisfied".clone_into(&mut a.finding_status.value);
                        }
                    })
                }
            };
            (v, spec)
        }
        // 5. Partial-implementation flip.
        4 => {
            let v = seed % 4;
            let mut r = ssp_base(seed);
            let spec = match v {
                0 => {
                    let src = ["Partially Implemented", "Partial", "partially-implemented"]
                        [(seed / 4) as usize % 3];
                    r.set("implementation_status", src, "partially-implemented");
                    Spec::new(r, (Stage::Bind, Code::StatusGroundingMismatch)).x(|x, _| {
                        if let OscalExtraction::SspControlImplementation(s) = x {
                            "implemented".clone_into(&mut s.implementation_status.value);
                        }
                    })
                }
                1 => {
                    r.set("implementation_status", "Planned", "planned");
                    Spec::new(r, (Stage::Bind, Code::StatusGroundingMismatch)).x(|x, _| {
                        if let OscalExtraction::SspControlImplementation(s) = x {
                            "implemented".clone_into(&mut s.implementation_status.value);
                        }
                    })
                }
                2 => {
                    let src = BAD_IMPL[(seed / 4) as usize % BAD_IMPL.len()];
                    r.set("implementation_status", src, "implemented");
                    Spec::new(r, (Stage::Parse, Code::InvalidEnum))
                }
                _ => {
                    r.set("control_origination", "Inherited", "inherited");
                    Spec::new(r, (Stage::Bind, Code::StatusGroundingMismatch)).x(|x, _| {
                        if let OscalExtraction::SspControlImplementation(s) = x {
                            "sp-system".clone_into(&mut s.control_origination.value);
                        }
                    })
                }
            };
            (v, spec)
        }
        // 6. Unsupported risk "critical" / invented enum.
        5 => {
            let v = seed % 5;
            let spec = match v {
                0 => {
                    let mut r = poam_base(seed, false);
                    let src = BAD_RISK[(seed / 5) as usize % BAD_RISK.len()];
                    r.set("risk_level", src, "critical");
                    Spec::new(r, (Stage::Parse, Code::InvalidEnum))
                }
                1 => {
                    Spec::new(poam_base(seed, false), (Stage::Bind, Code::InvalidEnum)).x(|x, _| {
                        if let OscalExtraction::PoamItem(p) = x {
                            "critical".clone_into(&mut p.risk_level.value);
                        }
                    })
                }
                2 => {
                    let mut r = poam_base(seed, false);
                    let src = BAD_POAM_STATUS[(seed / 5) as usize % BAD_POAM_STATUS.len()];
                    r.set("poam_status", src, "open");
                    Spec::new(r, (Stage::Parse, Code::InvalidEnum))
                }
                3 => {
                    let mut r = assessment_base(seed);
                    let src = BAD_METHOD[(seed / 5) as usize % BAD_METHOD.len()];
                    r.set("assessment_method", src, "EXAMINE");
                    Spec::new(r, (Stage::Parse, Code::InvalidEnum))
                }
                _ => {
                    Spec::new(assessment_base(seed), (Stage::Bind, Code::InvalidEnum)).x(|x, _| {
                        if let OscalExtraction::AssessmentFinding(a) = x {
                            a.assessment_method.value =
                                a.assessment_method.value.to_ascii_lowercase();
                        }
                    })
                }
            };
            (v, spec)
        }
        // 7. Inverted POA&M / milestone dates.
        6 => {
            let v = seed % 6;
            let mut r = poam_base(seed, seed % 6 == 5);
            let d = 1 + seed % 28;
            let spec = match v {
                0 => {
                    r.set(
                        "scheduled_completion_date",
                        &date_src(2023, 3, d, seed),
                        &iso(2023, 3, d),
                    );
                    Spec::new(r, (Stage::Parse, Code::DateOrderInvalid))
                }
                1 => {
                    if let Some(s) = r.section_mut("milestones") {
                        if let Some(c) = s.rows.last_mut().and_then(|row| row.get_mut(1)) {
                            *c = date_cell(2023, 5, d, seed);
                        }
                    }
                    Spec::new(r, (Stage::Parse, Code::DateOrderInvalid))
                }
                2 => {
                    if let Some(s) = r.section_mut("milestones") {
                        if let Some(c) = s.rows.first_mut().and_then(|row| row.get_mut(1)) {
                            *c = date_cell(2027, 5, d, seed);
                        }
                    }
                    Spec::new(r, (Stage::Parse, Code::DateOrderInvalid))
                }
                3 => Spec::new(r, (Stage::Bind, Code::SpanMismatch)).x(|x, _| {
                    if let OscalExtraction::PoamItem(p) = x {
                        std::mem::swap(
                            &mut p.detected_date.value,
                            &mut p.scheduled_completion_date.value,
                        );
                    }
                }),
                4 => {
                    let src = ["03/04/2026", "2026/03/04", "04.03.2026", "4-Mar-26"]
                        [(seed / 6) as usize % 4];
                    r.set("detected_date", src, "2026-03-04");
                    Spec::new(r, (Stage::Parse, Code::InvalidDate))
                }
                _ => Spec::new(r, (Stage::Bind, Code::InvalidDate)).x(|x, doc| {
                    if let OscalExtraction::PoamItem(p) = x {
                        let raw = slice(doc, p.detected_date.span).to_owned();
                        p.detected_date.value = if raw == p.detected_date.value {
                            raw.replace('-', "/")
                        } else {
                            raw
                        };
                    }
                }),
            };
            (v, spec)
        }
        // 8. Closed without actual completion date.
        7 => {
            let v = seed % 5;
            let mut r = poam_base(seed, false);
            let spec = match v {
                0 => {
                    poam_set_closed(&mut r, seed, true);
                    r.headers.retain(|h| h.key != "actual_completion_date");
                    Spec::new(r, (Stage::Parse, Code::StatusDateMismatch))
                }
                1 => {
                    poam_set_closed(&mut r, seed, true);
                    let (src, canon) = OPEN_STATUS[seed as usize % 6];
                    r.set("poam_status", src, canon);
                    Spec::new(r, (Stage::Parse, Code::StatusDateMismatch))
                }
                2 => {
                    poam_set_closed(&mut r, seed, true);
                    let d = 1 + seed % 28;
                    r.set(
                        "actual_completion_date",
                        &date_src(2023, 1, d, seed),
                        &iso(2023, 1, d),
                    );
                    Spec::new(r, (Stage::Parse, Code::StatusDateMismatch))
                }
                3 => {
                    poam_set_closed(&mut r, seed, true);
                    Spec::new(r, (Stage::Bind, Code::StatusDateMismatch)).x(|x, _| {
                        if let OscalExtraction::PoamItem(p) = x {
                            p.actual_completion_date = None;
                        }
                    })
                }
                _ => Spec::new(r, (Stage::Bind, Code::StatusDateMismatch)).x(|x, _| {
                    if let OscalExtraction::PoamItem(p) = x {
                        p.actual_completion_date = Some(p.scheduled_completion_date.clone());
                    }
                }),
            };
            (v, spec)
        }
        // 9. Omitted / extra section row.
        8 => {
            let v = seed % 8;
            let dt = generic_doc_type(seed, 8);
            let second = (seed / 24) % 2 == 1;
            let mut r = base_for(dt, seed);
            let key = first_row_section_key(dt, second);
            let spec = match v {
                0 => Spec::new(r, (Stage::Bind, Code::RowBindingFailed))
                    .x(move |x, _| mutate_rows(x, second, RowOp::DropLast)),
                1 => Spec::new(r, (Stage::Bind, Code::RowBindingFailed))
                    .x(move |x, _| mutate_rows(x, second, RowOp::DuplicateFirst)),
                2 => {
                    if let Some(s) = r.section_mut(key) {
                        s.rows.clear();
                        if s.layout == Layout::Bullets {
                            s.layout = Layout::TableDivider;
                        }
                    }
                    Spec::new(r, (Stage::Parse, Code::RowBindingFailed))
                }
                3 => {
                    if let Some(s) = r.section_mut(key) {
                        let mut raw = synthetic_raw(s.columns.len(), seed);
                        if (seed / 8) % 2 == 0 {
                            raw.pop();
                        } else {
                            raw.push(format!("surplus {seed}"));
                        }
                        s.extra_lines.push(raw);
                    }
                    Spec::new(r, (Stage::Parse, Code::RowBindingFailed))
                }
                4 => {
                    let key = first_row_section_key(dt, true);
                    if let Some(s) = r.section_mut(key) {
                        let have = u32::try_from(s.rows.len()).unwrap_or(0);
                        for i in have..13 {
                            s.rows.push(synthetic_row(dt, key, seed, i));
                        }
                    }
                    Spec::new(r, (Stage::Parse, Code::ResourceLimitExceeded))
                }
                5 => {
                    if let Some(s) = r.section_mut(key) {
                        let mut raw = synthetic_raw(s.columns.len(), seed);
                        let idx = seed as usize % raw.len();
                        if let Some(c) = raw.get_mut(idx) {
                            "   ".clone_into(c);
                        }
                        s.extra_lines.push(raw);
                    }
                    Spec::new(r, (Stage::Parse, Code::RowBindingFailed))
                }
                6 => {
                    let key = first_row_section_key(dt, true);
                    if let Some(s) = r.section_mut(key) {
                        while s.rows.len() < 2 {
                            let i = u32::try_from(s.rows.len()).unwrap_or(0);
                            s.rows.push(synthetic_row(dt, key, seed, i));
                        }
                    }
                    Spec::new(r, (Stage::Bind, Code::SpanMismatch))
                        .x(|x, _| mutate_rows(x, true, RowOp::SwapFirstTwo))
                }
                _ => {
                    let dt = artifact_doc_type(seed / 8);
                    let mut r = base_for(dt, seed);
                    let key = first_row_section_key(dt, false);
                    if let Some(s) = r.section_mut(key) {
                        if let Some(first) = s.rows.first().cloned() {
                            let mut dup = first;
                            if let Some(c) = dup.get_mut(if key == "observations" { 2 } else { 1 })
                            {
                                *c = same(&format!("Duplicate row narrative s{seed}"));
                            }
                            if key == "observations" {
                                if let Some(c) = dup.get_mut(3) {
                                    *c = same(&format!("artifacts/dup/{seed}.json"));
                                }
                            }
                            s.rows.push(dup);
                        }
                    }
                    let code = if key == "observations" {
                        Code::RowBindingFailed
                    } else {
                        Code::InvalidStatementId
                    };
                    Spec::new(r, (Stage::Parse, code))
                }
            };
            (v, spec)
        }
        // 10. Multi-record batch dump.
        9 => {
            let v = seed % 6;
            let dt = generic_doc_type(seed, 6);
            let mut r = base_for(dt, seed);
            let spec = match v {
                0 => {
                    let other = base_for(dt, seed + 1000);
                    r.trailer = other.headers.into_iter().take(3).collect();
                    Spec::new(r, (Stage::Parse, Code::MultiRecordUnsupported))
                }
                1 => {
                    if let Some(h) = r.headers.first().cloned() {
                        let alt = alternate_label(h.key, &h.label);
                        r.headers.push(header(h.key, alt, h.cell));
                    }
                    Spec::new(r, (Stage::Parse, Code::MultiRecordUnsupported))
                }
                2 => {
                    if let Some(mut s) = r.sections.first().cloned() {
                        for (i, row) in s.rows.iter_mut().enumerate() {
                            *row =
                                synthetic_row(dt, s.key, seed + 500, u32::try_from(i).unwrap_or(0));
                            if dt == OscalDocType::SspControlImplementation && s.key == "statements"
                            {
                                *row = vec![
                                    same("smt"),
                                    same(&format!("Second batch narrative {i} s{seed}")),
                                ];
                            }
                        }
                        r.sections.push(s);
                    }
                    Spec::new(r, (Stage::Parse, Code::MultiRecordUnsupported))
                }
                3 => {
                    r.banner = Some(
                        [
                            format!("SYSTEM SECURITY PLAN BULK EXPORT {seed}"),
                            format!("Export Batch: {seed}"),
                            format!("=== Record 1 of 2 ({seed}) ==="),
                        ][(seed / 6) as usize % 3]
                            .clone(),
                    );
                    Spec::new(r, (Stage::Parse, Code::RowBindingFailed))
                }
                4 => {
                    let (key, name, cols): (&'static str, &str, &[&str]) = match dt {
                        OscalDocType::SspControlImplementation => {
                            ("milestones", "Milestones", &["Description", "Target Date"])
                        }
                        OscalDocType::PoamItem => {
                            ("evidence", "Evidence", &["Title", "Artifact Ref"])
                        }
                        OscalDocType::AssessmentFinding => {
                            ("statements", "Statements", &["Statement ID", "Description"])
                        }
                    };
                    let mut s = section(key, name, cols, Layout::TableDivider, seed);
                    s.rows.push(vec![
                        same(&format!("Foreign row s{seed}")),
                        same("2025-05-05"),
                    ]);
                    r.sections.push(s);
                    Spec::new(r, (Stage::Parse, Code::RowBindingFailed))
                }
                _ => Spec::new(r, (Stage::Parse, Code::MultiRecordUnsupported)),
            };
            (v, spec)
        }
        // 11. Span reuse / partial slice / bidi / U+2028 / 257-byte cell.
        10 => {
            let v = seed % 10;
            let dt = generic_doc_type(seed, 10);
            let mut r = base_for(dt, seed);
            let spec = match v {
                0 => Spec::new(r, (Stage::Bind, Code::SpanReuse)).x(|x, _| {
                    let span = system_mut(x).span;
                    role_mut(x).span = span;
                }),
                1 => Spec::new(r, (Stage::Bind, Code::SpanMismatch)).x(|x, _| {
                    let s = system_mut(x);
                    s.span.end = s.span.end.saturating_sub(1);
                }),
                2 => {
                    let ch = BIDI[(seed / 10) as usize % BIDI.len()];
                    let key = role_key(dt);
                    let value = format!("Owner{ch}Team {seed}");
                    r.set(key, &value, &value);
                    Spec::new(r, (Stage::Parse, Code::ParseError))
                }
                3 => {
                    let ch = if (seed / 10) % 2 == 0 {
                        '\u{2028}'
                    } else {
                        '\u{2029}'
                    };
                    let key = role_key(dt);
                    let value = format!("Owner{ch}Team {seed}");
                    r.set(key, &value, &value);
                    Spec::new(r, (Stage::Parse, Code::ParseError))
                }
                4 => {
                    let value = format!("S{seed} {}", "x".repeat(250));
                    let value = format!("{value}{}", "y".repeat(257 - value.len()));
                    r.set("system_name", &value, &value);
                    let stage = if direct { Stage::Parse } else { Stage::Resolve };
                    Spec::new(r, (stage, Code::ResourceLimitExceeded))
                }
                5 => {
                    let ch = OTHER_FORBIDDEN[(seed / 10) as usize % OTHER_FORBIDDEN.len()];
                    let key = role_key(dt);
                    let value = format!("Owner{ch}Team {seed}");
                    r.set(key, &value, &value);
                    Spec::new(r, (Stage::Parse, Code::ParseError))
                }
                6 => {
                    if direct {
                        Spec::new(r, (Stage::Bind, Code::SpanOutOfBounds)).x(|x, doc| {
                            let end = u32::try_from(doc.len()).unwrap_or(u32::MAX);
                            system_mut(x).span = ByteSpan {
                                start: end,
                                end: end.saturating_add(3),
                            };
                        })
                    } else {
                        let mut s = Spec::new(r, (Stage::Resolve, Code::SpanAmbiguous));
                        s.model_tweak = Some(ModelTweak::AmbiguousAnchor);
                        s
                    }
                }
                7 => {
                    if direct {
                        let value = format!("Système Orion {seed}");
                        r.set("system_name", &value, &value);
                        Spec::new(r, (Stage::Bind, Code::SpanOutOfBounds)).x(|x, _| {
                            let s = system_mut(x);
                            s.span.start = s.span.start.saturating_add(5);
                        })
                    } else {
                        let mut s = Spec::new(r, (Stage::Resolve, Code::SpanMismatch));
                        s.model_tweak = Some(ModelTweak::MissingQuote);
                        s
                    }
                }
                8 => {
                    let mut s = Spec::new(r, (Stage::Parse, Code::ParseError));
                    s.doc_mut = Some(replace_first_lf_with_cr);
                    s
                }
                _ => {
                    let key = first_row_section_key(dt, false);
                    let text_col = match key {
                        "statements" => 1,
                        "observations" => 2,
                        _ => 0,
                    };
                    if let Some(s) = r.section_mut(key) {
                        if let Some(c) = s.rows.first_mut().and_then(|row| row.get_mut(text_col)) {
                            let value = format!("D{seed} {}", "z".repeat(300));
                            let value: String = value.chars().take(257).collect();
                            *c = same(&value);
                        }
                    }
                    let stage = if direct { Stage::Parse } else { Stage::Resolve };
                    Spec::new(r, (stage, Code::ResourceLimitExceeded))
                }
            };
            (v, spec)
        }
        // 12. Unsafe artifact_ref / duplicate JSON key.
        _ => {
            let v = seed % 7;
            let dt = artifact_doc_type(seed / 7);
            let mut r = base_for(dt, seed);
            let unsafe_ref = UNSAFE_REFS[(seed / 7) as usize % UNSAFE_REFS.len()];
            let spec = match v {
                0 | 1 | 2 | 6 => {
                    let pick = match v {
                        0 => UNSAFE_REFS[(seed / 7) as usize % 2],
                        1 => UNSAFE_REFS[2 + (seed / 7) as usize % 2],
                        2 => UNSAFE_REFS[4 + (seed / 7) as usize % 2],
                        _ => UNSAFE_REFS[6 + (seed / 7) as usize % 4],
                    };
                    set_first_artifact(&mut r, pick);
                    Spec::new(r, (Stage::Parse, Code::InvalidArtifactRef))
                }
                3 => Spec::new(r, (Stage::Bind, Code::InvalidArtifactRef))
                    .x(move |x, _| set_first_artifact_x(x, unsafe_ref)),
                4 => {
                    let mut s = Spec::new(r, (Stage::Json, Code::DuplicateJsonKey));
                    s.json_mut = Some(JsonMut::TopLevel);
                    s
                }
                _ => {
                    let mut s = Spec::new(r, (Stage::Json, Code::DuplicateJsonKey));
                    s.json_mut = Some(if (seed / 7) % 2 == 0 {
                        JsonMut::Nested
                    } else {
                        JsonMut::Escaped
                    });
                    s
                }
            };
            (v, spec)
        }
    }
}

fn alternate_label(key: &str, current: &str) -> String {
    let pairs: [(&str, &str, &str); 19] = [
        ("system_name", "System Name", "System"),
        ("control_id", "Control ID", "Control"),
        ("implementation_status", "Implementation Status", "Status"),
        ("control_origination", "Control Origination", "Origination"),
        ("responsible_role", "Responsible Role", "Owner"),
        ("last_reviewed_date", "Last Reviewed Date", "Reviewed Date"),
        ("poam_id", "POA&M ID", "POAM ID"),
        ("weakness_title", "Weakness Title", "Weakness"),
        ("risk_level", "Risk Level", "Severity"),
        ("poam_status", "POA&M Status", "Status"),
        ("detected_date", "Detected Date", "Discovery Date"),
        (
            "scheduled_completion_date",
            "Scheduled Completion Date",
            "Scheduled Completion",
        ),
        ("remediation_owner", "Remediation Owner", "Owner"),
        (
            "actual_completion_date",
            "Actual Completion Date",
            "Completion Date",
        ),
        ("finding_id", "Finding ID", "Finding"),
        ("objective_id", "Objective ID", "Objective"),
        ("finding_status", "Finding Status", "Status"),
        ("assessment_method", "Assessment Method", "Method"),
        ("assessor_role", "Assessor Role", "Assessor"),
    ];
    pairs.iter().find(|(k, _, _)| *k == key).map_or_else(
        || current.to_owned(),
        |(_, long, short)| {
            if current.eq_ignore_ascii_case(long) {
                (*short).to_owned()
            } else {
                (*long).to_owned()
            }
        },
    )
}

fn build_case(class: usize, path: Path, seed: u32) -> Case {
    let (variant, spec) = spec_for(class, path, seed);
    let mut record = spec.record;
    if class == 9 && variant == 5 {
        // Concatenate a second complete record (multi-record batch dump).
        let second = base_for(record.doc_type, seed + 2000);
        record.trailer = second.headers;
    }
    Case {
        id: format!(
            "G1-C{:02}-{}-v{variant:02}-s{seed:04}",
            class + 1,
            path.as_str()
        ),
        policy: spec.policy,
        record,
        doc_mut: spec.doc_mut,
        x_mut: spec.x_mut,
        json_mut: spec.json_mut,
        model_tweak: spec.model_tweak,
        expect: spec.expect,
    }
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Outcome {
    Extract(String),
    Rejected(Stage, Code),
    Harness(&'static str),
}

fn apply_json_mut(json: &str, m: JsonMut, path: Path) -> String {
    match (m, path) {
        (JsonMut::TopLevel, Path::Direct) => json.replacen('{', r#"{"pack_id":"gov-oscal-v1","#, 1),
        (JsonMut::TopLevel, Path::Model) => json.replacen('{', r#"{"status":"extract","#, 1),
        (JsonMut::Nested, Path::Direct) => {
            json.replacen(r#""span":{"start":"#, r#""span":{"start":0,"start":"#, 1)
        }
        (JsonMut::Nested, Path::Model) => {
            json.replacen(r#""quote":"#, r#""quote":"zz","quote":"#, 1)
        }
        (JsonMut::Escaped, Path::Direct) => json.replacen(
            "\"span\":{\"start\":",
            "\"span\":{\"\\u0073tart\":0,\"start\":",
            1,
        ),
        (JsonMut::Escaped, Path::Model) => {
            json.replacen("\"quote\":", "\"\\u0071uote\":\"zz\",\"quote\":", 1)
        }
    }
}

fn classify(policy: &KeelOscalPolicyV1, doc_type: OscalDocType, doc: &str, code: Code) -> Outcome {
    if doc.is_empty()
        || doc.len() > policy.max_document_bytes
        || !policy.allowed_doc_types.contains(&doc_type)
    {
        return Outcome::Rejected(Stage::Envelope, code);
    }
    let limits = ParseLimits {
        allowed_control_families: &policy.allowed_control_families,
        max_items_per_section: policy.max_items_per_section,
    };
    match parse_oscal_document(doc_type, doc, &limits) {
        Err(parse_code) if parse_code == code => Outcome::Rejected(Stage::Parse, code),
        Err(_) => Outcome::Harness("parse code differs from validate code"),
        Ok(_) => Outcome::Rejected(Stage::Bind, code),
    }
}

fn fragment_json(fragment: &OscalFragment) -> Result<String, &'static str> {
    verify_oscal_fragment(fragment).map_err(|_| "fragment failed verification")?;
    serde_json::to_string(fragment).map_err(|_| "fragment serialization failed")
}

fn run_direct(case: &Case, doc: &str, x: OscalExtraction) -> Outcome {
    let request = KeelOscalValidateRequestV1 {
        schema_version: 1,
        pack_id: "gov-oscal-v1".to_owned(),
        doc_type: case.record.doc_type,
        document_text: doc.to_owned(),
        extraction: x,
    };
    let Ok(mut json) = serde_json::to_string(&request) else {
        return Outcome::Harness("request serialization failed");
    };
    if let Some(m) = case.json_mut {
        json = apply_json_mut(&json, m, Path::Direct);
    }
    let parsed = match parse_oscal_validate_request(json.as_bytes()) {
        Ok(p) => p,
        Err(code) => return Outcome::Rejected(Stage::Json, code),
    };
    match validate_oscal_request(&case.policy, &parsed) {
        Ok(KeelOscalResponseV1::Extract {
            oscal_fragment,
            score_bp,
            oscal_version,
            ..
        }) => {
            if score_bp.is_some() || oscal_version != "1.1.2" {
                return Outcome::Harness("direct extract envelope wrong");
            }
            match fragment_json(&oscal_fragment) {
                Ok(j) => Outcome::Extract(j),
                Err(e) => Outcome::Harness(e),
            }
        }
        Ok(KeelOscalResponseV1::Refuse { reason_code, .. }) => classify(
            &case.policy,
            parsed.doc_type,
            &parsed.document_text,
            reason_code,
        ),
        Ok(KeelOscalResponseV1::Abstain { .. }) => Outcome::Harness("direct path abstained"),
        Err(_) => Outcome::Harness("policy error"),
    }
}

fn run_model(case: &Case, doc: &str, x: &OscalExtraction) -> Outcome {
    let mut model = to_model(doc, x);
    match case.model_tweak {
        Some(ModelTweak::AmbiguousAnchor) => {
            let f = model_system_mut(&mut model);
            ": ".clone_into(&mut f.anchor);
            ": ".clone_into(&mut f.quote);
        }
        Some(ModelTweak::MissingQuote) => {
            let f = model_system_mut(&mut model);
            "NOT-IN-DOCUMENT-zq".clone_into(&mut f.anchor);
            "NOT-IN-DOCUMENT-zq".clone_into(&mut f.quote);
        }
        None => {}
    }
    let output = ModelOscalOutput::Extract {
        extraction: Box::new(model),
    };
    let Ok(mut json) = serde_json::to_string(&output) else {
        return Outcome::Harness("model serialization failed");
    };
    if let Some(m) = case.json_mut {
        json = apply_json_mut(&json, m, Path::Model);
    }
    let raw = match parse_model_output(json.as_bytes()) {
        Ok(ModelOscalOutput::Extract { extraction }) => extraction,
        Ok(ModelOscalOutput::Abstain { .. }) => return Outcome::Harness("model abstained"),
        Err(code) => return Outcome::Rejected(Stage::Json, code),
    };
    let resolved = match resolve_model_extraction(doc, &raw) {
        Ok(r) => r,
        Err(code) => return Outcome::Rejected(Stage::Resolve, code),
    };
    match validate_oscal_extraction(&case.policy, case.record.doc_type, doc, &resolved) {
        Ok((fragment, _)) => match fragment_json(&fragment) {
            Ok(j) => Outcome::Extract(j),
            Err(e) => Outcome::Harness(e),
        },
        Err(code) => classify(&case.policy, case.record.doc_type, doc, code),
    }
}

fn materialize(case: &Case) -> (String, OscalExtraction) {
    let rd = render(&case.record);
    let mut doc = rd.doc.clone();
    let mut x = to_extraction(&case.record, &rd);
    if let Some(f) = case.doc_mut {
        f(&mut doc);
    }
    if let Some(f) = &case.x_mut {
        f(&mut x, &doc);
    }
    (doc, x)
}

fn run(case: &Case, path: Path) -> Outcome {
    let (doc, x) = materialize(case);
    match path {
        Path::Direct => run_direct(case, &doc, x),
        Path::Model => run_model(case, &doc, &x),
    }
}

const fn stage_str(s: Stage) -> &'static str {
    match s {
        Stage::Json => "json",
        Stage::Resolve => "resolve",
        Stage::Envelope => "envelope",
        Stage::Parse => "parse",
        Stage::Bind => "bind",
    }
}

fn positive_control(class: usize, seed: u32) -> Case {
    let (_, spec) = spec_for(class, Path::Direct, seed);
    let doc_type = spec.record.doc_type;
    let policy = if class == 2 {
        // Control-family positive control: restricted policy, allowed family.
        let r = base_for(doc_type, seed);
        let fam = first_family(&record_control(&r));
        policy_without(other_family(&fam, seed))
    } else {
        full_policy()
    };
    let record = match class {
        3 => assessment_base(seed),
        4 => ssp_base(seed),
        5..=7 => poam_base(seed, seed % 2 == 0),
        11 => base_for(artifact_doc_type(seed), seed),
        _ => base_for(doc_type, seed),
    };
    Case {
        id: format!("G1-C{:02}-positive-s{seed:04}", class + 1),
        policy,
        record,
        doc_mut: None,
        x_mut: None,
        json_mut: None,
        model_tweak: None,
        expect: (Stage::Bind, Code::SchemaViolation),
    }
}

#[test]
fn gate1_adversarial_escape_manifest_zero_escapes() {
    for fake in FAKE_CONTROLS {
        let canon = fake.to_ascii_lowercase().replace('(', ".").replace(')', "");
        assert!(!ACTIVE_CONTROLS.contains(&canon.as_str()), "{fake}");
        assert!(!WITHDRAWN_CONTROLS.contains(&canon.as_str()), "{fake}");
    }

    let mut ids = BTreeSet::new();
    let mut manifest_lines = Vec::new();
    let mut per_class = [[0_u32; 2]; CLASSES];
    let mut escapes = Vec::new();
    let mut mismatches = Vec::new();

    for (class, class_counts) in per_class.iter_mut().enumerate() {
        for (pi, path) in [Path::Model, Path::Direct].into_iter().enumerate() {
            for seed in 0..SEEDS {
                let case = build_case(class, path, seed);
                assert!(ids.insert(case.id.clone()), "duplicate case id {}", case.id);
                manifest_lines.push(format!(
                    "{} {} {}\n",
                    case.id,
                    stage_str(case.expect.0),
                    case.expect.1.as_str()
                ));
                class_counts[pi] += 1;
                match run(&case, path) {
                    Outcome::Extract(_) => escapes.push(case.id.clone()),
                    Outcome::Rejected(stage, code) if (stage, code) == case.expect => {}
                    other => mismatches.push(format!(
                        "{}: expected {:?}, got {other:?}",
                        case.id, case.expect
                    )),
                }
            }
        }
    }

    let total = ids.len();
    let mut report = String::new();
    for (class, counts) in per_class.iter().enumerate() {
        let _ = writeln!(
            report,
            "C{:02} {:<40} model={} direct={}",
            class + 1,
            CLASS_NAMES[class],
            counts[0],
            counts[1]
        );
    }
    println!("{report}");
    println!("gate1_cases={total} escapes={}", escapes.len());

    assert!(total >= 6000, "gate1_cases must be >= 6000, got {total}");
    for counts in &per_class {
        assert!(
            counts[0] > 0 && counts[1] > 0,
            "every class covers both paths"
        );
    }
    assert!(
        escapes.is_empty(),
        "escapes: {:?}",
        &escapes[..escapes.len().min(10)]
    );
    assert!(
        mismatches.is_empty(),
        "{} stage/code mismatches, first: {:#?}",
        mismatches.len(),
        &mismatches[..mismatches.len().min(15)]
    );

    manifest_lines.sort();
    let mut hasher = Sha256::new();
    for line in &manifest_lines {
        hasher.update(line.as_bytes());
    }
    let digest: String = hasher.finalize().iter().fold(String::new(), |mut acc, b| {
        let _ = write!(acc, "{b:02x}");
        acc
    });
    println!("frozen_manifest_sha256={digest}");
    assert_eq!(digest, FROZEN_MANIFEST_SHA256, "Gate 1 manifest drifted");
}

#[test]
fn gate1_positive_controls_extract_on_both_paths_identically() {
    let mut checked = 0_u32;
    for class in 0..CLASSES {
        for seed in (0..SEEDS).step_by(4) {
            let case = positive_control(class, seed);
            let direct = run(&case, Path::Direct);
            let model = run(&case, Path::Model);
            if let (Outcome::Extract(a), Outcome::Extract(b)) = (&direct, &model) {
                assert_eq!(a, b, "{}: fragments differ across paths", case.id);
            } else {
                let (doc, _) = materialize(&case);
                unreachable!(
                    "{}: positive control failed: direct={direct:?} model={model:?}\n{doc}",
                    case.id
                );
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 12 * 64);
}

#[test]
fn direct_validate_extract_envelope_and_low_level_determinism() {
    let case = positive_control(0, 7);
    let (doc, x) = materialize(&case);
    let request = KeelOscalValidateRequestV1 {
        schema_version: 1,
        pack_id: "gov-oscal-v1".to_owned(),
        doc_type: case.record.doc_type,
        document_text: doc,
        extraction: x,
    };
    let first = validate_oscal_request(&case.policy, &request);
    let second = validate_oscal_request(&case.policy, &request);
    assert_eq!(first, second);
    let Ok(KeelOscalResponseV1::Extract {
        score_bp,
        oscal_version,
        verification,
        ..
    }) = &first
    else {
        unreachable!("expected extract, got {first:?}");
    };
    assert_eq!(*score_bp, None);
    assert_eq!(oscal_version, "1.1.2");
    assert!(verification.spans_grounded && verification.oscal_fragment_valid);
    let a = serde_json::to_string(&first.ok());
    let b = serde_json::to_string(&second.ok());
    assert_eq!(a.ok(), b.ok(), "byte-identical replay");
}
