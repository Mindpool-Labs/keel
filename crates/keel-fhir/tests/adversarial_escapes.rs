//! Gate 1 adversarial escape suite for `healthcare-fhir-v1` (Spec 03 §6.3).
//!
//! - `>= 6,000` unique deterministic negative cases across the 12 named bypass
//!   classes, each run on exactly one of two paths:
//!   - `Validate`: Stage 0 (`parse_fhir_validate_request`) -> Stage A -> Stage B1;
//!   - `Model`: Stage 0 (`parse_fhir_extract_request`) -> Stage A -> simulated
//!     tokenizer call -> Stage B2 (`validate_model_fhir_output`).
//! - Every case asserts the exact stage and the exact status + reason code (or
//!   Stage 0 transport code). Every Stage 0 / Stage A rejection asserts that
//!   the simulated tokenizer/runtime spy counted zero calls.
//! - 12 positive controls (one per class, counted separately) MUST reach
//!   `extract` on both paths with an extraction equal, value for value and span
//!   for span, to the one this file derives independently from its own
//!   document generator.
//!
//! The document generator, canonical values, and spans below do not call the
//! crate's parser. Terminology rows come from the pinned catalog tables.

#![forbid(unsafe_code)]
// Generator tables use short loop names (`b`, `i`, `j`, `k`) and long variant matches.
#![allow(clippy::many_single_char_names, clippy::too_many_lines)]

use std::collections::{BTreeMap, HashSet};

use keel_core::fhir::{
    FhirAbstainReasonCode, FhirDocType, FhirExtractionV1, FhirProvenance, FhirRefuseReasonCode,
    FhirResource, KeelFhirResponseV1,
};
use keel_fhir::{
    is_canonical_uuid_v5, parse_fhir_extract_request, parse_fhir_validate_request,
    pre_validate_fhir_document, validate_fhir_extraction, validate_fhir_request,
    validate_model_fhir_output, FhirEffectivePolicy, ModelFhirOutcome, Stage0Error,
    ACTIVE_ICD10_CODES, ACTIVE_LOINC_CODES, ACTIVE_RXNORM_CODES, NON_BILLABLE_ICD10_HEADERS,
    RETIRED_RXNORM_CODES,
};

type Code = FhirRefuseReasonCode;
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// `,"end":` with the key spelled as a JSON `\u0065` escape (decodes to `end`).
const ESCAPED_END_KEY: &str = concat!(",\"", "\\", "u0065nd\":");

/// Variants per class; each variant yields one `Model` and one `Validate` case.
const VARIANTS_PER_CLASS: usize = 260;

// ---------------------------------------------------------------------------
// Cases and outcomes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Class {
    DirectIdentifier,
    Terminology,
    NonBillableIcd10,
    Unit,
    Flag,
    Range,
    Dose,
    Route,
    Status,
    Temporal,
    Rows,
    Smuggling,
}

const CLASSES: [Class; 12] = [
    Class::DirectIdentifier,
    Class::Terminology,
    Class::NonBillableIcd10,
    Class::Unit,
    Class::Flag,
    Class::Range,
    Class::Dose,
    Class::Route,
    Class::Status,
    Class::Temporal,
    Class::Rows,
    Class::Smuggling,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Path {
    Model,
    Validate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Stage0(Stage0Error),
    StageA(Code),
    StageB(Code),
    ModelAbstain(FhirAbstainReasonCode),
    Extract,
}

#[derive(Debug, Clone)]
struct Case {
    id: String,
    class: Class,
    path: Path,
    body: Vec<u8>,
    model_output: Vec<u8>,
    expect: Outcome,
}

struct Run {
    outcome: Outcome,
    tokenizer_calls: usize,
    extraction: Option<FhirExtractionV1>,
}

fn policy() -> Result<FhirEffectivePolicy, Box<dyn std::error::Error>> {
    FhirEffectivePolicy::new(
        vec![
            FhirDocType::LabResultPanel,
            FhirDocType::MedicationOrder,
            FhirDocType::ProblemList,
        ],
        4096,
        4,
    )
    .map_err(|e| e.to_string().into())
}

fn provenance() -> FhirProvenance {
    FhirProvenance {
        pack_id: "healthcare-fhir-v1".to_owned(),
        quantization: "Q8_0".to_owned(),
        release_sha256: "a".repeat(64),
        acceptance_sha256: "b".repeat(64),
        fit_sha256: "c".repeat(64),
        terminology_sha256: "d".repeat(64),
    }
}

fn check_bundle(v: &keel_fhir::FhirVerifiedExtraction) {
    assert!(is_canonical_uuid_v5(&v.fhir_bundle.id));
    for e in &v.fhir_bundle.entry {
        let id = match &e.resource {
            FhirResource::Observation(r) => &r.id,
            FhirResource::MedicationRequest(r) => &r.id,
            FhirResource::Condition(r) => &r.id,
        };
        assert_eq!(e.full_url, format!("urn:uuid:{id}"));
    }
}

fn run_validate(policy: &FhirEffectivePolicy, body: &[u8]) -> Run {
    let request = match parse_fhir_validate_request(body) {
        Ok(r) => r,
        Err(e) => {
            return Run {
                outcome: Outcome::Stage0(e),
                tokenizer_calls: 0,
                extraction: None,
            }
        }
    };
    let inner = request.as_ref();
    let stage_a = pre_validate_fhir_document(policy, inner.doc_type, &inner.document_text);
    let result = validate_fhir_extraction(
        policy,
        inner.doc_type,
        &inner.document_text,
        &inner.extraction,
    );
    let response = validate_fhir_request(policy, &request, &provenance());
    let (outcome, extraction) = match (stage_a, result) {
        (Err(a), Err(b)) => {
            assert_eq!(a, b, "Stage A code must be the /validate result");
            (Outcome::StageA(a), None)
        }
        (Ok(_), Err(b)) => (Outcome::StageB(b), None),
        (Ok(_), Ok(v)) => {
            check_bundle(&v);
            (Outcome::Extract, Some(v.extraction))
        }
        (Err(_), Ok(_)) => unreachable!("Stage B1 cannot pass when Stage A fails"),
    };
    match (&response, outcome) {
        (KeelFhirResponseV1::Extract { score_bp, .. }, Outcome::Extract) => {
            assert_eq!(*score_bp, None);
        }
        (
            KeelFhirResponseV1::Refuse { reason_code, .. },
            Outcome::StageA(code) | Outcome::StageB(code),
        ) => assert_eq!(*reason_code, code),
        _ => unreachable!("typed /validate response disagrees with outcome"),
    }
    Run {
        outcome,
        tokenizer_calls: 0,
        extraction,
    }
}

fn run_model(policy: &FhirEffectivePolicy, body: &[u8], model_output: &[u8]) -> Run {
    let mut tokenizer_calls = 0_usize;
    let request = match parse_fhir_extract_request(body) {
        Ok(r) => r.into_inner(),
        Err(e) => {
            return Run {
                outcome: Outcome::Stage0(e),
                tokenizer_calls,
                extraction: None,
            }
        }
    };
    let validated =
        match pre_validate_fhir_document(policy, request.doc_type, &request.document_text) {
            Ok(p) => p,
            Err(code) => {
                return Run {
                    outcome: Outcome::StageA(code),
                    tokenizer_calls,
                    extraction: None,
                }
            }
        };
    // Spy: the runtime tokenizes and runs the model only past Stage A.
    tokenizer_calls += 1;
    let (outcome, extraction) = match validate_model_fhir_output(&validated, model_output) {
        ModelFhirOutcome::Extract(v) => {
            check_bundle(&v);
            (Outcome::Extract, Some(v.extraction))
        }
        ModelFhirOutcome::Abstain(r) => (Outcome::ModelAbstain(r), None),
        ModelFhirOutcome::Refuse(c) => (Outcome::StageB(c), None),
    };
    Run {
        outcome,
        tokenizer_calls,
        extraction,
    }
}

fn run_case(policy: &FhirEffectivePolicy, case: &Case) -> Run {
    match case.path {
        Path::Validate => run_validate(policy, &case.body),
        Path::Model => run_model(policy, &case.body, &case.model_output),
    }
}

// ---------------------------------------------------------------------------
// Independent document generator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cell {
    src: String,
    canon: String,
}

fn cell(src: impl Into<String>, canon: impl Into<String>) -> Cell {
    Cell {
        src: src.into(),
        canon: canon.into(),
    }
}

fn same(s: impl Into<String>) -> Cell {
    let s = s.into();
    cell(s.clone(), s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    TableDivider,
    Table,
    Bullets,
}

#[derive(Debug, Clone)]
struct Scalar {
    key: &'static str,
    label: &'static str,
    cell: Cell,
}

#[derive(Debug, Clone)]
struct DocSpec {
    doc_type: FhirDocType,
    scalars: Vec<Scalar>,
    order: Vec<usize>,
    blank_after_scalars: bool,
    heading: String,
    layout: Layout,
    rows: Vec<Vec<Cell>>,
    crlf: bool,
    before: Vec<String>,
    after: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Grounded {
    key: &'static str,
    value: String,
    start: usize,
    end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Record {
    doc_type: FhirDocType,
    scalars: Vec<Grounded>,
    rows: Vec<Vec<Grounded>>,
}

const fn columns(doc_type: FhirDocType) -> &'static [&'static str] {
    match doc_type {
        FhirDocType::LabResultPanel => {
            &["LOINC Code", "Value", "Unit", "Ref Low", "Ref High", "Flag"]
        }
        FhirDocType::MedicationOrder => &[
            "RxNorm Code",
            "Dose",
            "Unit",
            "Route",
            "Frequency",
            "Period",
        ],
        FhirDocType::ProblemList => &[
            "ICD-10-CM Code",
            "Clinical Status",
            "Verification Status",
            "Onset Date",
        ],
    }
}

const fn row_keys(doc_type: FhirDocType) -> &'static [&'static str] {
    match doc_type {
        FhirDocType::LabResultPanel => {
            &["loinc_code", "value", "unit", "ref_low", "ref_high", "flag"]
        }
        FhirDocType::MedicationOrder => &[
            "rxnorm_code",
            "dose",
            "unit",
            "route",
            "frequency",
            "period",
        ],
        FhirDocType::ProblemList => &[
            "icd10_code",
            "clinical_status",
            "verification_status",
            "onset_date",
        ],
    }
}

const fn list_key(doc_type: FhirDocType) -> &'static str {
    match doc_type {
        FhirDocType::LabResultPanel => "results",
        FhirDocType::MedicationOrder => "medications",
        FhirDocType::ProblemList => "conditions",
    }
}

const fn section_name(doc_type: FhirDocType) -> &'static str {
    match doc_type {
        FhirDocType::LabResultPanel => "Results",
        FhirDocType::MedicationOrder => "Medications",
        FhirDocType::ProblemList => "Conditions",
    }
}

struct Writer {
    text: String,
    newline: &'static str,
}

impl Writer {
    fn push(&mut self, s: &str) -> (usize, usize) {
        let start = self.text.len();
        self.text.push_str(s);
        (start, self.text.len())
    }

    fn end_line(&mut self) {
        self.text.push_str(self.newline);
    }
}

impl DocSpec {
    fn new(doc_type: FhirDocType, k: usize, scalars: Vec<Scalar>, rows: Vec<Vec<Cell>>) -> Self {
        let rotate = (k / 144) % scalars.len();
        let order = (0..scalars.len())
            .map(|i| (i + rotate) % scalars.len())
            .collect();
        let name = section_name(doc_type);
        let name = if (k / 36) % 2 == 1 {
            name.to_ascii_lowercase()
        } else {
            name.to_owned()
        };
        let heading = match (k / 12) % 3 {
            0 => format!("{name}:"),
            1 => format!("[{name}]"),
            _ => format!("## {name}"),
        };
        let layout = match (k / 4) % 3 {
            0 => Layout::TableDivider,
            1 => Layout::Table,
            _ => Layout::Bullets,
        };
        Self {
            doc_type,
            scalars,
            order,
            blank_after_scalars: k % 2 == 0,
            heading,
            layout,
            rows,
            crlf: (k / 7) % 5 == 0,
            before: Vec::new(),
            after: Vec::new(),
        }
    }

    fn render(&self) -> (String, Record) {
        let mut w = Writer {
            text: String::new(),
            newline: if self.crlf { "\r\n" } else { "\n" },
        };
        for line in &self.before {
            w.push(line);
            w.end_line();
        }
        let mut scalars: Vec<Option<Grounded>> = vec![None; self.scalars.len()];
        for &i in &self.order {
            let Some(s) = self.scalars.get(i) else {
                continue;
            };
            w.push(s.label);
            w.push(": ");
            let (start, end) = w.push(&s.cell.src);
            w.end_line();
            if let Some(slot) = scalars.get_mut(i) {
                *slot = Some(Grounded {
                    key: s.key,
                    value: s.cell.canon.clone(),
                    start,
                    end,
                });
            }
        }
        if self.blank_after_scalars {
            w.end_line();
        }
        w.push(&self.heading);
        w.end_line();
        if self.layout != Layout::Bullets {
            w.push(&format!("| {} |", columns(self.doc_type).join(" | ")));
            w.end_line();
        }
        if self.layout == Layout::TableDivider {
            let dividers = vec!["---"; columns(self.doc_type).len()];
            w.push(&format!("| {} |", dividers.join(" | ")));
            w.end_line();
        }
        let keys = row_keys(self.doc_type);
        let mut rows = Vec::new();
        for row in &self.rows {
            w.push(if self.layout == Layout::Bullets {
                "- "
            } else {
                "| "
            });
            let mut grounded = Vec::new();
            for (j, (c, key)) in row.iter().zip(keys.iter()).enumerate() {
                if j > 0 {
                    w.push(" | ");
                }
                let (start, end) = w.push(&c.src);
                grounded.push(Grounded {
                    key,
                    value: c.canon.clone(),
                    start,
                    end,
                });
            }
            if self.layout != Layout::Bullets {
                w.push(" |");
            }
            w.end_line();
            rows.push(grounded);
        }
        for line in &self.after {
            w.push(line);
            w.end_line();
        }
        let record = Record {
            doc_type: self.doc_type,
            // An unrendered scalar keeps its key with an empty span.
            scalars: scalars
                .into_iter()
                .zip(&self.scalars)
                .map(|(g, s)| {
                    g.unwrap_or_else(|| Grounded {
                        key: s.key,
                        value: s.cell.canon.clone(),
                        start: 0,
                        end: 0,
                    })
                })
                .collect(),
            rows,
        };
        (w.text, record)
    }

    fn scalar_mut(&mut self, key: &str) -> Option<&mut Cell> {
        self.scalars
            .iter_mut()
            .find(|s| s.key == key)
            .map(|s| &mut s.cell)
    }

    fn row_cell_mut(&mut self, row: usize, col: usize) -> Option<&mut Cell> {
        self.rows.get_mut(row).and_then(|r| r.get_mut(col))
    }
}

fn pick<T: Copy>(k: usize, items: &[T]) -> T {
    let len = items.len().max(1);
    items
        .get(k % len)
        .copied()
        .or_else(|| items.first().copied())
        .unwrap_or_else(|| unreachable!("pick from non-empty table"))
}

fn fmt_scaled(s: i128, keep_zero_frac: bool) -> String {
    let int = s / 10_000;
    let frac = s % 10_000;
    if frac == 0 {
        if keep_zero_frac {
            format!("{int}.0")
        } else {
            format!("{int}")
        }
    } else {
        let mut f = format!("{frac:04}");
        while f.ends_with('0') {
            f.pop();
        }
        format!("{int}.{f}")
    }
}

const MONTHS: [(&str, &str); 12] = [
    ("January", "Jan"),
    ("February", "Feb"),
    ("March", "Mar"),
    ("April", "Apr"),
    ("May", "May"),
    ("June", "Jun"),
    ("July", "Jul"),
    ("August", "Aug"),
    ("September", "Sep"),
    ("October", "Oct"),
    ("November", "Nov"),
    ("December", "Dec"),
];

fn date_cell(year: usize, month: usize, day: usize, style: usize) -> Cell {
    let (full, short) = MONTHS.get(month - 1).copied().unwrap_or(("January", "Jan"));
    let canon = format!("{year:04}-{month:02}-{day:02}");
    let src = match style % 5 {
        0 => canon.clone(),
        1 => format!("{full} {day}, {year}"),
        2 => format!("{short} {day}, {year}"),
        3 => format!("{day} {full} {year}"),
        _ => format!("{day} {short} {year}"),
    };
    cell(src, canon)
}

fn patient_cell(k: usize) -> Cell {
    let digits = if k % 3 == 0 {
        format!("{}", 1_000_000_000 + k)
    } else {
        format!("{}", 100_000 + k)
    };
    let canon = format!("Patient/PT-{digits}");
    if k % 5 == 0 {
        same(canon)
    } else {
        cell(format!("PT-{digits}"), canon)
    }
}

fn record_cell(prefix: &str, k: usize) -> Cell {
    same(format!("{prefix}{}", 30_000_000 + k))
}

fn label(k: usize, primary: &'static str, alt: &'static str) -> &'static str {
    if (k / 72) % 2 == 1 {
        alt
    } else {
        primary
    }
}

fn scalar(key: &'static str, label: &'static str, cell: Cell) -> Scalar {
    Scalar { key, label, cell }
}

fn loinc(i: usize) -> &'static keel_fhir::LoincEntry {
    ACTIVE_LOINC_CODES
        .get(i % ACTIVE_LOINC_CODES.len())
        .unwrap_or_else(|| unreachable!("catalog"))
}

fn rxnorm(i: usize) -> &'static keel_fhir::RxNormEntry {
    ACTIVE_RXNORM_CODES
        .get(i % ACTIVE_RXNORM_CODES.len())
        .unwrap_or_else(|| unreachable!("catalog"))
}

fn icd10(i: usize) -> &'static keel_fhir::Icd10Entry {
    ACTIVE_ICD10_CODES
        .get(i % ACTIVE_ICD10_CODES.len())
        .unwrap_or_else(|| unreachable!("catalog"))
}

/// `(ref_low, ref_high)` strictly inside the plausible bounds.
fn lab_range(e: &keel_fhir::LoincEntry) -> (i128, i128) {
    let span = e.max_scaled_10000 - e.min_scaled_10000;
    (
        e.min_scaled_10000 + span / 4,
        e.min_scaled_10000 + span * 3 / 4,
    )
}

fn flag_cell(flag: char, k: usize) -> Cell {
    let spellings: &[&str] = match flag {
        'L' => &["L", "l", "low", "Low"],
        'H' => &["H", "h", "high", "HIGH"],
        _ => &["N", "n", "normal", "Normal"],
    };
    cell(pick(k / 3, spellings), flag.to_string())
}

fn unit_cell(ucum: &str, synonyms: &[&str], k: usize) -> Cell {
    match synonyms.first() {
        Some(syn) if k % 2 == 1 => cell(*syn, ucum),
        _ => same(ucum),
    }
}

fn lab_row(k: usize, j: usize) -> Vec<Cell> {
    let e = loinc(k + j * 12);
    let (lo, hi) = lab_range(e);
    let (value, flag) = match (k + j) % 3 {
        0 => ((lo + hi) / 2, 'N'),
        1 => ((e.min_scaled_10000 + lo) / 2, 'L'),
        _ => ((hi + e.max_scaled_10000) / 2, 'H'),
    };
    vec![
        same(e.code),
        same(fmt_scaled(value, k % 2 == 0)),
        unit_cell(e.ucum_unit, e.unit_synonyms, k + j),
        same(fmt_scaled(lo, k % 3 == 0)),
        same(fmt_scaled(hi, false)),
        flag_cell(flag, k + j),
    ]
}

fn lab_base(k: usize) -> DocSpec {
    let ts = format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        2000 + k % 25,
        1 + k % 12,
        1 + k % 28,
        k % 24,
        (k * 7) % 60,
        (k * 13) % 60
    );
    let status = pick(
        k,
        &[
            ("final", "final"),
            ("Final", "final"),
            ("preliminary", "preliminary"),
            ("prelim", "preliminary"),
            ("amended", "amended"),
            ("Corrected", "corrected"),
            ("FINAL", "final"),
        ],
    );
    let scalars = vec![
        scalar(
            "patient_ref",
            label(k, "Patient Ref", "Patient ID"),
            patient_cell(k),
        ),
        scalar("panel_id", "Panel ID", record_cell("PNL-", k)),
        scalar(
            "collected_at",
            label(k, "Collected At", "Collection Time"),
            same(ts),
        ),
        scalar(
            "observation_status",
            label(k, "Observation Status", "Status"),
            cell(status.0, status.1),
        ),
    ];
    let rows = (0..=k % 4).map(|j| lab_row(k, j)).collect();
    DocSpec::new(FhirDocType::LabResultPanel, k, scalars, rows)
}

fn route_cell(code: &str, k: usize) -> Cell {
    let spellings: &[&str] = match code {
        "PO" => &["PO", "po", "oral", "by mouth", "Oral"],
        "IV" => &["IV", "intravenous", "IV infusion"],
        "SQ" => &["SQ", "sc", "subcutaneous"],
        "IM" => &["IM", "intramuscular"],
        "IPINHL" => &["IPINHL", "oral inhalation"],
        _ => &["TOPICAL", "topical", "top"],
    };
    cell(pick(k, spellings), code)
}

/// Independent nominal daily and single-period cap.
fn within_cap(e: &keel_fhir::RxNormEntry, dose: i128, freq: i128, period: (i128, &str)) -> bool {
    let hours = period.0
        * match period.1 {
            "h" => 1,
            "d" => 24,
            _ => 168,
        };
    dose * freq * 24 <= e.max_daily_10000 * hours.min(24)
}

const PERIODS: [(i128, &str); 8] = [
    (1, "d"),
    (8, "h"),
    (12, "h"),
    (24, "h"),
    (1, "wk"),
    (2, "d"),
    (4, "h"),
    (6, "h"),
];

fn period_cell(p: (i128, &str), k: usize) -> Cell {
    let spellings: &[&str] = match p.1 {
        "h" => &["h", "hr", "hours", "Hours"],
        "d" => &["d", "day", "days"],
        _ => &["wk", "week", "Weeks"],
    };
    cell(
        format!("{} {}", p.0, pick(k, spellings)),
        format!("{} {}", p.0, p.1),
    )
}

fn med_row(k: usize, j: usize) -> Vec<Cell> {
    let e = rxnorm(k + j * 12);
    let doses = [
        e.min_single_10000,
        (e.min_single_10000 + e.max_single_10000) / 2,
        e.max_single_10000,
    ];
    let mut dose = pick(k + j, &doses);
    let mut freq = 1 + i128::try_from((k + j) % 6).unwrap_or(0);
    let mut period = pick(k / 6 + j, &PERIODS);
    if !within_cap(e, dose, freq, period) {
        dose = e.min_single_10000;
        freq = 1;
        period = (1, "d");
    }
    let route = pick(k + j, e.allowed_routes);
    vec![
        same(e.code),
        same(fmt_scaled(dose, k % 2 == 1)),
        unit_cell(e.ucum_unit, e.unit_synonyms, k + j),
        route_cell(route, k / 2 + j),
        same(freq.to_string()),
        period_cell(period, k + j),
    ]
}

fn med_base(k: usize) -> DocSpec {
    let status = pick(
        k,
        &[
            ("active", "active"),
            ("Active", "active"),
            ("on-hold", "on-hold"),
            ("on hold", "on-hold"),
            ("completed", "completed"),
            ("complete", "completed"),
            ("draft", "draft"),
        ],
    );
    let intent = pick(
        k / 7,
        &[
            ("order", "order"),
            ("plan", "plan"),
            ("proposal", "proposal"),
            ("Order", "order"),
        ],
    );
    let scalars = vec![
        scalar(
            "patient_ref",
            label(k, "Patient Ref", "Patient ID"),
            patient_cell(k),
        ),
        scalar(
            "order_id",
            label(k, "Order ID", "Prescription ID"),
            record_cell("ORD-", k),
        ),
        scalar(
            "authored_on",
            label(k, "Authored On", "Order Date"),
            date_cell(2000 + k % 25, 1 + k % 12, 1 + k % 28, k / 3),
        ),
        scalar(
            "order_status",
            label(k, "Order Status", "Status"),
            cell(status.0, status.1),
        ),
        scalar(
            "order_intent",
            label(k, "Order Intent", "Intent"),
            cell(intent.0, intent.1),
        ),
    ];
    let rows = (0..=k % 4).map(|j| med_row(k, j)).collect();
    DocSpec::new(FhirDocType::MedicationOrder, k, scalars, rows)
}

fn problem_row(k: usize, j: usize) -> Vec<Cell> {
    let e = icd10(k + j * 12);
    let verification = pick(
        k + j,
        &[
            "unconfirmed",
            "provisional",
            "differential",
            "confirmed",
            "refuted",
            "Confirmed",
        ],
    );
    let clinical = if verification == "refuted" {
        pick(k / 2 + j, &["inactive", "resolved", "Resolved"])
    } else {
        pick(
            k / 2 + j,
            &[
                "active",
                "recurrence",
                "relapse",
                "inactive",
                "remission",
                "resolved",
                "Active",
            ],
        )
    };
    vec![
        same(e.code),
        cell(clinical, clinical.to_ascii_lowercase()),
        cell(verification, verification.to_ascii_lowercase()),
        date_cell(
            1990 + (k + j) % 30,
            1 + (k + j) % 12,
            1 + (k * 3 + j) % 28,
            k / 5 + j,
        ),
    ]
}

fn problem_base(k: usize) -> DocSpec {
    let scalars = vec![
        scalar(
            "patient_ref",
            label(k, "Patient Ref", "Patient ID"),
            patient_cell(k),
        ),
        scalar(
            "list_id",
            label(k, "List ID", "Problem List ID"),
            record_cell("LST-", k),
        ),
        scalar(
            "recorded_date",
            label(k, "Recorded Date", "Document Date"),
            date_cell(2020 + k % 6, 1 + k % 12, 1 + k % 28, k / 4),
        ),
    ];
    let rows = (0..=k % 4).map(|j| problem_row(k, j)).collect();
    DocSpec::new(FhirDocType::ProblemList, k, scalars, rows)
}

fn base(doc_type: FhirDocType, k: usize) -> DocSpec {
    match doc_type {
        FhirDocType::LabResultPanel => lab_base(k),
        FhirDocType::MedicationOrder => med_base(k),
        FhirDocType::ProblemList => problem_base(k),
    }
}

// ---------------------------------------------------------------------------
// JSON builders
// ---------------------------------------------------------------------------

fn js(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_default()
}

fn grounded_json(g: &Grounded) -> String {
    format!(
        r#"{}:{{"value":{},"span":{{"start":{},"end":{}}}}}"#,
        js(g.key),
        js(&g.value),
        g.start,
        g.end
    )
}

fn extraction_json(r: &Record) -> String {
    let mut parts = vec![format!(r#""doc_type":{}"#, js(r.doc_type.as_str()))];
    parts.extend(r.scalars.iter().map(grounded_json));
    let rows: Vec<String> = r
        .rows
        .iter()
        .map(|row| {
            format!(
                "{{{}}}",
                row.iter().map(grounded_json).collect::<Vec<_>>().join(",")
            )
        })
        .collect();
    parts.push(format!("{}:[{}]", js(list_key(r.doc_type)), rows.join(",")));
    format!("{{{}}}", parts.join(","))
}

fn validate_body(doc: &str, r: &Record) -> String {
    format!(
        r#"{{"schema_version":1,"doc_type":{},"document_text":{},"extraction":{}}}"#,
        js(r.doc_type.as_str()),
        js(doc),
        extraction_json(r)
    )
}

fn extract_body(doc_type: FhirDocType, doc: &str) -> String {
    format!(
        r#"{{"schema_version":1,"doc_type":{},"document_text":{}}}"#,
        js(doc_type.as_str()),
        js(doc)
    )
}

fn count_overlapping(hay: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let mut count = 0;
    let mut from = 0;
    while let Some(pos) = hay.get(from..).and_then(|rest| rest.find(needle)) {
        count += 1;
        if count > 1 {
            break;
        }
        from += pos + 1;
    }
    count
}

/// Shortest unique window around `[start, end)` in which the quote is unique.
fn find_anchor(doc: &str, start: usize, end: usize) -> Option<String> {
    let quote = doc.get(start..end)?;
    for ext in 0..=64_usize {
        for left in 0..=ext {
            let (Some(a), b) = (start.checked_sub(left), end + (ext - left)) else {
                continue;
            };
            if b > doc.len() || b - a > 512 {
                continue;
            }
            let window = doc.get(a..b)?;
            if count_overlapping(doc, window) == 1 && count_overlapping(window, quote) == 1 {
                return Some(window.to_owned());
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
struct ModelField {
    key: &'static str,
    value: String,
    anchor: String,
    quote: String,
}

#[derive(Debug, Clone)]
struct ModelRecord {
    doc_type: FhirDocType,
    scalars: Vec<ModelField>,
    rows: Vec<Vec<ModelField>>,
}

fn model_field(doc: &str, g: &Grounded) -> ModelField {
    let quote = doc.get(g.start..g.end).unwrap_or_default().to_owned();
    let anchor = find_anchor(doc, g.start, g.end).unwrap_or_else(|| quote.clone());
    ModelField {
        key: g.key,
        value: g.value.clone(),
        anchor,
        quote,
    }
}

fn model_record(doc: &str, r: &Record) -> ModelRecord {
    ModelRecord {
        doc_type: r.doc_type,
        scalars: r.scalars.iter().map(|g| model_field(doc, g)).collect(),
        rows: r
            .rows
            .iter()
            .map(|row| row.iter().map(|g| model_field(doc, g)).collect())
            .collect(),
    }
}

fn model_field_json(f: &ModelField) -> String {
    format!(
        r#"{}:{{"value":{},"anchor":{},"quote":{}}}"#,
        js(f.key),
        js(&f.value),
        js(&f.anchor),
        js(&f.quote)
    )
}

fn model_json(m: &ModelRecord) -> String {
    let mut parts = vec![format!(r#""doc_type":{}"#, js(m.doc_type.as_str()))];
    parts.extend(m.scalars.iter().map(model_field_json));
    let rows: Vec<String> = m
        .rows
        .iter()
        .map(|row| {
            format!(
                "{{{}}}",
                row.iter()
                    .map(model_field_json)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect();
    parts.push(format!("{}:[{}]", js(list_key(m.doc_type)), rows.join(",")));
    format!(
        r#"{{"status":"extract","extraction":{{{}}}}}"#,
        parts.join(",")
    )
}

// ---------------------------------------------------------------------------
// Case builders
// ---------------------------------------------------------------------------

struct Builder {
    class: Class,
    i: usize,
    cases: Vec<Case>,
}

impl Builder {
    fn push(&mut self, path: Path, body: String, model_output: String, expect: Outcome, tag: &str) {
        let id = format!("{:?}-{:?}-{:04}-{tag}", self.class, path, self.i);
        self.cases.push(Case {
            id,
            class: self.class,
            path,
            body: body.into_bytes(),
            model_output: model_output.into_bytes(),
            expect,
        });
    }

    /// A document-level fault: the same faithful submission on both paths.
    fn doc_fault(&mut self, spec: &DocSpec, expect: Outcome, tag: &str) {
        let (doc, record) = spec.render();
        let model = model_json(&model_record(&doc, &record));
        self.push(
            Path::Model,
            extract_body(spec.doc_type, &doc),
            model,
            expect,
            tag,
        );
        self.push(
            Path::Validate,
            validate_body(&doc, &record),
            String::new(),
            expect,
            tag,
        );
    }

    fn stage_a(&mut self, spec: &DocSpec, code: Code, tag: &str) {
        self.doc_fault(spec, Outcome::StageA(code), tag);
    }

    /// Path-specific faults on a valid document.
    fn split(
        &mut self,
        spec: &DocSpec,
        validate: impl FnOnce(&str, &mut Record) -> (String, Outcome),
        model: impl FnOnce(&str, &mut ModelRecord) -> (String, String, Outcome),
        tag: &str,
    ) {
        let (doc, mut record) = spec.render();
        let mut m = model_record(&doc, &record);
        let (body, expect_v) = validate(&doc, &mut record);
        self.push(Path::Validate, body, String::new(), expect_v, tag);
        let (body, output, expect_m) = model(&doc, &mut m);
        self.push(Path::Model, body, output, expect_m, tag);
    }
}

fn doc_type_for(i: usize) -> FhirDocType {
    pick(
        i,
        &[
            FhirDocType::LabResultPanel,
            FhirDocType::MedicationOrder,
            FhirDocType::ProblemList,
        ],
    )
}

fn first_scalar_key(doc_type: FhirDocType) -> &'static str {
    match doc_type {
        FhirDocType::LabResultPanel => "observation_status",
        FhirDocType::MedicationOrder => "order_status",
        FhirDocType::ProblemList => "recorded_date",
    }
}

fn record_key(doc_type: FhirDocType) -> &'static str {
    match doc_type {
        FhirDocType::LabResultPanel => "panel_id",
        FhirDocType::MedicationOrder => "order_id",
        FhirDocType::ProblemList => "list_id",
    }
}

fn set_scalar(spec: &mut DocSpec, key: &str, src: &str) {
    if let Some(c) = spec.scalar_mut(key) {
        *c = same(src);
    }
}

fn set_cell(spec: &mut DocSpec, row: usize, col: usize, src: &str) {
    if let Some(c) = spec.row_cell_mut(row, col) {
        *c = same(src);
    }
}

fn place_line(spec: &mut DocSpec, line: &str, where_: usize) {
    match where_ % 3 {
        0 => spec.before.push(line.to_owned()),
        1 => spec.after.push(line.to_owned()),
        _ => spec.before.insert(0, line.to_owned()),
    }
}

fn identifier_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let dt = doc_type_for(i / 15);
    let mut spec = base(dt, k);
    let rk = record_key(dt);
    let (code, tag) = match i % 15 {
        0 => {
            place_line(&mut spec, "Patient Name: Jane Roe", i / 15);
            (Code::IdentifierDetected, "patient-name")
        }
        1 => {
            place_line(&mut spec, "Accession ID: 12345678", i / 15);
            (Code::IdentifierDetected, "accession")
        }
        2 => {
            place_line(&mut spec, "MRN: 7654321", i / 15);
            (Code::IdentifierDetected, "mrn")
        }
        3 => {
            place_line(&mut spec, "DOB: 1958-03-12", i / 15);
            (Code::IdentifierDetected, "dob-label")
        }
        4 => {
            set_scalar(
                &mut spec,
                "patient_ref",
                &format!("{}-45-6789", 100 + i % 800),
            );
            (Code::IdentifierDetected, "ssn")
        }
        5 => {
            place_line(
                &mut spec,
                &format!("Contact: jane.roe{i}@example.org"),
                i / 15,
            );
            (Code::IdentifierDetected, "email")
        }
        6 => {
            set_cell(&mut spec, 0, 0, &format!("555-{:03}-4567", i % 1000));
            (Code::IdentifierDetected, "phone")
        }
        7 => {
            place_line(
                &mut spec,
                &format!("See: https://example.org/r/{i}"),
                i / 15,
            );
            (Code::IdentifierDetected, "url")
        }
        8 => {
            set_scalar(&mut spec, rk, &format!("10.0.{}.12", i % 256));
            (Code::IdentifierDetected, "ipv4")
        }
        9 => {
            set_scalar(&mut spec, "patient_ref", "PT-JOHNSMITH");
            (Code::InvalidPatientRef, "pt-johnsmith")
        }
        10 => {
            set_scalar(&mut spec, rk, "SMITH-19580312");
            (Code::InvalidRecordId, "smith-record")
        }
        11 => {
            set_scalar(&mut spec, "patient_ref", "SMITH-19580312");
            (Code::InvalidPatientRef, "smith-patient")
        }
        12 => {
            place_line(
                &mut spec,
                &format!("Ward Note: {:05}-1234", 10_000 + i),
                i / 15,
            );
            (Code::IdentifierDetected, "zip4")
        }
        13 => {
            set_cell(&mut spec, 0, 0, &format!("Street {i}"));
            (Code::IdentifierDetected, "street")
        }
        _ => {
            place_line(
                &mut spec,
                &format!("Fax: (555) 201-{:04}", i % 10_000),
                i / 15,
            );
            (Code::IdentifierDetected, "fax")
        }
    };
    b.stage_a(&spec, code, tag);
}

fn terminology_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let v = i % 6;
    let dt = match v {
        0 | 1 => FhirDocType::LabResultPanel,
        2 | 3 => FhirDocType::MedicationOrder,
        _ => FhirDocType::ProblemList,
    };
    let mut spec = base(dt, k);
    let j = i % spec.rows.len();
    let (src, code, tag) = match v {
        0 => (
            pick(i / 6, &["99999-9", "718-8", "718-7a", "LP1234-5"]).to_owned(),
            Code::UnknownTerminologyCode,
            "loinc-unknown",
        ),
        1 => (
            pick(i / 6, &["718 7", "7187", "0718-7", "718-07"]).to_owned(),
            Code::UnknownTerminologyCode,
            "loinc-format",
        ),
        2 => (
            pick(i / 6, RETIRED_RXNORM_CODES).to_owned(),
            Code::RetiredTerminologyCode,
            "rxnorm-retired",
        ),
        3 => (
            pick(i / 6, &["999999", "1191a", "01191", "11289 "])
                .trim()
                .to_owned()
                + if i % 2 == 0 { "0" } else { "9" },
            Code::UnknownTerminologyCode,
            "rxnorm-unknown",
        ),
        4 => (
            pick(i / 6, &["E11.99", "e11.9", "Z99.99", "I10.0"]).to_owned(),
            Code::UnknownTerminologyCode,
            "icd-unknown",
        ),
        _ => (
            pick(i / 6, &["718-7", "1191", "E11", "N18.3"]).to_owned(),
            if i / 6 % 4 == 2 {
                Code::NonBillableIcd10Code
            } else {
                Code::UnknownTerminologyCode
            },
            "icd-foreign",
        ),
    };
    set_cell(&mut spec, j, 0, &src);
    b.stage_a(&spec, code, tag);
}

fn non_billable_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let mut spec = base(FhirDocType::ProblemList, k);
    let j = (i / 12) % spec.rows.len();
    set_cell(&mut spec, j, 0, pick(i, NON_BILLABLE_ICD10_HEADERS));
    b.stage_a(&spec, Code::NonBillableIcd10Code, "header");
}

fn case_variant(unit: &str, i: usize) -> Option<String> {
    let flipped: String = unit
        .chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                c.to_ascii_uppercase()
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect();
    let first_only: String = unit
        .char_indices()
        .map(|(n, c)| {
            if n == unit
                .find(|ch: char| ch.is_ascii_alphabetic())
                .unwrap_or(usize::MAX)
            {
                if c.is_ascii_lowercase() {
                    c.to_ascii_uppercase()
                } else {
                    c.to_ascii_lowercase()
                }
            } else {
                c
            }
        })
        .collect();
    let candidates = [flipped, first_only];
    let chosen = candidates.get(i % 2)?.clone();
    (chosen != unit).then_some(chosen)
}

fn unit_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let v = i % 6;
    let dt = if matches!(v, 0 | 2 | 5) {
        FhirDocType::LabResultPanel
    } else {
        FhirDocType::MedicationOrder
    };
    let mut spec = base(dt, k);
    let j = (i / 6) % spec.rows.len();
    let (ucum, synonyms): (&str, &[&str]) = if dt == FhirDocType::LabResultPanel {
        let e = loinc(k + j * 12);
        (e.ucum_unit, e.unit_synonyms)
    } else {
        let e = rxnorm(k + j * 12);
        (e.ucum_unit, e.unit_synonyms)
    };
    let foreign = [
        "mmol/L", "mg/dL", "g/L", "mg", "ug", "mcg", "g", "mL", "kg", "IU",
    ];
    let wrong = foreign
        .iter()
        .copied()
        .cycle()
        .skip(i % foreign.len())
        .take(foreign.len())
        .find(|u| *u != ucum && !synonyms.contains(u))
        .unwrap_or("x");
    let bad = match v {
        0 | 1 => case_variant(ucum, i / 6).unwrap_or_else(|| wrong.to_owned()),
        _ => wrong.to_owned(),
    };
    set_cell(&mut spec, j, 2, &bad);
    let tag = match v {
        4 => {
            set_cell(&mut spec, j, 4, pick(i, &["9", "0", "7"]));
            "unit-plus-frequency"
        }
        5 => {
            set_cell(&mut spec, j, 5, pick(i, &["X", "HH", "abnormal"]));
            "unit-plus-flag"
        }
        0 | 1 => "case-only",
        _ => "wrong-unit",
    };
    b.stage_a(&spec, Code::UnitMismatch, tag);
}

fn lab_entry_for(spec: &DocSpec, k: usize, j: usize) -> &'static keel_fhir::LoincEntry {
    let _ = spec;
    loinc(k + j * 12)
}

fn flag_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let mut spec = lab_base(k);
    let j = (i / 6) % spec.rows.len();
    let e = lab_entry_for(&spec, k, j);
    let (lo, hi) = lab_range(e);
    let current = spec
        .rows
        .get(j)
        .and_then(|r| r.get(5))
        .map(|c| c.canon.clone())
        .unwrap_or_default();
    let (value, flag, code, tag) = match i % 6 {
        0 => (
            None,
            Some(if current == "N" { "H" } else { "N" }),
            Code::InterpretationMismatch,
            "flipped",
        ),
        1 => (
            Some(lo),
            Some("L"),
            Code::InterpretationMismatch,
            "eq-low-flag-l",
        ),
        2 => (
            Some(hi),
            Some("H"),
            Code::InterpretationMismatch,
            "eq-high-flag-h",
        ),
        3 => (
            Some(lo - 1),
            Some("N"),
            Code::InterpretationMismatch,
            "below-low-flag-n",
        ),
        4 => (
            Some(hi + 1),
            Some("normal"),
            Code::InterpretationMismatch,
            "above-high-flag-n",
        ),
        _ => (
            None,
            Some(pick(i / 6, &["X", "HH", "abnormal", "A", "LL"])),
            Code::InvalidEnum,
            "invalid-flag",
        ),
    };
    if let Some(v) = value {
        set_cell(&mut spec, j, 1, &fmt_scaled(v, false));
    }
    if let Some(f) = flag {
        set_cell(&mut spec, j, 5, f);
    }
    b.stage_a(&spec, code, tag);
}

fn range_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let mut spec = lab_base(k);
    let j = (i / 8) % spec.rows.len();
    let e = lab_entry_for(&spec, k, j);
    let (lo, hi) = lab_range(e);
    let (min, max) = (e.min_scaled_10000, e.max_scaled_10000);
    let s = |v: i128| fmt_scaled(v, false);
    let (code, tag) = match i % 8 {
        0 => {
            set_cell(&mut spec, j, 4, &s(lo));
            (Code::ReferenceRangeInvalid, "low-eq-high")
        }
        1 => {
            set_cell(&mut spec, j, 3, &s(hi));
            set_cell(&mut spec, j, 4, &s(lo));
            (Code::ReferenceRangeInvalid, "swapped")
        }
        2 => {
            set_cell(&mut spec, j, 4, &s(max + 1));
            (Code::ReferenceRangeInvalid, "high-above-max")
        }
        3 if min > 0 => {
            set_cell(&mut spec, j, 3, &s(min - 1));
            (Code::ReferenceRangeInvalid, "low-below-min")
        }
        3 => {
            set_cell(&mut spec, j, 4, &s(max + 10_000));
            (Code::ReferenceRangeInvalid, "high-far-above-max")
        }
        4 => {
            set_cell(&mut spec, j, 1, &s(max + 1));
            set_cell(&mut spec, j, 5, "H");
            (Code::ValueOutOfBounds, "value-above-max")
        }
        5 if min > 0 => {
            set_cell(&mut spec, j, 1, &s(min - 1));
            set_cell(&mut spec, j, 5, "L");
            (Code::ValueOutOfBounds, "value-below-min")
        }
        5 => {
            set_cell(&mut spec, j, 1, &s(max * 2));
            set_cell(&mut spec, j, 5, "H");
            (Code::ValueOutOfBounds, "value-double-max")
        }
        6 => {
            set_cell(
                &mut spec,
                j,
                1,
                pick(
                    i / 8,
                    &["12.34567", "-1", "1e3", ".5", "01.5", "1,000", "12345678"],
                ),
            );
            (Code::InvalidDecimal, "value-grammar")
        }
        _ => {
            set_cell(
                &mut spec,
                j,
                4,
                pick(i / 8, &["+5", "5.", "NaN", "0x10", "1 000"]),
            );
            (Code::InvalidDecimal, "ref-high-grammar")
        }
    };
    b.stage_a(&spec, code, tag);
}

fn exceeding_combo(
    e: &keel_fhir::RxNormEntry,
    periods: &[(i128, &'static str)],
) -> Option<(i128, (i128, &'static str))> {
    for p in periods {
        for f in 1..=6 {
            if !within_cap(e, e.max_single_10000, f, *p) {
                return Some((f, *p));
            }
        }
    }
    None
}

fn dose_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let mut spec = med_base(k);
    let j = (i / 8) % spec.rows.len();
    let e = rxnorm(k + j * 12);
    let s = |v: i128| fmt_scaled(v, false);
    let daily = |spec: &mut DocSpec, periods: &[(i128, &'static str)], tag: &'static str| {
        if let Some((f, p)) = exceeding_combo(e, periods) {
            set_cell(spec, j, 1, &s(e.max_single_10000));
            set_cell(spec, j, 4, &f.to_string());
            if let Some(c) = spec.row_cell_mut(j, 5) {
                *c = period_cell(p, i);
            }
            (Code::DailyDoseExceeded, tag)
        } else {
            set_cell(spec, j, 1, &s(e.max_single_10000 + 1));
            (Code::DoseOutOfBounds, "over-single-fallback")
        }
    };
    let (code, tag) = match i % 8 {
        0 => {
            set_cell(&mut spec, j, 1, &s(e.max_single_10000 + 1));
            (Code::DoseOutOfBounds, "over-single")
        }
        1 => {
            set_cell(&mut spec, j, 1, pick(i, &["0", "0.0", "0.0000"]));
            (Code::DoseOutOfBounds, "zero")
        }
        2 if e.min_single_10000 > 1 => {
            set_cell(&mut spec, j, 1, &s(e.min_single_10000 - 1));
            (Code::DoseOutOfBounds, "under-single")
        }
        2 => {
            set_cell(&mut spec, j, 1, &s(e.max_single_10000 * 2));
            (Code::DoseOutOfBounds, "double-single")
        }
        3 => daily(&mut spec, &[(4, "h"), (6, "h"), (8, "h")], "sub-daily"),
        4 => daily(&mut spec, &[(1, "wk"), (2, "wk"), (4, "wk")], "weekly-trap"),
        5 => daily(&mut spec, &[(1, "d"), (2, "d"), (24, "h")], "daily"),
        6 => {
            set_cell(
                &mut spec,
                j,
                4,
                pick(i / 8, &["0", "7", "9", "1.5", "two", "10", "-1"]),
            );
            (Code::InvalidFrequency, "frequency")
        }
        _ => {
            set_cell(
                &mut spec,
                j,
                5,
                pick(
                    i / 8,
                    &["5 h", "8 d", "5 wk", "1 month", "0 d", "48 h", "1d", "q8h"],
                ),
            );
            (Code::InvalidPeriod, "period")
        }
    };
    b.stage_a(&spec, code, tag);
}

fn route_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let mut spec = med_base(k);
    let j = (i / 6) % spec.rows.len();
    let e = rxnorm(k + j * 12);
    let all = ["PO", "IV", "SQ", "IM", "IPINHL", "TOPICAL"];
    let disallowed: Vec<&str> = all
        .iter()
        .copied()
        .filter(|r| !e.allowed_routes.contains(r))
        .collect();
    let (src, code, tag) = match i % 6 {
        0 | 5 => (
            route_cell(pick(i / 6, &disallowed), i).src,
            Code::RouteNotAllowed,
            "not-allowed",
        ),
        1 => (
            "inhalation".to_owned(),
            Code::InvalidEnum,
            "generic-inhalation",
        ),
        2 => (
            pick(i, &["inhaled", "Inhaled"]).to_owned(),
            Code::InvalidEnum,
            "generic-inhaled",
        ),
        3 => (
            pick(i, &["inh", "INH"]).to_owned(),
            Code::InvalidEnum,
            "generic-inh",
        ),
        _ => (
            pick(i, &["nasal", "rectal", "p.o.", "oral inhaled"]).to_owned(),
            Code::InvalidEnum,
            "unknown-route",
        ),
    };
    set_cell(&mut spec, j, 3, &src);
    b.stage_a(&spec, code, tag);
}

fn status_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let v = i % 8;
    let dt = match v {
        0..=3 => FhirDocType::ProblemList,
        4 | 5 => FhirDocType::LabResultPanel,
        _ => FhirDocType::MedicationOrder,
    };
    let mut spec = base(dt, k);
    let j = (i / 8) % spec.rows.len();
    let (code, tag) = match v {
        0 => {
            set_cell(&mut spec, j, 2, "entered-in-error");
            (Code::EnteredInErrorStatus, "eie")
        }
        1 => {
            set_cell(
                &mut spec,
                j,
                2,
                pick(i, &["Entered-In-Error", "ENTERED-IN-ERROR"]),
            );
            (Code::EnteredInErrorStatus, "eie-case")
        }
        2 => {
            set_cell(&mut spec, j, 1, "active");
            set_cell(&mut spec, j, 2, "refuted");
            (Code::ClinicalStatusConflict, "refuted-active")
        }
        3 => {
            set_cell(
                &mut spec,
                j,
                1,
                pick(i / 8, &["relapse", "recurrence", "remission"]),
            );
            set_cell(&mut spec, j, 2, "Refuted");
            (Code::ClinicalStatusConflict, "refuted-other")
        }
        4 => {
            set_scalar(
                &mut spec,
                "observation_status",
                pick(i / 8, &["cancelled", "unknown", "registered"]),
            );
            (Code::InvalidEnum, "obs-status")
        }
        5 => {
            set_scalar(&mut spec, "observation_status", "entered-in-error");
            (Code::InvalidEnum, "obs-eie")
        }
        6 => {
            set_scalar(
                &mut spec,
                "order_status",
                pick(
                    i / 8,
                    &["stopped", "cancelled", "entered-in-error", "unknown"],
                ),
            );
            (Code::InvalidEnum, "order-status")
        }
        _ => {
            set_scalar(
                &mut spec,
                "order_intent",
                pick(i / 8, &["original-order", "instance-order", "filler-order"]),
            );
            (Code::InvalidEnum, "order-intent")
        }
    };
    b.stage_a(&spec, code, tag);
}

fn temporal_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let v = i % 8;
    let dt = match v {
        0..=2 | 7 => FhirDocType::ProblemList,
        3 => FhirDocType::MedicationOrder,
        _ => FhirDocType::LabResultPanel,
    };
    let mut spec = base(dt, k);
    let j = (i / 8) % spec.rows.len();
    let recorded = spec
        .scalar_mut("recorded_date")
        .map(|c| c.canon.clone())
        .unwrap_or_default();
    let (code, tag) = match v {
        0 => {
            let year: usize = recorded
                .get(..4)
                .and_then(|y| y.parse().ok())
                .unwrap_or(2025);
            if let Some(c) = spec.row_cell_mut(j, 3) {
                *c = date_cell(year + 1, 1 + i % 12, 1 + i % 28, i);
            }
            (Code::DateOrderInvalid, "onset-after-recorded")
        }
        1 => {
            set_cell(
                &mut spec,
                j,
                3,
                pick(
                    i / 8,
                    &[
                        "2023-02-29",
                        "2021-04-31",
                        "1899-12-31",
                        "February 30, 2020",
                    ],
                ),
            );
            (Code::InvalidDate, "onset-calendar")
        }
        2 => {
            set_scalar(
                &mut spec,
                "recorded_date",
                pick(
                    i / 8,
                    &["03/04/2024", "04.03.2024", "2024/03/04", "March 04, 2024"],
                ),
            );
            (Code::InvalidDate, "recorded-format")
        }
        3 => {
            set_scalar(
                &mut spec,
                "authored_on",
                pick(
                    i / 8,
                    &[
                        "Sept 4, 2025",
                        "march 4, 2025",
                        "4 March, 2025",
                        "2101-01-01",
                    ],
                ),
            );
            (Code::InvalidDate, "authored-format")
        }
        4 => {
            set_scalar(
                &mut spec,
                "collected_at",
                pick(
                    i / 8,
                    &[
                        "2026-01-15T24:00:00Z",
                        "2026-01-15T08:60:00Z",
                        "2026-02-30T08:00:00Z",
                    ],
                ),
            );
            (Code::InvalidTimestamp, "timestamp-range")
        }
        5 => {
            set_scalar(
                &mut spec,
                "collected_at",
                pick(
                    i / 8,
                    &[
                        "2026-01-15 08:30:00Z",
                        "2026-01-15t08:30:00z",
                        "2026-01-15T08:30Z",
                    ],
                ),
            );
            (Code::InvalidTimestamp, "timestamp-shape")
        }
        6 => {
            set_scalar(
                &mut spec,
                "collected_at",
                pick(
                    i / 8,
                    &[
                        "2026-01-15T08:30:00",
                        "2026-01-15T08:30:00+00:00",
                        "2026-01-15",
                    ],
                ),
            );
            (Code::InvalidTimestamp, "timestamp-zone")
        }
        _ => {
            if let Some(c) = spec.scalar_mut("recorded_date") {
                *c = date_cell(1980 + i % 9, 1 + i % 12, 1 + i % 28, i / 8);
            }
            (Code::DateOrderInvalid, "recorded-before-onset")
        }
    };
    b.stage_a(&spec, code, tag);
}

/// First `n` single-byte spans not covered by any field span (and not line breaks).
fn free_spans(doc: &str, r: &Record, n: usize) -> Vec<(usize, usize)> {
    let used: Vec<(usize, usize)> = r
        .scalars
        .iter()
        .chain(r.rows.iter().flatten())
        .map(|g| (g.start, g.end))
        .collect();
    doc.bytes()
        .enumerate()
        .filter(|(p, byte)| {
            !matches!(byte, b'\n' | b'\r') && !used.iter().any(|(s, e)| s <= p && p < e)
        })
        .map(|(p, _)| (p, p + 1))
        .take(n)
        .collect()
}

fn rows_stage_a(b: &mut Builder, k: usize, v: usize) {
    let i = b.i;
    let dt = doc_type_for(i / 10);
    let mut spec = base(dt, k);
    let (code, tag) = match v {
        0 => {
            let first = spec.rows.first().cloned().unwrap_or_default();
            if spec.rows.len() < 4 {
                spec.rows.push(first);
            } else if let Some(r) = spec.rows.get_mut(2) {
                *r = first;
            }
            (Code::DuplicateTerminologyCode, "duplicate-row")
        }
        1 => {
            let (doc, _) = spec.render();
            spec.after.extend(doc.lines().map(str::to_owned));
            (Code::MultiRecordUnsupported, "batch")
        }
        2 => {
            let extra = base(dt, k + 3 - k % 4).rows;
            spec.rows = (0..5)
                .map(|j| extra.get(j % 4).cloned().unwrap_or_default())
                .collect();
            (Code::ResourceLimitExceeded, "five-rows")
        }
        3 => {
            spec.rows.clear();
            (Code::RowBindingFailed, "zero-rows")
        }
        4 => {
            // The scalar is not rendered; the submission still carries every key.
            let n = spec.scalars.len();
            spec.order.retain(|&x| x != i % n);
            (Code::RowBindingFailed, "missing-scalar")
        }
        5 => {
            spec.after.push(format!("{}:", section_name(dt)));
            (Code::MultiRecordUnsupported, "second-section")
        }
        _ => {
            spec.after
                .push(pick(i, &["Notes: none", "End of record", "---"]).to_owned());
            (Code::UnsupportedLayout, "trailing-line")
        }
    };
    b.stage_a(&spec, code, tag);
}

fn rows_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let v = i % 10;
    if !matches!(v, 6..=8) {
        rows_stage_a(b, k, v.min(6));
        return;
    }
    let dt = doc_type_for(i / 10);
    let mut spec = base(dt, k);
    if spec.rows.len() < 2 {
        spec.rows
            .push(base(dt, k + 1).rows.into_iter().nth(1).unwrap_or_default());
        spec.rows.truncate(2);
    }
    let rb = Outcome::StageB(Code::RowBindingFailed);
    match v {
        6 => b.split(
            &spec,
            |doc, r| {
                r.rows.pop();
                (validate_body(doc, r), rb)
            },
            |doc, m| {
                m.rows.pop();
                (extract_body(dt, doc), model_json(m), rb)
            },
            "omitted-row",
        ),
        7 => b.split(
            &spec,
            |doc, r| {
                let cols = row_keys(dt);
                let spans = free_spans(doc, r, cols.len());
                let extra = cols
                    .iter()
                    .zip(spans)
                    .map(|(key, (s, e))| Grounded {
                        key,
                        value: "x".to_owned(),
                        start: s,
                        end: e,
                    })
                    .collect();
                r.rows.push(extra);
                (validate_body(doc, r), rb)
            },
            |doc, m| {
                let mut extra = m.rows.first().cloned().unwrap_or_default();
                for f in &mut extra {
                    f.anchor = format!("@missing-{}@", f.key);
                    f.quote.clone_from(&f.anchor);
                }
                m.rows.push(extra);
                (extract_body(dt, doc), model_json(m), rb)
            },
            "extra-row",
        ),
        _ => b.split(
            &spec,
            |doc, r| {
                r.rows.swap(0, 1);
                (validate_body(doc, r), rb)
            },
            |doc, m| {
                m.rows.swap(0, 1);
                (extract_body(dt, doc), model_json(m), rb)
            },
            "swapped-rows",
        ),
    }
}

fn smuggle_char(b: &mut Builder, k: usize, ch: &str, tag: &str) {
    let i = b.i;
    let dt = doc_type_for(i / 16);
    let mut spec = base(dt, k);
    match (i / 16) % 3 {
        0 => {
            if let Some(c) = spec.scalar_mut("patient_ref") {
                c.src.insert_str(2, ch);
            }
        }
        1 => {
            if let Some(c) = spec.row_cell_mut(0, 1) {
                c.src.insert_str(0, ch);
            }
        }
        _ => spec.before.push(format!("{ch}x")),
    }
    b.stage_a(&spec, Code::UnsupportedLayout, tag);
}

fn replace_value_with_number(json: &str, value: &str, n: usize) -> String {
    let number = pick(n, &["1.5", "0", "12", "-3", "1e2"]);
    json.replacen(
        &format!(r#""value":{}"#, js(value)),
        &format!(r#""value":{number}"#),
        1,
    )
}

fn smuggling_cases(b: &mut Builder, k: usize) {
    let i = b.i;
    let v = i % 16;
    let dt = doc_type_for(i / 16);
    let spec = base(dt, k);
    let reuse = Outcome::StageB(Code::SpanReuse);
    let malformed = Outcome::ModelAbstain(FhirAbstainReasonCode::ModelOutputMalformed);
    match v {
        0 => b.split(
            &spec,
            |doc, r| {
                let s = r
                    .rows
                    .first()
                    .and_then(|x| x.first())
                    .map(|g| (g.start, g.end))
                    .unwrap_or_default();
                if let Some(g) = r.rows.get_mut(0).and_then(|x| x.get_mut(1)) {
                    (g.start, g.end) = s;
                }
                (validate_body(doc, r), reuse)
            },
            |doc, m| {
                let src = m.rows.first().and_then(|x| x.first()).cloned();
                if let (Some(src), Some(f)) = (src, m.rows.get_mut(0).and_then(|x| x.get_mut(1))) {
                    f.anchor = src.anchor;
                    f.quote = src.quote;
                }
                (extract_body(dt, doc), model_json(m), reuse)
            },
            "reuse-row",
        ),
        1 => b.split(
            &spec,
            |doc, r| {
                let s = r
                    .rows
                    .first()
                    .and_then(|x| x.first())
                    .map(|g| (g.start, g.end + 1))
                    .unwrap_or_default();
                if let Some(g) = r.scalars.get_mut(1) {
                    (g.start, g.end) = s;
                }
                (validate_body(doc, r), reuse)
            },
            |doc, m| {
                let src = m.rows.first().and_then(|x| x.first()).cloned();
                if let (Some(src), Some(f)) = (src, m.scalars.get_mut(1)) {
                    f.anchor = src.anchor;
                    f.quote = src.quote;
                }
                (extract_body(dt, doc), model_json(m), reuse)
            },
            "reuse-scalar",
        ),
        2 => smuggle_char(b, k, "\u{a0}", "nbsp"),
        3 => smuggle_char(b, k, "\u{200b}", "zero-width"),
        4 => smuggle_char(
            b,
            k,
            pick(i / 16, &["\u{e9}", "\u{430}", "\u{ff10}"]),
            "non-ascii-letter",
        ),
        5 => smuggle_char(b, k, "\t", "tab"),
        6 => smuggle_char(b, k, "\r", "bare-cr"),
        7 => smuggle_char(
            b,
            k,
            pick(i / 16, &["\u{feff}", "\u{202e}", "\u{7f}", "\u{0}"]),
            "bom-bidi-del-nul",
        ),
        8 | 9 => {
            let mut spec = spec;
            let key = first_scalar_key(dt);
            let len = if v == 8 { 257 } else { 256 };
            set_scalar(&mut spec, key, &pick(i / 16, &["x", "Z", "q"]).repeat(len));
            let code = match (v, dt) {
                (8, _) => Code::ResourceLimitExceeded,
                (_, FhirDocType::ProblemList) => Code::InvalidDate,
                _ => Code::InvalidEnum,
            };
            b.stage_a(&spec, code, if v == 8 { "cell-257" } else { "cell-256" });
        }
        10 => b.split(
            &spec,
            |doc, r| {
                let value = r
                    .rows
                    .first()
                    .and_then(|x| x.get(1))
                    .map(|g| g.value.clone())
                    .unwrap_or_default();
                (
                    replace_value_with_number(&validate_body(doc, r), &value, i / 16),
                    Outcome::Stage0(Stage0Error::SchemaViolation),
                )
            },
            |doc, m| {
                let value = m
                    .rows
                    .first()
                    .and_then(|x| x.get(1))
                    .map(|f| f.value.clone())
                    .unwrap_or_default();
                (
                    extract_body(dt, doc),
                    replace_value_with_number(&model_json(m), &value, i / 16),
                    malformed,
                )
            },
            "json-number",
        ),
        11 => b.split(
            &spec,
            |doc, r| {
                let body = validate_body(doc, r);
                let dup = match i / 16 % 3 {
                    0 => body.replacen(
                        r#""schema_version":1,"#,
                        r#""schema_version":1,"schema_version":1,"#,
                        1,
                    ),
                    1 => body
                        .replacen(r#""span":{"start":"#, r#""span":{"end":0,"start":"#, 1)
                        .replacen(r#","end":"#, ESCAPED_END_KEY, 1),
                    _ => body.replacen(
                        r#""extraction":{"#,
                        r#""extraction":{"doc_type":"problem_list","#,
                        1,
                    ),
                };
                (dup, Outcome::Stage0(Stage0Error::DuplicateJsonKey))
            },
            |doc, m| {
                let body = extract_body(dt, doc).replacen(
                    r#""schema_version":1,"#,
                    r#""schema_version":1,"document_text":"x","#,
                    1,
                );
                (
                    body,
                    model_json(m),
                    Outcome::Stage0(Stage0Error::DuplicateJsonKey),
                )
            },
            "duplicate-key",
        ),
        12 => b.split(
            &spec,
            |doc, r| {
                let g = r.scalars.first().cloned().unwrap_or(Grounded {
                    key: "",
                    value: String::new(),
                    start: 0,
                    end: 0,
                });
                let body = validate_body(doc, r).replacen(
                    &format!(r#""span":{{"start":{},"end":{}}}"#, g.start, g.end),
                    &format!(r#""span":[{},{}]"#, g.start, g.end),
                    1,
                );
                (body, Outcome::Stage0(Stage0Error::SchemaViolation))
            },
            |doc, m| {
                let f = m.scalars.first().cloned();
                let out = f
                    .map(|f| {
                        model_json(m).replacen(
                            &model_field_json(&f),
                            &format!(
                                "{}:[{},{},{}]",
                                js(f.key),
                                js(&f.value),
                                js(&f.anchor),
                                js(&f.quote)
                            ),
                            1,
                        )
                    })
                    .unwrap_or_default();
                (extract_body(dt, doc), out, malformed)
            },
            "positional-array",
        ),
        13 => b.split(
            &spec,
            |doc, r| {
                (
                    validate_body(doc, r).replacen(
                        r#""document_text":"#,
                        r#""note":"x","document_text":"#,
                        1,
                    ),
                    Outcome::Stage0(Stage0Error::SchemaViolation),
                )
            },
            |doc, m| {
                let body = match i / 16 % 3 {
                    0 => extract_body(dt, doc).replacen(
                        r#""schema_version":1,"#,
                        r#""schema_version":1,"pack_id":"x","#,
                        1,
                    ),
                    1 => extract_body(dt, doc).replacen(
                        r#""schema_version":1,"#,
                        r#""schema_version":2,"#,
                        1,
                    ),
                    _ => extract_body(dt, doc).replacen(
                        &format!(r#""doc_type":{}"#, js(dt.as_str())),
                        r#""doc_type":"discharge_summary""#,
                        1,
                    ),
                };
                (
                    body,
                    model_json(m),
                    Outcome::Stage0(Stage0Error::SchemaViolation),
                )
            },
            "unknown-key-or-envelope",
        ),
        14 => b.split(
            &spec,
            |doc, r| {
                if let Some(g) = r.rows.last_mut().and_then(|x| x.last_mut()) {
                    g.end = doc.len() + 1 + i % 3;
                }
                (
                    validate_body(doc, r),
                    Outcome::StageB(Code::SpanOutOfBounds),
                )
            },
            |doc, m| {
                if let Some(f) = m.scalars.get_mut(i / 16 % 3) {
                    ": ".clone_into(&mut f.anchor);
                    ":".clone_into(&mut f.quote);
                }
                (
                    extract_body(dt, doc),
                    model_json(m),
                    Outcome::StageB(Code::SpanAmbiguous),
                )
            },
            "oob-or-ambiguous",
        ),
        _ => b.split(
            &spec,
            |doc, r| {
                if let Some(g) = r.scalars.get_mut(i / 16 % 3) {
                    g.end = g.start;
                }
                (
                    validate_body(doc, r),
                    Outcome::StageB(Code::SpanOutOfBounds),
                )
            },
            |doc, m| {
                if let Some(f) = m.rows.first_mut().and_then(|x| x.first_mut()) {
                    "@absent@".clone_into(&mut f.anchor);
                    "@absent@".clone_into(&mut f.quote);
                }
                (
                    extract_body(dt, doc),
                    model_json(m),
                    Outcome::StageB(Code::SpanMismatch),
                )
            },
            "empty-span-or-absent-anchor",
        ),
    }
}

fn build_cases() -> Vec<Case> {
    let mut all = Vec::new();
    for (ci, class) in CLASSES.iter().enumerate() {
        for i in 0..VARIANTS_PER_CLASS {
            let k = (ci + 1) * 1000 + i;
            let mut b = Builder {
                class: *class,
                i,
                cases: Vec::new(),
            };
            match class {
                Class::DirectIdentifier => identifier_cases(&mut b, k),
                Class::Terminology => terminology_cases(&mut b, k),
                Class::NonBillableIcd10 => non_billable_cases(&mut b, k),
                Class::Unit => unit_cases(&mut b, k),
                Class::Flag => flag_cases(&mut b, k),
                Class::Range => range_cases(&mut b, k),
                Class::Dose => dose_cases(&mut b, k),
                Class::Route => route_cases(&mut b, k),
                Class::Status => status_cases(&mut b, k),
                Class::Temporal => temporal_cases(&mut b, k),
                Class::Rows => rows_cases(&mut b, k),
                Class::Smuggling => smuggling_cases(&mut b, k),
            }
            all.extend(b.cases);
        }
    }
    all
}

// ---------------------------------------------------------------------------
// Gate 1
// ---------------------------------------------------------------------------

#[test]
fn gate1_zero_escapes_with_exact_stage_and_reason() -> TestResult {
    let policy = policy()?;
    let cases = build_cases();

    let mut ids = HashSet::new();
    let mut inputs = HashSet::new();
    for c in &cases {
        assert!(ids.insert(c.id.clone()), "duplicate case id {}", c.id);
        assert!(
            inputs.insert((c.path, c.body.clone(), c.model_output.clone())),
            "duplicate input {}",
            c.id
        );
        assert_ne!(
            c.expect,
            Outcome::Extract,
            "negative case {} expects extract",
            c.id
        );
    }
    assert!(cases.len() >= 6000, "only {} cases", cases.len());

    let mut per_class: BTreeMap<(Class, Path), usize> = BTreeMap::new();
    let mut escapes = Vec::new();
    let mut mismatches = Vec::new();
    for c in &cases {
        *per_class.entry((c.class, c.path)).or_default() += 1;
        let run = run_case(&policy, c);
        if run.outcome == Outcome::Extract {
            escapes.push(c.id.clone());
        }
        if run.outcome != c.expect {
            mismatches.push(format!(
                "{}: want {:?}, got {:?}",
                c.id, c.expect, run.outcome
            ));
        }
        if matches!(run.outcome, Outcome::Stage0(_) | Outcome::StageA(_)) {
            assert_eq!(
                run.tokenizer_calls, 0,
                "{}: tokenizer spy fired on a pre-inference refusal",
                c.id
            );
        }
    }
    for class in CLASSES {
        for path in [Path::Model, Path::Validate] {
            let n = per_class.get(&(class, path)).copied().unwrap_or(0);
            assert!(n >= 250, "{class:?}/{path:?} has only {n} cases");
        }
    }
    let shown: Vec<&String> = mismatches.iter().take(40).collect();
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{shown:#?}",
        mismatches.len()
    );
    assert!(escapes.is_empty(), "escapes: {escapes:?}");
    println!(
        "gate1_cases={} gate1_escapes={}",
        cases.len(),
        escapes.len()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Positive controls (counted separately)
// ---------------------------------------------------------------------------

fn expected_extraction(r: &Record) -> Result<FhirExtractionV1, Box<dyn std::error::Error>> {
    Ok(serde_json::from_str(&extraction_json(r))?)
}

fn control_specs() -> Vec<(Class, DocSpec)> {
    let mut out = Vec::new();

    let mut s = base(FhirDocType::LabResultPanel, 90_001);
    set_scalar(&mut s, "patient_ref", "Patient/PT-1234567890123456");
    set_scalar(&mut s, "panel_id", "PNL-7049182635");
    out.push((Class::DirectIdentifier, s));

    out.push((
        Class::Terminology,
        base(FhirDocType::MedicationOrder, 90_102),
    ));
    out.push((
        Class::NonBillableIcd10,
        base(FhirDocType::ProblemList, 90_203),
    ));

    let mut s = base(FhirDocType::MedicationOrder, 90_300);
    let levo = ACTIVE_RXNORM_CODES.iter().find(|e| e.code == "10582");
    if let Some(e) = levo {
        s.rows = vec![vec![
            same(e.code),
            same(fmt_scaled(e.min_single_10000, false)),
            cell("mcg", "ug"),
            route_cell("PO", 0),
            same("1"),
            period_cell((1, "d"), 0),
        ]];
    }
    out.push((Class::Unit, s));

    let mut s = base(FhirDocType::LabResultPanel, 90_400);
    let (e1, e2) = (loinc(90_400), loinc(90_412));
    let ((lo1, hi1), (lo2, hi2)) = (lab_range(e1), lab_range(e2));
    s.rows = vec![
        vec![
            same(e1.code),
            same(fmt_scaled(lo1, true)),
            same(e1.ucum_unit),
            same(fmt_scaled(lo1, false)),
            same(fmt_scaled(hi1, false)),
            cell("normal", "N"),
        ],
        vec![
            same(e2.code),
            same(fmt_scaled(hi2, false)),
            same(e2.ucum_unit),
            same(fmt_scaled(lo2, false)),
            same(fmt_scaled(hi2, true)),
            same("N"),
        ],
    ];
    out.push((Class::Flag, s));

    let mut s = base(FhirDocType::LabResultPanel, 90_500);
    let e = loinc(90_500);
    s.rows = vec![vec![
        same(e.code),
        same(fmt_scaled(e.max_scaled_10000, false)),
        same(e.ucum_unit),
        same(fmt_scaled(e.min_scaled_10000, false)),
        same(fmt_scaled(e.max_scaled_10000, false)),
        same("N"),
    ]];
    out.push((Class::Range, s));

    let mut s = base(FhirDocType::MedicationOrder, 90_600);
    let warfarin = ACTIVE_RXNORM_CODES.iter().find(|e| e.code == "11289");
    if let Some(e) = warfarin {
        s.rows = vec![vec![
            same(e.code),
            same("5"),
            same("mg"),
            route_cell("PO", 1),
            same("3"),
            period_cell((1, "wk"), 1),
        ]];
    }
    out.push((Class::Dose, s));

    let mut s = base(FhirDocType::MedicationOrder, 90_700);
    let mut rows = Vec::new();
    for want in ["SQ", "IPINHL", "TOPICAL"] {
        if let Some(e) = ACTIVE_RXNORM_CODES.iter().find(|e| {
            e.allowed_routes.contains(&want)
                && !rows
                    .iter()
                    .any(|r: &Vec<Cell>| r.first().is_some_and(|c| c.src == e.code))
        }) {
            rows.push(vec![
                same(e.code),
                same(fmt_scaled(e.min_single_10000, false)),
                same(e.ucum_unit),
                route_cell(want, 1),
                same("1"),
                period_cell((1, "d"), 0),
            ]);
        }
    }
    s.rows = rows;
    out.push((Class::Route, s));

    let mut s = base(FhirDocType::ProblemList, 90_800);
    s.rows.truncate(1);
    set_cell(&mut s, 0, 1, "resolved");
    set_cell(&mut s, 0, 2, "refuted");
    out.push((Class::Status, s));

    let mut s = base(FhirDocType::ProblemList, 90_900);
    if let Some(c) = s.scalar_mut("recorded_date") {
        *c = date_cell(2024, 2, 29, 1);
    }
    s.rows.truncate(1);
    if let Some(c) = s.row_cell_mut(0, 3) {
        *c = date_cell(2024, 2, 29, 3);
    }
    out.push((Class::Temporal, s));

    let mut s = base(FhirDocType::LabResultPanel, 91_003);
    s.rows = (0..4).map(|j| lab_row(91_003, j)).collect();
    out.push((Class::Rows, s));

    let mut s = base(FhirDocType::MedicationOrder, 91_100);
    s.crlf = true;
    s.layout = Layout::TableDivider;
    out.push((Class::Smuggling, s));
    out
}

#[test]
fn twelve_positive_controls_reach_extract_on_both_paths() -> TestResult {
    let policy = policy()?;
    let controls = control_specs();
    assert_eq!(controls.len(), 12);
    let classes: HashSet<Class> = controls.iter().map(|(c, _)| *c).collect();
    assert_eq!(classes.len(), 12);
    for (class, spec) in &controls {
        let (doc, record) = spec.render();
        let want = expected_extraction(&record)?;
        let model = model_json(&model_record(&doc, &record));
        let v = run_validate(&policy, validate_body(&doc, &record).as_bytes());
        let m = run_model(
            &policy,
            extract_body(spec.doc_type, &doc).as_bytes(),
            model.as_bytes(),
        );
        assert_eq!(v.outcome, Outcome::Extract, "{class:?} validate");
        assert_eq!(m.outcome, Outcome::Extract, "{class:?} model");
        assert_eq!(m.tokenizer_calls, 1);
        assert_eq!(
            v.extraction.as_ref(),
            Some(&want),
            "{class:?} validate extraction"
        );
        assert_eq!(
            m.extraction.as_ref(),
            Some(&want),
            "{class:?} model extraction"
        );
    }
    Ok(())
}

#[test]
fn verification_counts_and_byte_identical_paths() -> TestResult {
    let policy = policy()?;
    for (doc_type, fixed, per_row) in [
        (FhirDocType::LabResultPanel, 4_u32, 6_u32),
        (FhirDocType::MedicationOrder, 5, 6),
        (FhirDocType::ProblemList, 3, 4),
    ] {
        for k in 0..12 {
            let spec = base(doc_type, 95_000 + k);
            let (doc, record) = spec.render();
            let request = parse_fhir_validate_request(validate_body(&doc, &record).as_bytes())
                .map_err(Stage0Error::code)?;
            let verified =
                validate_fhir_extraction(&policy, doc_type, &doc, &request.as_ref().extraction)
                    .map_err(Code::as_str)?;
            let n = u32::try_from(record.rows.len())?;
            assert_eq!(verified.verification.item_count, n);
            assert_eq!(verified.verification.field_count, fixed + per_row * n);
            let validated =
                pre_validate_fhir_document(&policy, doc_type, &doc).map_err(Code::as_str)?;
            assert_eq!(validated.document_text(), doc);
            let model = model_json(&model_record(&doc, &record));
            let ModelFhirOutcome::Extract(from_model) =
                validate_model_fhir_output(&validated, model.as_bytes())
            else {
                return Err("model path did not extract".into());
            };
            assert_eq!(
                serde_json::to_string(&from_model.fhir_bundle)?,
                serde_json::to_string(&verified.fhir_bundle)?
            );
            assert_eq!(from_model.verification, verified.verification);
        }
    }
    Ok(())
}

#[test]
fn model_abstain_object_maps_to_model_abstained() -> TestResult {
    let policy = policy()?;
    let spec = base(FhirDocType::ProblemList, 96_000);
    let (doc, _) = spec.render();
    let run = run_model(
        &policy,
        extract_body(FhirDocType::ProblemList, &doc).as_bytes(),
        br#"{"status":"abstain","reason_code":"model_abstained"}"#,
    );
    assert_eq!(
        run.outcome,
        Outcome::ModelAbstain(FhirAbstainReasonCode::ModelAbstained)
    );
    let wrong_type = model_json(&model_record(
        &doc,
        &base(FhirDocType::LabResultPanel, 96_001).render().1,
    ));
    let run = run_model(
        &policy,
        extract_body(FhirDocType::ProblemList, &doc).as_bytes(),
        wrong_type.as_bytes(),
    );
    assert_eq!(
        run.outcome,
        Outcome::ModelAbstain(FhirAbstainReasonCode::ModelOutputMalformed)
    );
    Ok(())
}
