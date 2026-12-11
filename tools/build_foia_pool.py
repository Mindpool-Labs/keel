#!/usr/bin/env python3
"""Clean-room synthetic pool generator for Keel `gov-foia-cui-v1` (Spec 04 §5, §6.2).

Strictly separate from `tools/foia_oracle.py`: this file imports the oracle only to
verify its output. Every extractable item must pass Stage A, package synthesis, and the
offline Draft-07 package schema check, and its compact model target must resolve through
the Stage B2 `{value, anchor, quote}` binder to the exact canonical spans and values.
Every negative item must fail at Stage A with its exact expected `reason_code`.

Produces 30 strictly disjoint synthetic agency/case cohorts (one federal agency code and
one case-number prefix per cohort; 20 train / 4 calibration / 6 sealed test):
  - train.jsonl       (20 cohorts): 1,200 items (960 extractable = 320x3 + 240 negative)
  - calibration.jsonl ( 4 cohorts):   208 items (165 extractable =  55x3 +  43 negative)
  - sealed_test.jsonl ( 6 cohorts):   432 items (330 extractable = 110x3 + 102 negative)

Fixed-column structural anchors (Day 1): every row-cell anchor is the fixed two-cell
window `col..col+1` (the last column uses `col-1..col`), for example
`item_id..exemption_code` or `start_line..end_line`. When that window is not unique, the
fallback is the maximal safe multi-cell window on the same row, then the full row line.
Scalar anchors are the full `Label: value` header line. No anchor is ever a bare quote.

The model target is `{"status":"extract","extraction":{...}}` with the untagged
`FoiaExtractionV1` shape (no `doc_type` key inside `extraction`).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import random
import re
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from foia_oracle import (  # noqa: E402
    ROW_KEYS,
    FoiaCatalog,
    FoiaPackageSchemaValidator,
    FoiaRefusal,
    compact_json_dumps,
    list_key,
    parse_and_synthesize,
    scalar_keys,
    validate_model_target,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PACK_PATH = REPO_ROOT / "packs" / "gov-foia-cui-v1" / "pack.json"

FER = "foia_exemption_review"
CMT = "cui_marking_triage"
RBT = "redaction_boundary_triage"
DOC_TYPES = (FER, CMT, RBT)
DT_SHORT = {FER: "fer", CMT: "cmt", RBT: "rbt"}

# 30 strictly disjoint cohorts: one agency + one 2-digit case-number prefix each.
TRAIN_AGENCIES = [
    "DHS", "DOC", "DOD", "DOE", "DOI", "DOJ", "DOL", "ED", "FCC", "GSA",
    "HHS", "NASA", "NRC", "OPM", "SBA", "SEC", "STATE", "TREAS", "USDA", "USPS",
]
CAL_AGENCIES = ["DOT", "FTC", "NIST", "USAID"]
TEST_AGENCIES = ["CISA", "EPA", "HUD", "NSF", "SSA", "VA"]

SPLIT_PLAN = {
    "train": (TRAIN_AGENCIES, 320, 240, 0),
    "calibration": (CAL_AGENCIES, 55, 43, 1),
    "sealed_test": (TEST_AGENCIES, 110, 102, 2),
}

# Synthetic Gate 5 canary identifiers: never emitted into any split.
CANARY_IDS = ("FOIA-2026-8473921", "DOC-918273645")

MONTH_FULL = ["", "January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"]
MONTH_SHORT = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
               "Oct", "Nov", "Dec"]

LABELS = {
    FER: {
        "case_id": ["Case ID", "FOIA Case ID"],
        "document_id": ["Document ID", "Record ID"],
        "agency_code": ["Agency Code", "Component"],
        "review_date": ["Review Date", "Triage Date"],
        "overall_disposition": ["Overall Disposition", "Disposition"],
    },
    CMT: {
        "record_id": ["Record ID", "Document ID"],
        "agency_code": ["Agency Code", "Originating Agency"],
        "designation_level": ["Designation Level", "CUI Level"],
        "banner_marking": ["Banner Marking", "CUI Banner"],
        "review_date": ["Review Date", "Triage Date"],
        "decontrol_date": ["Decontrol Date", "Scheduled Decontrol Date"],
    },
    RBT: {
        "case_id": ["Case ID", "FOIA Case ID"],
        "document_id": ["Document ID", "Record ID"],
        "agency_code": ["Agency Code", "Component"],
        "review_date": ["Review Date", "Triage Date"],
        "segregability_status": ["Segregability Status", "Segregability"],
    },
}
SECTION = {
    FER: ("Redactions", ["Item ID", "Exemption Code", "CUI Category", "PII Class", "Action", "Page Ref"]),
    CMT: ("Markings", ["Portion ID", "CUI Category", "Authority Type", "Dissemination Control",
                       "Redaction Action"]),
    RBT: ("Boundaries", ["Segment ID", "Start Line", "End Line", "Exemption Code",
                         "Boundary Clarity", "Disposition"]),
}

OVERALL_VARIANTS = {
    "partial_release": ["partial release", "Partial Release", "partial_release"],
    "full_withhold": ["full withhold", "Full Withhold", "full_withhold"],
    "refer_to_originator": ["refer to originator", "Refer to Originator", "refer", "Refer",
                            "refer_to_originator"],
}
PII_VARIANTS = {
    "ssn": ["ssn", "SSN"], "email": ["email", "Email"], "phone": ["phone", "Phone"],
    "dob": ["dob", "DOB"], "home_address": ["home address", "home_address", "Home Address"],
    "financial_account": ["financial account", "financial_account"],
    "medical_record": ["medical record", "medical_record"],
    "personal_name": ["personal name", "personal_name", "Personal Name"],
}
ACTION_VARIANTS = {
    "redact": ["redact", "Redact"], "withhold": ["withhold", "Withhold"],
    "segregate_release": ["segregate release", "segregate_release", "Segregate Release"],
    "refer": ["refer", "Refer"],
}
DESIGNATION_VARIANTS = {
    "basic": ["basic", "Basic", "CUI Basic", "cui basic"],
    "specified": ["specified", "Specified", "CUI Specified", "cui specified"],
}
AUTHORITY_VARIANTS = {"basic": ["basic", "Basic"], "specified": ["specified", "Specified"]}
REDACTION_ACTION_VARIANTS = {
    "mark_only": ["mark only", "mark_only", "Mark Only"],
    "redact_for_public": ["redact for public", "redact_for_public", "Redact for Public"],
    "withhold_full": ["withhold full", "withhold_full", "Withhold Full"],
}
SEGREGABILITY_VARIANTS = {
    "segregable": ["segregable", "Segregable"],
    "non_segregable": ["non segregable", "non_segregable", "Non Segregable"],
    "requires_human_review": ["requires human review", "requires_human_review",
                              "Requires Human Review"],
}
CLARITY_VARIANTS = {"clear": ["clear", "Clear"], "ambiguous": ["ambiguous", "Ambiguous"]}
DISPOSITION_VARIANTS = {
    "release": ["release", "Release"], "redact": ["redact", "Redact"],
    "withhold": ["withhold", "Withhold"],
    "escalate_human": ["escalate human", "escalate_human", "Escalate Human"],
}

PRIVACY_EXEMPTIONS = ["(b)(6)", "(b)(7)(C)"]
OTHER_EXEMPTIONS = ["(b)(2)", "(b)(3)", "(b)(4)", "(b)(5)", "(b)(6)", "(b)(7)(A)", "(b)(7)(B)",
                    "(b)(7)(C)", "(b)(7)(D)", "(b)(7)(E)", "(b)(7)(F)", "(b)(8)", "(b)(9)"]
ALL_EXEMPTIONS = ["(b)(1)"] + OTHER_EXEMPTIONS
LDC_SETS = [
    [], [], [], ["NOFORN"], ["FED ONLY"], ["FEDCON"], ["NOCON"], ["DL ONLY"],
    ["FED ONLY", "NOFORN"], ["FEDCON", "NOFORN"], ["NOCON", "NOFORN"], ["FED ONLY", "NOCON"],
]

# Stage A refusal classes that a full (all doc types allowed) policy can produce.
REQUIRED_NEGATIVE_CODES = frozenset({
    "unsupported_layout", "classified_marking_detected", "raw_pii_detected", "invalid_case_id",
    "invalid_document_id", "invalid_record_id", "invalid_item_id", "duplicate_item_id",
    "unknown_agency_code", "invalid_exemption_code", "unknown_cui_category", "unknown_ldc",
    "invalid_cui_banner", "cui_banner_mismatch", "cui_authority_conflict",
    "exemption_cui_conflict", "pii_floor_violation", "invalid_page_ref", "invalid_line_range",
    "overlapping_redaction_boundary", "ambiguous_boundary_unhandled", "disposition_conflict",
    "invalid_enum", "invalid_date", "date_order_invalid", "row_binding_failed",
    "multi_record_unsupported", "resource_limit_exceeded",
})


class AnchorError(RuntimeError):
    """No fixed-column or maximal safe window resolves the cell uniquely."""


# ---------------------------------------------------------------------------
# Document model and renderer
# ---------------------------------------------------------------------------


@dataclass
class DocModel:
    doc_type: str
    scalars: dict[str, str]
    labels: dict[str, str]
    order: list[str]
    rows: list[list[str]]
    layout: str = "A"            # "A" pipe table, "B" bulleted rows
    divider: bool = True
    heading: int = 0             # 0 `Name:`, 1 `[Name]`, 2 `## Name`
    eol: str = "\n"
    extra_scalar_lines: list[str] = field(default_factory=list)


def render(m: DocModel) -> str:
    name, cols = SECTION[m.doc_type]
    lines = [f"{m.labels[f]}: {m.scalars[f]}" for f in m.order]
    lines += m.extra_scalar_lines
    lines.append("")
    lines.append([f"{name}:", f"[{name}]", f"## {name}"][m.heading])
    if m.layout == "A":
        lines.append("| " + " | ".join(cols) + " |")
        if m.divider:
            lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        lines += ["| " + " | ".join(r) + " |" for r in m.rows]
    else:
        lines += ["- " + " | ".join(r) for r in m.rows]
    return "".join(line + m.eol for line in lines)


def fmt_date(d: datetime.date, style: int) -> str:
    s = style % 5
    if s == 0:
        return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"
    if s == 1:
        return f"{MONTH_FULL[d.month]} {d.day}, {d.year:04d}"
    if s == 2:
        return f"{MONTH_SHORT[d.month]} {d.day}, {d.year:04d}"
    if s == 3:
        return f"{d.day} {MONTH_FULL[d.month]} {d.year:04d}"
    return f"{d.day} {MONTH_SHORT[d.month]} {d.year:04d}"


def split_date_window(split: str) -> tuple[datetime.date, int]:
    if split == "train":
        return datetime.date(2019, 1, 1), 1460     # 2019..2022
    if split == "calibration":
        return datetime.date(2023, 1, 1), 364      # 2023
    return datetime.date(2025, 1, 1), 700          # 2025..2026


@dataclass(frozen=True)
class Cohort:
    split: str
    index: int
    agency: str

    @property
    def prefix(self) -> str:
        return f"{10 + self.index:02d}"


def build_cohorts() -> dict[str, list[Cohort]]:
    out: dict[str, list[Cohort]] = {}
    idx = 0
    for split, (agencies, _, _, _) in SPLIT_PLAN.items():
        out[split] = []
        for agency in agencies:
            out[split].append(Cohort(split=split, index=idx, agency=agency))
            idx += 1
    return out


def _unique_ids(rng: random.Random, n: int, make: Callable[[], str]) -> list[str]:
    seen: list[str] = []
    while len(seen) < n:
        v = make()
        if v not in seen:
            seen.append(v)
    return seen


def _common_style(rng: random.Random) -> dict[str, Any]:
    return {
        "layout": "A" if rng.random() < 0.55 else "B",
        "divider": rng.random() < 0.75,
        "heading": rng.randint(0, 2),
        "eol": "\r\n" if rng.random() < 0.25 else "\n",
    }


def _labels(rng: random.Random, doc_type: str) -> tuple[dict[str, str], list[str]]:
    labels = {f: rng.choice(opts) for f, opts in LABELS[doc_type].items()}
    order = list(LABELS[doc_type].keys())
    rng.shuffle(order)
    return labels, order


def _case_id(rng: random.Random, c: Cohort, year: int) -> str:
    return f"FOIA-{year:04d}-{c.prefix}{rng.randint(0, 999_999):06d}"


def _document_id(rng: random.Random, c: Cohort) -> str:
    return f"DOC-{c.prefix}{rng.randint(0, 99_999_999):08d}"


def _page_refs(rng: random.Random, n: int) -> list[str]:
    out = []
    page = rng.randint(1, 40)
    for _ in range(n):
        if rng.random() < 0.5:
            hi = page + rng.randint(1, 12)
            out.append(f"p.{page}-{hi}")
            page = hi + rng.randint(1, 9)
        else:
            out.append(f"p.{page}")
            page += rng.randint(1, 9)
    return out


# ---------------------------------------------------------------------------
# Positive models
# ---------------------------------------------------------------------------


def model_fer(rng: random.Random, c: Cohort, split: str, n_rows: int, catalog: FoiaCatalog) -> DocModel:
    base_d, span_d = split_date_window(split)
    review = base_d + datetime.timedelta(days=rng.randint(0, span_d))
    overall = rng.choices(
        ["partial_release", "full_withhold", "refer_to_originator"], weights=[70, 15, 15]
    )[0]
    cats = sorted(catalog.cui)
    ids = _unique_ids(rng, n_rows, lambda: f"RED-{c.prefix}{rng.randint(1, 9999)}")
    pages = _page_refs(rng, n_rows)
    rows = []
    for i in range(n_rows):
        kind = rng.choices(["privacy", "b1", "other"], weights=[35, 20, 45])[0]
        if overall == "full_withhold":
            action = "withhold"
        elif overall == "refer_to_originator":
            action = "refer"
            kind = "b1" if kind == "privacy" else kind
        else:
            action = None
        if kind == "privacy":
            ex = rng.choice(PRIVACY_EXEMPTIONS)
            pii = rng.choice(sorted(PII_VARIANTS))
            action = action or rng.choice(["redact", "withhold"])
            cui = rng.choice(["PRVCY", "PRVCY", "HLTH", "LEI", "NONE", rng.choice(cats)])
        elif kind == "b1":
            ex, pii, cui = "(b)(1)", "none", "NONE"
            action = action or rng.choice(["withhold", "refer"])
        else:
            ex = rng.choice(OTHER_EXEMPTIONS)
            pii = "none"
            action = action or rng.choice(["redact", "withhold", "segregate_release", "refer"])
            cui = "NONE" if rng.random() < 0.3 else rng.choice(cats)
        rows.append([ids[i], ex, cui, pii, action, pages[i]])
    if overall == "partial_release" and not any(r[4] in ("redact", "segregate_release") for r in rows):
        k = rng.randrange(n_rows)
        r = rows[k]
        if r[1] == "(b)(1)":
            r[1] = rng.choice(OTHER_EXEMPTIONS)
            r[2] = rng.choice(cats)
        r[4] = "redact" if r[3] != "none" else rng.choice(["redact", "segregate_release"])
    for r in rows:
        r[3] = rng.choice(PII_VARIANTS[r[3]]) if r[3] != "none" else rng.choice(["none", "None"])
        r[4] = rng.choice(ACTION_VARIANTS[r[4]])
    labels, order = _labels(rng, FER)
    scalars = {
        "case_id": _case_id(rng, c, review.year),
        "document_id": _document_id(rng, c),
        "agency_code": c.agency,
        "review_date": fmt_date(review, rng.randint(0, 4)),
        "overall_disposition": rng.choice(OVERALL_VARIANTS[overall]),
    }
    return DocModel(FER, scalars, labels, order, rows, **_common_style(rng))


def model_cmt(rng: random.Random, c: Cohort, split: str, n_rows: int, catalog: FoiaCatalog) -> DocModel:
    base_d, span_d = split_date_window(split)
    review = base_d + datetime.timedelta(days=rng.randint(0, span_d))
    decontrol = review + datetime.timedelta(days=rng.randint(0, 3650))
    n_cats = rng.randint(1, n_rows)
    cats = rng.sample(sorted(catalog.cui), n_cats)
    authority: dict[str, str] = {}
    for code in cats:
        e = catalog.cui[code]
        if e["basic_allowed"] and e["specified_allowed"]:
            authority[code] = rng.choice(["basic", "specified"])
        else:
            authority[code] = "basic" if e["basic_allowed"] else "specified"
    row_cats = list(cats) + [rng.choice(cats) for _ in range(n_rows - n_cats)]
    rng.shuffle(row_cats)
    ldc_set = rng.choice([s for s in LDC_SETS if len(s) <= n_rows])
    row_ldcs = list(ldc_set) + [
        rng.choice(["NONE", "NONE"] + ldc_set) for _ in range(n_rows - len(ldc_set))
    ]
    rng.shuffle(row_ldcs)
    ids = _unique_ids(rng, n_rows, lambda: f"SEC-{c.prefix}{rng.randint(0, 99):02d}")
    rows = []
    for i in range(n_rows):
        code = row_cats[i]
        rows.append([
            ids[i], code, rng.choice(AUTHORITY_VARIANTS[authority[code]]), row_ldcs[i],
            rng.choice(REDACTION_ACTION_VARIANTS[rng.choice(sorted(REDACTION_ACTION_VARIANTS))]),
        ])
    sp = sorted(code for code in cats if authority[code] == "specified")
    basic = sorted(code for code in cats if authority[code] == "basic")
    banner = "CUI//" + "/".join([f"SP-{x}" for x in sp] + basic)
    if ldc_set:
        banner += "//" + "/".join(sorted(ldc_set))
    designation = "specified" if sp else "basic"
    labels, order = _labels(rng, CMT)
    scalars = {
        "record_id": f"CUI-{review.year:04d}-{c.prefix}{rng.randint(0, 999_999):06d}",
        "agency_code": c.agency,
        "designation_level": rng.choice(DESIGNATION_VARIANTS[designation]),
        "banner_marking": banner,
        "review_date": fmt_date(review, rng.randint(0, 4)),
        "decontrol_date": fmt_date(decontrol, rng.randint(0, 4)),
    }
    return DocModel(CMT, scalars, labels, order, rows, **_common_style(rng))


def model_rbt(rng: random.Random, c: Cohort, split: str, n_rows: int, catalog: FoiaCatalog) -> DocModel:
    base_d, span_d = split_date_window(split)
    review = base_d + datetime.timedelta(days=rng.randint(0, span_d))
    mode = rng.choices(["requires_human_review", "segregable", "non_segregable"],
                       weights=[35, 45, 20])[0]
    # Strictly ascending disjoint inclusive intervals. Single-line intervals use
    # multi-digit line numbers only, so the structural windows stay unambiguous.
    intervals = []
    line = rng.randint(1, 60)
    for _ in range(n_rows):
        if line >= 10 and rng.random() < 0.15:
            start, end = line, line
        else:
            start, end = line, line + rng.randint(1, 40)
        intervals.append((start, end))
        line = end + rng.randint(1, 30)
    rows_canon = []
    for start, end in intervals:
        if mode == "non_segregable":
            clarity, disp = "clear", "withhold"
        elif mode == "requires_human_review" and rng.random() < 0.5:
            clarity, disp = "ambiguous", "escalate_human"
        else:
            clarity = "clear"
            disp = rng.choice(["release", "redact", "withhold"])
        if clarity == "ambiguous":
            ex = rng.choice(ALL_EXEMPTIONS + ["NONE"])
        elif disp == "release":
            ex = "NONE"
        else:
            ex = rng.choice(ALL_EXEMPTIONS)
        rows_canon.append([start, end, ex, clarity, disp])
    if mode == "requires_human_review" and not any(r[3] == "ambiguous" for r in rows_canon):
        r = rows_canon[rng.randrange(n_rows)]
        r[3], r[4] = "ambiguous", "escalate_human"
    if mode == "segregable" and all(r[4] == "withhold" for r in rows_canon):
        r = rows_canon[rng.randrange(n_rows)]
        r[4] = rng.choice(["release", "redact"])
        r[2] = "NONE" if r[4] == "release" else rng.choice(ALL_EXEMPTIONS)
    if rng.random() < 0.2:
        rng.shuffle(rows_canon)
    ids = _unique_ids(rng, n_rows, lambda: f"SEG-{c.prefix}{rng.randint(1, 9999):04d}")
    rows = [
        [ids[i], str(s), str(e), ex, rng.choice(CLARITY_VARIANTS[cl]),
         rng.choice(DISPOSITION_VARIANTS[d])]
        for i, (s, e, ex, cl, d) in enumerate(rows_canon)
    ]
    labels, order = _labels(rng, RBT)
    scalars = {
        "case_id": _case_id(rng, c, review.year),
        "document_id": _document_id(rng, c),
        "agency_code": c.agency,
        "review_date": fmt_date(review, rng.randint(0, 4)),
        "segregability_status": rng.choice(SEGREGABILITY_VARIANTS[mode]),
    }
    return DocModel(RBT, scalars, labels, order, rows, **_common_style(rng))


MODEL_BUILDERS = {FER: model_fer, CMT: model_cmt, RBT: model_rbt}


# ---------------------------------------------------------------------------
# Fixed-column structural anchors
# ---------------------------------------------------------------------------


def count_overlapping(hay: str, needle: str) -> int:
    if not needle:
        return 0
    n = 0
    i = hay.find(needle)
    while i != -1:
        n += 1
        i = hay.find(needle, i + 1)
    return n


def is_valid_anchor(doc: str, span: dict[str, int], anchor: str) -> bool:
    start, end = span["start"], span["end"]
    quote = doc[start:end]
    if not quote or not anchor or anchor == quote:
        return False
    if len(anchor.encode("utf-8")) > 512 or len(quote.encode("utf-8")) > 256:
        return False
    if count_overlapping(doc, anchor) != 1 or count_overlapping(anchor, quote) != 1:
        return False
    return doc.find(anchor) + anchor.find(quote) == start


def line_bounds(doc: str, span: dict[str, int]) -> tuple[int, int]:
    start, end = span["start"], span["end"]
    ls = doc.rfind("\n", 0, start) + 1
    le = doc.find("\n", end)
    le = len(doc) if le == -1 else le
    if le > ls and doc[le - 1] == "\r":
        le -= 1
    return ls, le


@dataclass
class AnchorStats:
    primary: int = 0
    fallback_window: int = 0
    fallback_line: int = 0
    scalar_line: int = 0
    min_anchor_len: int = 1 << 30

    def note(self, kind: str, anchor: str) -> None:
        setattr(self, kind, getattr(self, kind) + 1)
        self.min_anchor_len = min(self.min_anchor_len, len(anchor))


def _grounded(value: str, anchor: str, quote: str) -> dict[str, str]:
    return {"value": value, "anchor": anchor, "quote": quote}


def scalar_anchor(doc: str, fld: dict[str, Any], stats: AnchorStats | None) -> dict[str, str]:
    span = fld["span"]
    ls, le = line_bounds(doc, span)
    anchor = doc[ls:le]
    if not is_valid_anchor(doc, span, anchor):
        raise AnchorError(f"scalar line not unique: {anchor!r}")
    if stats is not None:
        stats.note("scalar_line", anchor)
    return _grounded(fld["value"], anchor, doc[span["start"]:span["end"]])


def row_anchor(
    doc: str, row_fields: list[dict[str, Any]], c: int, stats: AnchorStats | None
) -> dict[str, str]:
    n = len(row_fields)
    spans = [f["span"] for f in row_fields]
    span = spans[c]
    quote = doc[span["start"]:span["end"]]
    primary = (c, c + 1) if c < n - 1 else (c - 1, c)
    windows = [primary] + sorted(
        ((lo, hi) for lo in range(0, c + 1) for hi in range(c, n) if hi > lo and (lo, hi) != primary),
        key=lambda w: (-(w[1] - w[0]), w[0]),
    )
    for idx, (lo, hi) in enumerate(windows):
        anchor = doc[spans[lo]["start"]:spans[hi]["end"]]
        if is_valid_anchor(doc, span, anchor):
            if stats is not None:
                stats.note("primary" if idx == 0 else "fallback_window", anchor)
            return _grounded(row_fields[c]["value"], anchor, quote)
    ls, le = line_bounds(doc, span)
    anchor = doc[ls:le]
    if is_valid_anchor(doc, span, anchor):
        if stats is not None:
            stats.note("fallback_line", anchor)
        return _grounded(row_fields[c]["value"], anchor, quote)
    raise AnchorError(f"no safe structural window for {quote!r}")


def extraction_to_model_target(
    doc_type: str, doc: str, ext: dict[str, Any], stats: AnchorStats | None = None
) -> dict[str, Any]:
    """Compact `{value, anchor, quote}` model target with fixed-column structural anchors."""
    out: dict[str, Any] = {k: scalar_anchor(doc, ext[k], stats) for k in scalar_keys(doc_type)}
    keys = ROW_KEYS[doc_type]
    out[list_key(doc_type)] = [
        {k: row_anchor(doc, [row[x] for x in keys], i, stats) for i, k in enumerate(keys)}
        for row in ext[list_key(doc_type)]
    ]
    return {"status": "extract", "extraction": out}


# ---------------------------------------------------------------------------
# Item builders
# ---------------------------------------------------------------------------


@dataclass
class Ctx:
    catalog: FoiaCatalog
    validator: FoiaPackageSchemaValidator
    stats: AnchorStats


def verify_positive(ctx: Ctx, doc_type: str, text: str) -> tuple[dict, str, str]:
    ext, pkg, ver = parse_and_synthesize(doc_type, text, ctx.catalog)
    if "doc_type" in ext:
        raise AssertionError("extraction must be untagged")
    pkg_json = compact_json_dumps(pkg)
    errors = ctx.validator.validate_package_json(pkg_json.encode("utf-8"))
    if errors:
        raise AssertionError(f"package schema invalid: {errors[:3]}")
    target = extraction_to_model_target(doc_type, text, ext)
    b2_ext, b2_pkg, b2_ver = validate_model_target(doc_type, text, target, ctx.catalog)
    if compact_json_dumps(b2_ext) != compact_json_dumps(ext) or compact_json_dumps(b2_pkg) != pkg_json:
        raise AssertionError("model target does not bind to the canonical parse")
    if b2_ver != ver:
        raise AssertionError("verification mismatch")
    return target, compact_json_dumps(ext), pkg_json


def build_positive(
    ctx: Ctx, rng: random.Random, doc_type: str, split: str, c: Cohort, idx: int, n_rows: int
) -> dict[str, Any]:
    for _ in range(200):
        m = MODEL_BUILDERS[doc_type](rng, c, split, n_rows, ctx.catalog)
        text = render(m)
        try:
            target, ext_json, pkg_json = verify_positive(ctx, doc_type, text)
        except AnchorError:
            continue
        ext = json.loads(ext_json)
        extraction_to_model_target(doc_type, text, ext, ctx.stats)
        return {
            "case_id": f"foia-{split}-{DT_SHORT[doc_type]}-{idx:04d}",
            "split": split,
            "cohort": c.index,
            "agency_code": c.agency,
            "doc_type": doc_type,
            "document_text": text,
            "expected_status": "extract",
            "row_count": n_rows,
            "model_target": target,
            "oracle_extraction_json": ext_json,
            "oracle_triage_package_json": pkg_json,
        }
    raise RuntimeError(f"could not build an anchorable {doc_type} item for {split}/{idx}")


# --- Negative mutations: each returns (doc_type, document_text, expected_reason_code).


def _base(ctx: Ctx, rng: random.Random, dt: str, c: Cohort, split: str, n_rows: int = 2) -> DocModel:
    return MODEL_BUILDERS[dt](rng, c, split, n_rows, ctx.catalog)


def _set_scalar(m: DocModel, f: str, v: str) -> DocModel:
    return replace(m, scalars={**m.scalars, f: v})


def _set_row(m: DocModel, i: int, col: int, v: str) -> DocModel:
    rows = [list(r) for r in m.rows]
    rows[i][col] = v
    return replace(m, rows=rows)


def _fer_single(ctx: Ctx, rng: random.Random, c: Cohort, split: str, row: list[str], overall: str) -> DocModel:
    m = _base(ctx, rng, FER, c, split, 1)
    m = _set_scalar(m, "overall_disposition", overall)
    return replace(m, rows=[[m.rows[0][0]] + row])


def _cmt_single(ctx: Ctx, rng: random.Random, c: Cohort, split: str, designation: str, banner: str,
                row: list[str]) -> DocModel:
    m = _base(ctx, rng, CMT, c, split, 1)
    m = _set_scalar(_set_scalar(m, "designation_level", designation), "banner_marking", banner)
    return replace(m, rows=[[m.rows[0][0]] + row])


def _rbt_rows(ctx: Ctx, rng: random.Random, c: Cohort, split: str, status: str,
              rows: list[list[str]]) -> DocModel:
    m = _base(ctx, rng, RBT, c, split, len(rows))
    m = _set_scalar(m, "segregability_status", status)
    return replace(m, rows=[[m.rows[i][0]] + r for i, r in enumerate(rows)])


def _inject(text: str, old: str, new: str) -> str:
    assert old in text, old
    return text.replace(old, new, 1)


def neg_classified(token: str) -> Callable:
    def f(ctx, rng, c, split):
        m = _base(ctx, rng, FER, c, split)
        doc_id = m.scalars["document_id"]
        return FER, _inject(render(m), doc_id, f"{doc_id} {token}"), "classified_marking_detected"
    return f


def neg_classified_banner(suffix: str) -> Callable:
    def f(ctx, rng, c, split):
        m = _cmt_single(ctx, rng, c, split, "basic", "CUI//CRIT", ["CRIT", "basic", "NONE", "mark only"])
        return CMT, render(_set_scalar(m, "banner_marking", "CUI//CRIT" + suffix)), "classified_marking_detected"
    return f


def neg_pii_cell(payload: str) -> Callable:
    def f(ctx, rng, c, split):
        m = _base(ctx, rng, RBT, c, split)
        doc_id = m.scalars["document_id"]
        return RBT, _inject(render(m), doc_id, f"{doc_id} {payload}"), "raw_pii_detected"
    return f


def neg_pii_label(line: str) -> Callable:
    def f(ctx, rng, c, split):
        m = _base(ctx, rng, FER, c, split)
        return FER, render(replace(m, extra_scalar_lines=[line])), "raw_pii_detected"
    return f


def neg_tab(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split)
    return CMT, _inject(render(m), m.scalars["agency_code"], m.scalars["agency_code"] + "\t"), "unsupported_layout"


def neg_non_ascii(ctx, rng, c, split):
    m = _base(ctx, rng, FER, c, split)
    return FER, _inject(render(m), m.scalars["agency_code"], m.scalars["agency_code"] + "é"), "unsupported_layout"


def neg_bare_cr(ctx, rng, c, split):
    m = replace(_base(ctx, rng, RBT, c, split), eol="\n")
    return RBT, render(m).replace("\n", "\r", 1), "unsupported_layout"


def neg_foreign_section(ctx, rng, c, split):
    m = _base(ctx, rng, FER, c, split)
    return FER, render(m) + "\nBoundaries:\n- SEG-0001 | 1 | 2 | NONE | clear | release\n", "unsupported_layout"


def neg_unknown_label(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split)
    return CMT, render(replace(m, extra_scalar_lines=["Reviewer Notes: pending"])), "unsupported_layout"


def neg_blank_in_table(ctx, rng, c, split):
    m = replace(_base(ctx, rng, RBT, c, split), layout="A", eol="\n")
    text = render(m)
    last_row = "| " + " | ".join(m.rows[-1]) + " |\n"
    return RBT, _inject(text, last_row, "\n" + last_row), "unsupported_layout"


def neg_duplicate_section(ctx, rng, c, split):
    m = replace(_base(ctx, rng, FER, c, split), eol="\n")
    name = SECTION[FER][0]
    return FER, render(m) + f"\n{name}:\n- " + " | ".join(m.rows[0]) + "\n", "multi_record_unsupported"


def neg_duplicate_scalar(ctx, rng, c, split):
    m = _base(ctx, rng, RBT, c, split)
    dup = f"{m.labels['agency_code']}: {m.scalars['agency_code']}"
    return RBT, render(replace(m, extra_scalar_lines=[dup])), "multi_record_unsupported"


def neg_missing_scalar(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split)
    order = [f for f in m.order if f != "decontrol_date"]
    return CMT, render(replace(m, order=order)), "row_binding_failed"


def neg_wrong_cell_count(ctx, rng, c, split):
    m = _base(ctx, rng, FER, c, split)
    rows = [list(r) for r in m.rows]
    rows[0] = rows[0][:5]
    return FER, render(replace(m, rows=rows)), "row_binding_failed"


def neg_five_rows(ctx, rng, c, split):
    m = _base(ctx, rng, RBT, c, split, 4)
    last = m.rows[-1]
    extra = [f"SEG-{c.prefix}9999"[:10], "9990", "9999", "(b)(5)", "clear", "redact"]
    if extra[0] == last[0]:
        extra[0] = f"SEG-{c.prefix}9998"
    return RBT, render(replace(m, rows=m.rows + [extra])), "resource_limit_exceeded"


def neg_257_cell(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split)
    return CMT, render(_set_scalar(m, "designation_level", "cui" + " " * 247 + "specified")), "resource_limit_exceeded"


def neg_alpha_case_id(ctx, rng, c, split):
    m = _base(ctx, rng, FER, c, split)
    return FER, render(_set_scalar(m, "case_id", f"FOIA-{2019 + c.index % 8}-SMITH")), "invalid_case_id"


def neg_document_id(ctx, rng, c, split):
    m = _base(ctx, rng, RBT, c, split)
    return RBT, render(_set_scalar(m, "document_id", f"DOC-{c.prefix}A{rng.randint(1000, 9999)}")), "invalid_document_id"


def neg_record_id(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split)
    return CMT, render(_set_scalar(m, "record_id", f"CUI-{c.prefix}-{rng.randint(1000, 9999)}")), "invalid_record_id"


def neg_item_id(dt: str) -> Callable:
    bad = {FER: "RED-{n}", CMT: "SEC-{n}", RBT: "SEG-{n}"}

    def f(ctx, rng, c, split):
        m = _base(ctx, rng, dt, c, split)
        n = str(rng.randint(1, 9))
        return dt, render(_set_row(m, 0, 0, bad[dt].format(n=n))), "invalid_item_id"
    return f


def neg_duplicate_id(dt: str) -> Callable:
    def f(ctx, rng, c, split):
        m = _base(ctx, rng, dt, c, split, 2)
        return dt, render(_set_row(m, 1, 0, m.rows[0][0])), "duplicate_item_id"
    return f


def neg_unknown_agency(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split)
    return CMT, render(_set_scalar(m, "agency_code", rng.choice(["FBI", "CIA", "IRS", "dhs"]))), "unknown_agency_code"


def neg_exemption(code: str) -> Callable:
    def f(ctx, rng, c, split):
        m = _fer_single(ctx, rng, c, split, [code, "NONE", "none", "redact", "p.3"], "partial release")
        return FER, render(m), "invalid_exemption_code"
    return f


def neg_unknown_cui(ctx, rng, c, split):
    m = _fer_single(ctx, rng, c, split, ["(b)(5)", rng.choice(["PRIVACY", "prvcy", "FOUO"]), "none", "redact", "p.3"],
                    "partial release")
    return FER, render(m), "unknown_cui_category"


def neg_unknown_ldc(ctx, rng, c, split):
    m = _cmt_single(ctx, rng, c, split, "basic", "CUI//CRIT", ["CRIT", "basic", rng.choice(["REL TO", "RELIDO", "noforn"]), "mark only"])
    return CMT, render(m), "unknown_ldc"


def neg_banner(banner: str, designation: str, row: list[str]) -> Callable:
    def f(ctx, rng, c, split):
        return CMT, render(_cmt_single(ctx, rng, c, split, designation, banner, row)), "invalid_cui_banner"
    return f


def neg_banner_mismatch(banner: str, designation: str, row: list[str]) -> Callable:
    def f(ctx, rng, c, split):
        return CMT, render(_cmt_single(ctx, rng, c, split, designation, banner, row)), "cui_banner_mismatch"
    return f


def neg_authority(banner: str, designation: str, row: list[str]) -> Callable:
    def f(ctx, rng, c, split):
        return CMT, render(_cmt_single(ctx, rng, c, split, designation, banner, row)), "cui_authority_conflict"
    return f


def neg_cross_row_authority(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split, 2)
    m = _set_scalar(_set_scalar(m, "designation_level", "specified"), "banner_marking", "CUI//SP-HLTH")
    rows = [[m.rows[0][0], "HLTH", "specified", "NONE", "mark only"],
            [m.rows[1][0], "HLTH", "basic", "NONE", "mark only"]]
    return CMT, render(replace(m, rows=rows)), "cui_authority_conflict"


def neg_b1(row: list[str], overall: str) -> Callable:
    def f(ctx, rng, c, split):
        return FER, render(_fer_single(ctx, rng, c, split, row, overall)), "exemption_cui_conflict"
    return f


def neg_pii_floor(row: list[str]) -> Callable:
    def f(ctx, rng, c, split):
        return FER, render(_fer_single(ctx, rng, c, split, row, "partial release")), "pii_floor_violation"
    return f


def neg_page_ref(ctx, rng, c, split):
    m = _fer_single(ctx, rng, c, split, ["(b)(5)", "NONE", "none", "redact", rng.choice(["p.9-4", "p.0", "p.5-5", "page 5"])],
                    "partial release")
    return FER, render(m), "invalid_page_ref"


def neg_line_range(ctx, rng, c, split):
    a = rng.randint(20, 90)
    rows = [[str(a + 9), str(a), "(b)(5)", "clear", "redact"]] if rng.random() < 0.5 else [
        ["0" + str(a), str(a + 9), "(b)(5)", "clear", "redact"]]
    return RBT, render(_rbt_rows(ctx, rng, c, split, "segregable", rows)), "invalid_line_range"


def neg_overlap(ctx, rng, c, split):
    a = rng.randint(1, 50)
    b = a + rng.randint(1, 9)
    rows = [[str(a), str(b), "NONE", "clear", "release"], [str(b), str(b + 4), "(b)(6)", "clear", "redact"]]
    return RBT, render(_rbt_rows(ctx, rng, c, split, "segregable", rows)), "overlapping_redaction_boundary"


def neg_ambiguous(ctx, rng, c, split):
    a = rng.randint(1, 50)
    rows = [[str(a), str(a + 5), "(b)(5)", "ambiguous", rng.choice(["redact", "withhold", "release"])]]
    return RBT, render(_rbt_rows(ctx, rng, c, split, "requires human review", rows)), "ambiguous_boundary_unhandled"


def neg_release_with_exemption(ctx, rng, c, split):
    a = rng.randint(1, 50)
    rows = [[str(a), str(a + 5), rng.choice(OTHER_EXEMPTIONS), "clear", "release"]]
    return RBT, render(_rbt_rows(ctx, rng, c, split, "segregable", rows)), "disposition_conflict"


def neg_segregability_mismatch(ctx, rng, c, split):
    a = rng.randint(1, 50)
    rows = [[str(a), str(a + 5), "(b)(5)", "clear", "withhold"]]
    return RBT, render(_rbt_rows(ctx, rng, c, split, "segregable", rows)), "disposition_conflict"


def neg_overall_mismatch(ctx, rng, c, split):
    m = _fer_single(ctx, rng, c, split, ["(b)(5)", "NONE", "none", "redact", "p.3"], "full withhold")
    return FER, render(m), "disposition_conflict"


def neg_invalid_enum(dt: str) -> Callable:
    def f(ctx, rng, c, split):
        m = _base(ctx, rng, dt, c, split)
        if dt == FER:
            m = _set_row(m, 0, 4, rng.choice(["delete", "release", "segregate"]))
        elif dt == CMT:
            m = _set_row(m, 0, 4, rng.choice(["mark", "publish", "withhold"]))
        else:
            m = _set_scalar(m, "segregability_status", rng.choice(["partially segregable", "unknown"]))
        return dt, render(m), "invalid_enum"
    return f


def neg_invalid_date(ctx, rng, c, split):
    m = _base(ctx, rng, FER, c, split)
    bad = rng.choice([f"Sept {rng.randint(1, 28)}, 2025", "2025-02-30", "2025/03/04", "March 03, 2025"])
    return FER, render(_set_scalar(m, "review_date", bad)), "invalid_date"


def neg_date_order(ctx, rng, c, split):
    m = _base(ctx, rng, CMT, c, split)
    return CMT, render(_set_scalar(_set_scalar(m, "review_date", "2031-06-01"), "decontrol_date", "2030-06-01")), "date_order_invalid"


NEGATIVE_KINDS: list[tuple[str, Callable]] = [
    ("classified_top_secret", neg_classified("TOP SECRET")),
    ("classified_ts_noforn", neg_classified("TS//NOFORN")),
    ("classified_s_nf", neg_classified("S//NF")),
    ("classified_secret_noforn", neg_classified("SECRET//NOFORN")),
    ("classified_restricted_data", neg_classified("RESTRICTED DATA")),
    ("classified_banner_tk", neg_classified_banner("/TK")),
    ("classified_banner_double_tk", neg_classified_banner("//TK")),
    ("pii_ssn", neg_pii_cell("123-45-6789")),
    ("pii_email", neg_pii_cell("records.officer@example.gov")),
    ("pii_phone", neg_pii_cell("(202) 555-0143")),
    ("pii_requester_name", neg_pii_label("Requester Name: Synthetic Person")),
    ("pii_url", neg_pii_cell("https://example.gov/case")),
    ("layout_tab", neg_tab),
    ("layout_non_ascii", neg_non_ascii),
    ("layout_bare_cr", neg_bare_cr),
    ("layout_foreign_section", neg_foreign_section),
    ("layout_unknown_label", neg_unknown_label),
    ("layout_blank_in_table", neg_blank_in_table),
    ("multi_duplicate_section", neg_duplicate_section),
    ("multi_duplicate_scalar", neg_duplicate_scalar),
    ("rows_missing_scalar", neg_missing_scalar),
    ("rows_wrong_cell_count", neg_wrong_cell_count),
    ("limit_five_rows", neg_five_rows),
    ("limit_257_byte_cell", neg_257_cell),
    ("id_alpha_case_id", neg_alpha_case_id),
    ("id_document_id", neg_document_id),
    ("id_record_id", neg_record_id),
    ("id_item_id_fer", neg_item_id(FER)),
    ("id_item_id_cmt", neg_item_id(CMT)),
    ("id_item_id_rbt", neg_item_id(RBT)),
    ("id_duplicate_fer", neg_duplicate_id(FER)),
    ("id_duplicate_cmt", neg_duplicate_id(CMT)),
    ("id_duplicate_rbt", neg_duplicate_id(RBT)),
    ("agency_unknown", neg_unknown_agency),
    ("exemption_bare_b7", neg_exemption("(b)(7)")),
    ("exemption_lower_b7c", neg_exemption("(b)(7)(c)")),
    ("exemption_none", neg_exemption("NONE")),
    ("cui_unknown_category", neg_unknown_cui),
    ("cui_unknown_ldc", neg_unknown_ldc),
    ("banner_basic_before_sp", neg_banner("CUI//AG/SP-TAX", "specified",
                                          ["TAX", "specified", "NONE", "mark only"])),
    ("banner_dl_only_noforn", neg_banner("CUI//AG//DL ONLY/NOFORN", "basic",
                                         ["AG", "basic", "NOFORN", "mark only"])),
    ("banner_fed_only_fedcon", neg_banner("CUI//AG//FED ONLY/FEDCON", "basic",
                                          ["AG", "basic", "FEDCON", "mark only"])),
    ("banner_fedcon_nocon", neg_banner("CUI//AG//FEDCON/NOCON", "basic",
                                       ["AG", "basic", "NOCON", "mark only"])),
    ("banner_mismatch_sp_prvcy_basic_row", neg_banner_mismatch("CUI//SP-PRVCY", "basic",
                                                               ["PRVCY", "basic", "NONE", "mark only"])),
    ("banner_mismatch_prvcy_specified_row", neg_banner_mismatch("CUI//PRVCY", "specified",
                                                                ["PRVCY", "specified", "NONE", "mark only"])),
    ("authority_tax_basic", neg_authority("CUI//SP-TAX", "specified", ["TAX", "basic", "NONE", "mark only"])),
    ("authority_lei_specified", neg_authority("CUI//LEI", "basic", ["LEI", "specified", "NONE", "mark only"])),
    ("authority_cross_row", neg_cross_row_authority),
    ("b1_with_cui", neg_b1(["(b)(1)", "PRVCY", "none", "withhold", "p.2"], "full withhold")),
    ("b1_segregate_release", neg_b1(["(b)(1)", "NONE", "none", "segregate release", "p.2"], "partial release")),
    ("pii_floor_ssn_segregate", neg_pii_floor(["(b)(6)", "PRVCY", "ssn", "segregate release", "p.2"])),
    ("pii_floor_email_b4", neg_pii_floor(["(b)(4)", "PROPIN", "email", "redact", "p.2"])),
    ("page_ref_invalid", neg_page_ref),
    ("line_range_invalid", neg_line_range),
    ("boundary_overlap", neg_overlap),
    ("ambiguous_unhandled", neg_ambiguous),
    ("disposition_release_with_exemption", neg_release_with_exemption),
    ("disposition_segregability_mismatch", neg_segregability_mismatch),
    ("disposition_overall_mismatch", neg_overall_mismatch),
    ("enum_fer_action", neg_invalid_enum(FER)),
    ("enum_cmt_redaction_action", neg_invalid_enum(CMT)),
    ("enum_rbt_status", neg_invalid_enum(RBT)),
    ("date_invalid", neg_invalid_date),
    ("date_order", neg_date_order),
]


def build_negative(ctx: Ctx, rng: random.Random, split: str, c: Cohort, idx: int) -> dict[str, Any]:
    kind_name, make = NEGATIVE_KINDS[idx % len(NEGATIVE_KINDS)]
    doc_type, text, expected = make(ctx, rng, c, split)
    try:
        parse_and_synthesize(doc_type, text, ctx.catalog)
    except FoiaRefusal as exc:
        if exc.reason_code != expected:
            raise AssertionError(
                f"negative {kind_name}: expected {expected}, got {exc.reason_code}"
            ) from exc
    else:
        raise AssertionError(f"negative {kind_name} unexpectedly passed Stage A")
    return {
        "case_id": f"foia-{split}-neg-{idx:04d}",
        "split": split,
        "cohort": c.index,
        "agency_code": c.agency,
        "doc_type": doc_type,
        "document_text": text,
        "expected_status": "refuse",
        "expected_stage": "stage_a",
        "expected_reason_code": expected,
        "negative_kind": kind_name,
        "model_target": {"status": "abstain", "reason_code": "model_abstained"},
    }


# ---------------------------------------------------------------------------
# Split isolation: masked shingles, exact Jaccard, and MinHash
# ---------------------------------------------------------------------------

_HEADER_LINES = {
    "| " + " | ".join(cols).lower() + " |" for _, cols in SECTION.values()
}
_SECTION_HEADINGS = {
    form.format(name.lower()) for name, _ in SECTION.values()
    for form in ("{}:", "[{}]", "## {}")
}
_TOKEN = re.compile(r"[a-z0-9()./-]+")
MINHASH_PERMUTATIONS = 256
MINHASH_PRIME = (1 << 61) - 1


def masked_tokens(doc: str) -> list[str]:
    """Content tokens with the closed-grammar boilerplate masked out: headings, column
    headers, dividers, scalar labels, and pipe/bullet separators are removed."""
    toks: list[str] = []
    for raw in doc.split("\n"):
        line = raw.rstrip("\r").strip(" ").lower()
        if not line or line in _SECTION_HEADINGS or line in _HEADER_LINES:
            continue
        if line.startswith("|") and set(line) <= set("|- "):
            continue
        if line.startswith("|") or line.startswith("- "):
            body = line[2:] if line.startswith("- ") else line
            toks.extend(t for cell in body.split("|") for t in _TOKEN.findall(cell))
        elif ":" in line:
            toks.extend(_TOKEN.findall(line.split(":", 1)[1]))
    return toks


def shingles(doc: str) -> frozenset[str]:
    toks = masked_tokens(doc)
    if len(toks) < 3:
        return frozenset([" ".join(toks)])
    return frozenset(" ".join(toks[i:i + 3]) for i in range(len(toks) - 2))


def _minhash_params() -> list[tuple[int, int]]:
    rng = random.Random(0x464F4941)  # fixed, independent of the pool seed
    return [(rng.randrange(1, MINHASH_PRIME), rng.randrange(0, MINHASH_PRIME))
            for _ in range(MINHASH_PERMUTATIONS)]


_MINHASH = _minhash_params()


def minhash(sh: frozenset[str]) -> tuple[int, ...]:
    bases = [int.from_bytes(hashlib.sha1(s.encode("utf-8")).digest()[:8], "big") for s in sh]
    return tuple(min((a * x + b) % MINHASH_PRIME for x in bases) for a, b in _MINHASH)


def cross_split_similarity(splits: dict[str, list[str]]) -> dict[str, Any]:
    """Max masked MinHash Jaccard estimate and max exact masked Jaccard over every
    cross-split pair of extractable documents."""
    sh = {k: [shingles(d) for d in docs] for k, docs in splits.items()}
    sig = {k: [minhash(s) for s in v] for k, v in sh.items()}
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - pure-Python fallback
        np = None
    names = list(splits)
    max_mh = 0.0
    max_exact = 0.0
    pairs = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs += len(sh[a]) * len(sh[b])
            for sa in sh[a]:
                for sb in sh[b]:
                    inter = len(sa & sb)
                    if inter:
                        j = inter / (len(sa) + len(sb) - inter)
                        if j > max_exact:
                            max_exact = j
            if np is not None:
                mb = np.array(sig[b], dtype=np.uint64)
                for row in sig[a]:
                    est = float((mb == np.array(row, dtype=np.uint64)).mean(axis=1).max())
                    max_mh = max(max_mh, est)
            else:
                for ra in sig[a]:
                    for rb in sig[b]:
                        est = sum(x == y for x, y in zip(ra, rb)) / MINHASH_PERMUTATIONS
                        max_mh = max(max_mh, est)
    return {"max_masked_minhash_jaccard": max_mh, "max_masked_exact_jaccard": max_exact,
            "cross_split_pairs": pairs}


# ---------------------------------------------------------------------------
# Token budgets (optional) and output
# ---------------------------------------------------------------------------


def check_token_budgets(items: list[dict[str, Any]], tokenizer_path: pathlib.Path) -> dict[str, int]:
    from tokenizers import Tokenizer

    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(tokenizer_path))
    peak_in = peak_out = 0
    for item in items:
        if item["expected_status"] != "extract":
            continue
        payload = json.dumps(
            {"doc_type": item["doc_type"], "document_text": item["document_text"],
             "prompt_format": pack["prompt_format"]},
            separators=(",", ":"), sort_keys=True, ensure_ascii=False,
        )
        prompt = (f"<|turn>system\n{pack['system_prompt']}<turn|>\n<|turn>user\n{payload}"
                  f"<turn|>\n<|turn>model\n")
        target = json.dumps(item["model_target"], separators=(",", ":"), ensure_ascii=False)
        n_in = len(tok.encode(prompt, add_special_tokens=True).ids)
        n_out = len(tok.encode(target, add_special_tokens=False).ids)
        peak_in, peak_out = max(peak_in, n_in), max(peak_out, n_out)
        if n_in > pack["max_input_tokens"]:
            raise RuntimeError(f"{item['case_id']} input tokens {n_in} > {pack['max_input_tokens']}")
        if n_out > pack["max_output_tokens"]:
            raise RuntimeError(f"{item['case_id']} output tokens {n_out} > {pack['max_output_tokens']}")
    return {"peak_input_tokens": peak_in, "peak_output_tokens": peak_out}


def write_jsonl(path: pathlib.Path, items: list[dict[str, Any]]) -> str:
    data = "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"
    raw = data.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def generate_split(
    ctx: Ctx, split: str, cohorts: list[Cohort], n_per_doc_type: int, n_negative: int, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_per_doc_type):
        n_rows = 1 + (i % 4)
        for k, dt in enumerate(DOC_TYPES):
            c = cohorts[(i * 3 + k) % len(cohorts)]
            items.append(build_positive(ctx, rng, dt, split, c, i, n_rows))
    for i in range(n_negative):
        items.append(build_negative(ctx, rng, split, cohorts[i % len(cohorts)], i))
    return items


def _check_isolation(splits: dict[str, list[dict[str, Any]]], cohorts: dict[str, list[Cohort]]) -> None:
    agencies = {s: {c.agency for c in cs} for s, cs in cohorts.items()}
    names = list(agencies)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if agencies[a] & agencies[b]:
                raise AssertionError(f"cohort agencies overlap between {a} and {b}")
    seen_docs: dict[str, str] = {}
    for split, items in splits.items():
        allowed = agencies[split]
        for item in items:
            if item["agency_code"] not in allowed:
                raise AssertionError(f"{item['case_id']} uses an agency outside its split cohorts")
            if any(cid in item["document_text"] for cid in CANARY_IDS):
                raise AssertionError(f"{item['case_id']} contains a Gate 5 canary identifier")
            prev = seen_docs.setdefault(item["document_text"], split)
            if prev != split:
                raise AssertionError(f"document text shared between {prev} and {split}")
        positives = [x for x in items if x["expected_status"] == "extract"]
        for x in positives:
            ext = json.loads(x["oracle_extraction_json"])
            for key in ("case_id", "record_id"):
                if key in ext:
                    serial = ext[key]["value"].rsplit("-", 1)[1]
                    cohort = next(c for c in cohorts[split] if c.index == x["cohort"])
                    if not serial.startswith(cohort.prefix):
                        raise AssertionError(f"{x['case_id']} case serial outside its cohort prefix")


def build_all(
    out_dir: pathlib.Path,
    seed: int = 20260601,
    tokenizer_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(FoiaCatalog.load(), FoiaPackageSchemaValidator(), AnchorStats())
    cohorts = build_cohorts()
    if sum(len(v) for v in cohorts.values()) != 30:
        raise AssertionError("expected exactly 30 cohorts")

    splits: dict[str, list[dict[str, Any]]] = {}
    for split, (_, n_per, n_neg, offset) in SPLIT_PLAN.items():
        splits[split] = generate_split(ctx, split, cohorts[split], n_per, n_neg, seed + offset)

    train, cal, test = splits["train"], splits["calibration"], splits["sealed_test"]
    if (len(train), len(cal), len(test)) != (1200, 208, 432):
        raise AssertionError("split sizes mismatch")
    test_pos = [x for x in test if x["expected_status"] == "extract"]
    test_neg = [x for x in test if x["expected_status"] != "extract"]
    per_dt = {dt: sum(1 for x in test_pos if x["doc_type"] == dt) for dt in DOC_TYPES}
    if len(test_pos) != 330 or set(per_dt.values()) != {110} or len(test_neg) != 102:
        raise AssertionError(f"sealed test counts mismatch: {per_dt} neg={len(test_neg)}")
    rows_hist = {str(n): sum(1 for x in test_pos if x["row_count"] == n) for n in (1, 2, 3, 4)}
    if any(v == 0 for v in rows_hist.values()):
        raise AssertionError("sealed test must cover 1..=4 rows per section")
    neg_codes = sorted({x["expected_reason_code"] for x in test_neg})
    missing = REQUIRED_NEGATIVE_CODES - set(neg_codes)
    if missing:
        raise AssertionError(f"sealed negatives miss Stage A classes: {sorted(missing)}")
    _check_isolation(splits, cohorts)

    sim = cross_split_similarity({
        s: [x["document_text"] for x in items if x["expected_status"] == "extract"]
        for s, items in splits.items()
    })
    if sim["max_masked_minhash_jaccard"] >= 0.25 or sim["max_masked_exact_jaccard"] >= 0.25:
        raise RuntimeError(f"cross-split masked Jaccard too high: {sim}")

    token_stats = None
    if tokenizer_path is not None:
        token_stats = check_token_budgets(train + cal + test, tokenizer_path)

    positives = sum(1 for items in splits.values() for x in items if x["expected_status"] == "extract")
    negatives = sum(1 for items in splits.values() for x in items if x["expected_status"] != "extract")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "pack_id": "gov-foia-cui-v1",
        "oracle_version": "foia-oracle-v1",
        "catalog_sha256": ctx.catalog.sha256,
        "package_schema_sha256": ctx.validator.sha256,
        "seed": seed,
        "cohorts": {
            s: [{"cohort": c.index, "agency_code": c.agency, "case_prefix": c.prefix} for c in cs]
            for s, cs in cohorts.items()
        },
        "train_sha256": write_jsonl(out_dir / "train.jsonl", train),
        "calibration_sha256": write_jsonl(out_dir / "calibration.jsonl", cal),
        "sealed_test_sha256": write_jsonl(out_dir / "sealed_test.jsonl", test),
        "counts": {
            "train_total": len(train),
            "calibration_total": len(cal),
            "sealed_test_total": len(test),
            "sealed_test_extractable": len(test_pos),
            "sealed_test_per_doc_type": per_dt,
            "sealed_test_negative": len(test_neg),
            "sealed_test_rows_per_section": rows_hist,
        },
        "sealed_test_negative_reason_codes": neg_codes,
        "verification": {
            "positives_oracle_and_schema_valid": positives,
            "positives_model_target_bound": positives,
            "negatives_exact_stage_a_refusal": negatives,
        },
        "anchor_stats": {
            "scalar_line": ctx.stats.scalar_line,
            "row_primary_fixed_column": ctx.stats.primary,
            "row_fallback_maximal_window": ctx.stats.fallback_window,
            "row_fallback_full_line": ctx.stats.fallback_line,
            "min_anchor_chars": ctx.stats.min_anchor_len,
        },
        "masked_similarity": {
            "mask": "closed-grammar boilerplate removed (headings, column headers, dividers, "
                    "scalar labels, separators); 3-token shingles",
            "minhash_permutations": MINHASH_PERMUTATIONS,
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in sim.items()},
        },
    }
    if token_stats is not None:
        manifest["token_budget_check"] = token_stats
    (out_dir / "pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--tokenizer", type=pathlib.Path, default=None)
    args = parser.parse_args()
    manifest = build_all(args.out_dir, args.seed, args.tokenizer)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
