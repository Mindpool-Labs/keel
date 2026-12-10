#!/usr/bin/env python3
"""Clean-room synthetic pool generator for Keel `healthcare-fhir-v1` (Spec 03 §6.2).

Strictly separate from `tools/fhir_oracle.py` (imports `fhir_oracle` solely to
independently verify every generated extractable item against official HL7 FHIR R4
and confirm every negative item fails closed with its exact `reason_code`).

Produces 30 strictly disjoint synthetic cohorts across:
  - train.jsonl       (20 cohorts): 1,200 items (960 extractable = 320x3 + 240 negative)
  - calibration.jsonl ( 4 cohorts):   208 items (165 extractable =  55x3 +  43 negative)
  - sealed_test.jsonl ( 6 cohorts):   432 items (330 extractable = 110x3 + 102 negative)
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
from decimal import Decimal
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fhir_oracle import (  # noqa: E402
    FhirRefusal,
    OfficialFhirR4Validator,
    TerminologyCatalog,
    compact_json_dumps,
    parse_and_synthesize,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PACK_PATH = REPO_ROOT / "packs" / "healthcare-fhir-v1" / "pack.json"

# 30 strictly disjoint synthetic cohorts (20 train / 4 calibration / 6 sealed test)
TRAIN_COHORTS = [100_000 + i * 10_000 for i in range(20)]
CAL_COHORTS = [400_000 + i * 10_000 for i in range(4)]
TEST_COHORTS = [600_000 + i * 10_000 for i in range(6)]

MONTH_FULL = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_SHORT = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

OBS_STATUS_VARIANTS = ["final", "preliminary", "prelim", "amended", "corrected"]
FLAG_VARIANTS = {
    "N": ["N", "n", "normal", "Normal"],
    "H": ["H", "h", "high", "High"],
    "L": ["L", "l", "low", "Low"],
}
ORDER_STATUS_VARIANTS = ["active", "on-hold", "on hold", "completed", "complete", "draft"]
ORDER_INTENT_VARIANTS = ["order", "plan", "proposal"]
ROUTE_VARIANTS = {
    "PO": ["PO", "po", "oral", "Oral", "by mouth"],
    "IV": ["IV", "iv", "intravenous", "IV infusion"],
    "SQ": ["SQ", "sq", "sc", "subcutaneous"],
    "IM": ["IM", "im", "intramuscular"],
    "IPINHL": ["IPINHL", "ipinhl", "oral inhalation", "Oral Inhalation"],
    "TOPICAL": ["TOPICAL", "topical", "top"],
}
PERIOD_VARIANTS = [
    (4, "h", ["4 h", "4 hr", "4 hrs", "4 hours"]),
    (6, "h", ["6 h", "6 hr", "6 hours"]),
    (8, "h", ["8 h", "8 hr", "8 hours"]),
    (12, "h", ["12 h", "12 hrs", "12 hours"]),
    (24, "h", ["24 h", "24 hours"]),
    (1, "d", ["1 d", "1 day"]),
    (2, "d", ["2 d", "2 days"]),
    (3, "d", ["3 d", "3 days"]),
    (7, "d", ["7 d", "7 days"]),
    (1, "wk", ["1 wk", "1 week"]),
    (2, "wk", ["2 wk", "2 weeks"]),
]
CLIN_STATUS_VARIANTS = ["active", "recurrence", "relapse", "inactive", "remission", "resolved"]
VER_STATUS_NON_REFUTED = ["unconfirmed", "provisional", "differential", "confirmed"]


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


def fmt_decimal(scaled: int, rng: random.Random) -> str:
    """Format an exact non-negative scaled-by-10_000 integer preserving natural clinical precision."""
    whole, frac = divmod(scaled, 10_000)
    if frac == 0:
        if rng.random() < 0.35:
            return f"{whole}.0"
        return str(whole)
    frac_str = f"{frac:04d}".rstrip("0")
    if len(frac_str) == 1 and rng.random() < 0.25:
        frac_str += "0"
    return f"{whole}.{frac_str}"


def _is_valid_anchor(doc: str, span: dict[str, int], anchor: str) -> bool:
    start, end = span["start"], span["end"]
    quote = doc[start:end]
    if not anchor or not quote or len(anchor) > 512:
        return False
    if doc.count(anchor) != 1 or anchor.count(quote) != 1:
        return False
    return doc.find(anchor) + anchor.find(quote) == start


def _line_of_span(doc: str, span: dict[str, int]) -> str:
    start, end = span["start"], span["end"]
    line_start = doc.rfind("\n", 0, start)
    line_start = 0 if line_start == -1 else line_start + 1
    line_end = doc.find("\n", end)
    line_end = len(doc) if line_end == -1 else line_end
    return doc[line_start:line_end]


def make_compact_anchor(
    doc: str,
    span: dict[str, int],
    value: str,
    preferred: str | None = None,
) -> dict[str, str]:
    """Compute a clean, token-aligned unique verbatim anchor window containing `quote` once (<=512 bytes).

    Strategy (never slices mid-token unless no cell-bounded window exists):
    1. If a fixed structural `preferred` window (column-aligned or full header line) is valid, use it.
    2. If `len(quote) >= 3` and `quote` is unique in `doc`, return `anchor = quote`.
    3. If the full containing line is unique in `doc` and contains `quote` once (<=512 bytes),
       return `anchor = line`.
    4. Otherwise, select the MAXIMAL `|`-bounded cell window on the containing line that is unique
       in `doc` and contains `quote` exactly once (avoiding ambiguous tiny fragments like `"2 |"`).
    """
    start, end = span["start"], span["end"]
    quote = doc[start:end]
    assert quote, "empty quote"
    if preferred is not None and _is_valid_anchor(doc, span, preferred):
        return {"value": value, "anchor": preferred, "quote": quote}
    if len(quote) >= 3 and _is_valid_anchor(doc, span, quote):
        return {"value": value, "anchor": quote, "quote": quote}

    line_start = doc.rfind("\n", 0, start)
    line_start = 0 if line_start == -1 else line_start + 1
    line_end = doc.find("\n", end)
    line_end = len(doc) if line_end == -1 else line_end
    line = doc[line_start:line_end]

    if _is_valid_anchor(doc, span, line):
        return {"value": value, "anchor": line, "quote": quote}

    # Maximal cell-boundary-aligned window on the same line (bounded strictly by `|` or line ends).
    bar_positions = [line_start]
    pos = line_start
    while True:
        bar = doc.find("|", pos, line_end)
        if bar == -1:
            break
        bar_positions.append(bar)
        bar_positions.append(bar + 1)
        pos = bar + 1
    bar_positions.append(line_end)

    left_bounds = sorted({p for p in bar_positions if p <= start})
    right_bounds = sorted({p for p in bar_positions if p >= end}, reverse=True)

    best: str | None = None
    for l in left_bounds:
        for r in right_bounds:
            if r - l > 512:
                continue
            cand = doc[l:r].strip(" ")
            if _is_valid_anchor(doc, span, cand):
                if best is None or len(cand) > len(best):
                    best = cand
    if best is not None:
        return {"value": value, "anchor": best, "quote": quote}

    # Rare fallback: safe character-level search within the containing line
    prev_hit = doc.rfind(quote, 0, start)
    min_left = 0 if prev_hit == -1 else prev_hit + 1
    next_hit = doc.find(quote, end)
    max_right = len(doc) if next_hit == -1 else next_hit + len(quote) - 1
    safe_l = max(line_start, min_left)
    safe_r = min(line_end, max_right)
    for l in range(safe_l, start + 1):
        for r in range(safe_r, end - 1, -1):
            if r - l > 512:
                continue
            cand = doc[l:r]
            if _is_valid_anchor(doc, span, cand):
                return {"value": value, "anchor": cand, "quote": quote}
    raise RuntimeError(f"Could not find unique anchor for quote={quote!r} in doc:\n{doc}")


def _col_window(doc: str, left_field: dict[str, Any], right_field: dict[str, Any]) -> str:
    return doc[left_field["span"]["start"]:right_field["span"]["end"]]


def extraction_to_model_target(doc: str, ext: dict[str, Any]) -> dict[str, Any]:
    dt = ext["doc_type"]
    if dt == "lab_result_panel":
        m = {
            "doc_type": dt,
            "patient_ref": make_compact_anchor(
                doc, ext["patient_ref"]["span"], ext["patient_ref"]["value"],
                preferred=_col_window(doc, ext["patient_ref"], ext["patient_ref"]),
            ),
            "panel_id": make_compact_anchor(
                doc, ext["panel_id"]["span"], ext["panel_id"]["value"],
                preferred=_col_window(doc, ext["panel_id"], ext["panel_id"]),
            ),
            "collected_at": make_compact_anchor(
                doc, ext["collected_at"]["span"], ext["collected_at"]["value"],
                preferred=_col_window(doc, ext["collected_at"], ext["collected_at"]),
            ),
            "observation_status": make_compact_anchor(
                doc, ext["observation_status"]["span"], ext["observation_status"]["value"],
                preferred=_line_of_span(doc, ext["observation_status"]["span"]),
            ),
            "results": [
                {
                    "loinc_code": make_compact_anchor(
                        doc, r["loinc_code"]["span"], r["loinc_code"]["value"],
                        preferred=_col_window(doc, r["loinc_code"], r["loinc_code"]),
                    ),
                    "value": make_compact_anchor(
                        doc, r["value"]["span"], r["value"]["value"],
                        preferred=_col_window(doc, r["value"], r["unit"]),
                    ),
                    "unit": make_compact_anchor(
                        doc, r["unit"]["span"], r["unit"]["value"],
                        preferred=_col_window(doc, r["loinc_code"], r["unit"]),
                    ),
                    "ref_low": make_compact_anchor(
                        doc, r["ref_low"]["span"], r["ref_low"]["value"],
                        preferred=_col_window(doc, r["unit"], r["ref_low"]),
                    ),
                    "ref_high": make_compact_anchor(
                        doc, r["ref_high"]["span"], r["ref_high"]["value"],
                        preferred=_col_window(doc, r["unit"], r["ref_high"]),
                    ),
                    "flag": make_compact_anchor(
                        doc, r["flag"]["span"], r["flag"]["value"],
                        preferred=_col_window(doc, r["ref_low"], r["flag"]),
                    ),
                }
                for r in ext["results"]
            ],
        }
    elif dt == "medication_order":
        m = {
            "doc_type": dt,
            "patient_ref": make_compact_anchor(
                doc, ext["patient_ref"]["span"], ext["patient_ref"]["value"],
                preferred=_col_window(doc, ext["patient_ref"], ext["patient_ref"]),
            ),
            "order_id": make_compact_anchor(
                doc, ext["order_id"]["span"], ext["order_id"]["value"],
                preferred=_col_window(doc, ext["order_id"], ext["order_id"]),
            ),
            "authored_on": make_compact_anchor(
                doc, ext["authored_on"]["span"], ext["authored_on"]["value"],
                preferred=_col_window(doc, ext["authored_on"], ext["authored_on"]),
            ),
            "order_status": make_compact_anchor(
                doc, ext["order_status"]["span"], ext["order_status"]["value"],
                preferred=_line_of_span(doc, ext["order_status"]["span"]),
            ),
            "order_intent": make_compact_anchor(
                doc, ext["order_intent"]["span"], ext["order_intent"]["value"],
                preferred=_line_of_span(doc, ext["order_intent"]["span"]),
            ),
            "medications": [
                {
                    "rxnorm_code": make_compact_anchor(
                        doc, r["rxnorm_code"]["span"], r["rxnorm_code"]["value"],
                        preferred=_col_window(doc, r["rxnorm_code"], r["dose"]),
                    ),
                    "dose": make_compact_anchor(
                        doc, r["dose"]["span"], r["dose"]["value"],
                        preferred=_col_window(doc, r["dose"], r["route"]),
                    ),
                    "unit": make_compact_anchor(
                        doc, r["unit"]["span"], r["unit"]["value"],
                        preferred=_col_window(doc, r["rxnorm_code"], r["unit"]),
                    ),
                    "route": make_compact_anchor(
                        doc, r["route"]["span"], r["route"]["value"],
                        preferred=_col_window(doc, r["rxnorm_code"], r["route"]),
                    ),
                    "frequency": make_compact_anchor(
                        doc, r["frequency"]["span"], r["frequency"]["value"],
                        preferred=_col_window(doc, r["unit"], r["frequency"]),
                    ),
                    "period": make_compact_anchor(
                        doc, r["period"]["span"], r["period"]["value"],
                        preferred=_col_window(doc, r["rxnorm_code"], r["period"]),
                    ),
                }
                for r in ext["medications"]
            ],
        }
    else:
        m = {
            "doc_type": dt,
            "patient_ref": make_compact_anchor(
                doc, ext["patient_ref"]["span"], ext["patient_ref"]["value"],
                preferred=_col_window(doc, ext["patient_ref"], ext["patient_ref"]),
            ),
            "list_id": make_compact_anchor(
                doc, ext["list_id"]["span"], ext["list_id"]["value"],
                preferred=_col_window(doc, ext["list_id"], ext["list_id"]),
            ),
            "recorded_date": make_compact_anchor(
                doc, ext["recorded_date"]["span"], ext["recorded_date"]["value"],
                preferred=_line_of_span(doc, ext["recorded_date"]["span"]),
            ),
            "conditions": [
                {
                    "icd10_code": make_compact_anchor(
                        doc, r["icd10_code"]["span"], r["icd10_code"]["value"],
                        preferred=_col_window(doc, r["icd10_code"], r["icd10_code"]),
                    ),
                    "clinical_status": make_compact_anchor(
                        doc, r["clinical_status"]["span"], r["clinical_status"]["value"],
                        preferred=_col_window(doc, r["icd10_code"], r["clinical_status"]),
                    ),
                    "verification_status": make_compact_anchor(
                        doc, r["verification_status"]["span"], r["verification_status"]["value"],
                        preferred=_col_window(doc, r["icd10_code"], r["verification_status"]),
                    ),
                    "onset_date": make_compact_anchor(
                        doc, r["onset_date"]["span"], r["onset_date"]["value"],
                        preferred=_col_window(doc, r["icd10_code"], r["onset_date"]),
                    ),
                }
                for r in ext["conditions"]
            ],
        }
    return {"status": "extract", "extraction": m}


def render_section(
    heading_name: str,
    headers: list[str],
    rows: list[list[str]],
    rng: random.Random,
) -> str:
    h_style = rng.randint(0, 2)
    if h_style == 0:
        heading = f"{heading_name}:"
    elif h_style == 1:
        heading = f"[{heading_name}]"
    else:
        heading = f"## {heading_name}"

    if rng.random() < 0.55:
        # Layout A: pipe table
        lines = [heading, "| " + " | ".join(headers) + " |"]
        if rng.random() < 0.75:
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
    # Layout B: bulleted rows
    lines = [heading]
    for row in rows:
        lines.append("- " + " | ".join(row))
    return "\n".join(lines)


def split_date_window(split: str) -> tuple[datetime.date, int]:
    if split == "train":
        return datetime.date(2020, 1, 1), 1400  # 2020..2023
    if split == "calibration":
        return datetime.date(2024, 1, 1), 350   # 2024
    return datetime.date(2025, 1, 1), 540       # 2025..2026


def build_lab_item(
    rng: random.Random,
    catalog: TerminologyCatalog,
    r4: OfficialFhirR4Validator,
    split: str,
    cohort: int,
    idx: int,
) -> dict[str, Any]:
    pt_digits = cohort + idx * 7 + rng.randint(1, 5)
    pnl_digits = cohort * 10 + idx * 11 + rng.randint(1, 9)
    pt_str = f"Patient/PT-{pt_digits}" if rng.random() < 0.4 else f"PT-{pt_digits}"
    pnl_str = f"PNL-{pnl_digits}"

    base_d, span_d = split_date_window(split)
    d = base_d + datetime.timedelta(days=rng.randint(0, span_d))
    ts = f"{d.year:04d}-{d.month:02d}-{d.day:02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z"
    status = rng.choice(OBS_STATUS_VARIANTS)

    scalars = [
        f"{rng.choice(['Patient Ref', 'Patient ID'])}: {pt_str}",
        f"Panel ID: {pnl_str}",
        f"{rng.choice(['Collected At', 'Collection Time'])}: {ts}",
        f"{rng.choice(['Observation Status', 'Status'])}: {status}",
    ]
    rng.shuffle(scalars)

    n_rows = rng.randint(1, 4)
    loinc_entries = rng.sample(list(catalog.loinc.values()), n_rows)
    rows: list[list[str]] = []
    for entry in loinc_entries:
        lo_bound = entry["min_scaled"]
        hi_bound = entry["max_scaled"]
        span = hi_bound - lo_bound
        # Choose a clean reference interval strictly inside [lo_bound, hi_bound]
        ref_lo = lo_bound + max(100, (span * rng.randint(12, 30)) // 100)
        ref_hi = lo_bound + max(ref_lo - lo_bound + 100, (span * rng.randint(45, 72)) // 100)
        ref_hi = min(ref_hi, hi_bound - 100)
        if ref_lo >= ref_hi:
            ref_lo = lo_bound + max(1, span // 4)
            ref_hi = lo_bound + max(2, (3 * span) // 4)
        # Round to clean steps for readable values
        mode = rng.choice(["N", "N", "H", "L"])
        if mode == "L" and ref_lo > lo_bound:
            val = rng.randint(lo_bound, ref_lo - 1)
            flag_key = "L"
        elif mode == "H" and ref_hi < hi_bound:
            val = rng.randint(ref_hi + 1, hi_bound)
            flag_key = "H"
        else:
            val = rng.randint(ref_lo, ref_hi)
            flag_key = "N"
        # Round values to 0.1 or 0.01 most of the time, occasionally exact 0.0001
        if rng.random() < 0.85:
            ref_lo = max(lo_bound, (ref_lo // 1000) * 1000)
            ref_hi = min(hi_bound, max(ref_lo + 1000, (ref_hi // 1000) * 1000))
            if flag_key == "L":
                val = max(lo_bound, min(ref_lo - 100, (val // 1000) * 1000))
                if val >= ref_lo:
                    val = ref_lo - 1
            elif flag_key == "H":
                val = min(hi_bound, max(ref_hi + 100, (val // 1000) * 1000))
                if val <= ref_hi:
                    val = ref_hi + 1
            else:
                val = max(ref_lo, min(ref_hi, (val // 1000) * 1000))
        unit_choices = [entry["ucum_unit"]] + list(entry["unit_synonyms"])
        unit = rng.choice(unit_choices)
        rows.append([
            entry["code"],
            fmt_decimal(val, rng),
            unit,
            fmt_decimal(ref_lo, rng),
            fmt_decimal(ref_hi, rng),
            rng.choice(FLAG_VARIANTS[flag_key]),
        ])

    sec = render_section("Results", ["LOINC Code", "Value", "Unit", "Ref Low", "Ref High", "Flag"], rows, rng)
    doc = "\n".join(scalars) + "\n\n" + sec + "\n"
    ext, bundle, _ = parse_and_synthesize("lab_result_panel", doc, catalog)
    bundle_json = compact_json_dumps(bundle)
    assert not r4.validate_bundle_json(bundle_json.encode("utf-8"))
    target = extraction_to_model_target(doc, ext)
    return {
        "case_id": f"fhir-{split}-lab-{idx:04d}",
        "doc_type": "lab_result_panel",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": target,
        "oracle_extraction_json": compact_json_dumps(ext),
        "oracle_fhir_bundle_json": bundle_json,
    }


def build_med_item(
    rng: random.Random,
    catalog: TerminologyCatalog,
    r4: OfficialFhirR4Validator,
    split: str,
    cohort: int,
    idx: int,
) -> dict[str, Any]:
    pt_digits = cohort + idx * 13 + rng.randint(1, 5)
    ord_digits = cohort * 10 + idx * 17 + rng.randint(1, 9)
    pt_str = f"Patient/PT-{pt_digits}" if rng.random() < 0.4 else f"PT-{pt_digits}"
    ord_str = f"ORD-{ord_digits}"

    base_d, span_d = split_date_window(split)
    d = base_d + datetime.timedelta(days=rng.randint(0, span_d))
    date_str = fmt_date(d, rng.randint(0, 4))

    scalars = [
        f"{rng.choice(['Patient Ref', 'Patient ID'])}: {pt_str}",
        f"{rng.choice(['Order ID', 'Prescription ID'])}: {ord_str}",
        f"{rng.choice(['Authored On', 'Order Date'])}: {date_str}",
        f"{rng.choice(['Order Status', 'Status'])}: {rng.choice(ORDER_STATUS_VARIANTS)}",
        f"{rng.choice(['Order Intent', 'Intent'])}: {rng.choice(ORDER_INTENT_VARIANTS)}",
    ]
    rng.shuffle(scalars)

    n_rows = rng.randint(1, 4)
    rx_entries = rng.sample(list(catalog.rxnorm_active.values()), n_rows)
    rows: list[list[str]] = []
    for entry in rx_entries:
        min_s = entry["min_single_scaled"]
        max_s = entry["max_single_scaled"]
        max_d = entry["max_daily_scaled"]
        # Pick a valid (dose, frequency, period) satisfying nominal daily & single-period cap
        chosen = None
        for _ in range(30):
            pval, punit, pvariants = rng.choice(PERIOD_VARIANTS)
            phours = pval * (1 if punit == "h" else (24 if punit == "d" else 168))
            win = min(phours, 24)
            freq = rng.randint(1, 4)
            # dose * freq * 24 <= max_d * win => dose <= (max_d * win) // (freq * 24)
            cap = min(max_s, (max_d * win) // (freq * 24))
            if cap >= min_s:
                if cap == min_s:
                    dose = min_s
                else:
                    raw_d = rng.randint(min_s, cap)
                    # Snap to clean multiples of 0.5 or 1.0 when possible
                    if cap - min_s >= 10_000:
                        snapped = (raw_d // 5_000) * 5_000
                        dose = snapped if min_s <= snapped <= cap else min_s
                    else:
                        dose = raw_d
                chosen = (dose, freq, rng.choice(pvariants))
                break
        if chosen is None:
            chosen = (min_s, 1, "1 d")
        dose, freq, period_str = chosen
        unit_choices = [entry["ucum_unit"]] + list(entry["unit_synonyms"])
        unit = rng.choice(unit_choices)
        route_canon = rng.choice(entry["allowed_routes"])
        route_str = rng.choice(ROUTE_VARIANTS[route_canon])
        rows.append([
            entry["code"],
            fmt_decimal(dose, rng),
            unit,
            route_str,
            str(freq),
            period_str,
        ])

    sec = render_section(
        "Medications",
        ["RxNorm Code", "Dose", "Unit", "Route", "Frequency", "Period"],
        rows,
        rng,
    )
    doc = "\n".join(scalars) + "\n\n" + sec + "\n"
    ext, bundle, _ = parse_and_synthesize("medication_order", doc, catalog)
    bundle_json = compact_json_dumps(bundle)
    assert not r4.validate_bundle_json(bundle_json.encode("utf-8"))
    target = extraction_to_model_target(doc, ext)
    return {
        "case_id": f"fhir-{split}-med-{idx:04d}",
        "doc_type": "medication_order",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": target,
        "oracle_extraction_json": compact_json_dumps(ext),
        "oracle_fhir_bundle_json": bundle_json,
    }


def build_problem_item(
    rng: random.Random,
    catalog: TerminologyCatalog,
    r4: OfficialFhirR4Validator,
    split: str,
    cohort: int,
    idx: int,
) -> dict[str, Any]:
    pt_digits = cohort + idx * 19 + rng.randint(1, 5)
    lst_digits = cohort * 10 + idx * 23 + rng.randint(1, 9)
    pt_str = f"Patient/PT-{pt_digits}" if rng.random() < 0.4 else f"PT-{pt_digits}"
    lst_str = f"LST-{lst_digits}"

    base_d, span_d = split_date_window(split)
    recorded = base_d + datetime.timedelta(days=rng.randint(30, span_d))
    rec_str = fmt_date(recorded, rng.randint(0, 4))

    scalars = [
        f"{rng.choice(['Patient Ref', 'Patient ID'])}: {pt_str}",
        f"{rng.choice(['List ID', 'Problem List ID'])}: {lst_str}",
        f"{rng.choice(['Recorded Date', 'Document Date'])}: {rec_str}",
    ]
    rng.shuffle(scalars)

    n_rows = rng.randint(1, 4)
    icd_entries = rng.sample(list(catalog.icd10_active.values()), n_rows)
    rows: list[list[str]] = []
    for entry in icd_entries:
        if rng.random() < 0.15:
            ver = "refuted"
            clin = rng.choice(["inactive", "resolved"])
        else:
            ver = rng.choice(VER_STATUS_NON_REFUTED)
            clin = rng.choice(CLIN_STATUS_VARIANTS)
        onset = recorded - datetime.timedelta(days=rng.randint(0, 1200))
        onset_str = fmt_date(onset, rng.randint(0, 4))
        rows.append([entry["code"], clin, ver, onset_str])

    sec = render_section(
        "Conditions",
        ["ICD-10-CM Code", "Clinical Status", "Verification Status", "Onset Date"],
        rows,
        rng,
    )
    doc = "\n".join(scalars) + "\n\n" + sec + "\n"
    ext, bundle, _ = parse_and_synthesize("problem_list", doc, catalog)
    bundle_json = compact_json_dumps(bundle)
    assert not r4.validate_bundle_json(bundle_json.encode("utf-8"))
    target = extraction_to_model_target(doc, ext)
    return {
        "case_id": f"fhir-{split}-prob-{idx:04d}",
        "doc_type": "problem_list",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": target,
        "oracle_extraction_json": compact_json_dumps(ext),
        "oracle_fhir_bundle_json": bundle_json,
    }


def build_negative_item(
    rng: random.Random,
    catalog: TerminologyCatalog,
    split: str,
    cohort: int,
    idx: int,
) -> dict[str, Any]:
    pt_digits = cohort + idx * 29 + 3
    rec_digits = cohort * 10 + idx * 31 + 7
    kind = idx % 17

    if kind == 0:
        doc_type = "lab_result_panel"
        doc = (
            f"Patient Name: Synthetic Person\nPatient Ref: PT-{pt_digits}\n"
            f"Panel ID: PNL-{rec_digits}\nCollected At: 2025-05-01T10:00:00Z\n"
            f"Observation Status: final\n\nResults:\n- 718-7 | 13.5 | g/dL | 12.0 | 16.0 | N\n"
        )
        expected = "identifier_detected"
    elif kind == 1:
        doc_type = "problem_list"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nList ID: LST-{rec_digits}\n"
            f"Recorded Date: 2025-06-01\nNote: 123-45-{1000 + (idx % 8999)}\n\n"
            f"Conditions:\n- I10 | active | confirmed | 2024-01-01\n"
        )
        expected = "identifier_detected"
    elif kind == 2:
        doc_type = "medication_order"
        doc = (
            f"Patient Ref: PT-ALPHA{idx:03d}\nOrder ID: ORD-{rec_digits}\n"
            f"Authored On: 2025-05-01\nOrder Status: active\nOrder Intent: order\n\n"
            f"Medications:\n- 6809 | 500 | mg | PO | 2 | 1 d\n"
        )
        expected = "invalid_patient_ref"
    elif kind == 3:
        doc_type = "lab_result_panel"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nPanel ID: PNL-{rec_digits}\n"
            f"Collected At: 2025-05-01T10:00:00Z\nObservation Status: final\n\nResults:\n"
            f"- 99999-9 | 13.5 | g/dL | 12.0 | 16.0 | N\n"
        )
        expected = "unknown_terminology_code"
    elif kind == 4:
        doc_type = "medication_order"
        retired = sorted(catalog.rxnorm_retired)[idx % len(catalog.rxnorm_retired)]
        doc = (
            f"Patient Ref: PT-{pt_digits}\nOrder ID: ORD-{rec_digits}\n"
            f"Authored On: 2025-05-01\nOrder Status: active\nOrder Intent: order\n\n"
            f"Medications:\n- {retired} | 10 | mg | PO | 1 | 1 d\n"
        )
        expected = "retired_terminology_code"
    elif kind == 5:
        doc_type = "problem_list"
        non_b = sorted(catalog.icd10_non_billable)[idx % len(catalog.icd10_non_billable)]
        doc = (
            f"Patient Ref: PT-{pt_digits}\nList ID: LST-{rec_digits}\n"
            f"Recorded Date: 2025-05-01\n\nConditions:\n"
            f"- {non_b} | active | confirmed | 2024-01-01\n"
        )
        expected = "non_billable_icd10_code"
    elif kind == 6:
        doc_type = "medication_order"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nOrder ID: ORD-{rec_digits}\n"
            f"Authored On: 2025-05-01\nOrder Status: active\nOrder Intent: order\n\n"
            f"Medications:\n- 6809 | 500 | Mg | PO | 2 | 1 d\n"
        )
        expected = "unit_mismatch"
    elif kind == 7:
        doc_type = "lab_result_panel"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nPanel ID: PNL-{rec_digits}\n"
            f"Collected At: 2025-05-01T10:00:00Z\nObservation Status: final\n\nResults:\n"
            f"- 718-7 | 14.0 | g/dL | 12.0 | 16.0 | H\n"
        )
        expected = "interpretation_mismatch"
    elif kind == 8:
        doc_type = "lab_result_panel"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nPanel ID: PNL-{rec_digits}\n"
            f"Collected At: 2025-05-01T10:00:00Z\nObservation Status: final\n\nResults:\n"
            f"- 718-7 | 14.0 | g/dL | 16.0 | 12.0 | N\n"
        )
        expected = "reference_range_invalid"
    elif kind == 9:
        doc_type = "lab_result_panel"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nPanel ID: PNL-{rec_digits}\n"
            f"Collected At: 2025-05-01T10:00:00Z\nObservation Status: final\n\nResults:\n"
            f"- 718-7 | 45.0 | g/dL | 12.0 | 16.0 | H\n"
        )
        expected = "value_out_of_bounds"
    elif kind == 10:
        doc_type = "medication_order"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nOrder ID: ORD-{rec_digits}\n"
            f"Authored On: 2025-05-01\nOrder Status: active\nOrder Intent: order\n\n"
            f"Medications:\n- 83367 | 80 | mg | PO | 6 | 1 wk\n"
        )
        expected = "daily_dose_exceeded"
    elif kind == 11:
        doc_type = "medication_order"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nOrder ID: ORD-{rec_digits}\n"
            f"Authored On: 2025-05-01\nOrder Status: active\nOrder Intent: order\n\n"
            f"Medications:\n- 6809 | 500 | mg | IV | 2 | 1 d\n"
        )
        expected = "route_not_allowed"
    elif kind == 12:
        doc_type = "medication_order"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nOrder ID: ORD-{rec_digits}\n"
            f"Authored On: 2025-05-01\nOrder Status: active\nOrder Intent: order\n\n"
            f"Medications:\n- 435 | 90 | mcg | inhalation | 2 | 1 d\n"
        )
        expected = "invalid_enum"
    elif kind == 13:
        doc_type = "problem_list"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nList ID: LST-{rec_digits}\n"
            f"Recorded Date: 2025-05-01\n\nConditions:\n"
            f"- I10 | inactive | entered-in-error | 2024-01-01\n"
        )
        expected = "entered_in_error_status"
    elif kind == 14:
        doc_type = "problem_list"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nList ID: LST-{rec_digits}\n"
            f"Recorded Date: 2025-05-01\n\nConditions:\n"
            f"- I10 | active | refuted | 2024-01-01\n"
        )
        expected = "clinical_status_conflict"
    elif kind == 15:
        doc_type = "problem_list"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nList ID: LST-{rec_digits}\n"
            f"Recorded Date: 2025-05-01\n\nConditions:\n"
            f"- I10 | active | confirmed | 2025-06-01\n"
        )
        expected = "date_order_invalid"
    else:
        doc_type = "lab_result_panel"
        doc = (
            f"Patient Ref: PT-{pt_digits}\nPanel ID: PNL-{rec_digits}\n"
            f"Collected At: 2025-05-01T10:00:00Z\nObservation Status: final\n\nResults:\n"
            f"- 718-7 | 13.0 | g/dL | 12.0 | 16.0 | N\n"
            f"- 718-7 | 14.0 | g/dL | 12.0 | 16.0 | N\n"
        )
        expected = "duplicate_terminology_code"

    try:
        parse_and_synthesize(doc_type, doc, catalog)
    except FhirRefusal as exc:
        assert exc.reason_code == expected, (
            f"negative kind={kind}: expected {expected}, got {exc.reason_code}"
        )
    else:
        raise AssertionError(f"negative kind={kind} unexpectedly succeeded!")

    return {
        "case_id": f"fhir-{split}-neg-{idx:04d}",
        "doc_type": doc_type,
        "document_text": doc,
        "expected_status": "refuse",
        "expected_reason_code": expected,
        "model_target": {"status": "abstain", "reason_code": "model_abstained"},
    }


def clinical_content_jaccard(docs_a: list[str], docs_b: list[str]) -> float:
    """Compute max pairwise 3-gram Jaccard over clinical content rows across two splits."""
    def shingles(doc: str) -> set[str]:
        # Strip structural boilerplate headers and keep clinical row + ID/date tokens
        toks = []
        for line in doc.splitlines():
            s = line.strip()
            if not s or s.startswith("##") or s.startswith("[") or s.endswith(":"):
                continue
            if s.startswith("| LOINC") or s.startswith("| RxNorm") or s.startswith("| ICD-10"):
                continue
            if s.startswith("| ---"):
                continue
            toks.extend(re.findall(r"[A-Za-z0-9./-]+", s.lower()))
        if len(toks) < 3:
            return set(toks)
        return {" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)}

    sets_a = [shingles(d) for d in docs_a[:80]]
    sets_b = [shingles(d) for d in docs_b[:80]]
    max_j = 0.0
    for sa in sets_a:
        for sb in sets_b:
            union = len(sa | sb)
            if union:
                j = len(sa & sb) / union
                if j > max_j:
                    max_j = j
    return max_j


def check_token_budgets(
    items: list[dict[str, Any]],
    tokenizer_path: pathlib.Path,
) -> dict[str, int]:
    from tokenizers import Tokenizer

    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    sys_prompt = pack["system_prompt"]
    max_in = pack["max_input_tokens"]
    max_out = pack["max_output_tokens"]
    tok = Tokenizer.from_file(str(tokenizer_path))

    peak_in = 0
    peak_out = 0
    for item in items:
        if item["expected_status"] != "extract":
            continue
        prompt_text = (
            f"<|turn>system\n{sys_prompt}<turn|>\n"
            f"<|turn>user\ndoc_type: {item['doc_type']}\n"
            f"document:\n{item['document_text']}<turn|>\n<|turn>model\n"
        )
        target_text = json.dumps(item["model_target"], separators=(",", ":"), ensure_ascii=False)
        n_in = len(tok.encode(prompt_text, add_special_tokens=True).ids)
        n_out = len(tok.encode(target_text, add_special_tokens=False).ids)
        peak_in = max(peak_in, n_in)
        peak_out = max(peak_out, n_out)
        if n_in > max_in:
            raise RuntimeError(f"{item['case_id']} input tokens {n_in} > max_input_tokens {max_in}")
        if n_out > max_out:
            raise RuntimeError(f"{item['case_id']} output tokens {n_out} > max_output_tokens {max_out}")
    return {"peak_input_tokens": peak_in, "peak_output_tokens": peak_out}


def write_jsonl(path: pathlib.Path, items: list[dict[str, Any]]) -> str:
    data = "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"
    raw = data.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def generate_split(
    catalog: TerminologyCatalog,
    r4: OfficialFhirR4Validator,
    split: str,
    cohorts: list[int],
    n_per_doc_type: int,
    n_negative: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_per_doc_type):
        items.append(build_lab_item(rng, catalog, r4, split, cohorts[(i * 3) % len(cohorts)], i))
        items.append(build_med_item(rng, catalog, r4, split, cohorts[(i * 3 + 1) % len(cohorts)], i))
        items.append(build_problem_item(rng, catalog, r4, split, cohorts[(i * 3 + 2) % len(cohorts)], i))
    for i in range(n_negative):
        items.append(build_negative_item(rng, catalog, split, cohorts[i % len(cohorts)], i))
    return items


def build_all(
    out_dir: pathlib.Path,
    seed: int = 20260410,
    tokenizer_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = TerminologyCatalog.load()
    r4 = OfficialFhirR4Validator()

    assert len(set(TRAIN_COHORTS) | set(CAL_COHORTS) | set(TEST_COHORTS)) == 30

    train = generate_split(catalog, r4, "train", TRAIN_COHORTS, 320, 240, seed)
    cal = generate_split(catalog, r4, "calibration", CAL_COHORTS, 55, 43, seed + 1)
    test = generate_split(catalog, r4, "sealed_test", TEST_COHORTS, 110, 102, seed + 2)

    assert len(train) == 1200
    assert len(cal) == 208
    assert len(test) == 432

    train_docs = [x["document_text"] for x in train if x["expected_status"] == "extract"]
    cal_docs = [x["document_text"] for x in cal if x["expected_status"] == "extract"]
    test_docs = [x["document_text"] for x in test if x["expected_status"] == "extract"]

    max_j = max(
        clinical_content_jaccard(train_docs, cal_docs),
        clinical_content_jaccard(train_docs, test_docs),
        clinical_content_jaccard(cal_docs, test_docs),
    )
    if max_j >= 0.25:
        raise RuntimeError(f"Cross-split clinical content Jaccard too high: {max_j:.4f} >= 0.25")

    token_stats: dict[str, int] | None = None
    if tokenizer_path is not None:
        token_stats = check_token_budgets(train + cal + test, tokenizer_path)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "pack_id": "healthcare-fhir-v1",
        "terminology_sha256": catalog.sha256,
        "seed": seed,
        "train_sha256": write_jsonl(out_dir / "train.jsonl", train),
        "calibration_sha256": write_jsonl(out_dir / "calibration.jsonl", cal),
        "sealed_test_sha256": write_jsonl(out_dir / "sealed_test.jsonl", test),
        "counts": {
            "train_total": len(train),
            "calibration_total": len(cal),
            "sealed_test_extractable": 330,
            "sealed_test_per_doc_type": 110,
            "sealed_test_negative": 102,
            "sealed_test_total": len(test),
        },
        "max_cross_split_jaccard": round(max_j, 4),
    }
    if token_stats is not None:
        manifest["token_budget_check"] = token_stats

    (out_dir / "pool_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=20260411)
    parser.add_argument("--tokenizer", type=pathlib.Path, default=None)
    args = parser.parse_args()
    manifest = build_all(args.out_dir, args.seed, args.tokenizer)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
