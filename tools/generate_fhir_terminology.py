#!/usr/bin/env python3
"""Verify packs/healthcare-fhir-v1/terminology-v1.json and generate crates/keel-fhir/src/terminology_data.rs.

Zero proprietary licensed terminologies (no SNOMED CT, no AMA CPT).
All entries are verified against:
  - Official HL7 FHIR R4 v3-codesystems.json (CC0 / Public Domain)
  - Official US Public Domain CDC FY2025 ICD-10-CM Order File (billable flag 1 vs 0 + official description)
  - LOINC Mod-10 check digits and pinned NLM ClinicalTables / RxNav reference metadata
  - Closed independently verified same-scale APPROVED_UCUM_ALIASES table
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TERMINOLOGY_JSON = REPO_ROOT / "packs" / "healthcare-fhir-v1" / "terminology-v1.json"
DEFAULT_RUST_OUT = REPO_ROOT / "crates" / "keel-fhir" / "src" / "terminology_data.rs"

EXPECTED_V3_CODESYSTEMS_SHA256 = "b9e75b6586b61843042e543280a91adc1bdd4d8a2df3427e30fa5f404b004646"
EXPECTED_ICD10_ORDER_2025_SHA256 = "88ec3c01a58a2d4ee14b670550197b437a2cfbb7a1097fad0848e0e2690f9b13"

# Closed, independently verified same-scale UCUM alias table (case-sensitive byte-for-byte).
# Any synonym outside this exact map (e.g., "g" -> "mg") MUST fail generator verification.
APPROVED_UCUM_ALIASES: dict[str, str] = {
    "mcg": "ug",
    "K/uL": "10*3/uL",
    "mIU/L": "m[IU]/L",
    "INR": "{INR}",
    "units": "[IU]",
}

ALLOWED_HL7_ROUTES: tuple[str, ...] = ("IM", "IPINHL", "IV", "PO", "SQ", "TOPICAL")
ALLOWED_HL7_INTERPRETATIONS: tuple[str, ...] = ("H", "L", "N")

DECIMAL_RE = re.compile(r"^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$")
LOINC_RE = re.compile(r"^([0-9]+)-([0-9])$")
RXNORM_RE = re.compile(r"^[1-9][0-9]{0,9}$")
ICD10_RE = re.compile(r"^[A-TV-Z][0-9][0-9AB](\.[0-9A-TV-Z]{1,4})?$")

SCALE = 10_000
MAX_SCALED = 99_999_999_999


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def parse_scaled_10000(lexeme: str) -> int:
    if not isinstance(lexeme, str) or not DECIMAL_RE.fullmatch(lexeme):
        raise ValueError(f"invalid decimal lexeme: {lexeme!r}")
    d = Decimal(lexeme)
    scaled = int(d * SCALE)
    if Decimal(scaled) != d * SCALE:
        raise ValueError(f"non-exact decimal scaling: {lexeme!r}")
    return scaled


def loinc_mod10_valid(code: str) -> bool:
    m = LOINC_RE.fullmatch(code)
    if not m:
        return False
    digits, check = m.group(1), int(m.group(2))
    s = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 0:
            v = d * 2
            s += (v // 10) + (v % 10)
        else:
            s += d
    return ((10 - (s % 10)) % 10) == check


def require_printable_ascii(text: str, label: str) -> None:
    if not isinstance(text, str) or not text:
        raise ValueError(f"{label} must be non-empty string")
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code > 0x7E:
            raise ValueError(f"{label} contains non-printable-ASCII byte: {text!r}")


def collect_v3_codes(concepts: list[dict[str, Any]], out: set[str]) -> None:
    for item in concepts:
        code = item.get("code")
        if isinstance(code, str):
            out.add(code)
        sub = item.get("concept")
        if isinstance(sub, list):
            collect_v3_codes(sub, out)


def verify_v3_codesystems(v3_path: Path) -> None:
    raw = v3_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_V3_CODESYSTEMS_SHA256:
        raise ValueError(
            f"v3-codesystems.json SHA-256 mismatch: got {digest}, expected {EXPECTED_V3_CODESYSTEMS_SHA256}"
        )
    bundle = json.loads(raw.decode("utf-8"))
    route_codes: set[str] = set()
    interp_codes: set[str] = set()
    for entry in bundle.get("entry", []):
        res = entry.get("resource", {})
        url = res.get("url", "")
        if url == "http://terminology.hl7.org/CodeSystem/v3-RouteOfAdministration":
            collect_v3_codes(res.get("concept", []), route_codes)
        elif url == "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation":
            collect_v3_codes(res.get("concept", []), interp_codes)
    for code in ALLOWED_HL7_ROUTES:
        if code not in route_codes:
            raise ValueError(f"route code {code!r} missing from official HL7 v3-RouteOfAdministration")
    for code in ALLOWED_HL7_INTERPRETATIONS:
        if code not in interp_codes:
            raise ValueError(
                f"interpretation code {code!r} missing from official HL7 v3-ObservationInterpretation"
            )


def verify_icd10_order_file(order_path: Path, data: dict[str, Any]) -> None:
    raw = order_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_ICD10_ORDER_2025_SHA256:
        raise ValueError(
            f"icd10cm-order-2025.txt SHA-256 mismatch: got {digest}, expected {EXPECTED_ICD10_ORDER_2025_SHA256}"
        )
    by_code: dict[str, tuple[str, str]] = {}
    for line in raw.decode("utf-8").splitlines():
        if len(line) < 78:
            continue
        raw_code = line[6:13].strip()
        billable = line[14:15]
        long_desc = line[77:].strip()
        dotted = raw_code if len(raw_code) <= 3 else f"{raw_code[:3]}.{raw_code[3:]}"
        by_code[dotted] = (billable, long_desc)

    for entry in data["active_icd10_codes"]:
        code = entry["code"]
        if code not in by_code:
            raise ValueError(f"active ICD-10-CM code {code!r} missing from CDC order file")
        flag, desc = by_code[code]
        if flag != "1":
            raise ValueError(f"active ICD-10-CM code {code!r} is NOT billable (flag={flag!r})")
        if entry["display"] != desc:
            raise ValueError(
                f"active ICD-10-CM code {code!r} display mismatch: {entry['display']!r} != {desc!r}"
            )

    for entry in data["non_billable_icd10_headers"]:
        code = entry["code"]
        if code not in by_code:
            raise ValueError(f"non-billable ICD-10-CM code {code!r} missing from CDC order file")
        flag, desc = by_code[code]
        if flag != "0":
            raise ValueError(f"non-billable ICD-10-CM code {code!r} IS billable (flag={flag!r})")
        if entry["display"] != desc:
            raise ValueError(
                f"non-billable ICD-10-CM code {code!r} display mismatch: {entry['display']!r} != {desc!r}"
            )


def verify_nlm_reference(nlm_ref_path: Path, data: dict[str, Any]) -> None:
    ref = json.loads(nlm_ref_path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    loinc_map = {item["code"]: item["display"] for item in ref["loinc"]}
    rx_active_map = {item["code"]: (item["display"], item["tty"]) for item in ref["rxnorm_active"]}
    rx_retired_map = {item["code"]: (item["display"], item["status"]) for item in ref["rxnorm_retired"]}

    for entry in data["active_loinc_codes"]:
        code = entry["code"]
        if code not in loinc_map:
            raise ValueError(f"LOINC {code!r} missing from pinned NLM reference")
        if entry["display"] != loinc_map[code]:
            raise ValueError(
                f"LOINC {code!r} display mismatch: {entry['display']!r} != {loinc_map[code]!r}"
            )

    for entry in data["active_rxnorm_codes"]:
        code = entry["code"]
        if code not in rx_active_map:
            raise ValueError(f"RxNorm {code!r} missing from pinned NLM reference")
        exp_disp, exp_tty = rx_active_map[code]
        if exp_tty != "IN":
            raise ValueError(f"RxNorm {code!r} is not TTY=IN in NLM reference")
        if entry["display"] != exp_disp:
            raise ValueError(
                f"RxNorm {code!r} display mismatch: {entry['display']!r} != {exp_disp!r}"
            )

    for entry in data["retired_rxnorm_codes"]:
        code = entry["code"]
        if code not in rx_retired_map:
            raise ValueError(f"Retired RxNorm {code!r} missing from pinned NLM reference")
        exp_disp, exp_status = rx_retired_map[code]
        if exp_status not in ("Retired", "Obsolete", "Remapped"):
            raise ValueError(f"Retired RxNorm {code!r} unexpected status {exp_status!r}")
        if entry["display"] != exp_disp:
            raise ValueError(
                f"Retired RxNorm {code!r} display mismatch: {entry['display']!r} != {exp_disp!r}"
            )


def validate_terminology(
    data: dict[str, Any],
    v3_path: Path | None = None,
    icd10_order_path: Path | None = None,
    nlm_ref_path: Path | None = None,
) -> None:
    expected_top_keys = {
        "schema_version",
        "terminology_id",
        "fhir_version",
        "attribution_notice",
        "active_loinc_codes",
        "active_rxnorm_codes",
        "retired_rxnorm_codes",
        "active_icd10_codes",
        "non_billable_icd10_headers",
    }
    if set(data.keys()) != expected_top_keys:
        raise ValueError(f"unexpected top-level keys: {sorted(data.keys())}")
    if data["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    if data["terminology_id"] != "keel-uscdi-core-v1":
        raise ValueError("terminology_id must be keel-uscdi-core-v1")
    if data["fhir_version"] != "4.0.1":
        raise ValueError("fhir_version must be 4.0.1")
    require_printable_ascii(data["attribution_notice"], "attribution_notice")

    loinc_list = data["active_loinc_codes"]
    rx_active_list = data["active_rxnorm_codes"]
    rx_retired_list = data["retired_rxnorm_codes"]
    icd_active_list = data["active_icd10_codes"]
    icd_non_billable_list = data["non_billable_icd10_headers"]

    if len(loinc_list) != 48:
        raise ValueError(f"expected 48 active LOINC codes, got {len(loinc_list)}")
    if len(rx_active_list) != 48:
        raise ValueError(f"expected 48 active RxNorm codes, got {len(rx_active_list)}")
    if len(rx_retired_list) != 8:
        raise ValueError(f"expected 8 retired RxNorm codes, got {len(rx_retired_list)}")
    if len(icd_active_list) != 48:
        raise ValueError(f"expected 48 active ICD-10-CM codes, got {len(icd_active_list)}")
    if len(icd_non_billable_list) != 12:
        raise ValueError(f"expected 12 non-billable ICD-10-CM headers, got {len(icd_non_billable_list)}")

    # Validate LOINC
    seen_loinc: set[str] = set()
    for item in loinc_list:
        if set(item.keys()) != {
            "code",
            "display",
            "ucum_unit",
            "unit_synonyms",
            "min_plausible",
            "max_plausible",
        }:
            raise ValueError(f"unexpected LOINC keys: {item}")
        code = item["code"]
        require_printable_ascii(code, "loinc.code")
        require_printable_ascii(item["display"], f"loinc[{code}].display")
        require_printable_ascii(item["ucum_unit"], f"loinc[{code}].ucum_unit")
        if not loinc_mod10_valid(code):
            raise ValueError(f"LOINC Mod-10 check failed: {code!r}")
        if code in seen_loinc:
            raise ValueError(f"duplicate LOINC code: {code!r}")
        seen_loinc.add(code)
        syns = item["unit_synonyms"]
        if not isinstance(syns, list) or len(syns) != len(set(syns)):
            raise ValueError(f"invalid/duplicate unit_synonyms for LOINC {code!r}")
        for syn in syns:
            require_printable_ascii(syn, f"loinc[{code}].unit_synonym")
            if syn == item["ucum_unit"]:
                raise ValueError(f"synonym equals canonical unit for LOINC {code!r}: {syn!r}")
            if syn not in APPROVED_UCUM_ALIASES or APPROVED_UCUM_ALIASES[syn] != item["ucum_unit"]:
                raise ValueError(
                    f"unapproved UCUM alias for LOINC {code!r}: {syn!r} -> {item['ucum_unit']!r}"
                )
        lo = parse_scaled_10000(item["min_plausible"])
        hi = parse_scaled_10000(item["max_plausible"])
        if not (0 <= lo < hi <= MAX_SCALED):
            raise ValueError(f"invalid LOINC bounds for {code!r}: {lo}..{hi}")

    # Validate RxNorm active & retired
    seen_rx_active: set[str] = set()
    for item in rx_active_list:
        if set(item.keys()) != {
            "code",
            "display",
            "ucum_unit",
            "unit_synonyms",
            "allowed_routes",
            "min_single",
            "max_single",
            "max_daily",
        }:
            raise ValueError(f"unexpected RxNorm keys: {item}")
        code = item["code"]
        require_printable_ascii(code, "rxnorm.code")
        if not RXNORM_RE.fullmatch(code):
            raise ValueError(f"invalid RxNorm code syntax: {code!r}")
        require_printable_ascii(item["display"], f"rxnorm[{code}].display")
        require_printable_ascii(item["ucum_unit"], f"rxnorm[{code}].ucum_unit")
        if code in seen_rx_active:
            raise ValueError(f"duplicate active RxNorm code: {code!r}")
        seen_rx_active.add(code)
        syns = item["unit_synonyms"]
        if not isinstance(syns, list) or len(syns) != len(set(syns)):
            raise ValueError(f"invalid/duplicate unit_synonyms for RxNorm {code!r}")
        for syn in syns:
            require_printable_ascii(syn, f"rxnorm[{code}].unit_synonym")
            if syn == item["ucum_unit"]:
                raise ValueError(f"synonym equals canonical unit for RxNorm {code!r}: {syn!r}")
            if syn not in APPROVED_UCUM_ALIASES or APPROVED_UCUM_ALIASES[syn] != item["ucum_unit"]:
                raise ValueError(
                    f"unapproved UCUM alias for RxNorm {code!r}: {syn!r} -> {item['ucum_unit']!r}"
                )
        routes = item["allowed_routes"]
        if not isinstance(routes, list) or not routes or len(routes) != len(set(routes)):
            raise ValueError(f"invalid allowed_routes for RxNorm {code!r}: {routes!r}")
        for route in routes:
            if route not in ALLOWED_HL7_ROUTES:
                raise ValueError(f"disallowed HL7 route for RxNorm {code!r}: {route!r}")
        min_s = parse_scaled_10000(item["min_single"])
        max_s = parse_scaled_10000(item["max_single"])
        max_d = parse_scaled_10000(item["max_daily"])
        if not (0 < min_s <= max_s <= max_d <= MAX_SCALED):
            raise ValueError(f"invalid RxNorm dose bounds for {code!r}: {min_s}..{max_s} / {max_d}")

    seen_rx_retired: set[str] = set()
    for item in rx_retired_list:
        if set(item.keys()) != {"code", "display"}:
            raise ValueError(f"unexpected retired RxNorm keys: {item}")
        code = item["code"]
        require_printable_ascii(code, "retired_rxnorm.code")
        if not RXNORM_RE.fullmatch(code):
            raise ValueError(f"invalid retired RxNorm code syntax: {code!r}")
        require_printable_ascii(item["display"], f"retired_rxnorm[{code}].display")
        if code in seen_rx_retired or code in seen_rx_active:
            raise ValueError(f"duplicate or colliding retired RxNorm code: {code!r}")
        seen_rx_retired.add(code)

    # Validate ICD-10-CM active & non-billable
    seen_icd_active: set[str] = set()
    for item in icd_active_list:
        if set(item.keys()) != {"code", "display"}:
            raise ValueError(f"unexpected active ICD-10-CM keys: {item}")
        code = item["code"]
        require_printable_ascii(code, "icd10.code")
        if not ICD10_RE.fullmatch(code):
            raise ValueError(f"invalid ICD-10-CM syntax: {code!r}")
        require_printable_ascii(item["display"], f"icd10[{code}].display")
        if code in seen_icd_active:
            raise ValueError(f"duplicate active ICD-10-CM code: {code!r}")
        seen_icd_active.add(code)

    seen_icd_non: set[str] = set()
    for item in icd_non_billable_list:
        if set(item.keys()) != {"code", "display"}:
            raise ValueError(f"unexpected non-billable ICD-10-CM keys: {item}")
        code = item["code"]
        require_printable_ascii(code, "non_billable_icd10.code")
        if not ICD10_RE.fullmatch(code):
            raise ValueError(f"invalid non-billable ICD-10-CM syntax: {code!r}")
        require_printable_ascii(item["display"], f"non_billable_icd10[{code}].display")
        if code in seen_icd_non or code in seen_icd_active:
            raise ValueError(f"duplicate or colliding non-billable ICD-10-CM code: {code!r}")
        seen_icd_non.add(code)

    if v3_path is not None:
        verify_v3_codesystems(v3_path)
    if icd10_order_path is not None:
        verify_icd10_order_file(icd10_order_path, data)
    if nlm_ref_path is not None:
        verify_nlm_reference(nlm_ref_path, data)


def rust_str(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def render_rust(data: dict[str, Any], raw_sha256: str) -> str:
    loinc_sorted = sorted(data["active_loinc_codes"], key=lambda x: x["code"])
    rx_active_sorted = sorted(data["active_rxnorm_codes"], key=lambda x: x["code"])
    rx_retired_sorted = sorted(data["retired_rxnorm_codes"], key=lambda x: x["code"])
    icd_active_sorted = sorted(data["active_icd10_codes"], key=lambda x: x["code"])
    icd_non_sorted = sorted(data["non_billable_icd10_headers"], key=lambda x: x["code"])

    lines: list[str] = [
        "// @generated by tools/generate_fhir_terminology.py from packs/healthcare-fhir-v1/terminology-v1.json.",
        "// DO NOT EDIT BY HAND.",
        "",
        "/// Exact SHA-256 of the raw `packs/healthcare-fhir-v1/terminology-v1.json` bytes.",
        f'pub const TERMINOLOGY_SHA256: &str = "{raw_sha256}";',
        "",
        "/// Active LOINC laboratory observation entry.",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct LoincEntry {",
        "    pub code: &'static str,",
        "    pub display: &'static str,",
        "    pub ucum_unit: &'static str,",
        "    pub unit_synonyms: &'static [&'static str],",
        "    pub min_scaled_10000: i128,",
        "    pub max_scaled_10000: i128,",
        "}",
        "",
        "/// Active ingredient-level (`TTY=IN`) `RxNorm` medication entry.",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct RxNormEntry {",
        "    pub code: &'static str,",
        "    pub display: &'static str,",
        "    pub ucum_unit: &'static str,",
        "    pub unit_synonyms: &'static [&'static str],",
        "    pub allowed_routes: &'static [&'static str],",
        "    pub min_single_10000: i128,",
        "    pub max_single_10000: i128,",
        "    pub max_daily_10000: i128,",
        "}",
        "",
        "/// Active billable ICD-10-CM diagnosis entry.",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct Icd10Entry {",
        "    pub code: &'static str,",
        "    pub display: &'static str,",
        "}",
        "",
        f"pub const ACTIVE_LOINC_CODES: &[LoincEntry] = &[",
    ]
    for item in loinc_sorted:
        syns = ", ".join(rust_str(s) for s in item["unit_synonyms"])
        lo = parse_scaled_10000(item["min_plausible"])
        hi = parse_scaled_10000(item["max_plausible"])
        lines.append("    LoincEntry {")
        lines.append(f"        code: {rust_str(item['code'])},")
        lines.append(f"        display: {rust_str(item['display'])},")
        lines.append(f"        ucum_unit: {rust_str(item['ucum_unit'])},")
        lines.append(f"        unit_synonyms: &[{syns}],")
        lines.append(f"        min_scaled_10000: {lo:_},")
        lines.append(f"        max_scaled_10000: {hi:_},")
        lines.append("    },")
    lines.append("];")
    lines.append("")

    lines.append("pub const ACTIVE_RXNORM_CODES: &[RxNormEntry] = &[")
    for item in rx_active_sorted:
        syns = ", ".join(rust_str(s) for s in item["unit_synonyms"])
        routes = ", ".join(rust_str(r) for r in sorted(item["allowed_routes"]))
        min_s = parse_scaled_10000(item["min_single"])
        max_s = parse_scaled_10000(item["max_single"])
        max_d = parse_scaled_10000(item["max_daily"])
        lines.append("    RxNormEntry {")
        lines.append(f"        code: {rust_str(item['code'])},")
        lines.append(f"        display: {rust_str(item['display'])},")
        lines.append(f"        ucum_unit: {rust_str(item['ucum_unit'])},")
        lines.append(f"        unit_synonyms: &[{syns}],")
        lines.append(f"        allowed_routes: &[{routes}],")
        lines.append(f"        min_single_10000: {min_s:_},")
        lines.append(f"        max_single_10000: {max_s:_},")
        lines.append(f"        max_daily_10000: {max_d:_},")
        lines.append("    },")
    lines.append("];")
    lines.append("")

    lines.append("pub const RETIRED_RXNORM_CODES: &[&str] = &[")
    for item in rx_retired_sorted:
        lines.append(f"    {rust_str(item['code'])},")
    lines.append("];")
    lines.append("")

    lines.append("pub const ACTIVE_ICD10_CODES: &[Icd10Entry] = &[")
    for item in icd_active_sorted:
        lines.append("    Icd10Entry {")
        lines.append(f"        code: {rust_str(item['code'])},")
        lines.append(f"        display: {rust_str(item['display'])},")
        lines.append("    },")
    lines.append("];")
    lines.append("")

    lines.append("pub const NON_BILLABLE_ICD10_HEADERS: &[&str] = &[")
    for item in icd_non_sorted:
        lines.append(f"    {rust_str(item['code'])},")
    lines.append("];")
    lines.append("")

    lines.extend([
        "/// Exact case-sensitive lookup for an active LOINC entry.",
        "#[must_use]",
        "pub fn lookup_loinc(code: &str) -> Option<&'static LoincEntry> {",
        "    ACTIVE_LOINC_CODES",
        "        .binary_search_by_key(&code, |entry| entry.code)",
        "        .ok()",
        "        .and_then(|idx| ACTIVE_LOINC_CODES.get(idx))",
        "}",
        "",
        "/// Exact case-sensitive lookup for an active `TTY=IN` `RxNorm` entry.",
        "#[must_use]",
        "pub fn lookup_rxnorm(code: &str) -> Option<&'static RxNormEntry> {",
        "    ACTIVE_RXNORM_CODES",
        "        .binary_search_by_key(&code, |entry| entry.code)",
        "        .ok()",
        "        .and_then(|idx| ACTIVE_RXNORM_CODES.get(idx))",
        "}",
        "",
        "/// True when `code` is in the pinned retired `RxNorm` catalog.",
        "#[must_use]",
        "pub fn is_retired_rxnorm(code: &str) -> bool {",
        "    RETIRED_RXNORM_CODES.binary_search(&code).is_ok()",
        "}",
        "",
        "/// Exact case-sensitive lookup for an active billable ICD-10-CM entry.",
        "#[must_use]",
        "pub fn lookup_icd10(code: &str) -> Option<&'static Icd10Entry> {",
        "    ACTIVE_ICD10_CODES",
        "        .binary_search_by_key(&code, |entry| entry.code)",
        "        .ok()",
        "        .and_then(|idx| ACTIVE_ICD10_CODES.get(idx))",
        "}",
        "",
        "/// True when `code` is in the pinned non-billable ICD-10-CM header table.",
        "#[must_use]",
        "pub fn is_non_billable_icd10(code: &str) -> bool {",
        "    NON_BILLABLE_ICD10_HEADERS.binary_search(&code).is_ok()",
        "}",
        "",
    ])
    return "\n".join(lines)


def init_terminology_from_ref(ref_path: Path, out_path: Path) -> None:
    ref = json.loads(ref_path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    payload = {
        "schema_version": 1,
        "terminology_id": "keel-uscdi-core-v1",
        "fhir_version": "4.0.1",
        "attribution_notice": (
            "Contains clean-room USCDI core subset referencing LOINC (Regenstrief Institute, Inc., "
            "https://loinc.org), RxNorm (U.S. National Library of Medicine, Public Domain), "
            "ICD-10-CM FY2025 (CDC/NCHS, U.S. Public Domain), UCUM, and HL7 FHIR R4 v3 CodeSystems (CC0). "
            "Excludes AMA CPT and SNOMED CT."
        ),
        "active_loinc_codes": sorted(
            [
                {
                    "code": x["code"],
                    "display": x["display"],
                    "ucum_unit": x["ucum_unit"],
                    "unit_synonyms": sorted(x["unit_synonyms"]),
                    "min_plausible": x["min_plausible"],
                    "max_plausible": x["max_plausible"],
                }
                for x in ref["loinc"]
            ],
            key=lambda x: x["code"],
        ),
        "active_rxnorm_codes": sorted(
            [
                {
                    "code": x["code"],
                    "display": x["display"],
                    "ucum_unit": x["ucum_unit"],
                    "unit_synonyms": sorted(x["unit_synonyms"]),
                    "allowed_routes": sorted(x["allowed_routes"]),
                    "min_single": x["min_single"],
                    "max_single": x["max_single"],
                    "max_daily": x["max_daily"],
                }
                for x in ref["rxnorm_active"]
            ],
            key=lambda x: x["code"],
        ),
        "retired_rxnorm_codes": sorted(
            [{"code": x["code"], "display": x["display"]} for x in ref["rxnorm_retired"]],
            key=lambda x: x["code"],
        ),
        "active_icd10_codes": sorted(
            [{"code": x["code"], "display": x["display"]} for x in ref["icd10_billable"]],
            key=lambda x: x["code"],
        ),
        "non_billable_icd10_headers": sorted(
            [{"code": x["code"], "display": x["display"]} for x in ref["icd10_non_billable"]],
            key=lambda x: x["code"],
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_TERMINOLOGY_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUST_OUT)
    parser.add_argument("--init-from-ref", type=Path, default=None)
    parser.add_argument("--v3-codesystems", type=Path, default=None)
    parser.add_argument("--icd10-order-file", type=Path, default=None)
    parser.add_argument("--nlm-ref", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="Fail if generated Rust differs from disk")
    args = parser.parse_args()

    if args.init_from_ref is not None:
        init_terminology_from_ref(args.init_from_ref, args.input)

    raw_bytes = args.input.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
    validate_terminology(
        data,
        v3_path=args.v3_codesystems,
        icd10_order_path=args.icd10_order_file,
        nlm_ref_path=args.nlm_ref,
    )
    rendered = render_rust(data, raw_sha256)

    if args.check:
        existing = args.output.read_text(encoding="utf-8")
        if existing != rendered:
            print(f"ERROR: {args.output} is out of date with {args.input}", file=sys.stderr)
            return 1
        print(f"OK: {args.output} matches {args.input} (TERMINOLOGY_SHA256={raw_sha256})")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Generated {args.output} (TERMINOLOGY_SHA256={raw_sha256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
