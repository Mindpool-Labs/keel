#!/usr/bin/env python3
"""Independent clean-room Python oracle for Keel `healthcare-fhir-v1` (Spec 03).

Parses raw `document_text` from scratch using raw `packs/healthcare-fhir-v1/terminology-v1.json`,
enforces all Stage 0 and Stage A/B deterministic invariants with zero floating-point math,
synthesizes compact canonical HL7 FHIR R4 (4.0.1) `Bundle` JSON bytes (preserving exact decimal
lexemes and RFC 4122/9562 SHA-1 UUIDv5s), and validates offline against pinned official HL7
`fhir.schema.json` (Draft-06), `v3-codesystems.json`, and explicit FHIRPath invariants
(`con-3`, `con-4`, `con-5`, `tim-1`, `tim-2`, `qty-3`, `bdl-7`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

ORACLE_VERSION = "fhir-oracle-v1"
FHIR_VERSION = "4.0.1"
PACK_ID = "healthcare-fhir-v1"

EXPECTED_FHIR_SCHEMA_SHA256 = "2230406893b4cf002a4ee1e5e2bbeca22ac5d2d4931b3e9ef7b9594bbc376a01"
EXPECTED_V3_CODESYSTEMS_SHA256 = "b9e75b6586b61843042e543280a91adc1bdd4d8a2df3427e30fa5f404b004646"
KEEL_FHIR_UUIDV5_NAMESPACE = uuid.UUID("c4b8d190-3f2a-5e7c-8a4d-91f3b7c2e5a1")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TERMINOLOGY_PATH = REPO_ROOT / "packs" / "healthcare-fhir-v1" / "terminology-v1.json"
DEFAULT_FHIR_SCHEMA_PATH = Path("/tmp/hl7-fhir-r4-ref/fhir.schema.json")
DEFAULT_V3_CODESYSTEMS_PATH = Path("/tmp/hl7-fhir-r4-ref/v3-codesystems.json")

MAX_CELL_BYTES = 256
MAX_ANCHOR_BYTES = 512
SCALE = 10_000

VALID_DOC_TYPES = ("lab_result_panel", "medication_order", "problem_list")

FORBIDDEN_IDENTIFIER_LABELS = frozenset({
    "patient name",
    "name",
    "full name",
    "first name",
    "last name",
    "dob",
    "date of birth",
    "birth date",
    "ssn",
    "social security",
    "social security number",
    "mrn",
    "medical record number",
    "accession id",
    "accession number",
    "phone",
    "telephone",
    "mobile",
    "fax",
    "email",
    "e-mail",
    "address",
    "street",
    "street address",
    "city",
    "zip",
    "zip code",
    "postal code",
    "account number",
    "member id",
    "policy number",
    "insurance id",
    "beneficiary id",
})

RE_SSN = re.compile(r"(?:^|[^0-9-])\d{3}-\d{2}-\d{4}(?:$|[^0-9-])")
RE_WORD_SSN = re.compile(r"(?:^|[^A-Za-z0-9])ssn(?:$|[^A-Za-z0-9])", re.IGNORECASE)
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_PHONE_PAREN = re.compile(r"(?:\+1[- ]?)?\(\d{3}\)[- .]?\d{3}[- .]\d{4}")
RE_PHONE_SEP = re.compile(r"(?:^|[^0-9-])\d{3}[- .]\d{3}[- .]\d{4}(?:$|[^0-9-])")
RE_ZIP4 = re.compile(r"(?:^|[^0-9-])\d{5}-\d{4}(?:$|[^0-9-])")
RE_BIRTH_ADDR = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:dob|date of birth|street|avenue|boulevard|apt)(?:$|[^A-Za-z0-9])",
    re.IGNORECASE,
)
RE_URI_PREFIX = re.compile(r"(?:http://|https://|mailto:|tel:)", re.IGNORECASE)
RE_IPV4 = re.compile(r"(?:^|[^0-9.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:$|[^0-9.])")

RE_PATIENT_REF = re.compile(r"^(?:Patient/)?(PT-[0-9]{6,16})$")
RE_PANEL_ID = re.compile(r"^PNL-[0-9]{6,16}$")
RE_ORDER_ID = re.compile(r"^ORD-[0-9]{6,16}$")
RE_LIST_ID = re.compile(r"^LST-[0-9]{6,16}$")
RE_DECIMAL = re.compile(r"^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$")
RE_FREQUENCY = re.compile(r"^[1-6]$")
RE_PERIOD = re.compile(
    r"^([1-9][0-9]?) (h|hr|hrs|hour|hours|d|day|days|wk|week|weeks)$", re.IGNORECASE
)
RE_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
RE_UTC_TS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z$")

MONTH_MAP = {
    "January": 1, "Jan": 1,
    "February": 2, "Feb": 2,
    "March": 3, "Mar": 3,
    "April": 4, "Apr": 4,
    "May": 5,
    "June": 6, "Jun": 6,
    "July": 7, "Jul": 7,
    "August": 8, "Aug": 8,
    "September": 9, "Sep": 9,
    "October": 10, "Oct": 10,
    "November": 11, "Nov": 11,
    "December": 12, "Dec": 12,
}
_MONTH_ALT = "|".join(MONTH_MAP.keys())
RE_EN_MDY = re.compile(rf"^({_MONTH_ALT}) ([1-9]|[12][0-9]|3[01]), (\d{{4}})$")
RE_EN_DMY = re.compile(rf"^([1-9]|[12][0-9]|3[01]) ({_MONTH_ALT}) (\d{{4}})$")

OBS_STATUS_MAP = {
    "final": "final",
    "preliminary": "preliminary",
    "prelim": "preliminary",
    "amended": "amended",
    "corrected": "corrected",
}
FLAG_MAP = {
    "n": "N",
    "normal": "N",
    "h": "H",
    "high": "H",
    "l": "L",
    "low": "L",
}
ORDER_STATUS_MAP = {
    "active": "active",
    "on-hold": "on-hold",
    "on hold": "on-hold",
    "completed": "completed",
    "complete": "completed",
    "draft": "draft",
}
ORDER_INTENT_MAP = {
    "order": "order",
    "plan": "plan",
    "proposal": "proposal",
}
ROUTE_MAP = {
    "po": "PO",
    "oral": "PO",
    "by mouth": "PO",
    "iv": "IV",
    "intravenous": "IV",
    "iv infusion": "IV",
    "sq": "SQ",
    "sc": "SQ",
    "subcutaneous": "SQ",
    "im": "IM",
    "intramuscular": "IM",
    "ipinhl": "IPINHL",
    "oral inhalation": "IPINHL",
    "topical": "TOPICAL",
    "top": "TOPICAL",
}
CLINICAL_STATUS_MAP = {
    "active": "active",
    "recurrence": "recurrence",
    "relapse": "relapse",
    "inactive": "inactive",
    "remission": "remission",
    "resolved": "resolved",
}
VERIFICATION_STATUS_MAP = {
    "unconfirmed": "unconfirmed",
    "provisional": "provisional",
    "differential": "differential",
    "confirmed": "confirmed",
    "refuted": "refuted",
}

SCALAR_SPECS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "lab_result_panel": [
        ("patient_ref", ("patient ref", "patient id")),
        ("panel_id", ("panel id",)),
        ("collected_at", ("collected at", "collection time")),
        ("observation_status", ("observation status", "status")),
    ],
    "medication_order": [
        ("patient_ref", ("patient ref", "patient id")),
        ("order_id", ("order id", "prescription id")),
        ("authored_on", ("authored on", "order date")),
        ("order_status", ("order status", "status")),
        ("order_intent", ("order intent", "intent")),
    ],
    "problem_list": [
        ("patient_ref", ("patient ref", "patient id")),
        ("list_id", ("list id", "problem list id")),
        ("recorded_date", ("recorded date", "document date")),
    ],
}

SECTION_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "lab_result_panel": ("results", ("loinc code", "value", "unit", "ref low", "ref high", "flag")),
    "medication_order": (
        "medications",
        ("rxnorm code", "dose", "unit", "route", "frequency", "period"),
    ),
    "problem_list": (
        "conditions",
        ("icd-10-cm code", "clinical status", "verification status", "onset date"),
    ),
}


class Stage0Error(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class FhirRefusal(Exception):
    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True)
class FhirDecimalToken:
    """Exact JSON number token emitted verbatim without float conversion."""

    lexeme: str


def compact_json_dumps(obj: Any) -> str:
    """Deterministic compact JSON serializer matching Rust `serde_json::to_string`."""
    if isinstance(obj, FhirDecimalToken):
        return obj.lexeme
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, list):
        return "[" + ",".join(compact_json_dumps(x) for x in obj) + "]"
    if isinstance(obj, dict):
        parts = []
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key must be str, got {type(k).__name__}")
            parts.append(json.dumps(k, ensure_ascii=False) + ":" + compact_json_dumps(v))
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"unsupported JSON value type: {type(obj).__name__}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise Stage0Error("duplicate_json_key")
        out[k] = v
    return out


def _reject_constant(val: str) -> Any:
    raise Stage0Error("parse_error")


def strict_json_loads_bytes(raw: bytes) -> Any:
    """Strict single-pass UTF-8 & JSON decoder (duplicate keys & nonstandard constants rejected)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Stage0Error("parse_error") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=Decimal,
            parse_constant=_reject_constant,
        )
    except Stage0Error:
        raise
    except Exception as exc:
        raise Stage0Error("parse_error") from exc


def type_strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            return False
        return all(type_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(type_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


@dataclass(frozen=True)
class TerminologyCatalog:
    sha256: str
    loinc: dict[str, dict[str, Any]]
    rxnorm_active: dict[str, dict[str, Any]]
    rxnorm_retired: frozenset[str]
    icd10_active: dict[str, dict[str, Any]]
    icd10_non_billable: frozenset[str]

    @classmethod
    def load(cls, path: Path = DEFAULT_TERMINOLOGY_PATH) -> TerminologyCatalog:
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        data = strict_json_loads_bytes(raw)
        loinc: dict[str, dict[str, Any]] = {}
        for item in data["active_loinc_codes"]:
            loinc[item["code"]] = {
                **item,
                "min_scaled": parse_scaled_10000(item["min_plausible"]),
                "max_scaled": parse_scaled_10000(item["max_plausible"]),
            }
        rx_active: dict[str, dict[str, Any]] = {}
        for item in data["active_rxnorm_codes"]:
            rx_active[item["code"]] = {
                **item,
                "min_single_scaled": parse_scaled_10000(item["min_single"]),
                "max_single_scaled": parse_scaled_10000(item["max_single"]),
                "max_daily_scaled": parse_scaled_10000(item["max_daily"]),
            }
        rx_retired = frozenset(item["code"] for item in data["retired_rxnorm_codes"])
        icd_active = {item["code"]: item for item in data["active_icd10_codes"]}
        icd_non = frozenset(item["code"] for item in data["non_billable_icd10_headers"])
        return cls(
            sha256=sha,
            loinc=loinc,
            rxnorm_active=rx_active,
            rxnorm_retired=rx_retired,
            icd10_active=icd_active,
            icd10_non_billable=icd_non,
        )


def parse_scaled_10000(text: str) -> int:
    if not RE_DECIMAL.fullmatch(text):
        raise FhirRefusal("invalid_decimal")
    if "." in text:
        int_s, frac_s = text.split(".", 1)
        frac_padded = frac_s + "0" * (4 - len(frac_s))
    else:
        int_s, frac_padded = text, "0000"
    return int(int_s) * SCALE + int(frac_padded)


def _is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _days_in_month(year: int, month: int) -> int:
    if month in (1, 3, 5, 7, 8, 10, 12):
        return 31
    if month in (4, 6, 9, 11):
        return 30
    if month == 2:
        return 29 if _is_leap_year(year) else 28
    return 0


def parse_date(text: str) -> tuple[str, tuple[int, int, int]]:
    m = RE_ISO_DATE.fullmatch(text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = RE_EN_MDY.fullmatch(text)
        if m:
            mo, d, y = MONTH_MAP[m.group(1)], int(m.group(2)), int(m.group(3))
        else:
            m = RE_EN_DMY.fullmatch(text)
            if m:
                d, mo, y = int(m.group(1)), MONTH_MAP[m.group(2)], int(m.group(3))
            else:
                raise FhirRefusal("invalid_date")
    if not (1900 <= y <= 2100) or not (1 <= mo <= 12) or not (1 <= d <= _days_in_month(y, mo)):
        raise FhirRefusal("invalid_date")
    return f"{y:04d}-{mo:02d}-{d:02d}", (y, mo, d)


def parse_utc_timestamp(text: str) -> str:
    m = RE_UTC_TS.fullmatch(text)
    if not m:
        raise FhirRefusal("invalid_timestamp")
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6))
    if (
        not (1900 <= y <= 2100)
        or not (1 <= mo <= 12)
        or not (1 <= d <= _days_in_month(y, mo))
        or not (0 <= hh <= 23)
        or not (0 <= mm <= 59)
        or not (0 <= ss <= 59)
    ):
        raise FhirRefusal("invalid_timestamp")
    return text


def _normalize_enum_cell(text: str) -> str:
    return " ".join(text.strip(" ").split(" ")).lower()


def parse_enum(text: str, mapping: dict[str, str]) -> str:
    key = _normalize_enum_cell(text)
    if key in mapping:
        return mapping[key]
    raise FhirRefusal("invalid_enum")


def parse_verification_status(text: str) -> str:
    key = _normalize_enum_cell(text)
    if key == "entered-in-error":
        raise FhirRefusal("entered_in_error_status")
    if key in VERIFICATION_STATUS_MAP:
        return VERIFICATION_STATUS_MAP[key]
    raise FhirRefusal("invalid_enum")


def parse_period(text: str) -> tuple[str, int, str, int]:
    m = RE_PERIOD.fullmatch(text)
    if not m:
        raise FhirRefusal("invalid_period")
    val = int(m.group(1))
    unit_raw = m.group(2).lower()
    if unit_raw in ("h", "hr", "hrs", "hour", "hours"):
        if val not in (4, 6, 8, 12, 24):
            raise FhirRefusal("invalid_period")
        return f"{val} h", val, "h", val
    if unit_raw in ("d", "day", "days"):
        if not (1 <= val <= 7):
            raise FhirRefusal("invalid_period")
        return f"{val} d", val, "d", val * 24
    if unit_raw in ("wk", "week", "weeks"):
        if not (1 <= val <= 4):
            raise FhirRefusal("invalid_period")
        return f"{val} wk", val, "wk", val * 168
    raise FhirRefusal("invalid_period")


def parse_patient_ref(text: str) -> str:
    m = RE_PATIENT_REF.fullmatch(text)
    if not m:
        raise FhirRefusal("invalid_patient_ref")
    return f"Patient/{m.group(1)}"


def check_ascii_and_split_lines(document_text: str) -> list[tuple[int, int, str]]:
    """Whole-document ASCII guard + strict CRLF/LF line splitting with byte spans."""
    raw = document_text.encode("utf-8")
    n = len(raw)
    i = 0
    lines: list[tuple[int, int, str]] = []
    line_start = 0
    while i < n:
        b = raw[i]
        if b == 0x0D:  # '\r'
            if i + 1 < n and raw[i + 1] == 0x0A:
                line_bytes = raw[line_start:i]
                lines.append((line_start, i, line_bytes.decode("ascii")))
                i += 2
                line_start = i
                continue
            raise FhirRefusal("unsupported_layout")
        if b == 0x0A:  # '\n'
            line_bytes = raw[line_start:i]
            lines.append((line_start, i, line_bytes.decode("ascii")))
            i += 1
            line_start = i
            continue
        if b < 0x20 or b > 0x7E:
            raise FhirRefusal("unsupported_layout")
        i += 1
    if line_start < n:
        lines.append((line_start, n, raw[line_start:n].decode("ascii")))
    return lines


def check_direct_identifiers(document_text: str, lines: list[tuple[int, int, str]]) -> None:
    """Whole-document direct-identifier denylist (Stage A Step 3)."""
    for _, _, line in lines:
        if ":" in line:
            label = line.split(":", 1)[0].strip(" ").lower()
            if label in FORBIDDEN_IDENTIFIER_LABELS:
                raise FhirRefusal("identifier_detected")
    for pattern in (
        RE_SSN,
        RE_WORD_SSN,
        RE_EMAIL,
        RE_PHONE_PAREN,
        RE_PHONE_SEP,
        RE_ZIP4,
        RE_BIRTH_ADDR,
        RE_URI_PREFIX,
        RE_IPV4,
    ):
        if pattern.search(document_text):
            raise FhirRefusal("identifier_detected")


def _trim_span(text: str, base_start: int, rel_start: int, rel_end: int) -> tuple[str, dict[str, int]]:
    s = rel_start
    e = rel_end
    while s < e and text[s] == " ":
        s += 1
    while e > s and text[e - 1] == " ":
        e -= 1
    cell = text[s:e]
    return cell, {"start": base_start + s, "end": base_start + e}


def _match_section_heading(line: str) -> str | None:
    if line.startswith(" "):
        return None
    trimmed = line.strip(" ")
    if not trimmed:
        return None
    if trimmed.startswith("## "):
        name = trimmed[3:].strip(" ").lower()
        return name if name in ("results", "medications", "conditions") else None
    if trimmed.startswith("[") and trimmed.endswith("]"):
        name = trimmed[1:-1].strip(" ").lower()
        return name if name in ("results", "medications", "conditions") else None
    if trimmed.endswith(":"):
        name = trimmed[:-1].strip(" ").lower()
        return name if name in ("results", "medications", "conditions") else None
    return None


def _is_pipe_divider(line: str, expected_cols: int) -> bool:
    if not (line.startswith("|") and line.endswith("|")):
        return False
    parts = line[1:-1].split("|")
    if len(parts) != expected_cols:
        return False
    for p in parts:
        t = p.strip(" ")
        if len(t) < 3 or any(ch != "-" for ch in t):
            return False
    return True


def _parse_pipe_row(line: str, line_start: int, expected_cols: int) -> list[tuple[str, dict[str, int]]]:
    if line.startswith(" "):
        raise FhirRefusal("unsupported_layout")
    if not (line.startswith("|") and line.endswith("|")):
        raise FhirRefusal("unsupported_layout")
    cells: list[tuple[str, dict[str, int]]] = []
    pos = 1
    end_limit = len(line) - 1
    while True:
        bar = line.find("|", pos, end_limit)
        if bar == -1:
            cell, span = _trim_span(line, line_start, pos, end_limit)
            cells.append((cell, span))
            break
        cell, span = _trim_span(line, line_start, pos, bar)
        cells.append((cell, span))
        pos = bar + 1
    if len(cells) != expected_cols:
        raise FhirRefusal("row_binding_failed")
    for cell, _ in cells:
        if not cell:
            raise FhirRefusal("row_binding_failed")
        if len(cell) > MAX_CELL_BYTES:
            raise FhirRefusal("resource_limit_exceeded")
    return cells


def _parse_bullet_row(line: str, line_start: int, expected_cols: int) -> list[tuple[str, dict[str, int]]]:
    if not line.startswith("- "):
        raise FhirRefusal("unsupported_layout")
    cells: list[tuple[str, dict[str, int]]] = []
    pos = 2
    end_limit = len(line)
    while True:
        bar = line.find("|", pos, end_limit)
        if bar == -1:
            cell, span = _trim_span(line, line_start, pos, end_limit)
            cells.append((cell, span))
            break
        cell, span = _trim_span(line, line_start, pos, bar)
        cells.append((cell, span))
        pos = bar + 1
    if len(cells) != expected_cols:
        raise FhirRefusal("row_binding_failed")
    for cell, _ in cells:
        if not cell:
            raise FhirRefusal("row_binding_failed")
        if len(cell) > MAX_CELL_BYTES:
            raise FhirRefusal("resource_limit_exceeded")
    return cells


def uuidv5_tuple(parts: list[str]) -> str:
    payload = b"".join(struct.pack(">I", len(p.encode("utf-8"))) + p.encode("utf-8") for p in parts)
    raw = hashlib.sha1(KEEL_FHIR_UUIDV5_NAMESPACE.bytes + payload).digest()[:16]
    b = bytearray(raw)
    b[6] = (b[6] & 0x0F) | 0x50
    b[8] = (b[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(b)))


def parse_and_synthesize(
    doc_type: str,
    document_text: str,
    catalog: TerminologyCatalog,
    allowed_doc_types: tuple[str, ...] = VALID_DOC_TYPES,
    max_document_bytes: int = 4096,
    max_items_per_section: int = 4,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run exact Stage A + canonical extraction + FHIR R4 Bundle synthesis."""
    # Step 1: Policy
    if doc_type not in allowed_doc_types:
        raise FhirRefusal("unsupported_document_type")
    if len(document_text.encode("utf-8")) > max_document_bytes:
        raise FhirRefusal("resource_limit_exceeded")

    # Step 2: Whole-document ASCII guard
    lines = check_ascii_and_split_lines(document_text)

    # Step 3: Whole-document direct-identifier denylist
    check_direct_identifiers(document_text, lines)

    # Step 4: Structural layout parse
    scalar_spec = SCALAR_SPECS[doc_type]
    label_to_field: dict[str, str] = {}
    for field_name, aliases in scalar_spec:
        for alias in aliases:
            label_to_field[alias] = field_name

    expected_sec_name, expected_headers = SECTION_SPECS[doc_type]
    expected_cols = len(expected_headers)

    scalars: dict[str, tuple[str, dict[str, int]]] = {}
    section_idx: int | None = None

    for idx, (lstart, lend, line) in enumerate(lines):
        if line.strip(" ") == "":
            continue
        sec_hit = _match_section_heading(line)
        if sec_hit is not None:
            if sec_hit != expected_sec_name:
                raise FhirRefusal("unsupported_layout")
            section_idx = idx
            break
        stripped_l = line.lstrip(" ")
        if stripped_l.startswith("|") or stripped_l.startswith("- "):
            raise FhirRefusal("unsupported_layout")
        colon = line.find(":")
        if colon == -1:
            raise FhirRefusal("unsupported_layout")
        if colon + 1 >= len(line) or line[colon + 1] != " ":
            raise FhirRefusal("unsupported_layout")
        raw_label = line[:colon].strip(" ").lower()
        if raw_label not in label_to_field:
            raise FhirRefusal("unsupported_layout")
        field_name = label_to_field[raw_label]
        if field_name in scalars:
            raise FhirRefusal("multi_record_unsupported")
        val_str, val_span = _trim_span(line, lstart, colon + 1, len(line))
        if not val_str:
            raise FhirRefusal("row_binding_failed")
        if len(val_str) > MAX_CELL_BYTES:
            raise FhirRefusal("resource_limit_exceeded")
        scalars[field_name] = (val_str, val_span)

    if section_idx is None:
        raise FhirRefusal("row_binding_failed")

    for field_name, _ in scalar_spec:
        if field_name not in scalars:
            raise FhirRefusal("row_binding_failed")

    # Parse section body (skip leading blank lines after heading)
    body_lines = lines[section_idx + 1 :]
    first_nonblank: int | None = None
    for i, (_, _, line) in enumerate(body_lines):
        if line.strip(" ") != "":
            first_nonblank = i
            break
    if first_nonblank is None:
        raise FhirRefusal("row_binding_failed")

    body_lines = body_lines[first_nonblank:]
    first_text = body_lines[0][2]

    rows: list[list[tuple[str, dict[str, int]]]] = []

    if first_text.startswith("|"):
        # Layout A: Pipe table (blank lines forbidden inside table; only trailing blank lines allowed)
        header_cells = _parse_pipe_row(body_lines[0][2], body_lines[0][0], expected_cols)
        got_headers = tuple(c[0].lower() for c in header_cells)
        if got_headers != expected_headers:
            raise FhirRefusal("unsupported_layout")
        pos = 1
        if pos < len(body_lines) and _is_pipe_divider(body_lines[pos][2], expected_cols):
            pos += 1
        seen_trailing_blank = False
        while pos < len(body_lines):
            lstart, _, line = body_lines[pos]
            if line.strip(" ") == "":
                seen_trailing_blank = True
                pos += 1
                continue
            sec_hit = _match_section_heading(line)
            if sec_hit == expected_sec_name:
                raise FhirRefusal("multi_record_unsupported")
            if sec_hit is not None:
                raise FhirRefusal("unsupported_layout")
            if seen_trailing_blank:
                # Blank line inside table OR trailing non-blank line after table
                raise FhirRefusal("unsupported_layout")
            rows.append(_parse_pipe_row(line, lstart, expected_cols))
            pos += 1
    elif first_text.startswith("- "):
        # Layout B: Structured bulleted rows
        for lstart, _, line in body_lines:
            if line.strip(" ") == "":
                continue
            sec_hit = _match_section_heading(line)
            if sec_hit == expected_sec_name:
                raise FhirRefusal("multi_record_unsupported")
            if sec_hit is not None:
                raise FhirRefusal("unsupported_layout")
            if not line.startswith("- "):
                raise FhirRefusal("unsupported_layout")
            rows.append(_parse_bullet_row(line, lstart, expected_cols))
    else:
        sec_hit = _match_section_heading(first_text)
        if sec_hit == expected_sec_name:
            raise FhirRefusal("multi_record_unsupported")
        raise FhirRefusal("unsupported_layout")

    if len(rows) == 0:
        raise FhirRefusal("row_binding_failed")
    if len(rows) > max_items_per_section:
        raise FhirRefusal("resource_limit_exceeded")

    # Step 5: Scalars in fixed spec order + Step 6..8 per doc_type
    if doc_type == "lab_result_panel":
        return _validate_and_build_lab(scalars, rows, catalog)
    if doc_type == "medication_order":
        return _validate_and_build_med(scalars, rows, catalog)
    if doc_type == "problem_list":
        return _validate_and_build_problem(scalars, rows, catalog)
    raise FhirRefusal("unsupported_document_type")


def _validate_and_build_lab(
    scalars: dict[str, tuple[str, dict[str, int]]],
    rows: list[list[tuple[str, dict[str, int]]]],
    catalog: TerminologyCatalog,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    # Step 5: scalars in fixed order
    patient_ref = parse_patient_ref(scalars["patient_ref"][0])
    panel_id = scalars["panel_id"][0]
    if not RE_PANEL_ID.fullmatch(panel_id):
        raise FhirRefusal("invalid_record_id")
    collected_at = parse_utc_timestamp(scalars["collected_at"][0])
    obs_status = parse_enum(scalars["observation_status"][0], OBS_STATUS_MAP)

    # Step 6: rows in source order
    parsed_rows = []
    for row in rows:
        (loinc_raw, loinc_span), (val_raw, val_span), (unit_raw, unit_span), (
            rlo_raw,
            rlo_span,
        ), (rhi_raw, rhi_span), (flag_raw, flag_span) = row

        # (a) per-column left-to-right
        entry = catalog.loinc.get(loinc_raw)
        if entry is None:
            raise FhirRefusal("unknown_terminology_code")
        val_scaled = parse_scaled_10000(val_raw)
        if unit_raw == entry["ucum_unit"] or unit_raw in entry["unit_synonyms"]:
            canon_unit = entry["ucum_unit"]
        else:
            raise FhirRefusal("unit_mismatch")
        rlo_scaled = parse_scaled_10000(rlo_raw)
        rhi_scaled = parse_scaled_10000(rhi_raw)
        flag_canon = parse_enum(flag_raw, FLAG_MAP)

        # (b) cross-column row invariants
        min_s = entry["min_scaled"]
        max_s = entry["max_scaled"]
        if not (min_s <= rlo_scaled < rhi_scaled <= max_s):
            raise FhirRefusal("reference_range_invalid")
        if not (min_s <= val_scaled <= max_s):
            raise FhirRefusal("value_out_of_bounds")
        if val_scaled < rlo_scaled:
            expected_flag = "L"
        elif val_scaled > rhi_scaled:
            expected_flag = "H"
        else:
            expected_flag = "N"
        if flag_canon != expected_flag:
            raise FhirRefusal("interpretation_mismatch")

        parsed_rows.append(
            (
                entry,
                {
                    "loinc_code": {"value": loinc_raw, "span": loinc_span},
                    "value": {"value": val_raw, "span": val_span},
                    "unit": {"value": canon_unit, "span": unit_span},
                    "ref_low": {"value": rlo_raw, "span": rlo_span},
                    "ref_high": {"value": rhi_raw, "span": rhi_span},
                    "flag": {"value": flag_canon, "span": flag_span},
                },
            )
        )

    # Step 7: duplicate terminology code
    seen_codes: set[str] = set()
    for entry, _ in parsed_rows:
        if entry["code"] in seen_codes:
            raise FhirRefusal("duplicate_terminology_code")
        seen_codes.add(entry["code"])

    extraction = {
        "doc_type": "lab_result_panel",
        "patient_ref": {"value": patient_ref, "span": scalars["patient_ref"][1]},
        "panel_id": {"value": panel_id, "span": scalars["panel_id"][1]},
        "collected_at": {"value": collected_at, "span": scalars["collected_at"][1]},
        "observation_status": {"value": obs_status, "span": scalars["observation_status"][1]},
        "results": [r for _, r in parsed_rows],
    }

    bundle_id = uuidv5_tuple(
        ["v1", PACK_ID, "lab_result_panel", patient_ref, panel_id, "bundle", ""]
    )
    entries = []
    for entry, row_ext in parsed_rows:
        obs_id = uuidv5_tuple(
            ["v1", PACK_ID, "lab_result_panel", patient_ref, panel_id, "observation", entry["code"]]
        )
        unit = row_ext["unit"]["value"]
        resource = {
            "resourceType": "Observation",
            "id": obs_id,
            "status": obs_status,
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                            "code": "laboratory",
                        }
                    ]
                }
            ],
            "code": {
                "coding": [
                    {
                        "system": "http://loinc.org",
                        "code": entry["code"],
                        "display": entry["display"],
                    }
                ]
            },
            "subject": {"reference": patient_ref},
            "effectiveDateTime": collected_at,
            "valueQuantity": {
                "value": FhirDecimalToken(row_ext["value"]["value"]),
                "unit": unit,
                "system": "http://unitsofmeasure.org",
                "code": unit,
            },
            "interpretation": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                            "code": row_ext["flag"]["value"],
                        }
                    ]
                }
            ],
            "referenceRange": [
                {
                    "low": {
                        "value": FhirDecimalToken(row_ext["ref_low"]["value"]),
                        "unit": unit,
                        "system": "http://unitsofmeasure.org",
                        "code": unit,
                    },
                    "high": {
                        "value": FhirDecimalToken(row_ext["ref_high"]["value"]),
                        "unit": unit,
                        "system": "http://unitsofmeasure.org",
                        "code": unit,
                    },
                }
            ],
        }
        entries.append({"fullUrl": f"urn:uuid:{obs_id}", "resource": resource})

    bundle = {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "collection",
        "entry": entries,
    }
    n_items = len(parsed_rows)
    verification = _make_verification(field_count=4 + 6 * n_items, item_count=n_items)
    return extraction, bundle, verification


def _validate_and_build_med(
    scalars: dict[str, tuple[str, dict[str, int]]],
    rows: list[list[tuple[str, dict[str, int]]]],
    catalog: TerminologyCatalog,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    # Step 5: scalars in fixed order
    patient_ref = parse_patient_ref(scalars["patient_ref"][0])
    order_id = scalars["order_id"][0]
    if not RE_ORDER_ID.fullmatch(order_id):
        raise FhirRefusal("invalid_record_id")
    authored_on, _ = parse_date(scalars["authored_on"][0])
    order_status = parse_enum(scalars["order_status"][0], ORDER_STATUS_MAP)
    order_intent = parse_enum(scalars["order_intent"][0], ORDER_INTENT_MAP)

    # Step 6: rows in source order
    parsed_rows = []
    for row in rows:
        (rx_raw, rx_span), (dose_raw, dose_span), (unit_raw, unit_span), (
            route_raw,
            route_span,
        ), (freq_raw, freq_span), (period_raw, period_span) = row

        # (a) per-column left-to-right
        if rx_raw in catalog.rxnorm_retired:
            raise FhirRefusal("retired_terminology_code")
        entry = catalog.rxnorm_active.get(rx_raw)
        if entry is None:
            raise FhirRefusal("unknown_terminology_code")
        dose_scaled = parse_scaled_10000(dose_raw)
        if unit_raw == entry["ucum_unit"] or unit_raw in entry["unit_synonyms"]:
            canon_unit = entry["ucum_unit"]
        else:
            raise FhirRefusal("unit_mismatch")
        route_canon = parse_enum(route_raw, ROUTE_MAP)
        if route_canon not in entry["allowed_routes"]:
            raise FhirRefusal("route_not_allowed")
        if not RE_FREQUENCY.fullmatch(freq_raw):
            raise FhirRefusal("invalid_frequency")
        freq_int = int(freq_raw)
        period_canon, period_val, period_unit, period_hours = parse_period(period_raw)

        # (b) cross-column row invariants
        if not (entry["min_single_scaled"] <= dose_scaled <= entry["max_single_scaled"]):
            raise FhirRefusal("dose_out_of_bounds")
        window_hours = min(period_hours, 24)
        if dose_scaled * freq_int * 24 > entry["max_daily_scaled"] * window_hours:
            raise FhirRefusal("daily_dose_exceeded")

        parsed_rows.append(
            (
                entry,
                freq_int,
                period_val,
                period_unit,
                {
                    "rxnorm_code": {"value": rx_raw, "span": rx_span},
                    "dose": {"value": dose_raw, "span": dose_span},
                    "unit": {"value": canon_unit, "span": unit_span},
                    "route": {"value": route_canon, "span": route_span},
                    "frequency": {"value": freq_raw, "span": freq_span},
                    "period": {"value": period_canon, "span": period_span},
                },
            )
        )

    # Step 7: duplicate terminology code
    seen_codes: set[str] = set()
    for entry, _, _, _, _ in parsed_rows:
        if entry["code"] in seen_codes:
            raise FhirRefusal("duplicate_terminology_code")
        seen_codes.add(entry["code"])

    extraction = {
        "doc_type": "medication_order",
        "patient_ref": {"value": patient_ref, "span": scalars["patient_ref"][1]},
        "order_id": {"value": order_id, "span": scalars["order_id"][1]},
        "authored_on": {"value": authored_on, "span": scalars["authored_on"][1]},
        "order_status": {"value": order_status, "span": scalars["order_status"][1]},
        "order_intent": {"value": order_intent, "span": scalars["order_intent"][1]},
        "medications": [r for _, _, _, _, r in parsed_rows],
    }

    bundle_id = uuidv5_tuple(
        ["v1", PACK_ID, "medication_order", patient_ref, order_id, "bundle", ""]
    )
    entries = []
    for entry, freq_int, period_val, period_unit, row_ext in parsed_rows:
        med_id = uuidv5_tuple(
            [
                "v1",
                PACK_ID,
                "medication_order",
                patient_ref,
                order_id,
                "medication-request",
                entry["code"],
            ]
        )
        unit = row_ext["unit"]["value"]
        resource = {
            "resourceType": "MedicationRequest",
            "id": med_id,
            "status": order_status,
            "intent": order_intent,
            "medicationCodeableConcept": {
                "coding": [
                    {
                        "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                        "code": entry["code"],
                        "display": entry["display"],
                    }
                ]
            },
            "subject": {"reference": patient_ref},
            "authoredOn": authored_on,
            "dosageInstruction": [
                {
                    "route": {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/v3-RouteOfAdministration",
                                "code": row_ext["route"]["value"],
                            }
                        ]
                    },
                    "timing": {
                        "repeat": {
                            "frequency": freq_int,
                            "period": period_val,
                            "periodUnit": period_unit,
                        }
                    },
                    "doseAndRate": [
                        {
                            "doseQuantity": {
                                "value": FhirDecimalToken(row_ext["dose"]["value"]),
                                "unit": unit,
                                "system": "http://unitsofmeasure.org",
                                "code": unit,
                            }
                        }
                    ],
                }
            ],
        }
        entries.append({"fullUrl": f"urn:uuid:{med_id}", "resource": resource})

    bundle = {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "collection",
        "entry": entries,
    }
    n_items = len(parsed_rows)
    verification = _make_verification(field_count=5 + 6 * n_items, item_count=n_items)
    return extraction, bundle, verification


def _validate_and_build_problem(
    scalars: dict[str, tuple[str, dict[str, int]]],
    rows: list[list[tuple[str, dict[str, int]]]],
    catalog: TerminologyCatalog,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    # Step 5: scalars in fixed order
    patient_ref = parse_patient_ref(scalars["patient_ref"][0])
    list_id = scalars["list_id"][0]
    if not RE_LIST_ID.fullmatch(list_id):
        raise FhirRefusal("invalid_record_id")
    recorded_date, recorded_tuple = parse_date(scalars["recorded_date"][0])

    # Step 6: rows in source order
    parsed_rows = []
    for row in rows:
        (icd_raw, icd_span), (clin_raw, clin_span), (ver_raw, ver_span), (
            onset_raw,
            onset_span,
        ) = row

        # (a) per-column left-to-right
        if icd_raw in catalog.icd10_non_billable:
            raise FhirRefusal("non_billable_icd10_code")
        entry = catalog.icd10_active.get(icd_raw)
        if entry is None:
            raise FhirRefusal("unknown_terminology_code")
        clin_canon = parse_enum(clin_raw, CLINICAL_STATUS_MAP)
        ver_canon = parse_verification_status(ver_raw)
        onset_canon, onset_tuple = parse_date(onset_raw)

        # (b) cross-column row invariant
        if ver_canon == "refuted" and clin_canon not in ("inactive", "resolved"):
            raise FhirRefusal("clinical_status_conflict")

        parsed_rows.append(
            (
                entry,
                onset_tuple,
                {
                    "icd10_code": {"value": icd_raw, "span": icd_span},
                    "clinical_status": {"value": clin_canon, "span": clin_span},
                    "verification_status": {"value": ver_canon, "span": ver_span},
                    "onset_date": {"value": onset_canon, "span": onset_span},
                },
            )
        )

    # Step 7: duplicate terminology code
    seen_codes: set[str] = set()
    for entry, _, _ in parsed_rows:
        if entry["code"] in seen_codes:
            raise FhirRefusal("duplicate_terminology_code")
        seen_codes.add(entry["code"])

    # Step 8: cross-field temporal order
    for _, onset_tuple, _ in parsed_rows:
        if onset_tuple > recorded_tuple:
            raise FhirRefusal("date_order_invalid")

    extraction = {
        "doc_type": "problem_list",
        "patient_ref": {"value": patient_ref, "span": scalars["patient_ref"][1]},
        "list_id": {"value": list_id, "span": scalars["list_id"][1]},
        "recorded_date": {"value": recorded_date, "span": scalars["recorded_date"][1]},
        "conditions": [r for _, _, r in parsed_rows],
    }

    bundle_id = uuidv5_tuple(["v1", PACK_ID, "problem_list", patient_ref, list_id, "bundle", ""])
    entries = []
    for entry, _, row_ext in parsed_rows:
        cond_id = uuidv5_tuple(
            ["v1", PACK_ID, "problem_list", patient_ref, list_id, "condition", entry["code"]]
        )
        resource = {
            "resourceType": "Condition",
            "id": cond_id,
            "clinicalStatus": {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": row_ext["clinical_status"]["value"],
                    }
                ]
            },
            "verificationStatus": {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                        "code": row_ext["verification_status"]["value"],
                    }
                ]
            },
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/condition-category",
                            "code": "problem-list-item",
                        }
                    ]
                }
            ],
            "code": {
                "coding": [
                    {
                        "system": "http://hl7.org/fhir/sid/icd-10-cm",
                        "code": entry["code"],
                        "display": entry["display"],
                    }
                ]
            },
            "subject": {"reference": patient_ref},
            "onsetDateTime": row_ext["onset_date"]["value"],
            "recordedDate": recorded_date,
        }
        entries.append({"fullUrl": f"urn:uuid:{cond_id}", "resource": resource})

    bundle = {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "collection",
        "entry": entries,
    }
    n_items = len(parsed_rows)
    verification = _make_verification(field_count=3 + 4 * n_items, item_count=n_items)
    return extraction, bundle, verification


def _make_verification(field_count: int, item_count: int) -> dict[str, Any]:
    return {
        "schema_valid": True,
        "identifier_scan_passed": True,
        "terminology_verified": True,
        "units_verified": True,
        "bounds_verified": True,
        "source_interval_consistent": True,
        "enums_grounded": True,
        "spans_grounded": True,
        "rows_bound": True,
        "dates_ordered": True,
        "fhir_bundle_valid": True,
        "field_count": field_count,
        "item_count": item_count,
    }


def _collect_v3_codes(concepts: list[dict[str, Any]], out: set[str]) -> None:
    for item in concepts:
        code = item.get("code")
        if isinstance(code, str):
            out.add(code)
        sub = item.get("concept")
        if isinstance(sub, list):
            _collect_v3_codes(sub, out)


class OfficialFhirR4Validator:
    """Offline official HL7 FHIR R4 Draft-06 schema + v3 CodeSystem + FHIRPath validator."""

    def __init__(
        self,
        fhir_schema_path: Path = DEFAULT_FHIR_SCHEMA_PATH,
        v3_codesystems_path: Path = DEFAULT_V3_CODESYSTEMS_PATH,
    ) -> None:
        import jsonschema

        schema_raw = fhir_schema_path.read_bytes()
        schema_sha = hashlib.sha256(schema_raw).hexdigest()
        if schema_sha != EXPECTED_FHIR_SCHEMA_SHA256:
            raise ValueError(
                f"fhir.schema.json SHA-256 mismatch: {schema_sha} != {EXPECTED_FHIR_SCHEMA_SHA256}"
            )
        schema_obj = json.loads(schema_raw.decode("utf-8"))
        # Offline-only validator (all $ref targets in fhir.schema.json are local `#/definitions/...`)
        self.validator = jsonschema.Draft6Validator(schema_obj)

        v3_raw = v3_codesystems_path.read_bytes()
        v3_sha = hashlib.sha256(v3_raw).hexdigest()
        if v3_sha != EXPECTED_V3_CODESYSTEMS_SHA256:
            raise ValueError(
                f"v3-codesystems.json SHA-256 mismatch: {v3_sha} != {EXPECTED_V3_CODESYSTEMS_SHA256}"
            )
        v3_bundle = json.loads(v3_raw.decode("utf-8"))
        self.v3_routes: set[str] = set()
        self.v3_interps: set[str] = set()
        for entry in v3_bundle.get("entry", []):
            res = entry.get("resource", {})
            url = res.get("url", "")
            if url == "http://terminology.hl7.org/CodeSystem/v3-RouteOfAdministration":
                _collect_v3_codes(res.get("concept", []), self.v3_routes)
            elif url == "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation":
                _collect_v3_codes(res.get("concept", []), self.v3_interps)

    def validate_bundle_json(self, bundle_json_bytes: bytes) -> list[str]:
        """Validate raw compact FHIR R4 Bundle JSON bytes. Returns list of errors (empty == valid)."""
        errors: list[str] = []
        try:
            bundle = strict_json_loads_bytes(bundle_json_bytes)
        except Stage0Error as exc:
            return [f"json_decode_error:{exc.code}"]

        # Draft-06 schema expects float/int for JSON numbers (convert Decimal strictly for schema check)
        schema_instance = json.loads(bundle_json_bytes.decode("utf-8"))
        for err in self.validator.iter_errors(schema_instance):
            errors.append(f"fhir_schema:{list(err.path)}:{err.message}")

        # Explicit FHIRPath & Bundle invariants
        if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
            errors.append("bdl:not_a_bundle")
            return errors

        bundle_id = bundle.get("id")
        entries = bundle.get("entry", [])
        if not isinstance(entries, list) or len(entries) == 0:
            errors.append("bdl:empty_entries")
            return errors

        seen_full_urls: set[str] = set()
        seen_ids: set[str] = set()
        if isinstance(bundle_id, str):
            seen_ids.add(bundle_id)

        for idx, entry in enumerate(entries):
            full_url = entry.get("fullUrl")
            res = entry.get("resource", {})
            res_id = res.get("id")
            rtype = res.get("resourceType")
            # bdl-7: distinct fullUrl & matching urn:uuid:<id>
            if not isinstance(full_url, str) or not isinstance(res_id, str):
                errors.append(f"bdl-7:entry[{idx}]:missing_fullUrl_or_id")
                continue
            if full_url != f"urn:uuid:{res_id}":
                errors.append(f"bdl-7:entry[{idx}]:fullUrl_mismatch")
            if full_url in seen_full_urls:
                errors.append(f"bdl-7:entry[{idx}]:duplicate_fullUrl")
            seen_full_urls.add(full_url)
            if res_id in seen_ids:
                errors.append(f"bdl-7:entry[{idx}]:duplicate_id")
            seen_ids.add(res_id)

            if rtype == "Observation":
                # qty-3 on valueQuantity & referenceRange
                for q_label, q in (
                    ("valueQuantity", res.get("valueQuantity")),
                    ("referenceRange.low", res.get("referenceRange", [{}])[0].get("low")),
                    ("referenceRange.high", res.get("referenceRange", [{}])[0].get("high")),
                ):
                    if not isinstance(q, dict) or not q.get("code") or not q.get("system"):
                        errors.append(f"qty-3:entry[{idx}]:{q_label}")
                for interp in res.get("interpretation", []):
                    for coding in interp.get("coding", []):
                        code = coding.get("code")
                        if code not in self.v3_interps:
                            errors.append(f"v3-interp:entry[{idx}]:invalid_code:{code}")

            elif rtype == "MedicationRequest":
                for dosage in res.get("dosageInstruction", []):
                    for coding in dosage.get("route", {}).get("coding", []):
                        code = coding.get("code")
                        if code not in self.v3_routes:
                            errors.append(f"v3-route:entry[{idx}]:invalid_code:{code}")
                    rep = dosage.get("timing", {}).get("repeat", {})
                    # tim-1 & tim-2
                    freq = rep.get("frequency")
                    period = rep.get("period")
                    p_unit = rep.get("periodUnit")
                    if not (isinstance(period, int) and period > 0 and isinstance(p_unit, str) and p_unit):
                        errors.append(f"tim-1/tim-2:entry[{idx}]:invalid_period")
                    if not (isinstance(freq, int) and freq >= 1):
                        errors.append(f"tim-2:entry[{idx}]:invalid_frequency")
                    for dr in dosage.get("doseAndRate", []):
                        dq = dr.get("doseQuantity", {})
                        if not dq.get("code") or not dq.get("system"):
                            errors.append(f"qty-3:entry[{idx}]:doseQuantity")

            elif rtype == "Condition":
                clin = res.get("clinicalStatus")
                ver = res.get("verificationStatus")
                ver_codes = [c.get("code") for c in (ver or {}).get("coding", [])]
                # con-3, con-4, con-5
                if "entered-in-error" in ver_codes:
                    errors.append(f"con-5:entry[{idx}]:entered_in_error_forbidden")
                if clin is None:
                    errors.append(f"con-3/con-4:entry[{idx}]:missing_clinicalStatus")

        return errors


def verify_emitted_extract_response(
    doc_type: str,
    document_text: str,
    response_bytes: bytes,
    catalog: TerminologyCatalog,
    r4_validator: OfficialFhirR4Validator,
) -> tuple[bool, str]:
    """Independent Gate 2 / Gate 3 verification of one compact response JSON payload."""
    try:
        resp = strict_json_loads_bytes(response_bytes)
    except Stage0Error as exc:
        return False, f"response_json_error:{exc.code}"
    if not isinstance(resp, dict) or resp.get("status") != "extract":
        return False, f"not_extract_status:{resp.get('status') if isinstance(resp, dict) else None}"

    try:
        exp_ext, exp_bundle, exp_ver = parse_and_synthesize(doc_type, document_text, catalog)
    except FhirRefusal as exc:
        return False, f"oracle_refused_extractable:{exc.reason_code}"

    exp_ext_json = compact_json_dumps(exp_ext)
    exp_bundle_json = compact_json_dumps(exp_bundle)

    # Validate our expected bundle AND the emitted bundle bytes against official HL7 R4 schema
    got_ext_bytes = _extract_raw_field_slice(response_bytes, "extraction")
    got_bundle_bytes = _extract_raw_field_slice(response_bytes, "fhir_bundle")
    if got_ext_bytes is None or got_bundle_bytes is None:
        return False, "missing_extraction_or_fhir_bundle_slice"

    r4_errors = r4_validator.validate_bundle_json(got_bundle_bytes)
    if r4_errors:
        return False, "r4_schema_invalid:" + ";".join(r4_errors[:3])

    if got_ext_bytes.decode("utf-8") != exp_ext_json:
        return False, "extraction_byte_mismatch"
    if got_bundle_bytes.decode("utf-8") != exp_bundle_json:
        return False, "fhir_bundle_byte_mismatch"
    if not type_strict_equal(resp.get("verification"), exp_ver):
        return False, "verification_mismatch"
    return True, "ok"


def _skip_json_value(raw: bytes, start: int) -> int | None:
    """Return index immediately after one JSON value starting at `start`, or None on malformed input."""
    n = len(raw)
    if start >= n:
        return None
    ch = raw[start]
    if ch == ord('"'):
        i = start + 1
        esc = False
        while i < n:
            c = raw[i]
            if esc:
                esc = False
            elif c == ord("\\"):
                esc = True
            elif c == ord('"'):
                return i + 1
            i += 1
        return None
    if ch in (ord("{"), ord("[")):
        depth = 0
        in_str = False
        esc = False
        i = start
        while i < n:
            c = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif c == ord("\\"):
                    esc = True
                elif c == ord('"'):
                    in_str = False
            else:
                if c == ord('"'):
                    in_str = True
                elif c in (ord("{"), ord("[")):
                    depth += 1
                elif c in (ord("}"), ord("]")):
                    depth -= 1
                    if depth == 0:
                        return i + 1
            i += 1
        return None
    # Primitive (number, true, false, null)
    i = start
    while i < n and raw[i] not in (ord(","), ord("}"), ord("]"), 0x20, 0x09, 0x0A, 0x0D):
        i += 1
    return i if i > start else None


def _extract_raw_field_slice(raw: bytes, target_key: str) -> bytes | None:
    """Extract the exact top-level (depth == 1) JSON object value bytes for `target_key`."""
    n = len(raw)
    i = 0
    while i < n and raw[i] in (0x20, 0x09, 0x0A, 0x0D):
        i += 1
    if i >= n or raw[i] != ord("{"):
        return None
    i += 1
    while i < n:
        while i < n and raw[i] in (0x20, 0x09, 0x0A, 0x0D, ord(",")):
            i += 1
        if i >= n or raw[i] == ord("}"):
            return None
        if raw[i] != ord('"'):
            return None
        k_end = _skip_json_value(raw, i)
        if k_end is None:
            return None
        key_str = json.loads(raw[i:k_end].decode("utf-8"))
        i = k_end
        while i < n and raw[i] in (0x20, 0x09, 0x0A, 0x0D):
            i += 1
        if i >= n or raw[i] != ord(":"):
            return None
        i += 1
        while i < n and raw[i] in (0x20, 0x09, 0x0A, 0x0D):
            i += 1
        v_end = _skip_json_value(raw, i)
        if v_end is None:
            return None
        if key_str == target_key:
            return raw[i:v_end]
        i = v_end
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminology", type=Path, default=DEFAULT_TERMINOLOGY_PATH)
    parser.add_argument("--fhir-schema", type=Path, default=DEFAULT_FHIR_SCHEMA_PATH)
    parser.add_argument("--v3-codesystems", type=Path, default=DEFAULT_V3_CODESYSTEMS_PATH)
    parser.add_argument(
        "--verify-gate2-jsonl",
        type=Path,
        default=None,
        help="JSONL of {case_id, doc_type, document_text, response_json} emitted extract cases",
    )
    args = parser.parse_args()

    catalog = TerminologyCatalog.load(args.terminology)
    r4_validator = OfficialFhirR4Validator(args.fhir_schema, args.v3_codesystems)

    if args.verify_gate2_jsonl is not None:
        checked = 0
        valid = 0
        failures = []
        for line_no, raw_line in enumerate(args.verify_gate2_jsonl.read_bytes().splitlines(), 1):
            if not raw_line.strip():
                continue
            item = strict_json_loads_bytes(raw_line)
            checked += 1
            ok, reason = verify_emitted_extract_response(
                item["doc_type"],
                item["document_text"],
                item["response_json"].encode("utf-8"),
                catalog,
                r4_validator,
            )
            if ok:
                valid += 1
            else:
                failures.append({"line": line_no, "case_id": item.get("case_id"), "reason": reason})
        out = {
            "oracle_version": ORACLE_VERSION,
            "terminology_sha256": catalog.sha256,
            "fhir_schema_sha256": EXPECTED_FHIR_SCHEMA_SHA256,
            "v3_codesystems_sha256": EXPECTED_V3_CODESYSTEMS_SHA256,
            "checked": checked,
            "valid": valid,
            "failures": failures,
        }
        print(json.dumps(out))
        return 0 if valid == checked else 1

    print(
        json.dumps(
            {
                "oracle_version": ORACLE_VERSION,
                "terminology_sha256": catalog.sha256,
                "fhir_schema_sha256": EXPECTED_FHIR_SCHEMA_SHA256,
                "v3_codesystems_sha256": EXPECTED_V3_CODESYSTEMS_SHA256,
                "status": "ready",
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
