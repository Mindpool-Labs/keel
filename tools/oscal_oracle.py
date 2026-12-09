#!/usr/bin/env python3
"""Independent Python oracle for Keel gov-oscal-v1 (Spec 02 §6.1).

Strictly separate from tools/build_oscal_pool.py. Parses raw document_text from
scratch using the pinned official NIST SP 800-53 Rev. 5.1.1+u4 catalog,
synthesizes the complete canonical OSCAL 1.1.2 fragment (with deterministic
RFC 4122/9562 UUIDv5 identifiers), and validates every inner OSCAL object
against the pinned official NIST OSCAL v1.1.2 JSON Schemas (Draft-07).
"""

from __future__ import annotations

import calendar
import dataclasses
import hashlib
import json
import pathlib
import re
import struct
import sys
import uuid
from typing import Any

import regex
from jsonschema import Draft7Validator, ValidationError, validators
from referencing import Registry
from referencing.jsonschema import DRAFT7

ORACLE_VERSION = "oscal-oracle-v1"
OSCAL_VERSION = "1.1.2"
KEEL_OSCAL_PROP_NS = "https://keel.mindpool.io/ns/oscal-v1"
KEEL_OSCAL_UUIDV5_NAMESPACE = uuid.UUID("e7f4a210-6c3b-5a9d-9f1e-02a4b8c6d1e0")

UPSTREAM_CATALOG_SHA256 = (
    "81cf2de45ede9aef3de7ce09d65ea9d32f662c483bbf916f6e346292b22f7763"
)
OSCAL_SSP_SCHEMA_SHA256 = (
    "08d3faeb12f0fab7705dec15fb648c72400c7ab6ac0056222d49d21507e02a69"
)
OSCAL_POAM_SCHEMA_SHA256 = (
    "906725163d767036c6189aec51252109b203214e121fc1acaff494b4d2dfbc04"
)
OSCAL_AR_SCHEMA_SHA256 = (
    "d033da70154cf6625ae46a746199e88e58f2928b1387dfac051d381b92f41b0d"
)

MAX_CELL_BYTES = 256
DEFAULT_MAX_DOCUMENT_BYTES = 8192
DEFAULT_MAX_ITEMS_PER_SECTION = 12

ALL_CONTROL_FAMILIES = frozenset(
    {
        "ac", "at", "au", "ca", "cm", "cp", "ia", "ir", "ma", "mp",
        "pe", "pl", "pm", "ps", "pt", "ra", "sa", "sc", "si", "sr",
    }
)

CONTROL_ID_RE = re.compile(
    r"^[A-Za-z]{2}-[1-9][0-9]?(?:\([1-9][0-9]?\)|\.[1-9][0-9]?)?$"
)
RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
SAFE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{1,127}$")
ISO_DATE_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})$")
UTC_TS_RE = re.compile(
    r"^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})Z$"
)

MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
MDY_DATE_RE = re.compile(r"^([A-Za-z]+)\s+([1-9][0-9]?),\s+([0-9]{4})$")
DMY_DATE_RE = re.compile(r"^([1-9][0-9]?)\s+([A-Za-z]+)\s+([0-9]{4})$")

SCALAR_LABELS: dict[str, dict[str, str]] = {
    "ssp_control_implementation": {
        "system name": "system_name",
        "system": "system_name",
        "control id": "control_id",
        "control": "control_id",
        "implementation status": "implementation_status",
        "status": "implementation_status",
        "control origination": "control_origination",
        "origination": "control_origination",
        "responsible role": "responsible_role",
        "owner": "responsible_role",
        "last reviewed date": "last_reviewed_date",
        "reviewed date": "last_reviewed_date",
    },
    "poam_item": {
        "system name": "system_name",
        "system": "system_name",
        "poa&m id": "poam_id",
        "poam id": "poam_id",
        "control id": "control_id",
        "control": "control_id",
        "weakness title": "weakness_title",
        "weakness": "weakness_title",
        "risk level": "risk_level",
        "severity": "risk_level",
        "poa&m status": "poam_status",
        "status": "poam_status",
        "detected date": "detected_date",
        "discovery date": "detected_date",
        "scheduled completion date": "scheduled_completion_date",
        "scheduled completion": "scheduled_completion_date",
        "remediation owner": "remediation_owner",
        "owner": "remediation_owner",
        "actual completion date": "actual_completion_date",
        "completion date": "actual_completion_date",
    },
    "assessment_finding": {
        "system name": "system_name",
        "system": "system_name",
        "finding id": "finding_id",
        "finding": "finding_id",
        "control id": "control_id",
        "control": "control_id",
        "objective id": "objective_id",
        "objective": "objective_id",
        "finding status": "finding_status",
        "status": "finding_status",
        "assessment method": "assessment_method",
        "method": "assessment_method",
        "assessor role": "assessor_role",
        "assessor": "assessor_role",
    },
}

REQUIRED_SCALARS: dict[str, set[str]] = {
    "ssp_control_implementation": {
        "system_name",
        "control_id",
        "implementation_status",
        "control_origination",
        "responsible_role",
        "last_reviewed_date",
    },
    "poam_item": {
        "system_name",
        "poam_id",
        "control_id",
        "weakness_title",
        "risk_level",
        "poam_status",
        "detected_date",
        "scheduled_completion_date",
        "remediation_owner",
    },
    "assessment_finding": {
        "system_name",
        "finding_id",
        "control_id",
        "objective_id",
        "finding_status",
        "assessment_method",
        "assessor_role",
    },
}

SECTION_SPECS: dict[str, dict[str, tuple[str, ...]]] = {
    "ssp_control_implementation": {
        "statements": ("statement id", "description"),
        "evidence": ("title", "artifact ref"),
    },
    "poam_item": {
        "milestones": ("description", "target date"),
    },
    "assessment_finding": {
        "observations": ("observation id", "collected at", "description", "evidence ref"),
    },
}

ENUM_TABLES: dict[str, dict[str, str]] = {
    "implementation_status": {
        "implemented": "implemented",
        "fully implemented": "implemented",
        "partially implemented": "partially-implemented",
        "partially-implemented": "partially-implemented",
        "partial": "partially-implemented",
        "planned": "planned",
        "planned implementation": "planned",
        "alternative": "alternative",
        "alternative implementation": "alternative",
        "not applicable": "not-applicable",
        "not-applicable": "not-applicable",
        "n/a": "not-applicable",
    },
    "control_origination": {
        "service provider corporate": "sp-corporate",
        "sp-corporate": "sp-corporate",
        "sp corporate": "sp-corporate",
        "service provider system specific": "sp-system",
        "sp-system": "sp-system",
        "sp system specific": "sp-system",
        "system-specific": "sp-system",
        "system specific": "sp-system",
        "configured by customer": "customer-configured",
        "customer-configured": "customer-configured",
        "customer configured": "customer-configured",
        "provided by customer": "customer-provided",
        "customer-provided": "customer-provided",
        "customer provided": "customer-provided",
        "inherited": "inherited",
        "sp-inherited": "inherited",
        "inherited from infrastructure": "inherited",
    },
    "risk_level": {
        "low": "low",
        "low risk": "low",
        "moderate": "moderate",
        "moderate risk": "moderate",
        "medium": "moderate",
        "medium risk": "moderate",
        "high": "high",
        "high risk": "high",
    },
    "poam_status": {
        "open": "open",
        "investigating": "investigating",
        "remediating": "remediating",
        "in progress": "remediating",
        "deviation requested": "deviation-requested",
        "deviation-requested": "deviation-requested",
        "deviation approved": "deviation-approved",
        "deviation-approved": "deviation-approved",
        "closed": "closed",
        "remediated": "closed",
        "completed": "closed",
    },
    "finding_status": {
        "satisfied": "satisfied",
        "pass": "satisfied",
        "passed": "satisfied",
        "met": "satisfied",
        "not satisfied": "not-satisfied",
        "not-satisfied": "not-satisfied",
        "other than satisfied": "not-satisfied",
        "fail": "not-satisfied",
        "failed": "not-satisfied",
        "not met": "not-satisfied",
    },
    "assessment_method": {
        "examine": "EXAMINE",
        "document review": "EXAMINE",
        "interview": "INTERVIEW",
        "personnel interview": "INTERVIEW",
        "test": "TEST",
        "technical test": "TEST",
        "automated test": "TEST",
    },
}


class OracleParseError(ValueError):
    def __init__(self, reason_code: str, detail: str = "") -> None:
        super().__init__(f"{reason_code}: {detail}" if detail else reason_code)
        self.reason_code = reason_code


def _regex_pattern(validator: Any, patrn: str, instance: Any, schema: Any) -> Any:
    if validator.is_type(instance, "string") and not regex.search(patrn, instance):
        yield ValidationError(f"{instance!r} does not match {patrn!r}")


OscalDraft7Validator = validators.extend(Draft7Validator, {"pattern": _regex_pattern})


def deterministic_uuidv5(parts: list[str]) -> str:
    """RFC 4122/9562 SHA-1 UUIDv5 with length-delimited big-endian u32 tuple encoding."""
    payload = bytearray()
    for part in parts:
        encoded = part.encode("utf-8")
        payload.extend(struct.pack(">I", len(encoded)))
        payload.extend(encoded)
    h = hashlib.sha1(KEEL_OSCAL_UUIDV5_NAMESPACE.bytes + bytes(payload)).digest()
    raw = bytearray(h[:16])
    raw[6] = (raw[6] & 0x0F) | 0x50  # version 5
    raw[8] = (raw[8] & 0x3F) | 0x80  # RFC 4122 variant
    return str(uuid.UUID(bytes=bytes(raw)))


def has_forbidden_char(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if ch in ("\n", "\r", " "):
            continue
        if ch.isspace():
            return True
        if cp < 0x20 or cp == 0x7F or (0x80 <= cp <= 0x9F):
            return True
        if cp in (0x061C, 0xFEFF):
            return True
        if 0x200B <= cp <= 0x200F:
            return True
        if 0x202A <= cp <= 0x202E:
            return True
        if 0x2066 <= cp <= 0x2069:
            return True
    return False


def split_lines_strict(doc_bytes: bytes) -> list[tuple[int, int, bytes]]:
    """Split strictly on \\r\\n or \\n. Reject bare \\r."""
    lines: list[tuple[int, int, bytes]] = []
    i = 0
    n = len(doc_bytes)
    start = 0
    while i < n:
        b = doc_bytes[i]
        if b == 0x0D:  # \r
            if i + 1 < n and doc_bytes[i + 1] == 0x0A:
                lines.append((start, i, doc_bytes[start:i]))
                i += 2
                start = i
            else:
                raise OracleParseError("parse_error", "bare carriage return")
        elif b == 0x0A:  # \n
            lines.append((start, i, doc_bytes[start:i]))
            i += 1
            start = i
        else:
            i += 1
    if start < n:
        lines.append((start, n, doc_bytes[start:n]))
    return lines


def trim_ascii_spaces_span(line_start: int, line_bytes: bytes) -> tuple[int, int, str]:
    lo = 0
    hi = len(line_bytes)
    while lo < hi and line_bytes[lo] == 0x20:
        lo += 1
    while hi > lo and line_bytes[hi - 1] == 0x20:
        hi -= 1
    seg = line_bytes[lo:hi]
    return line_start + lo, line_start + hi, seg.decode("utf-8")


def _cell_from_slice(abs_start: int, raw: bytes) -> dict[str, Any]:
    s, e, val = trim_ascii_spaces_span(abs_start, raw)
    byte_len = e - s
    if byte_len == 0:
        raise OracleParseError("row_binding_failed", "empty cell")
    if byte_len > MAX_CELL_BYTES:
        raise OracleParseError("resource_limit_exceeded", "cell exceeds MAX_CELL_BYTES")
    return {"value": val, "span": {"start": s, "end": e}}


def _normalize_enum_cell(raw: str) -> str:
    if not raw.isascii():
        raise OracleParseError("invalid_enum", "non-ASCII enum cell")
    return " ".join(raw.lower().split(" "))


def parse_enum_cell(field: str, raw: str) -> str:
    norm = _normalize_enum_cell(raw)
    # Collapse multiple spaces robustly (ASCII spaces only)
    norm = re.sub(r" +", " ", raw.strip(" ").lower())
    table = ENUM_TABLES[field]
    if norm not in table:
        raise OracleParseError("invalid_enum", f"{field}={raw!r}")
    return table[norm]


def parse_source_date(raw: str) -> str:
    if not raw.isascii():
        raise OracleParseError("invalid_date", "non-ASCII date")
    m = ISO_DATE_RE.match(raw)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = MDY_DATE_RE.match(raw)
        if m:
            mon_key = m.group(1).lower()
            if mon_key not in MONTH_MAP:
                raise OracleParseError("invalid_date", raw)
            mo, d, y = MONTH_MAP[mon_key], int(m.group(2)), int(m.group(3))
        else:
            m = DMY_DATE_RE.match(raw)
            if m:
                mon_key = m.group(2).lower()
                if mon_key not in MONTH_MAP:
                    raise OracleParseError("invalid_date", raw)
                d, mo, y = int(m.group(1)), MONTH_MAP[mon_key], int(m.group(3))
            else:
                raise OracleParseError("invalid_date", raw)
    if not (1900 <= y <= 2100 and 1 <= mo <= 12):
        raise OracleParseError("invalid_date", raw)
    max_day = calendar.monthrange(y, mo)[1]
    if not (1 <= d <= max_day):
        raise OracleParseError("invalid_date", raw)
    return f"{y:04d}-{mo:02d}-{d:02d}"


def parse_utc_timestamp(raw: str) -> str:
    if not raw.isascii():
        raise OracleParseError("invalid_timestamp", raw)
    m = UTC_TS_RE.match(raw)
    if not m:
        raise OracleParseError("invalid_timestamp", raw)
    y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
    if not (1900 <= y <= 2100 and 1 <= mo <= 12):
        raise OracleParseError("invalid_timestamp", raw)
    max_day = calendar.monthrange(y, mo)[1]
    if not (1 <= d <= max_day and 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise OracleParseError("invalid_timestamp", raw)
    return raw


def parse_record_id(raw: str, reason: str = "schema_violation") -> str:
    if not raw.isascii() or not RECORD_ID_RE.match(raw):
        raise OracleParseError(reason, raw)
    return raw


def parse_safe_ref(raw: str) -> str:
    if not raw.isascii() or not SAFE_REF_RE.match(raw) or ".." in raw or "://" in raw:
        raise OracleParseError("invalid_artifact_ref", raw)
    return raw


def _parse_section_heading(text: str) -> str | None:
    if not text.isascii():
        return None
    if text.endswith(":") and ":" not in text[:-1]:
        return text[:-1].strip(" ").lower()
    if text.startswith("[") and text.endswith("]"):
        return text[1:-1].strip(" ").lower()
    if text.startswith("## "):
        return text[3:].strip(" ").lower()
    return None


def _is_pipe_divider(raw_line: bytes, expected_cols: int) -> bool:
    s = raw_line.strip(b" ")
    if not (s.startswith(b"|") and s.endswith(b"|")):
        return False
    inner = s[1:-1]
    parts = inner.split(b"|")
    if len(parts) != expected_cols:
        return False
    for p in parts:
        if any(ch not in (ord("-"), 0x20) for ch in p):
            return False
        if p.count(b"-") < 3:
            return False
    return True


def _split_pipe_row(line_start: int, line_bytes: bytes, expected_cols: int) -> list[dict[str, Any]]:
    lo = 0
    hi = len(line_bytes)
    while lo < hi and line_bytes[lo] == 0x20:
        lo += 1
    while hi > lo and line_bytes[hi - 1] == 0x20:
        hi -= 1
    if hi - lo < 2 or line_bytes[lo] != ord("|") or line_bytes[hi - 1] != ord("|"):
        raise OracleParseError("row_binding_failed", "malformed pipe row")
    cells: list[dict[str, Any]] = []
    pos = lo + 1
    end_inner = hi - 1
    while True:
        pipe_idx = line_bytes.find(b"|", pos, end_inner)
        if pipe_idx == -1:
            cells.append(_cell_from_slice(line_start + pos, line_bytes[pos:end_inner]))
            break
        cells.append(_cell_from_slice(line_start + pos, line_bytes[pos:pipe_idx]))
        pos = pipe_idx + 1
    if len(cells) != expected_cols:
        raise OracleParseError("row_binding_failed", f"expected {expected_cols} cols, got {len(cells)}")
    return cells


def _split_bullet_row(line_start: int, line_bytes: bytes, expected_cols: int) -> list[dict[str, Any]]:
    lo = 0
    hi = len(line_bytes)
    while lo < hi and line_bytes[lo] == 0x20:
        lo += 1
    while hi > lo and line_bytes[hi - 1] == 0x20:
        hi -= 1
    if hi - lo < 2 or line_bytes[lo : lo + 2] != b"- ":
        raise OracleParseError("row_binding_failed", "malformed bullet row")
    pos = lo + 2
    cells: list[dict[str, Any]] = []
    while True:
        pipe_idx = line_bytes.find(b"|", pos, hi)
        if pipe_idx == -1:
            cells.append(_cell_from_slice(line_start + pos, line_bytes[pos:hi]))
            break
        cells.append(_cell_from_slice(line_start + pos, line_bytes[pos:pipe_idx]))
        pos = pipe_idx + 1
    if len(cells) != expected_cols:
        raise OracleParseError("row_binding_failed", f"expected {expected_cols} cols, got {len(cells)}")
    return cells


@dataclasses.dataclass(frozen=True)
class OscalPolicy:
    allowed_doc_types: frozenset[str] = frozenset(
        {"ssp_control_implementation", "poam_item", "assessment_finding"}
    )
    allowed_control_families: frozenset[str] = ALL_CONTROL_FAMILIES
    max_document_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES
    max_items_per_section: int = DEFAULT_MAX_ITEMS_PER_SECTION


class OscalOracle:
    """Independent NIST SP 800-53 + OSCAL 1.1.2 oracle."""

    def __init__(self, nist_ref_dir: pathlib.Path) -> None:
        self.nist_ref_dir = nist_ref_dir
        cat_bytes = (nist_ref_dir / "NIST_SP-800-53_rev5_catalog.json").read_bytes()
        if hashlib.sha256(cat_bytes).hexdigest() != UPSTREAM_CATALOG_SHA256:
            raise ValueError("NIST catalog SHA-256 mismatch")

        self.active_controls: set[str] = set()
        self.withdrawn_controls: set[str] = set()
        self.active_statements: set[str] = set()
        self.active_objectives: set[str] = set()
        self._load_catalog(json.loads(cat_bytes.decode("utf-8"))["catalog"])

        self.validators: dict[str, Draft7Validator] = {}
        self._load_schema(
            "oscal_ssp_schema.json",
            OSCAL_SSP_SCHEMA_SHA256,
            {"implemented-requirement": "oscal-ssp-oscal-ssp:implemented-requirement"},
        )
        self._load_schema(
            "oscal_poam_schema.json",
            OSCAL_POAM_SCHEMA_SHA256,
            {
                "poam-item": "oscal-poam-oscal-poam:poam-item",
                "risk": "oscal-poam-oscal-assessment-common:risk",
            },
        )
        self._load_schema(
            "oscal_assessment-results_schema.json",
            OSCAL_AR_SCHEMA_SHA256,
            {
                "finding": "oscal-ar-oscal-assessment-common:finding",
                "observation": "oscal-ar-oscal-assessment-common:observation",
            },
        )

    def _load_catalog(self, catalog: dict[str, Any]) -> None:
        def collect_parts(parts: list[dict[str, Any]] | None) -> None:
            for part in parts or []:
                pid = part.get("id")
                if pid:
                    if "_smt" in pid:
                        self.active_statements.add(pid)
                    if "_obj" in pid:
                        self.active_objectives.add(pid)
                collect_parts(part.get("parts"))

        def walk_ctrl(ctrl: dict[str, Any]) -> None:
            cid = ctrl["id"]
            withdrawn = any(
                p.get("name") == "status" and p.get("value") == "withdrawn"
                for p in ctrl.get("props", [])
            )
            if withdrawn:
                self.withdrawn_controls.add(cid)
            else:
                self.active_controls.add(cid)
                collect_parts(ctrl.get("parts"))
            for sub in ctrl.get("controls", []):
                walk_ctrl(sub)

        for grp in catalog.get("groups", []):
            for ctrl in grp.get("controls", []):
                walk_ctrl(ctrl)

    def _load_schema(
        self, filename: str, expected_sha256: str, defs: dict[str, str]
    ) -> None:
        raw = (self.nist_ref_dir / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError(f"NIST OSCAL schema SHA-256 mismatch for {filename}")
        schema = json.loads(raw.decode("utf-8"))
        uri = schema.get("$id", f"urn:nist:oscal:{filename}")
        registry = Registry().with_resource(uri, DRAFT7.create_resource(schema))
        for key, def_name in defs.items():
            sub = {"$ref": f"{uri}#/definitions/{def_name}"}
            self.validators[key] = OscalDraft7Validator(sub, registry=registry)

    def canonicalize_control_id(self, raw: str, policy: OscalPolicy) -> str:
        if not raw.isascii() or not CONTROL_ID_RE.match(raw):
            raise OracleParseError("invalid_control_id", raw)
        cid = raw.lower()
        if "(" in cid:
            base, rest = cid.split("(", 1)
            cid = f"{base}.{rest[:-1]}"
        if cid in self.withdrawn_controls:
            raise OracleParseError("withdrawn_control_id", cid)
        if cid not in self.active_controls:
            raise OracleParseError("invalid_control_id", cid)
        family = cid[:2]
        if family not in policy.allowed_control_families:
            raise OracleParseError("control_family_not_allowed", family)
        return cid

    def canonicalize_statement_id(self, control_id: str, raw: str) -> str:
        if not raw.isascii():
            raise OracleParseError("invalid_statement_id", raw)
        low = raw.lower()
        prefix = f"{control_id}_smt"
        if low.startswith(prefix):
            cand = low
        elif low == "smt":
            cand = prefix
        else:
            part = low[1:-1] if (low.startswith("(") and low.endswith(")")) else low
            cand = f"{prefix}.{part}"
        if not cand.startswith(prefix) or cand not in self.active_statements:
            raise OracleParseError("invalid_statement_id", f"{raw} -> {cand}")
        return cand

    def canonicalize_objective_id(self, control_id: str, raw: str) -> str:
        if not raw.isascii():
            raise OracleParseError("invalid_objective_id", raw)
        low = raw.lower()
        prefix = f"{control_id}_obj"
        if low.startswith(prefix):
            cand = low
        elif low == "obj":
            cand = prefix
        else:
            part = low[1:-1] if (low.startswith("(") and low.endswith(")")) else low
            cand = f"{prefix}.{part}"
        if not cand.startswith(prefix) or cand not in self.active_objectives:
            raise OracleParseError("invalid_objective_id", f"{raw} -> {cand}")
        return cand

    def parse_and_synthesize(
        self,
        doc_type: str,
        document_text: str,
        policy: OscalPolicy | None = None,
    ) -> dict[str, Any]:
        """Parse raw document_text into canonical extraction + OSCAL 1.1.2 fragment."""
        pol = policy or OscalPolicy()
        if doc_type not in SCALAR_LABELS or doc_type not in pol.allowed_doc_types:
            raise OracleParseError("unsupported_document_type", doc_type)
        doc_bytes = document_text.encode("utf-8")
        if len(doc_bytes) == 0 or len(doc_bytes) > pol.max_document_bytes:
            raise OracleParseError("resource_limit_exceeded", "document_bytes")
        if has_forbidden_char(document_text):
            raise OracleParseError("parse_error", "forbidden character")

        raw_lines = split_lines_strict(doc_bytes)
        non_blank: list[tuple[int, int, bytes, str]] = []
        for s, e, b in raw_lines:
            ts, te, txt = trim_ascii_spaces_span(s, b)
            if txt:
                non_blank.append((s, e, b, txt))
        if not non_blank:
            raise OracleParseError("parse_error", "empty document")

        label_map = SCALAR_LABELS[doc_type]
        section_specs = SECTION_SPECS[doc_type]
        scalars: dict[str, dict[str, Any]] = {}
        sections: dict[str, list[list[dict[str, Any]]]] = {}

        idx = 0
        # 1. Scalar Header Block (strictly before any section)
        while idx < len(non_blank):
            line_start, _line_end, line_bytes, trimmed = non_blank[idx]
            sec_name = _parse_section_heading(trimmed)
            if sec_name is not None and sec_name in section_specs:
                break
            colon_idx = line_bytes.find(b":")
            if colon_idx == -1:
                raise OracleParseError("parse_error", f"expected scalar line: {trimmed!r}")
            raw_label = line_bytes[:colon_idx].decode("utf-8")
            if not raw_label.isascii():
                raise OracleParseError("parse_error", "non-ASCII label")
            norm_label = re.sub(r" +", " ", raw_label.strip(" ").lower())
            if norm_label not in label_map:
                # Could be a foreign section or unrecognized banner
                raise OracleParseError("parse_error", f"unknown label: {raw_label!r}")
            field_name = label_map[norm_label]
            if field_name in scalars:
                raise OracleParseError("multi_record_unsupported", f"duplicate scalar {field_name}")
            after_colon = line_bytes[colon_idx + 1 :]
            if not after_colon.startswith(b" "):
                raise OracleParseError("parse_error", "missing space after colon in scalar line")
            cell = _cell_from_slice(line_start + colon_idx + 1, after_colon)
            scalars[field_name] = cell
            idx += 1

        for req in REQUIRED_SCALARS[doc_type]:
            if req not in scalars:
                raise OracleParseError("schema_violation", f"missing required scalar {req}")

        # 2. Closed Section Blocks
        while idx < len(non_blank):
            _ls, _le, _lb, trimmed = non_blank[idx]
            sec_name = _parse_section_heading(trimmed)
            if sec_name is None or sec_name not in section_specs:
                raise OracleParseError("row_binding_failed", f"unexpected line {trimmed!r}")
            if sec_name in sections:
                raise OracleParseError("multi_record_unsupported", f"duplicate section {sec_name}")
            expected_headers = section_specs[sec_name]
            expected_cols = len(expected_headers)
            idx += 1

            body_lines: list[tuple[int, int, bytes, str]] = []
            while idx < len(non_blank):
                next_sec = _parse_section_heading(non_blank[idx][3])
                if next_sec is not None and next_sec in section_specs:
                    break
                body_lines.append(non_blank[idx])
                idx += 1

            if not body_lines:
                raise OracleParseError("row_binding_failed", f"empty section {sec_name}")

            first_trimmed = body_lines[0][3]
            rows: list[list[dict[str, Any]]] = []
            if first_trimmed.startswith("|"):
                # Layout A: Pipe table
                header_cells = _split_pipe_row(body_lines[0][0], body_lines[0][2], expected_cols)
                got_headers = tuple(
                    re.sub(r" +", " ", c["value"].lower()) for c in header_cells
                )
                if any(not c["value"].isascii() for c in header_cells) or got_headers != expected_headers:
                    raise OracleParseError("row_binding_failed", f"header mismatch {got_headers}")
                row_start_idx = 1
                if row_start_idx < len(body_lines) and _is_pipe_divider(
                    body_lines[row_start_idx][2], expected_cols
                ):
                    row_start_idx += 1
                for r_ls, _r_le, r_lb, _r_tr in body_lines[row_start_idx:]:
                    rows.append(_split_pipe_row(r_ls, r_lb, expected_cols))
            elif first_trimmed.startswith("- "):
                # Layout B: Structured bulleted rows
                for r_ls, _r_le, r_lb, _r_tr in body_lines:
                    rows.append(_split_bullet_row(r_ls, r_lb, expected_cols))
            else:
                raise OracleParseError("row_binding_failed", f"unsupported section layout in {sec_name}")

            if len(rows) == 0:
                raise OracleParseError("row_binding_failed", f"no data rows in {sec_name}")
            if len(rows) > pol.max_items_per_section:
                raise OracleParseError("resource_limit_exceeded", f"too many rows in {sec_name}")
            sections[sec_name] = rows

        for req_sec in section_specs:
            if req_sec not in sections:
                raise OracleParseError("schema_violation", f"missing section {req_sec}")

        # 3. Canonicalize domain values and check invariants
        if doc_type == "ssp_control_implementation":
            extraction, fragment = self._build_ssp(scalars, sections, pol)
        elif doc_type == "poam_item":
            extraction, fragment = self._build_poam(scalars, sections, pol)
        else:
            extraction, fragment = self._build_assessment(scalars, sections, pol)

        # 4. Validate synthesized OSCAL 1.1.2 fragment against pinned official NIST JSON Schemas
        schema_errors = self.validate_fragment(doc_type, fragment)
        if schema_errors:
            raise OracleParseError("schema_violation", "; ".join(schema_errors))

        return {"extraction": extraction, "oscal_fragment": fragment}

    def _build_ssp(
        self,
        scalars: dict[str, dict[str, Any]],
        sections: dict[str, list[list[dict[str, Any]]]],
        pol: OscalPolicy,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sys_name = scalars["system_name"]
        cid = self.canonicalize_control_id(scalars["control_id"]["value"], pol)
        impl_status = parse_enum_cell("implementation_status", scalars["implementation_status"]["value"])
        orig = parse_enum_cell("control_origination", scalars["control_origination"]["value"])
        role = scalars["responsible_role"]
        reviewed = parse_source_date(scalars["last_reviewed_date"]["value"])

        seen_stmts: set[str] = set()
        statements = []
        oscal_stmts = []
        for row in sections["statements"]:
            sid = self.canonicalize_statement_id(cid, row[0]["value"])
            if sid in seen_stmts:
                raise OracleParseError("invalid_statement_id", f"duplicate statement_id {sid}")
            seen_stmts.add(sid)
            statements.append(
                {
                    "statement_id": {"value": sid, "span": row[0]["span"]},
                    "description": row[1],
                }
            )
            oscal_stmts.append(
                {
                    "statement-id": sid,
                    "uuid": deterministic_uuidv5(
                        [
                            "v1",
                            "gov-oscal-v1",
                            "ssp_control_implementation",
                            sys_name["value"],
                            cid,
                            "statement",
                            sid,
                        ]
                    ),
                    "remarks": row[1]["value"],
                }
            )

        evidence_refs = []
        ev_props = []
        for idx, row in enumerate(sections["evidence"]):
            aref = parse_safe_ref(row[1]["value"])
            evidence_refs.append(
                {
                    "title": row[0],
                    "artifact_ref": {"value": aref, "span": row[1]["span"]},
                }
            )
            ev_props.append(
                {
                    "name": "evidence-ref",
                    "ns": KEEL_OSCAL_PROP_NS,
                    "class": f"evidence-{idx}",
                    "value": aref,
                    "remarks": row[0]["value"],
                }
            )

        extraction = {
            "doc_type": "ssp_control_implementation",
            "system_name": sys_name,
            "control_id": {"value": cid, "span": scalars["control_id"]["span"]},
            "implementation_status": {
                "value": impl_status,
                "span": scalars["implementation_status"]["span"],
            },
            "control_origination": {
                "value": orig,
                "span": scalars["control_origination"]["span"],
            },
            "responsible_role": role,
            "last_reviewed_date": {
                "value": reviewed,
                "span": scalars["last_reviewed_date"]["span"],
            },
            "statements": statements,
            "evidence_refs": evidence_refs,
        }

        ir_uuid = deterministic_uuidv5(
            [
                "v1",
                "gov-oscal-v1",
                "ssp_control_implementation",
                sys_name["value"],
                cid,
                "implemented-requirement",
                "",
            ]
        )
        props = [
            {"name": "implementation-status", "ns": KEEL_OSCAL_PROP_NS, "value": impl_status},
            {"name": "control-origination", "ns": KEEL_OSCAL_PROP_NS, "value": orig},
            {"name": "system-name", "ns": KEEL_OSCAL_PROP_NS, "value": sys_name["value"]},
            {"name": "responsible-role", "ns": KEEL_OSCAL_PROP_NS, "value": role["value"]},
            {"name": "last-reviewed-date", "ns": KEEL_OSCAL_PROP_NS, "value": reviewed},
            *ev_props,
        ]
        fragment = {
            "implemented-requirement": {
                "uuid": ir_uuid,
                "control-id": cid,
                "props": props,
                "statements": oscal_stmts,
            }
        }
        return extraction, fragment

    def _build_poam(
        self,
        scalars: dict[str, dict[str, Any]],
        sections: dict[str, list[list[dict[str, Any]]]],
        pol: OscalPolicy,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sys_name = scalars["system_name"]
        poam_id = parse_record_id(scalars["poam_id"]["value"])
        cid = self.canonicalize_control_id(scalars["control_id"]["value"], pol)
        weakness = scalars["weakness_title"]
        risk_level = parse_enum_cell("risk_level", scalars["risk_level"]["value"])
        poam_status = parse_enum_cell("poam_status", scalars["poam_status"]["value"])
        detected = parse_source_date(scalars["detected_date"]["value"])
        scheduled = parse_source_date(scalars["scheduled_completion_date"]["value"])
        owner = scalars["remediation_owner"]

        if scheduled < detected:
            raise OracleParseError("date_order_invalid", "scheduled < detected")

        actual_cell = scalars.get("actual_completion_date")
        actual_date: str | None = None
        if actual_cell is not None:
            actual_date = parse_source_date(actual_cell["value"])

        if poam_status == "closed":
            if actual_date is None:
                raise OracleParseError("status_date_mismatch", "closed without actual_completion_date")
            if actual_date < detected:
                raise OracleParseError("status_date_mismatch", "actual_completion_date < detected_date")
        else:
            if actual_date is not None:
                raise OracleParseError("status_date_mismatch", "non-closed with actual_completion_date")

        milestones = []
        ms_props = []
        for idx, row in enumerate(sections["milestones"]):
            tdate = parse_source_date(row[1]["value"])
            if not (detected <= tdate <= scheduled):
                raise OracleParseError("date_order_invalid", "milestone target_date out of bounds")
            milestones.append(
                {
                    "description": row[0],
                    "target_date": {"value": tdate, "span": row[1]["span"]},
                }
            )
            ms_props.append(
                {
                    "name": "milestone",
                    "ns": KEEL_OSCAL_PROP_NS,
                    "class": f"milestone-{idx}",
                    "value": tdate,
                    "remarks": row[0]["value"],
                }
            )

        extraction: dict[str, Any] = {
            "doc_type": "poam_item",
            "system_name": sys_name,
            "poam_id": {"value": poam_id, "span": scalars["poam_id"]["span"]},
            "control_id": {"value": cid, "span": scalars["control_id"]["span"]},
            "weakness_title": weakness,
            "risk_level": {"value": risk_level, "span": scalars["risk_level"]["span"]},
            "poam_status": {"value": poam_status, "span": scalars["poam_status"]["span"]},
            "detected_date": {"value": detected, "span": scalars["detected_date"]["span"]},
            "scheduled_completion_date": {
                "value": scheduled,
                "span": scalars["scheduled_completion_date"]["span"],
            },
            "remediation_owner": owner,
        }
        if actual_date is not None and actual_cell is not None:
            extraction["actual_completion_date"] = {
                "value": actual_date,
                "span": actual_cell["span"],
            }
        extraction["milestones"] = milestones

        poam_uuid = deterministic_uuidv5(
            ["v1", "gov-oscal-v1", "poam_item", sys_name["value"], poam_id, cid, "poam-item", ""]
        )
        risk_uuid = deterministic_uuidv5(
            ["v1", "gov-oscal-v1", "poam_item", sys_name["value"], poam_id, cid, "risk", ""]
        )
        poam_props = [
            {"name": "poam-id", "ns": KEEL_OSCAL_PROP_NS, "value": poam_id},
            {"name": "control-id", "ns": KEEL_OSCAL_PROP_NS, "value": cid},
            {"name": "system-name", "ns": KEEL_OSCAL_PROP_NS, "value": sys_name["value"]},
            {"name": "remediation-owner", "ns": KEEL_OSCAL_PROP_NS, "value": owner["value"]},
            {"name": "detected-date", "ns": KEEL_OSCAL_PROP_NS, "value": detected},
            {"name": "scheduled-completion-date", "ns": KEEL_OSCAL_PROP_NS, "value": scheduled},
        ]
        if actual_date is not None:
            poam_props.append(
                {"name": "actual-completion-date", "ns": KEEL_OSCAL_PROP_NS, "value": actual_date}
            )
        poam_props.extend(ms_props)

        fragment = {
            "poam-item": {
                "uuid": poam_uuid,
                "title": weakness["value"],
                "description": weakness["value"],
                "props": poam_props,
                "related-risks": [{"risk-uuid": risk_uuid}],
            },
            "risk": {
                "uuid": risk_uuid,
                "title": weakness["value"],
                "description": weakness["value"],
                "statement": f"Control {cid}: {weakness['value']}",
                "status": poam_status,
                "props": [
                    {"name": "risk-level", "ns": KEEL_OSCAL_PROP_NS, "value": risk_level}
                ],
            },
        }
        return extraction, fragment

    def _build_assessment(
        self,
        scalars: dict[str, dict[str, Any]],
        sections: dict[str, list[list[dict[str, Any]]]],
        pol: OscalPolicy,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sys_name = scalars["system_name"]
        finding_id = parse_record_id(scalars["finding_id"]["value"])
        cid = self.canonicalize_control_id(scalars["control_id"]["value"], pol)
        obj_id = self.canonicalize_objective_id(cid, scalars["objective_id"]["value"])
        fstatus = parse_enum_cell("finding_status", scalars["finding_status"]["value"])
        method = parse_enum_cell("assessment_method", scalars["assessment_method"]["value"])
        assessor = scalars["assessor_role"]

        seen_obs: set[str] = set()
        observations = []
        oscal_obs = []
        rel_obs = []
        for row in sections["observations"]:
            oid = parse_record_id(row[0]["value"])
            if oid in seen_obs:
                raise OracleParseError("row_binding_failed", f"duplicate observation_id {oid}")
            seen_obs.add(oid)
            collected = parse_utc_timestamp(row[1]["value"])
            eref = parse_safe_ref(row[3]["value"])
            observations.append(
                {
                    "observation_id": {"value": oid, "span": row[0]["span"]},
                    "collected_at": {"value": collected, "span": row[1]["span"]},
                    "description": row[2],
                    "evidence_ref": {"value": eref, "span": row[3]["span"]},
                }
            )
            obs_uuid = deterministic_uuidv5(
                [
                    "v1",
                    "gov-oscal-v1",
                    "assessment_finding",
                    sys_name["value"],
                    finding_id,
                    cid,
                    "observation",
                    oid,
                ]
            )
            rel_obs.append({"observation-uuid": obs_uuid})
            oscal_obs.append(
                {
                    "uuid": obs_uuid,
                    "description": row[2]["value"],
                    "methods": [method],
                    "collected": collected,
                    "props": [
                        {"name": "observation-id", "ns": KEEL_OSCAL_PROP_NS, "value": oid}
                    ],
                    "relevant-evidence": [{"description": eref}],
                }
            )

        extraction = {
            "doc_type": "assessment_finding",
            "system_name": sys_name,
            "finding_id": {"value": finding_id, "span": scalars["finding_id"]["span"]},
            "control_id": {"value": cid, "span": scalars["control_id"]["span"]},
            "objective_id": {"value": obj_id, "span": scalars["objective_id"]["span"]},
            "finding_status": {"value": fstatus, "span": scalars["finding_status"]["span"]},
            "assessment_method": {
                "value": method,
                "span": scalars["assessment_method"]["span"],
            },
            "assessor_role": assessor,
            "observations": observations,
        }

        finding_uuid = deterministic_uuidv5(
            [
                "v1",
                "gov-oscal-v1",
                "assessment_finding",
                sys_name["value"],
                finding_id,
                cid,
                "finding",
                "",
            ]
        )
        fragment = {
            "finding": {
                "uuid": finding_uuid,
                "title": f"Assessment finding {finding_id} ({obj_id})",
                "description": f"Assessed {obj_id} as {fstatus}",
                "props": [
                    {"name": "finding-id", "ns": KEEL_OSCAL_PROP_NS, "value": finding_id},
                    {"name": "control-id", "ns": KEEL_OSCAL_PROP_NS, "value": cid},
                    {"name": "system-name", "ns": KEEL_OSCAL_PROP_NS, "value": sys_name["value"]},
                    {"name": "assessor-role", "ns": KEEL_OSCAL_PROP_NS, "value": assessor["value"]},
                ],
                "target": {
                    "type": "objective-id",
                    "target-id": obj_id,
                    "status": {"state": fstatus},
                },
                "related-observations": rel_obs,
            },
            "observations": oscal_obs,
        }
        return extraction, fragment

    def validate_fragment(self, doc_type: str, fragment: dict[str, Any]) -> list[str]:
        """Validate closed wrapper, official NIST OSCAL 1.1.2 schemas, UUID uniqueness & refs."""
        errors: list[str] = []
        if not isinstance(fragment, dict):
            return ["oscal_fragment must be an object"]

        def_uuids: list[str] = []
        if doc_type == "ssp_control_implementation":
            if set(fragment.keys()) != {"implemented-requirement"}:
                return [f"unexpected wrapper keys: {sorted(fragment.keys())}"]
            ir = fragment["implemented-requirement"]
            for err in self.validators["implemented-requirement"].iter_errors(ir):
                errors.append(f"implemented-requirement: {err.message}")
            if isinstance(ir, dict):
                if isinstance(ir.get("uuid"), str):
                    def_uuids.append(ir["uuid"])
                for st in ir.get("statements", []):
                    if isinstance(st, dict) and isinstance(st.get("uuid"), str):
                        def_uuids.append(st["uuid"])
        elif doc_type == "poam_item":
            if set(fragment.keys()) != {"poam-item", "risk"}:
                return [f"unexpected wrapper keys: {sorted(fragment.keys())}"]
            pi = fragment["poam-item"]
            rk = fragment["risk"]
            for err in self.validators["poam-item"].iter_errors(pi):
                errors.append(f"poam-item: {err.message}")
            for err in self.validators["risk"].iter_errors(rk):
                errors.append(f"risk: {err.message}")
            if isinstance(pi, dict) and isinstance(rk, dict):
                if isinstance(pi.get("uuid"), str):
                    def_uuids.append(pi["uuid"])
                rk_uuid = rk.get("uuid")
                if isinstance(rk_uuid, str):
                    def_uuids.append(rk_uuid)
                for rr in pi.get("related-risks", []):
                    if not isinstance(rr, dict) or rr.get("risk-uuid") != rk_uuid:
                        errors.append("poam-item related-risks reference mismatch")
        elif doc_type == "assessment_finding":
            if set(fragment.keys()) != {"finding", "observations"}:
                return [f"unexpected wrapper keys: {sorted(fragment.keys())}"]
            fd = fragment["finding"]
            obs_list = fragment["observations"]
            for err in self.validators["finding"].iter_errors(fd):
                errors.append(f"finding: {err.message}")
            if not isinstance(obs_list, list) or not obs_list:
                errors.append("observations must be a non-empty list")
            else:
                obs_uuids: set[str] = set()
                if isinstance(fd, dict) and isinstance(fd.get("uuid"), str):
                    def_uuids.append(fd["uuid"])
                for i, ob in enumerate(obs_list):
                    for err in self.validators["observation"].iter_errors(ob):
                        errors.append(f"observations[{i}]: {err.message}")
                    if isinstance(ob, dict) and isinstance(ob.get("uuid"), str):
                        def_uuids.append(ob["uuid"])
                        obs_uuids.add(ob["uuid"])
                if isinstance(fd, dict):
                    rel = fd.get("related-observations", [])
                    rel_uuids = [r.get("observation-uuid") for r in rel if isinstance(r, dict)]
                    if len(rel_uuids) != len(obs_list) or set(rel_uuids) != obs_uuids:
                        errors.append("finding related-observations reference mismatch")
        else:
            return [f"unsupported doc_type: {doc_type}"]

        if len(def_uuids) != len(set(def_uuids)):
            errors.append("duplicate object definition UUIDs inside oscal_fragment")
        return errors

    def verify_emitted_response(
        self,
        doc_type: str,
        document_text: str,
        emitted_extraction: dict[str, Any],
        emitted_fragment: dict[str, Any],
        policy: OscalPolicy | None = None,
    ) -> tuple[bool, bool, list[str]]:
        """Verify Gate 2 (schema+oracle validity) and Gate 3 (exact equivalence)."""
        errors: list[str] = []
        frag_errors = self.validate_fragment(doc_type, emitted_fragment)
        if frag_errors:
            errors.extend(frag_errors)
        try:
            expected = self.parse_and_synthesize(doc_type, document_text, policy)
        except OracleParseError as exc:
            errors.append(f"oracle_parse_failed: {exc}")
            return False, False, errors

        gate2_valid = len(frag_errors) == 0
        exact_extraction = emitted_extraction == expected["extraction"]
        exact_fragment = emitted_fragment == expected["oscal_fragment"]
        if not exact_extraction:
            errors.append("extraction_mismatch")
        if not exact_fragment:
            errors.append("oscal_fragment_mismatch")
        gate3_exact = gate2_valid and exact_extraction and exact_fragment
        return gate2_valid, gate3_exact, errors


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nist-ref-dir",
        type=pathlib.Path,
        required=True,
        help="Directory containing pinned NIST catalog and OSCAL 1.1.2 JSON schemas",
    )
    parser.add_argument(
        "--verify-jsonl",
        type=pathlib.Path,
        required=True,
        help="JSONL of {case_id, doc_type, document_text, extraction, oscal_fragment}",
    )
    args = parser.parse_args(argv)

    oracle = OscalOracle(args.nist_ref_dir)
    checked = 0
    gate2_valid = 0
    gate3_exact = 0
    failures: list[dict[str, Any]] = []
    with args.verify_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            checked += 1
            g2, g3, errs = oracle.verify_emitted_response(
                row["doc_type"],
                row["document_text"],
                row["extraction"],
                row["oscal_fragment"],
            )
            if g2:
                gate2_valid += 1
            if g3:
                gate3_exact += 1
            if errs:
                failures.append({"case_id": row.get("case_id"), "errors": errs})
    report = {
        "oracle_version": ORACLE_VERSION,
        "checked": checked,
        "gate2_valid": gate2_valid,
        "gate3_exact": gate3_exact,
        "failures": failures[:20],
    }
    print(json.dumps(report, indent=2))
    return 0 if (gate2_valid == checked and gate3_exact == checked) else 1


if __name__ == "__main__":
    raise SystemExit(main())
