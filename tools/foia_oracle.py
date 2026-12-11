#!/usr/bin/env python3
"""Independent clean-room Python oracle for Keel `gov-foia-cui-v1` (Spec 04 §6.1).

Parses raw `document_text` from scratch, enforces the exact Stage 0 envelope gate and the
Stage A deterministic input gate (ASCII guard, classified-marking guard, raw-PII guard,
closed structural grammar, scalar/row/cross-row/document invariants in exact precedence
order), applies the exact ordered Stage B mismatch table, synthesizes compact canonical
`FoiaCuiTriagePackageV1` JSON bytes with length-delimited RFC 4122/9562 SHA-1 UUIDv5 IDs,
and validates every package offline against the pinned Draft-07
`schemas/keel-foia-triage-package-v1.schema.json`.

Inputs are verified by raw-byte SHA-256 before use:
  - `packs/gov-foia-cui-v1/catalog-v1.json`           (CATALOG_SHA256)
  - `schemas/keel-foia-triage-package-v1.schema.json` (PACKAGE_SCHEMA_SHA256)

Zero floating-point math. Every JSON ingress is decoded with duplicate-key rejection,
`parse_float=Decimal`, and non-standard constant rejection.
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

ORACLE_VERSION = "foia-oracle-v1"
PACK_ID = "gov-foia-cui-v1"
FOIA_CUI_SPEC_VERSION = "32-cfr-2002-foia-v1"
AUTHORITY_FRAMEWORK = "5-usc-552-32-cfr-2002"
PACKAGE_SCHEMA_VERSION = 1
SCHEMA_VERSION = 1

CATALOG_SHA256 = "3a9d0b61cf717b3a7fd8039029b8773cf62588708d6bf129cab3b31498c79d1f"
PACKAGE_SCHEMA_SHA256 = "d4a3238b4f1ffb198d55c58296bff1682ffdbafdb1207a0520cde1fdbfda5774"
KEEL_FOIA_UUIDV5_NAMESPACE = uuid.UUID("7e2a94c1-6b18-5f0d-9c3a-41d8e5f2b609")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = REPO_ROOT / "packs" / "gov-foia-cui-v1" / "catalog-v1.json"
DEFAULT_PACKAGE_SCHEMA_PATH = REPO_ROOT / "schemas" / "keel-foia-triage-package-v1.schema.json"

MAX_REQUEST_BYTES = 65_536
MAX_JSON_DEPTH = 32
MAX_DOCUMENT_BYTES = 4096
MAX_ITEMS_PER_SECTION = 4
MAX_CELL_BYTES = 256
MAX_ANCHOR_BYTES = 512
MAX_QUOTE_BYTES = 256
MAX_BANNER_TOKENS = 4
NONE_SENTINEL = "NONE"

VALID_DOC_TYPES = ("foia_exemption_review", "cui_marking_triage", "redaction_boundary_triage")
LIST_FIELDS = ("redactions", "markings", "boundaries")

# ---------------------------------------------------------------------------
# Closed vocabularies (Spec 04 §2.4, §4.3)
# ---------------------------------------------------------------------------

FORBIDDEN_PII_LABELS = frozenset({
    "name", "full name", "first name", "last name", "subject name", "requester name",
    "person name", "dob", "date of birth", "birth date", "ssn", "social security",
    "social security number", "ein", "tin", "passport", "passport number", "driver license",
    "phone", "telephone", "mobile", "fax", "email", "e-mail", "address", "street",
    "street address", "home address", "city", "zip", "zip code", "postal code",
    "account number", "bank account", "routing number", "credit card", "mrn",
    "medical record number",
})

# Classified-marking guard (ASCII case-insensitive; applied to the lowercased document).
_NB = r"(?<![a-z0-9])"   # left boundary: text start or non-alphanumeric byte
_NA = r"(?![a-z0-9])"    # right boundary: text end or non-alphanumeric byte
RE_CLASSIFIED_PHRASE = re.compile(_NB + r"(?:top secret|restricted data|formerly restricted data)" + _NA)
RE_CLASSIFIED_PREFIX = re.compile(_NB + r"(?:ts//|ts/sci|s//|c//|secret//|confidential//)")
RE_CLASSIFIED_SLASH = re.compile(
    r"/(?:sci|sap|tk|si|hcs|orcon|imcon|frd|rd|cnwdi|nato|fgi)" + _NA
)
RE_CLASSIFIED_TOKEN = re.compile(
    _NB + r"(?:ts|secret|confidential|sci|sap|rd|frd|orcon|cnwdi|hcs|imcon)" + _NA
)

# Raw-PII formatted patterns (ASCII only; the document is verified ASCII first).
RE_SSN = re.compile(r"(?<![0-9-])[0-9]{3}-[0-9]{2}-[0-9]{4}(?![0-9-])")
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_PHONE_PAREN = re.compile(r"(?:\+1[- ]?)?\([0-9]{3}\)[- .]?[0-9]{3}[- .][0-9]{4}")
RE_PHONE_SEP = re.compile(r"(?<![0-9-])[0-9]{3}[- .][0-9]{3}[- .][0-9]{4}(?![0-9-])")
RE_ZIP4 = re.compile(r"(?<![0-9-])[0-9]{5}-[0-9]{4}(?![0-9-])")
RE_IPV4 = re.compile(r"(?<![0-9.])[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(?![0-9.])")
URI_MARKERS = ("http://", "https://", "mailto:", "tel:")

OVERALL_DISPOSITION_MAP = {
    "partial_release": "partial_release", "partial release": "partial_release",
    "full_withhold": "full_withhold", "full withhold": "full_withhold",
    "refer_to_originator": "refer_to_originator", "refer to originator": "refer_to_originator",
    "refer": "refer_to_originator",
}
PII_CLASS_MAP = {
    "none": "none", "ssn": "ssn", "email": "email", "phone": "phone", "dob": "dob",
    "home_address": "home_address", "home address": "home_address",
    "financial_account": "financial_account", "financial account": "financial_account",
    "medical_record": "medical_record", "medical record": "medical_record",
    "personal_name": "personal_name", "personal name": "personal_name",
}
ACTION_MAP = {
    "redact": "redact", "withhold": "withhold",
    "segregate_release": "segregate_release", "segregate release": "segregate_release",
    "refer": "refer",
}
DESIGNATION_LEVEL_MAP = {
    "basic": "basic", "cui basic": "basic",
    "specified": "specified", "cui specified": "specified",
}
AUTHORITY_TYPE_MAP = {"basic": "basic", "specified": "specified"}
REDACTION_ACTION_MAP = {
    "mark_only": "mark_only", "mark only": "mark_only",
    "redact_for_public": "redact_for_public", "redact for public": "redact_for_public",
    "withhold_full": "withhold_full", "withhold full": "withhold_full",
}
SEGREGABILITY_STATUS_MAP = {
    "segregable": "segregable",
    "non_segregable": "non_segregable", "non segregable": "non_segregable",
    "requires_human_review": "requires_human_review",
    "requires human review": "requires_human_review",
}
BOUNDARY_CLARITY_MAP = {"clear": "clear", "ambiguous": "ambiguous"}
DISPOSITION_MAP = {
    "release": "release", "redact": "redact", "withhold": "withhold",
    "escalate_human": "escalate_human", "escalate human": "escalate_human",
}

MONTHS = {
    "January": 1, "Jan": 1, "February": 2, "Feb": 2, "March": 3, "Mar": 3,
    "April": 4, "Apr": 4, "May": 5, "June": 6, "Jun": 6, "July": 7, "Jul": 7,
    "August": 8, "Aug": 8, "September": 9, "Sep": 9, "October": 10, "Oct": 10,
    "November": 11, "Nov": 11, "December": 12, "Dec": 12,
}

# Scalar label tables, in the exact per-doc_type Stage A check order.
SCALAR_SPECS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "foia_exemption_review": [
        ("case_id", ("case id", "foia case id")),
        ("document_id", ("document id", "record id")),
        ("agency_code", ("agency code", "component")),
        ("review_date", ("review date", "triage date")),
        ("overall_disposition", ("overall disposition", "disposition")),
    ],
    "cui_marking_triage": [
        ("record_id", ("record id", "document id")),
        ("agency_code", ("agency code", "originating agency")),
        ("designation_level", ("designation level", "cui level")),
        ("banner_marking", ("banner marking", "cui banner")),
        ("review_date", ("review date", "triage date")),
        ("decontrol_date", ("decontrol date", "scheduled decontrol date")),
    ],
    "redaction_boundary_triage": [
        ("case_id", ("case id", "foia case id")),
        ("document_id", ("document id", "record id")),
        ("agency_code", ("agency code", "component")),
        ("review_date", ("review date", "triage date")),
        ("segregability_status", ("segregability status", "segregability")),
    ],
}

SECTION_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "foia_exemption_review": (
        "redactions",
        ("item id", "exemption code", "cui category", "pii class", "action", "page ref"),
    ),
    "cui_marking_triage": (
        "markings",
        ("portion id", "cui category", "authority type", "dissemination control",
         "redaction action"),
    ),
    "redaction_boundary_triage": (
        "boundaries",
        ("segment id", "start line", "end line", "exemption code", "boundary clarity",
         "disposition"),
    ),
}
ALL_SECTION_NAMES = ("redactions", "markings", "boundaries")

ROW_KEYS: dict[str, tuple[str, ...]] = {
    "foia_exemption_review": (
        "item_id", "exemption_code", "cui_category", "pii_class", "action", "page_ref",
    ),
    "cui_marking_triage": (
        "portion_id", "cui_category", "authority_type", "ldc", "redaction_action",
    ),
    "redaction_boundary_triage": (
        "segment_id", "start_line", "end_line", "exemption_code", "boundary_clarity",
        "disposition",
    ),
}
SHAPE = {
    "foia_exemption_review": (5, 6),
    "cui_marking_triage": (6, 5),
    "redaction_boundary_triage": (5, 6),
}


def scalar_keys(doc_type: str) -> tuple[str, ...]:
    return tuple(name for name, _ in SCALAR_SPECS[doc_type])


def list_key(doc_type: str) -> str:
    return SECTION_SPECS[doc_type][0]


# ---------------------------------------------------------------------------
# Errors and strict JSON
# ---------------------------------------------------------------------------


class Stage0Error(Exception):
    """Content-free Stage 0 transport/envelope error (`payload_too_large`, `parse_error`,
    `duplicate_json_key`, `schema_violation`)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class FoiaRefusal(Exception):
    """Typed `status: "refuse"` with one closed `FoiaRefuseReasonCode`."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


def compact_json_dumps(obj: Any) -> str:
    """Deterministic compact JSON serializer matching Rust `serde_json::to_string`."""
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


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise Stage0Error("duplicate_json_key")
        out[k] = v
    return out


def reject_nonstandard(_value: str) -> Any:
    raise Stage0Error("parse_error")


def json_nesting_depth(raw: bytes) -> int:
    """String-aware maximum `{`/`[` nesting depth (runs before any recursive parse)."""
    depth = 0
    max_depth = 0
    in_string = False
    escaped = False
    for b in raw:
        if in_string:
            if escaped:
                escaped = False
            elif b == 0x5C:
                escaped = True
            elif b == 0x22:
                in_string = False
            continue
        if b == 0x22:
            in_string = True
        elif b in (0x7B, 0x5B):
            depth += 1
            max_depth = max(max_depth, depth)
        elif b in (0x7D, 0x5D):
            depth = max(depth - 1, 0)
    return max_depth


def strict_json_loads_bytes(raw: bytes) -> Any:
    """Strict single-pass UTF-8 + JSON decode of raw bytes (duplicate keys, NaN/Infinity,
    invalid UTF-8, and trailing non-whitespace all rejected; floats kept as `Decimal`)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Stage0Error("parse_error") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_float=Decimal,
            parse_constant=reject_nonstandard,
        )
    except Stage0Error:
        raise
    except (ValueError, RecursionError) as exc:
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


# ---------------------------------------------------------------------------
# Pinned catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoiaCatalog:
    sha256: str
    exemptions: dict[str, str]                 # code -> title
    cui: dict[str, dict[str, Any]]             # code -> {name, basic_allowed, specified_allowed}
    ldcs: tuple[str, ...]
    agencies: frozenset[str]

    @classmethod
    def load(cls, path: Path = DEFAULT_CATALOG_PATH) -> FoiaCatalog:
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != CATALOG_SHA256:
            raise ValueError(f"catalog-v1.json SHA-256 mismatch: {sha} != {CATALOG_SHA256}")
        data = strict_json_loads_bytes(raw)
        if data.get("catalog_id") != "keel-foia-cui-core-v1" or data.get(
            "foia_cui_spec_version"
        ) != FOIA_CUI_SPEC_VERSION:
            raise ValueError("catalog-v1.json is not keel-foia-cui-core-v1")
        exemptions = {e["code"]: e["title"] for e in data["foia_exemptions"]}
        cui = {
            c["code"]: {
                "name": c["name"],
                "basic_allowed": c["basic_allowed"] is True,
                "specified_allowed": c["specified_allowed"] is True,
            }
            for c in data["cui_categories"]
        }
        ldcs = tuple(data["nara_ldcs"])
        agencies = frozenset(data["federal_agencies"])
        if (len(exemptions), len(cui), len(ldcs), len(agencies)) != (14, 24, 5, 32):
            raise ValueError("catalog-v1.json cardinality mismatch")
        return cls(sha256=sha, exemptions=exemptions, cui=cui, ldcs=ldcs, agencies=agencies)


# ---------------------------------------------------------------------------
# Offline Draft-07 package schema validator
# ---------------------------------------------------------------------------


class FoiaPackageSchemaValidator:
    """Offline-only `Draft7Validator` over the pinned triage-package schema (zero remote refs)."""

    def __init__(self, path: Path = DEFAULT_PACKAGE_SCHEMA_PATH) -> None:
        import jsonschema

        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != PACKAGE_SCHEMA_SHA256:
            raise ValueError(
                f"keel-foia-triage-package-v1.schema.json SHA-256 mismatch: "
                f"{sha} != {PACKAGE_SCHEMA_SHA256}"
            )
        schema = strict_json_loads_bytes(raw)
        if schema.get("$schema") != "http://json-schema.org/draft-07/schema#":
            raise ValueError("package schema is not Draft-07")
        jsonschema.Draft7Validator.check_schema(schema)
        self.sha256 = sha
        self.validator = self._offline_validator(jsonschema, schema)

    @staticmethod
    def _offline_validator(jsonschema: Any, schema: dict[str, Any]) -> Any:
        try:
            from referencing import Registry
            from referencing.exceptions import NoSuchResource
        except ImportError:  # jsonschema < 4.18 resolves only local `#/definitions/...`
            return jsonschema.Draft7Validator(schema)

        def refuse_remote(uri: str) -> Any:
            raise NoSuchResource(ref=uri)

        return jsonschema.Draft7Validator(schema, registry=Registry(retrieve=refuse_remote))

    def validate_package_json(self, package_json_bytes: bytes) -> list[str]:
        """Validate raw compact package JSON bytes. Returns a list of errors (empty == valid)."""
        try:
            package = strict_json_loads_bytes(package_json_bytes)
        except Stage0Error as exc:
            return [f"json_decode_error:{exc.code}"]
        errors = [
            f"package_schema:{list(err.absolute_path)}:{err.message}"
            for err in self.validator.iter_errors(package)
        ]
        if errors or not isinstance(package, dict):
            return errors or ["package_not_object"]
        ids = [package.get("package_id")] + [e.get("entry_id") for e in package.get("entries", [])]
        if len(set(ids)) != len(ids):
            errors.append("package:uuidv5_ids_not_distinct")
        return errors


# ---------------------------------------------------------------------------
# Stage A guards
# ---------------------------------------------------------------------------


def check_document_characters(doc: str) -> None:
    """Whole-document character guard: printable ASCII, LF, or complete CRLF only."""
    raw = doc.encode("utf-8")
    n = len(raw)
    for i, b in enumerate(raw):
        if 0x20 <= b <= 0x7E or b == 0x0A:
            continue
        if b == 0x0D and i + 1 < n and raw[i + 1] == 0x0A:
            continue
        raise FoiaRefusal("unsupported_layout")


def has_classified_marking(doc: str) -> bool:
    hay = doc.lower()
    return bool(
        RE_CLASSIFIED_PHRASE.search(hay)
        or RE_CLASSIFIED_PREFIX.search(hay)
        or RE_CLASSIFIED_SLASH.search(hay)
        or RE_CLASSIFIED_TOKEN.search(hay)
    )


def has_forbidden_pii_label(doc: str) -> bool:
    for raw_line in doc.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if ":" in line:
            label = line.split(":", 1)[0].strip(" ").lower()
            if label in FORBIDDEN_PII_LABELS:
                return True
    return False


def has_pii_pattern(doc: str) -> bool:
    hay = doc.lower()
    if any(m in hay for m in URI_MARKERS):
        return True
    return any(
        p.search(hay)
        for p in (RE_SSN, RE_EMAIL, RE_PHONE_PAREN, RE_PHONE_SEP, RE_ZIP4, RE_IPV4)
    )


def check_classified_markings(doc: str) -> None:
    if has_classified_marking(doc):
        raise FoiaRefusal("classified_marking_detected")


def check_raw_pii(doc: str) -> None:
    if has_forbidden_pii_label(doc) or has_pii_pattern(doc):
        raise FoiaRefusal("raw_pii_detected")


# ---------------------------------------------------------------------------
# Lines, cells, and the closed structural grammar
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocLine:
    text: str
    start: int


@dataclass(frozen=True)
class Cell:
    text: str
    start: int
    end: int

    def span(self) -> dict[str, int]:
        return {"start": self.start, "end": self.end}


def split_document_lines(doc: str) -> list[DocLine]:
    out: list[DocLine] = []
    offset = 0
    segments = doc.split("\n")
    for idx, raw in enumerate(segments):
        terminated = idx + 1 < len(segments)
        text = raw[:-1] if terminated and raw.endswith("\r") else raw
        if "\r" in text:
            raise FoiaRefusal("unsupported_layout")
        out.append(DocLine(text=text, start=offset))
        offset += len(raw) + 1
    return out


def make_cell(segment: str, base: int) -> Cell:
    without_lead = segment.lstrip(" ")
    lead = len(segment) - len(without_lead)
    text = without_lead.rstrip(" ")
    if not text:
        raise FoiaRefusal("row_binding_failed")
    if len(text) > MAX_CELL_BYTES:
        raise FoiaRefusal("resource_limit_exceeded")
    start = base + lead
    return Cell(text=text, start=start, end=start + len(text))


def split_pipes(segment: str, base: int) -> list[tuple[str, int]]:
    out = []
    offset = base
    for piece in segment.split("|"):
        out.append((piece, offset))
        offset += len(piece) + 1
    return out


def split_table_row(text: str, start: int) -> list[tuple[str, int]] | None:
    if len(text) < 2 or not text.startswith("|") or not text[1:].endswith("|"):
        return None
    return split_pipes(text[1:-1], start + 1)


def _is_divider_like(piece: str) -> bool:
    return "-" in piece and all(ch in "- " for ch in piece)


def _is_valid_divider_cell(piece: str) -> bool:
    t = piece.strip(" ")
    return len(t) >= 3 and all(ch == "-" for ch in t)


def classify_heading(trimmed: str, own: str) -> str | None:
    """Returns `"own"`, `"foreign"`, or `None` (not a heading)."""

    def classify(name: str) -> str:
        return "own" if name.lower() == own else "foreign"

    if trimmed.startswith("[") and trimmed[1:].endswith("]"):
        return classify(trimmed[1:-1])
    if trimmed.startswith("## "):
        return classify(trimmed[3:])
    if trimmed.endswith(":"):
        name = trimmed[:-1]
        if name.lower() in ALL_SECTION_NAMES:
            return classify(name)
    return None


class _Section:
    def __init__(self, columns: tuple[str, ...]) -> None:
        self.columns = columns
        self.layout: str | None = None
        self.divider_allowed = False
        self.blank_in_table = False
        self.rows: list[list[Cell]] = []

    def note_blank(self) -> None:
        if self.layout == "table":
            self.blank_in_table = True

    def push_row(self, pieces: list[tuple[str, int]], max_items: int) -> None:
        if len(self.rows) >= max_items:
            raise FoiaRefusal("resource_limit_exceeded")
        if len(pieces) != len(self.columns):
            raise FoiaRefusal("row_binding_failed")
        self.rows.append([make_cell(p, base) for p, base in pieces])

    def push_bullet(self, text: str, start: int, max_items: int) -> None:
        if not text.startswith("- "):
            raise FoiaRefusal("unsupported_layout")
        self.push_row(split_pipes(text[2:], start + 2), max_items)

    def table_header(self, text: str, start: int) -> None:
        pieces = split_table_row(text, start)
        if pieces is None:
            raise FoiaRefusal("unsupported_layout")
        header_ok = len(pieces) == len(self.columns) and all(
            p.strip(" ").lower() == c for (p, _), c in zip(pieces, self.columns)
        )
        if not header_ok:
            raise FoiaRefusal("unsupported_layout")
        self.layout = "table"
        self.divider_allowed = True

    def table_line(self, text: str, start: int, max_items: int) -> None:
        if self.blank_in_table:
            raise FoiaRefusal("unsupported_layout")
        pieces = split_table_row(text, start)
        if pieces is None:
            raise FoiaRefusal("unsupported_layout")
        if all(_is_divider_like(p) for p, _ in pieces):
            valid = (
                self.divider_allowed
                and len(pieces) == len(self.columns)
                and all(_is_valid_divider_cell(p) for p, _ in pieces)
            )
            if not valid:
                raise FoiaRefusal("unsupported_layout")
            self.divider_allowed = False
            return
        self.divider_allowed = False
        self.push_row(pieces, max_items)

    def consume(self, line: DocLine, max_items: int) -> bool:
        text = line.text.rstrip(" ")
        body = text.lstrip(" ")
        is_table = body.startswith("|")
        is_bullet = body.startswith("- ")
        if not is_table and not is_bullet:
            return False
        if len(body) != len(text):
            raise FoiaRefusal("unsupported_layout")
        if self.layout is None and is_table:
            self.table_header(text, line.start)
        elif self.layout is None:
            self.layout = "bullets"
            self.push_bullet(text, line.start, max_items)
        elif self.layout == "table" and is_table:
            self.table_line(text, line.start, max_items)
        elif self.layout == "bullets" and is_bullet:
            self.push_bullet(text, line.start, max_items)
        else:
            raise FoiaRefusal("unsupported_layout")
        return True


def _find_label(label: str, doc_type: str) -> str | None:
    key = label.lower()
    for field_name, aliases in SCALAR_SPECS[doc_type]:
        if key in aliases:
            return field_name
    return None


def parse_structure(
    doc_type: str, lines: list[DocLine], max_items: int
) -> tuple[dict[str, Cell], list[list[Cell]]]:
    sec_name, columns = SECTION_SPECS[doc_type]
    scalars: dict[str, Cell] = {}
    section: _Section | None = None

    for line in lines:
        trimmed = line.text.strip(" ")
        if not trimmed:
            if section is not None:
                section.note_blank()
            continue
        heading = classify_heading(trimmed, sec_name)
        if heading == "own":
            if section is not None:
                raise FoiaRefusal("multi_record_unsupported")
            section = _Section(columns)
            continue
        if heading == "foreign":
            raise FoiaRefusal("unsupported_layout")
        if section is None:
            if ":" not in line.text:
                raise FoiaRefusal("unsupported_layout")
            label_part, value_part = line.text.split(":", 1)
            field_name = _find_label(label_part.strip(" "), doc_type)
            if field_name is None:
                raise FoiaRefusal("unsupported_layout")
            if not value_part.startswith(" "):
                raise FoiaRefusal("unsupported_layout")
            if field_name in scalars:
                raise FoiaRefusal("multi_record_unsupported")
            scalars[field_name] = make_cell(value_part, line.start + len(label_part) + 1)
            continue
        if not section.consume(line, max_items):
            repeats = False
            if ":" in line.text:
                f = _find_label(line.text.split(":", 1)[0].strip(" "), doc_type)
                repeats = f is not None and f in scalars
            raise FoiaRefusal("multi_record_unsupported" if repeats else "unsupported_layout")

    for field_name, _ in SCALAR_SPECS[doc_type]:
        if field_name not in scalars:
            raise FoiaRefusal("row_binding_failed")
    if section is None or not section.rows:
        raise FoiaRefusal("row_binding_failed")
    return scalars, section.rows


# ---------------------------------------------------------------------------
# Field grammars
# ---------------------------------------------------------------------------

_DIGITS = frozenset("0123456789")


def _digits_in(s: str, lo: int, hi: int) -> bool:
    return lo <= len(s) <= hi and all(ch in _DIGITS for ch in s)


def _year_serial_id(s: str, prefix: str) -> bool:
    if not s.startswith(prefix):
        return False
    rest = s[len(prefix):]
    if "-" not in rest:
        return False
    year, serial = rest.split("-", 1)
    return _digits_in(year, 4, 4) and year[:2] in ("19", "20") and _digits_in(serial, 4, 8)


def _prefixed_digits(s: str, prefix: str, lo: int, hi: int) -> bool:
    return s.startswith(prefix) and _digits_in(s[len(prefix):], lo, hi)


def is_valid_case_id(s: str) -> bool:
    return _year_serial_id(s, "FOIA-")


def is_valid_document_id(s: str) -> bool:
    return _prefixed_digits(s, "DOC-", 6, 16)


def is_valid_record_id(s: str) -> bool:
    return _year_serial_id(s, "CUI-")


def is_valid_item_id(s: str) -> bool:
    return _prefixed_digits(s, "RED-", 3, 6)


def is_valid_portion_id(s: str) -> bool:
    return _prefixed_digits(s, "SEC-", 2, 4)


def is_valid_segment_id(s: str) -> bool:
    return _prefixed_digits(s, "SEG-", 3, 6)


def parse_line_number(s: str) -> int | None:
    """`^[1-9][0-9]{0,3}$` -> `1..=9999`."""
    if not s or s[0] == "0" or len(s) > 4 or not all(ch in _DIGITS for ch in s):
        return None
    return int(s)


def parse_page_ref(s: str) -> tuple[int, ...] | None:
    """`^p\\.([1-9][0-9]{0,3})(?:-([1-9][0-9]{0,3}))?$`; a range needs `A < B`."""
    if not s.startswith("p."):
        return None
    rest = s[2:]
    if "-" not in rest:
        n = parse_line_number(rest)
        return None if n is None else (n,)
    a_s, b_s = rest.split("-", 1)
    a = parse_line_number(a_s)
    b = parse_line_number(b_s)
    if a is None or b is None or not a < b:
        return None
    return (a, b)


def normalize_enum_cell(cell: str) -> str:
    return " ".join(w for w in cell.split(" ") if w).lower()


def parse_enum(cell: str, mapping: dict[str, str]) -> str:
    key = normalize_enum_cell(cell)
    if key not in mapping:
        raise FoiaRefusal("invalid_enum")
    return mapping[key]


def _days_in_month(year: int, month: int) -> int:
    if month in (1, 3, 5, 7, 8, 10, 12):
        return 31
    if month in (4, 6, 9, 11):
        return 30
    if month == 2:
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        return 29 if leap else 28
    return 0


def _make_date(year: int | None, month: int | None, day: int | None) -> tuple[int, int, int] | None:
    if year is None or month is None or day is None:
        return None
    if not (1900 <= year <= 2100) or not (1 <= month <= 12):
        return None
    if not (1 <= day <= _days_in_month(year, month)):
        return None
    return (year, month, day)


def _exact_digits(s: str, n: int) -> int | None:
    return int(s) if len(s) == n and all(ch in _DIGITS for ch in s) else None


def _day_token(s: str) -> int | None:
    if not s or s[0] == "0" or len(s) > 2 or not all(ch in _DIGITS for ch in s):
        return None
    v = int(s)
    return v if 1 <= v <= 31 else None


def parse_grounded_date(cell: str) -> tuple[int, int, int] | None:
    """ISO `YYYY-MM-DD`, `Month D, YYYY`, or `D Month YYYY` (case-sensitive months, no `Sept`)."""
    if len(cell) == 10:
        parts = cell.split("-")
        if len(parts) == 3:
            got = _make_date(
                _exact_digits(parts[0], 4), _exact_digits(parts[1], 2), _exact_digits(parts[2], 2)
            )
            if got is not None:
                return got
    if " " in cell:
        month, rest = cell.split(" ", 1)
        if ", " in rest:
            day, year = rest.split(", ", 1)
            got = _make_date(_exact_digits(year, 4), MONTHS.get(month), _day_token(day))
            if got is not None:
                return got
    parts = cell.split(" ")
    if len(parts) == 3:
        return _make_date(_exact_digits(parts[2], 4), MONTHS.get(parts[1]), _day_token(parts[0]))
    return None


def iso(d: tuple[int, int, int]) -> str:
    return f"{d[0]:04d}-{d[1]:02d}-{d[2]:02d}"


def _ldc_set_is_exclusive(ldcs: list[str]) -> bool:
    s = set(ldcs)
    if "DL ONLY" in s and len(s) > 1:
        return False
    if "FED ONLY" in s and "FEDCON" in s:
        return False
    return not ("FEDCON" in s and "NOCON" in s)


def parse_banner(banner: str, catalog: FoiaCatalog) -> tuple[list[tuple[str, bool]], list[str]]:
    """Keel strict NARA CUI banner profile -> ([(cat, specified)], [ldc]) or `invalid_cui_banner`."""
    bad = FoiaRefusal("invalid_cui_banner")
    segments = banner.split("//")
    if len(segments) not in (2, 3) or segments[0] != "CUI":
        raise bad
    cats_seg = segments[1]
    ldc_seg = segments[2] if len(segments) == 3 else None
    if not cats_seg or (ldc_seg is not None and not ldc_seg):
        raise bad

    def tokens(segment: str) -> list[str]:
        toks = segment.split("/")
        if not toks or len(toks) > MAX_BANNER_TOKENS or any(not t for t in toks):
            raise bad
        return toks

    cats: list[tuple[str, bool]] = []
    for tok in tokens(cats_seg):
        specified = tok.startswith("SP-")
        code = tok[3:] if specified else tok
        entry = catalog.cui.get(code)
        if entry is None:
            raise bad
        if not (entry["specified_allowed"] if specified else entry["basic_allowed"]):
            raise bad
        if cats:
            prev_code, prev_sp = cats[-1]
            if prev_sp and not specified:
                ordered = True
            elif not prev_sp and specified:
                ordered = False
            else:
                ordered = prev_code < code
            if not ordered:
                raise bad
        if any(c == code for c, _ in cats):
            raise bad
        cats.append((code, specified))

    ldcs: list[str] = []
    if ldc_seg is not None:
        for tok in tokens(ldc_seg):
            if tok not in catalog.ldcs:
                raise bad
            if ldcs and ldcs[-1] >= tok:
                raise bad
            ldcs.append(tok)
        if not _ldc_set_is_exclusive(ldcs):
            raise bad
    return cats, ldcs


# ---------------------------------------------------------------------------
# Stage A semantic checks per doc_type
# ---------------------------------------------------------------------------


def _g(value: str, cell: Cell) -> dict[str, Any]:
    return {"value": value, "span": cell.span()}


def _check_unique(ids: list[str]) -> None:
    if len(set(ids)) != len(ids):
        raise FoiaRefusal("duplicate_item_id")


def _scalar_id(cell: Cell, ok: Any, code: str) -> dict[str, Any]:
    if not ok(cell.text):
        raise FoiaRefusal(code)
    return _g(cell.text, cell)


def _agency(cell: Cell, catalog: FoiaCatalog) -> dict[str, Any]:
    if cell.text not in catalog.agencies:
        raise FoiaRefusal("unknown_agency_code")
    return _g(cell.text, cell)


def _date(cell: Cell) -> tuple[dict[str, Any], tuple[int, int, int]]:
    d = parse_grounded_date(cell.text)
    if d is None:
        raise FoiaRefusal("invalid_date")
    return _g(iso(d), cell), d


def _build_exemption(
    scalars: dict[str, Cell], rows: list[list[Cell]], catalog: FoiaCatalog
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    case_id = _scalar_id(scalars["case_id"], is_valid_case_id, "invalid_case_id")
    document_id = _scalar_id(scalars["document_id"], is_valid_document_id, "invalid_document_id")
    agency_code = _agency(scalars["agency_code"], catalog)
    review_date, _ = _date(scalars["review_date"])
    overall = parse_enum(scalars["overall_disposition"].text, OVERALL_DISPOSITION_MAP)

    grounded_rows: list[dict[str, Any]] = []
    typed: list[dict[str, Any]] = []
    for c_item, c_ex, c_cui, c_pii, c_action, c_page in rows:
        if not is_valid_item_id(c_item.text):
            raise FoiaRefusal("invalid_item_id")
        if c_ex.text not in catalog.exemptions:
            raise FoiaRefusal("invalid_exemption_code")
        if c_cui.text == NONE_SENTINEL:
            cui_name = None
        elif c_cui.text in catalog.cui:
            cui_name = catalog.cui[c_cui.text]["name"]
        else:
            raise FoiaRefusal("unknown_cui_category")
        pii = parse_enum(c_pii.text, PII_CLASS_MAP)
        action = parse_enum(c_action.text, ACTION_MAP)
        if parse_page_ref(c_page.text) is None:
            raise FoiaRefusal("invalid_page_ref")
        # (b) cross-column row invariants: exemption_cui_conflict -> pii_floor_violation
        if c_ex.text == "(b)(1)" and (
            c_cui.text != NONE_SENTINEL or action not in ("withhold", "refer")
        ):
            raise FoiaRefusal("exemption_cui_conflict")
        if pii != "none" and (
            c_ex.text not in ("(b)(6)", "(b)(7)(C)") or action not in ("redact", "withhold")
        ):
            raise FoiaRefusal("pii_floor_violation")
        grounded_rows.append({
            "item_id": _g(c_item.text, c_item),
            "exemption_code": _g(c_ex.text, c_ex),
            "cui_category": _g(c_cui.text, c_cui),
            "pii_class": _g(pii, c_pii),
            "action": _g(action, c_action),
            "page_ref": _g(c_page.text, c_page),
        })
        typed.append({
            "exemption_title": catalog.exemptions[c_ex.text],
            "cui_category_name": cui_name,
            "action": action,
        })

    _check_unique([r["item_id"]["value"] for r in grounded_rows])
    actions = [t["action"] for t in typed]
    if overall == "full_withhold":
        ok = all(a == "withhold" for a in actions)
    elif overall == "refer_to_originator":
        ok = all(a == "refer" for a in actions)
    else:
        ok = any(a in ("redact", "segregate_release") for a in actions)
    if not ok:
        raise FoiaRefusal("disposition_conflict")

    extraction = {
        "case_id": case_id,
        "document_id": document_id,
        "agency_code": agency_code,
        "review_date": review_date,
        "overall_disposition": _g(overall, scalars["overall_disposition"]),
        "redactions": grounded_rows,
    }
    return extraction, typed


def _build_marking(
    scalars: dict[str, Cell], rows: list[list[Cell]], catalog: FoiaCatalog
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    record_id = _scalar_id(scalars["record_id"], is_valid_record_id, "invalid_record_id")
    agency_code = _agency(scalars["agency_code"], catalog)
    designation = parse_enum(scalars["designation_level"].text, DESIGNATION_LEVEL_MAP)
    banner_cell = scalars["banner_marking"]
    banner_cats, banner_ldcs = parse_banner(banner_cell.text, catalog)
    review_date, review = _date(scalars["review_date"])
    decontrol_date, decontrol = _date(scalars["decontrol_date"])

    grounded_rows: list[dict[str, Any]] = []
    typed: list[dict[str, Any]] = []
    for c_portion, c_cui, c_auth, c_ldc, c_action in rows:
        if not is_valid_portion_id(c_portion.text):
            raise FoiaRefusal("invalid_item_id")
        entry = catalog.cui.get(c_cui.text)
        if entry is None:
            raise FoiaRefusal("unknown_cui_category")
        authority = parse_enum(c_auth.text, AUTHORITY_TYPE_MAP)
        if c_ldc.text == NONE_SENTINEL:
            ldc = None
        elif c_ldc.text in catalog.ldcs:
            ldc = c_ldc.text
        else:
            raise FoiaRefusal("unknown_ldc")
        action = parse_enum(c_action.text, REDACTION_ACTION_MAP)
        allowed = entry["basic_allowed"] if authority == "basic" else entry["specified_allowed"]
        if not allowed:
            raise FoiaRefusal("cui_authority_conflict")
        grounded_rows.append({
            "portion_id": _g(c_portion.text, c_portion),
            "cui_category": _g(c_cui.text, c_cui),
            "authority_type": _g(authority, c_auth),
            "ldc": _g(c_ldc.text, c_ldc),
            "redaction_action": _g(action, c_action),
        })
        typed.append({
            "cui": c_cui.text,
            "cui_category_name": entry["name"],
            "authority": authority,
            "ldc": ldc,
        })

    _check_unique([r["portion_id"]["value"] for r in grounded_rows])
    # Cross-row authority agreement.
    for i, a in enumerate(typed):
        for b in typed[i + 1:]:
            if a["cui"] == b["cui"] and a["authority"] != b["authority"]:
                raise FoiaRefusal("cui_authority_conflict")
    # Document cui_banner_mismatch.
    mismatch = FoiaRefusal("cui_banner_mismatch")
    banner_map = dict(banner_cats)
    for t in typed:
        if t["cui"] not in banner_map:
            raise mismatch
        if banner_map[t["cui"]] != (t["authority"] == "specified"):
            raise mismatch
    row_cats = {t["cui"] for t in typed}
    if not all(code in row_cats for code, _ in banner_cats):
        raise mismatch
    any_specified = any(t["authority"] == "specified" for t in typed)
    if (designation == "specified") != any_specified:
        raise mismatch
    row_ldcs = sorted({t["ldc"] for t in typed if t["ldc"] is not None})
    if row_ldcs != banner_ldcs or not _ldc_set_is_exclusive(row_ldcs):
        raise mismatch
    if review > decontrol:
        raise FoiaRefusal("date_order_invalid")

    extraction = {
        "record_id": record_id,
        "agency_code": agency_code,
        "designation_level": _g(designation, scalars["designation_level"]),
        "banner_marking": _g(banner_cell.text, banner_cell),
        "review_date": review_date,
        "decontrol_date": decontrol_date,
        "markings": grounded_rows,
    }
    return extraction, typed


def _build_boundary(
    scalars: dict[str, Cell], rows: list[list[Cell]], catalog: FoiaCatalog
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    case_id = _scalar_id(scalars["case_id"], is_valid_case_id, "invalid_case_id")
    document_id = _scalar_id(scalars["document_id"], is_valid_document_id, "invalid_document_id")
    agency_code = _agency(scalars["agency_code"], catalog)
    review_date, _ = _date(scalars["review_date"])
    status = parse_enum(scalars["segregability_status"].text, SEGREGABILITY_STATUS_MAP)

    grounded_rows: list[dict[str, Any]] = []
    typed: list[dict[str, Any]] = []
    for c_seg, c_from, c_to, c_ex, c_clarity, c_disp in rows:
        if not is_valid_segment_id(c_seg.text):
            raise FoiaRefusal("invalid_item_id")
        start_line = parse_line_number(c_from.text)
        if start_line is None:
            raise FoiaRefusal("invalid_line_range")
        end_line = parse_line_number(c_to.text)
        if end_line is None:
            raise FoiaRefusal("invalid_line_range")
        if c_ex.text == NONE_SENTINEL:
            title = None
        elif c_ex.text in catalog.exemptions:
            title = catalog.exemptions[c_ex.text]
        else:
            raise FoiaRefusal("invalid_exemption_code")
        clarity = parse_enum(c_clarity.text, BOUNDARY_CLARITY_MAP)
        disposition = parse_enum(c_disp.text, DISPOSITION_MAP)
        # (b) cross-column row invariants.
        if start_line > end_line:
            raise FoiaRefusal("invalid_line_range")
        if clarity == "ambiguous":
            if disposition != "escalate_human":
                raise FoiaRefusal("ambiguous_boundary_unhandled")
        else:
            if disposition == "escalate_human":
                ok = False
            elif disposition == "release":
                ok = c_ex.text == NONE_SENTINEL
            else:
                ok = c_ex.text != NONE_SENTINEL
            if not ok:
                raise FoiaRefusal("disposition_conflict")
        grounded_rows.append({
            "segment_id": _g(c_seg.text, c_seg),
            "start_line": _g(str(start_line), c_from),
            "end_line": _g(str(end_line), c_to),
            "exemption_code": _g(c_ex.text, c_ex),
            "boundary_clarity": _g(clarity, c_clarity),
            "disposition": _g(disposition, c_disp),
        })
        typed.append({
            "start_line": start_line,
            "end_line": end_line,
            "exemption_title": title,
            "clarity": clarity,
            "disposition": disposition,
        })

    _check_unique([r["segment_id"]["value"] for r in grounded_rows])
    for i, a in enumerate(typed):
        for b in typed[i + 1:]:
            if a["start_line"] <= b["end_line"] and b["start_line"] <= a["end_line"]:
                raise FoiaRefusal("overlapping_redaction_boundary")
    any_ambiguous = any(t["clarity"] == "ambiguous" for t in typed)
    all_withhold = all(t["disposition"] == "withhold" for t in typed)
    if status == "requires_human_review":
        ok = any_ambiguous
    elif status == "non_segregable":
        ok = not any_ambiguous and all_withhold
    else:
        ok = not any_ambiguous and not all_withhold
    if not ok:
        raise FoiaRefusal("disposition_conflict")

    extraction = {
        "case_id": case_id,
        "document_id": document_id,
        "agency_code": agency_code,
        "review_date": review_date,
        "segregability_status": _g(status, scalars["segregability_status"]),
        "boundaries": grounded_rows,
    }
    return extraction, typed


@dataclass(frozen=True)
class ParsedFoiaDocument:
    doc_type: str
    extraction: dict[str, Any]
    typed_rows: list[dict[str, Any]]

    @property
    def item_count(self) -> int:
        return len(self.typed_rows)

    @property
    def field_count(self) -> int:
        fixed, per_row = SHAPE[self.doc_type]
        return fixed + per_row * self.item_count


def parse_foia_document(
    doc_type: str,
    document_text: str,
    catalog: FoiaCatalog,
    allowed_doc_types: tuple[str, ...] = VALID_DOC_TYPES,
    max_document_bytes: int = MAX_DOCUMENT_BYTES,
    max_items_per_section: int = MAX_ITEMS_PER_SECTION,
) -> ParsedFoiaDocument:
    """Stage A in exact precedence order -> one unique canonical parse (or `FoiaRefusal`)."""
    if doc_type not in VALID_DOC_TYPES:
        raise Stage0Error("schema_violation")
    # Step 1: effective policy.
    if doc_type not in allowed_doc_types:
        raise FoiaRefusal("unsupported_document_type")
    if len(document_text.encode("utf-8")) > max_document_bytes:
        raise FoiaRefusal("resource_limit_exceeded")
    # Steps 2-4: whole-document guards.
    check_document_characters(document_text)
    check_classified_markings(document_text)
    check_raw_pii(document_text)
    # Step 5: closed structural grammar.
    lines = split_document_lines(document_text)
    max_items = min(max_items_per_section, MAX_ITEMS_PER_SECTION)
    scalars, rows = parse_structure(doc_type, lines, max_items)
    # Steps 6-9: scalars, rows, cross-row, document-level.
    if doc_type == "foia_exemption_review":
        extraction, typed = _build_exemption(scalars, rows, catalog)
    elif doc_type == "cui_marking_triage":
        extraction, typed = _build_marking(scalars, rows, catalog)
    else:
        extraction, typed = _build_boundary(scalars, rows, catalog)
    return ParsedFoiaDocument(doc_type=doc_type, extraction=extraction, typed_rows=typed)


# ---------------------------------------------------------------------------
# Triage package synthesis (Spec 04 §4.4)
# ---------------------------------------------------------------------------


def uuidv5_tuple(parts: list[str]) -> str:
    """RFC 4122/9562 SHA-1 UUIDv5 over the length-delimited canonical name tuple."""
    if len(parts) != 7:
        raise ValueError("UUIDv5 name tuple must have exactly 7 elements")
    payload = b"".join(
        struct.pack(">I", len(p.encode("utf-8"))) + p.encode("utf-8") for p in parts
    )
    digest = hashlib.sha1(KEEL_FOIA_UUIDV5_NAMESPACE.bytes + payload).digest()[:16]
    return str(uuid.UUID(bytes=digest, version=5))


def synthesize_triage_package(parsed: ParsedFoiaDocument) -> dict[str, Any]:
    dt = parsed.doc_type
    x = parsed.extraction
    header = {
        "package_schema_version": PACKAGE_SCHEMA_VERSION,
        "package_id": "",
        "record_type": dt,
        "authority_framework": AUTHORITY_FRAMEWORK,
    }
    if dt == "foia_exemption_review":
        case_id, document_id = x["case_id"]["value"], x["document_id"]["value"]
        header["package_id"] = uuidv5_tuple([
            "v1", PACK_ID, dt, case_id, document_id,
            x["agency_code"]["value"], x["review_date"]["value"],
        ])
        entries = []
        for row, t in zip(x["redactions"], parsed.typed_rows):
            entries.append({
                "entry_id": uuidv5_tuple(
                    ["v1", PACK_ID, dt, case_id, document_id, "redaction", row["item_id"]["value"]]
                ),
                "item_id": row["item_id"]["value"],
                "exemption_code": row["exemption_code"]["value"],
                "exemption_title": t["exemption_title"],
                "cui_category": row["cui_category"]["value"],
                "cui_category_name": t["cui_category_name"],
                "pii_class": row["pii_class"]["value"],
                "action": row["action"]["value"],
                "page_ref": row["page_ref"]["value"],
            })
        return {
            **header,
            "case_id": case_id,
            "document_id": document_id,
            "agency_code": x["agency_code"]["value"],
            "review_date": x["review_date"]["value"],
            "overall_disposition": x["overall_disposition"]["value"],
            "entries": entries,
        }
    if dt == "cui_marking_triage":
        record_id, agency = x["record_id"]["value"], x["agency_code"]["value"]
        header["package_id"] = uuidv5_tuple([
            "v1", PACK_ID, dt, record_id, agency,
            x["review_date"]["value"], x["decontrol_date"]["value"],
        ])
        entries = []
        for row, t in zip(x["markings"], parsed.typed_rows):
            entries.append({
                "entry_id": uuidv5_tuple(
                    ["v1", PACK_ID, dt, record_id, agency, "marking", row["portion_id"]["value"]]
                ),
                "portion_id": row["portion_id"]["value"],
                "cui_category": t["cui"],
                "cui_category_name": t["cui_category_name"],
                "authority_type": row["authority_type"]["value"],
                "ldc": row["ldc"]["value"],
                "redaction_action": row["redaction_action"]["value"],
            })
        return {
            **header,
            "record_id": record_id,
            "agency_code": agency,
            "designation_level": x["designation_level"]["value"],
            "banner_marking": x["banner_marking"]["value"],
            "review_date": x["review_date"]["value"],
            "decontrol_date": x["decontrol_date"]["value"],
            "entries": entries,
        }
    case_id, document_id = x["case_id"]["value"], x["document_id"]["value"]
    header["package_id"] = uuidv5_tuple([
        "v1", PACK_ID, dt, case_id, document_id,
        x["agency_code"]["value"], x["review_date"]["value"],
    ])
    entries = []
    for row, t in zip(x["boundaries"], parsed.typed_rows):
        entries.append({
            "entry_id": uuidv5_tuple(
                ["v1", PACK_ID, dt, case_id, document_id, "boundary", row["segment_id"]["value"]]
            ),
            "segment_id": row["segment_id"]["value"],
            "start_line": t["start_line"],
            "end_line": t["end_line"],
            "exemption_code": row["exemption_code"]["value"],
            "exemption_title": t["exemption_title"],
            "boundary_clarity": row["boundary_clarity"]["value"],
            "disposition": row["disposition"]["value"],
        })
    return {
        **header,
        "case_id": case_id,
        "document_id": document_id,
        "agency_code": x["agency_code"]["value"],
        "review_date": x["review_date"]["value"],
        "segregability_status": x["segregability_status"]["value"],
        "entries": entries,
    }


def make_verification(field_count: int, item_count: int) -> dict[str, Any]:
    return {
        "schema_valid": True,
        "classified_guard_passed": True,
        "raw_pii_guard_passed": True,
        "privacy_exemption_floor_passed": True,
        "catalog_verified": True,
        "banner_consistent": True,
        "boundaries_non_overlapping": True,
        "ambiguity_escalated": True,
        "enums_grounded": True,
        "spans_grounded": True,
        "rows_bound": True,
        "dates_ordered": True,
        "package_valid": True,
        "field_count": field_count,
        "item_count": item_count,
    }


def parse_and_synthesize(
    doc_type: str,
    document_text: str,
    catalog: FoiaCatalog,
    allowed_doc_types: tuple[str, ...] = VALID_DOC_TYPES,
    max_document_bytes: int = MAX_DOCUMENT_BYTES,
    max_items_per_section: int = MAX_ITEMS_PER_SECTION,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Stage A + canonical untagged `FoiaExtractionV1` + `FoiaCuiTriagePackageV1` synthesis."""
    parsed = parse_foia_document(
        doc_type, document_text, catalog, allowed_doc_types, max_document_bytes,
        max_items_per_section,
    )
    package = synthesize_triage_package(parsed)
    verification = make_verification(parsed.field_count, parsed.item_count)
    return parsed.extraction, package, verification


# ---------------------------------------------------------------------------
# Stage B: span resolution and the exact ordered mismatch table
# ---------------------------------------------------------------------------

SPAN_LENGTH_INVALID = "length_invalid"
SPAN_AMBIGUOUS = "ambiguous"
SPAN_MISSING = "missing"


def _occurrence(haystack: str, needle: str) -> int | str:
    first = haystack.find(needle)
    if first == -1:
        return SPAN_MISSING
    if haystack.find(needle, first + 1) != -1:   # overlapping occurrences count
        return SPAN_AMBIGUOUS
    return first


def classify_span(doc: str, anchor: str, quote: str) -> dict[str, int] | str:
    """`{value, anchor, quote}` -> exact half-open span, or a span failure state."""
    if (
        not anchor
        or not quote
        or len(anchor.encode("utf-8")) > MAX_ANCHOR_BYTES
        or len(quote.encode("utf-8")) > MAX_QUOTE_BYTES
    ):
        return SPAN_LENGTH_INVALID
    a = _occurrence(doc, anchor)
    q = _occurrence(anchor, quote)
    if a == SPAN_AMBIGUOUS or q == SPAN_AMBIGUOUS:
        return SPAN_AMBIGUOUS
    if isinstance(a, str):
        return a
    if isinstance(q, str):
        return q
    start = len(doc[:a + q].encode("utf-8"))
    return {"start": start, "end": start + len(quote.encode("utf-8"))}


def _flatten(doc_type: str, extraction: dict[str, Any], resolve: Any) -> tuple[list, list]:
    scalars = [resolve(extraction[k]) for k in scalar_keys(doc_type)]
    rows = [[resolve(r[k]) for k in ROW_KEYS[doc_type]] for r in extraction[list_key(doc_type)]]
    return scalars, rows


def bind_submitted(
    doc: str,
    parsed: tuple[list, list],
    submitted: tuple[list, list],
) -> None:
    """Exact ordered Stage B1/B2 mismatch table (first failure wins)."""
    fields = list(submitted[0]) + [f for row in submitted[1] for f in row]
    states = [span for _, span in fields]
    if SPAN_LENGTH_INVALID in states:
        raise FoiaRefusal("span_mismatch")
    if SPAN_AMBIGUOUS in states:
        raise FoiaRefusal("span_ambiguous")
    if SPAN_MISSING in states:
        raise FoiaRefusal("span_mismatch")
    doc_len = len(doc.encode("utf-8"))
    spans = []
    for _, span in fields:
        if span["start"] >= span["end"] or span["end"] > doc_len:
            raise FoiaRefusal("span_out_of_bounds")
        spans.append((span["start"], span["end"]))
    spans.sort()
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        if s1 < e2 and s2 < e1:
            raise FoiaRefusal("span_reuse")
    if len(submitted[1]) != len(parsed[1]) or len(submitted[0]) != len(parsed[0]):
        raise FoiaRefusal("row_binding_failed")
    want = list(parsed[0]) + [f for row in parsed[1] for f in row]
    for (g_val, g_span), (w_val, w_span) in zip(fields, want):
        if g_span != w_span or g_val != w_val:
            raise FoiaRefusal("span_mismatch")


def validate_submitted_extraction(
    doc_type: str,
    document_text: str,
    extraction: dict[str, Any],
    catalog: FoiaCatalog,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Stage A + Stage B1 for a direct `/validate` extraction (`{value, span}` fields)."""
    parsed = parse_foia_document(doc_type, document_text, catalog)
    known = _flatten(doc_type, parsed.extraction, lambda f: (f["value"], f["span"]))
    got = _flatten(doc_type, extraction, lambda f: (f["value"], dict(f["span"])))
    bind_submitted(document_text, known, got)
    package = synthesize_triage_package(parsed)
    return parsed.extraction, package, make_verification(parsed.field_count, parsed.item_count)


def validate_model_target(
    doc_type: str,
    document_text: str,
    model_output: dict[str, Any],
    catalog: FoiaCatalog,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Stage A + Stage B2 steps 3-4 for one decoded model output object."""
    parsed = parse_foia_document(doc_type, document_text, catalog)
    _check_model_output_shape(doc_type, model_output)
    known = _flatten(doc_type, parsed.extraction, lambda f: (f["value"], f["span"]))
    got = _flatten(
        doc_type,
        model_output["extraction"],
        lambda f: (f["value"], classify_span(document_text, f["anchor"], f["quote"])),
    )
    bind_submitted(document_text, known, got)
    package = synthesize_triage_package(parsed)
    return parsed.extraction, package, make_verification(parsed.field_count, parsed.item_count)


# ---------------------------------------------------------------------------
# Stage 0 envelope shape checks
# ---------------------------------------------------------------------------


def _is_u32(v: Any) -> bool:
    return type(v) is int and 0 <= v <= 0xFFFFFFFF


def _object_only_shape(value: Any, depth: int = 1) -> bool:
    if depth > MAX_JSON_DEPTH or not isinstance(value, dict):
        return False
    for key, v in value.items():
        child = depth + 1
        if isinstance(v, list):
            if child > MAX_JSON_DEPTH or key not in LIST_FIELDS:
                return False
            if not all(_object_only_shape(item, child + 1) for item in v):
                return False
        elif isinstance(v, dict):
            if not _object_only_shape(v, child):
                return False
    return True


def _check_grounded(field: Any, keys: tuple[str, ...]) -> None:
    if not isinstance(field, dict) or tuple(sorted(field)) != tuple(sorted(keys)):
        raise Stage0Error("schema_violation")
    for k in keys:
        if k == "span":
            span = field["span"]
            if not isinstance(span, dict) or set(span) != {"start", "end"}:
                raise Stage0Error("schema_violation")
            if not (_is_u32(span["start"]) and _is_u32(span["end"])):
                raise Stage0Error("schema_violation")
        elif not isinstance(field[k], str):
            raise Stage0Error("schema_violation")


def _check_extraction_shape(doc_type: str, extraction: Any, field_keys: tuple[str, ...]) -> None:
    lk = list_key(doc_type)
    expected = set(scalar_keys(doc_type)) | {lk}
    if not isinstance(extraction, dict) or set(extraction) != expected:
        raise Stage0Error("schema_violation")
    for k in scalar_keys(doc_type):
        _check_grounded(extraction[k], field_keys)
    rows = extraction[lk]
    if not isinstance(rows, list):
        raise Stage0Error("schema_violation")
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(ROW_KEYS[doc_type]):
            raise Stage0Error("schema_violation")
        for k in ROW_KEYS[doc_type]:
            _check_grounded(row[k], field_keys)


def _check_model_output_shape(doc_type: str, obj: Any) -> None:
    if not isinstance(obj, dict) or obj.get("status") != "extract" or set(obj) != {
        "status", "extraction"
    }:
        raise Stage0Error("schema_violation")
    _check_extraction_shape(doc_type, obj["extraction"], ("value", "anchor", "quote"))


def parse_request_bytes(raw: bytes, route: str) -> dict[str, Any]:
    """Stage 0 gate for `/extract` (`route="extract"`) or `/validate` (`route="validate"`)."""
    if len(raw) > MAX_REQUEST_BYTES:
        raise Stage0Error("payload_too_large")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Stage0Error("parse_error") from exc
    if json_nesting_depth(raw) > MAX_JSON_DEPTH:
        raise Stage0Error("parse_error")
    obj = strict_json_loads_bytes(raw)
    if not _object_only_shape(obj):
        raise Stage0Error("schema_violation")
    for key in ("doc_type",):
        if key in obj and not isinstance(obj[key], str):
            raise Stage0Error("schema_violation")
    keys = {"schema_version", "doc_type", "document_text"}
    if route == "validate":
        keys.add("extraction")
    if set(obj) != keys:
        raise Stage0Error("schema_violation")
    if not _is_u32(obj["schema_version"]) or obj["schema_version"] != SCHEMA_VERSION:
        raise Stage0Error("schema_violation")
    if obj["doc_type"] not in VALID_DOC_TYPES or not isinstance(obj["document_text"], str):
        raise Stage0Error("schema_violation")
    if route == "validate":
        _check_extraction_shape(obj["doc_type"], obj["extraction"], ("value", "span"))
    return obj


def decide_request(raw: bytes, route: str, catalog: FoiaCatalog) -> dict[str, Any]:
    """Stage 0 + Stage A (+ Stage B1 on `/validate`) decision for one raw request body.

    Returns `{"stage": "stage0", "code": ...}`, `{"stage": "stage_a"|"stage_b1",
    "status": "refuse", "reason_code": ...}`, or the `/validate` success / `/extract`
    Stage A pass object.
    """
    try:
        req = parse_request_bytes(raw, route)
    except Stage0Error as exc:
        return {"stage": "stage0", "code": exc.code}
    try:
        parse_foia_document(req["doc_type"], req["document_text"], catalog)
    except FoiaRefusal as exc:
        return {"stage": "stage_a", "status": "refuse", "reason_code": exc.reason_code}
    if route == "extract":
        return {"stage": "stage_a", "status": "pass"}
    try:
        ext, pkg, ver = validate_submitted_extraction(
            req["doc_type"], req["document_text"], req["extraction"], catalog
        )
    except FoiaRefusal as exc:
        return {"stage": "stage_b1", "status": "refuse", "reason_code": exc.reason_code}
    return {"stage": "stage_b1", "status": "extract", "extraction": ext,
            "triage_package": pkg, "verification": ver}


# ---------------------------------------------------------------------------
# Gate 2: independent verification of emitted `/extract` responses
# ---------------------------------------------------------------------------

EXTRACT_RESPONSE_KEYS = (
    "status", "schema_version", "doc_type", "extraction", "triage_package", "verification",
    "score_bp", "provenance",
)


def verify_emitted_extract_response(
    doc_type: str,
    document_text: str,
    response_bytes: bytes,
    catalog: FoiaCatalog,
    validator: FoiaPackageSchemaValidator,
) -> tuple[bool, str]:
    """Independent Gate 2 / Gate 3 verification of one compact `KeelFoiaResponseV1` payload."""
    try:
        resp = strict_json_loads_bytes(response_bytes)
    except Stage0Error as exc:
        return False, f"response_json_error:{exc.code}"
    if not isinstance(resp, dict) or resp.get("status") != "extract":
        status = resp.get("status") if isinstance(resp, dict) else None
        return False, f"not_extract_status:{status}"
    if [k for k in resp if k not in EXTRACT_RESPONSE_KEYS] or list(resp) != [
        k for k in EXTRACT_RESPONSE_KEYS if k in resp
    ]:
        return False, "response_key_order_or_unknown_key"
    if resp.get("schema_version") != SCHEMA_VERSION or type(resp.get("schema_version")) is not int:
        return False, "schema_version_mismatch"
    if resp.get("doc_type") != doc_type:
        return False, "doc_type_mismatch"
    if "score_bp" in resp:
        bp = resp["score_bp"]
        if type(bp) is not int or not 0 <= bp <= 10_000:
            return False, "score_bp_out_of_range"
    prov = resp.get("provenance")
    if not isinstance(prov, dict):
        return False, "missing_provenance"
    if prov.get("pack_id") != PACK_ID:
        return False, "provenance_pack_id_mismatch"
    if prov.get("catalog_sha256") != catalog.sha256:
        return False, "provenance_catalog_sha256_mismatch"
    if prov.get("package_schema_sha256") != validator.sha256:
        return False, "provenance_package_schema_sha256_mismatch"

    try:
        exp_ext, exp_pkg, exp_ver = parse_and_synthesize(doc_type, document_text, catalog)
    except FoiaRefusal as exc:
        return False, f"oracle_refused_extractable:{exc.reason_code}"
    except Stage0Error as exc:
        return False, f"oracle_stage0:{exc.code}"

    exp_ext_json = compact_json_dumps(exp_ext)
    exp_pkg_json = compact_json_dumps(exp_pkg)
    exp_pkg_errors = validator.validate_package_json(exp_pkg_json.encode("utf-8"))
    if exp_pkg_errors:
        return False, "oracle_package_schema_invalid:" + ";".join(exp_pkg_errors[:3])

    got_ext_bytes = _extract_raw_field_slice(response_bytes, "extraction")
    got_pkg_bytes = _extract_raw_field_slice(response_bytes, "triage_package")
    if got_ext_bytes is None or got_pkg_bytes is None:
        return False, "missing_extraction_or_triage_package_slice"

    schema_errors = validator.validate_package_json(got_pkg_bytes)
    if schema_errors:
        return False, "package_schema_invalid:" + ";".join(schema_errors[:3])
    if got_ext_bytes.decode("utf-8") != exp_ext_json:
        return False, "extraction_byte_mismatch"
    if got_pkg_bytes.decode("utf-8") != exp_pkg_json:
        return False, "triage_package_byte_mismatch"
    if not type_strict_equal(resp.get("verification"), exp_ver):
        return False, "verification_mismatch"
    return True, "ok"


def _skip_json_value(raw: bytes, start: int) -> int | None:
    """Index immediately after one JSON value starting at `start`, or None on malformed input."""
    n = len(raw)
    if start >= n:
        return None
    ch = raw[start]
    if ch == 0x22:
        i = start + 1
        esc = False
        while i < n:
            c = raw[i]
            if esc:
                esc = False
            elif c == 0x5C:
                esc = True
            elif c == 0x22:
                return i + 1
            i += 1
        return None
    if ch in (0x7B, 0x5B):
        depth = 0
        in_str = False
        esc = False
        i = start
        while i < n:
            c = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif c == 0x5C:
                    esc = True
                elif c == 0x22:
                    in_str = False
            elif c == 0x22:
                in_str = True
            elif c in (0x7B, 0x5B):
                depth += 1
            elif c in (0x7D, 0x5D):
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        return None
    i = start
    while i < n and raw[i] not in (0x2C, 0x7D, 0x5D, 0x20, 0x09, 0x0A, 0x0D):
        i += 1
    return i if i > start else None


def _extract_raw_field_slice(raw: bytes, target_key: str) -> bytes | None:
    """Exact top-level (depth 1) JSON object value bytes for `target_key`."""
    ws = (0x20, 0x09, 0x0A, 0x0D)
    n = len(raw)
    i = 0
    while i < n and raw[i] in ws:
        i += 1
    if i >= n or raw[i] != 0x7B:
        return None
    i += 1
    while i < n:
        while i < n and raw[i] in ws + (0x2C,):
            i += 1
        if i >= n or raw[i] != 0x22:
            return None
        k_end = _skip_json_value(raw, i)
        if k_end is None:
            return None
        key_str = json.loads(raw[i:k_end].decode("utf-8"))
        i = k_end
        while i < n and raw[i] in ws:
            i += 1
        if i >= n or raw[i] != 0x3A:
            return None
        i += 1
        while i < n and raw[i] in ws:
            i += 1
        v_end = _skip_json_value(raw, i)
        if v_end is None:
            return None
        if key_str == target_key:
            return raw[i:v_end]
        i = v_end
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _check_item(
    item: Any, catalog: FoiaCatalog, validator: FoiaPackageSchemaValidator
) -> tuple[bool, str]:
    if not isinstance(item, dict):
        return False, "input_not_object"
    doc_type = item.get("doc_type")
    text = item.get("document_text")
    resp = item.get("response_json")
    if not (isinstance(doc_type, str) and isinstance(text, str) and isinstance(resp, str)):
        return False, "input_schema_violation"
    return verify_emitted_extract_response(
        doc_type, text, resp.encode("utf-8"), catalog, validator
    )


def _header(catalog: FoiaCatalog, validator: FoiaPackageSchemaValidator) -> dict[str, Any]:
    return {
        "oracle_version": ORACLE_VERSION,
        "catalog_sha256": catalog.sha256,
        "package_schema_sha256": validator.sha256,
    }


def run_gate2_batch(
    raw_jsonl: bytes, catalog: FoiaCatalog, validator: FoiaPackageSchemaValidator
) -> dict[str, Any]:
    checked = 0
    valid = 0
    failures = []
    results = []
    for line_no, raw_line in enumerate(raw_jsonl.splitlines(), 1):
        if not raw_line.strip():
            continue
        checked += 1
        try:
            item = strict_json_loads_bytes(raw_line)
        except Stage0Error as exc:
            failures.append({"line": line_no, "case_id": None, "reason": f"input_{exc.code}"})
            results.append({"case_id": "", "response_sha256": "", "valid": False})
            continue
        ok, reason = _check_item(item, catalog, validator)
        case_id = item.get("case_id") if isinstance(item, dict) and isinstance(item.get("case_id"), str) else ""
        resp_json = item.get("response_json") if isinstance(item, dict) and isinstance(item.get("response_json"), str) else ""
        resp_sha256 = hashlib.sha256(resp_json.encode("utf-8")).hexdigest() if resp_json else ""
        results.append({"case_id": case_id, "response_sha256": resp_sha256, "valid": ok})
        if ok:
            valid += 1
        else:
            failures.append({"line": line_no, "case_id": case_id or None, "reason": reason})
    return {
        **_header(catalog, validator),
        "checked": checked,
        "valid": valid,
        "failures": failures,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--package-schema", type=Path, default=DEFAULT_PACKAGE_SCHEMA_PATH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-gate2-jsonl",
        type=str,
        default=None,
        help="JSONL of {case_id, doc_type, document_text, response_json} emitted extract cases "
        "('-' reads stdin)",
    )
    mode.add_argument(
        "--check-response",
        action="store_true",
        help="Check one {case_id, doc_type, document_text, response_json} JSON object from stdin",
    )
    args = parser.parse_args(argv)

    catalog = FoiaCatalog.load(args.catalog)
    validator = FoiaPackageSchemaValidator(args.package_schema)

    if args.verify_gate2_jsonl is not None:
        if args.verify_gate2_jsonl == "-":
            raw = sys.stdin.buffer.read()
        else:
            raw = Path(args.verify_gate2_jsonl).read_bytes()
        out = run_gate2_batch(raw, catalog, validator)
        print(json.dumps(out))
        return 0 if out["valid"] == out["checked"] else 1

    if args.check_response:
        raw = sys.stdin.buffer.read()
        try:
            item = strict_json_loads_bytes(raw)
        except Stage0Error as exc:
            ok, reason, case_id = False, f"input_{exc.code}", None
        else:
            ok, reason = _check_item(item, catalog, validator)
            case_id = item.get("case_id") if isinstance(item, dict) else None
        print(json.dumps({**_header(catalog, validator), "case_id": case_id, "valid": ok,
                          "reason": reason}))
        return 0 if ok else 1

    print(json.dumps({**_header(catalog, validator), "status": "ready"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
