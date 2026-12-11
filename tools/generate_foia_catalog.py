#!/usr/bin/env python3
"""Generate and verify the pinned US Public-Domain FOIA & NARA CUI catalog.

Reads the pinned dated NARA CUI Registry Category Marking List snapshot
(`packs/gov-foia-cui-v1/nara-cui-registry-snapshot-2024-04-09.json`), verifies
every `{code, name, basic_allowed, specified_allowed}` entry and exact
cardinalities, writes canonical `packs/gov-foia-cui-v1/catalog-v1.json`,
computes `CATALOG_SHA256` and `PACKAGE_SCHEMA_SHA256` from raw file bytes, and
emits `crates/keel-foia/src/catalog_data.rs`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "packs/gov-foia-cui-v1/nara-cui-registry-snapshot-2024-04-09.json"
CATALOG_PATH = REPO_ROOT / "packs/gov-foia-cui-v1/catalog-v1.json"
PACKAGE_SCHEMA_PATH = REPO_ROOT / "schemas/keel-foia-triage-package-v1.schema.json"
RUST_OUT_PATH = REPO_ROOT / "crates/keel-foia/src/catalog_data.rs"

FOIA_EXEMPTIONS: list[dict[str, str]] = [
    {"code": "(b)(1)", "title": "Classified National Defense or Foreign Policy Information"},
    {"code": "(b)(2)", "title": "Internal Personnel Rules and Practices"},
    {"code": "(b)(3)", "title": "Information Exempted by Another Federal Statute"},
    {"code": "(b)(4)", "title": "Trade Secrets and Commercial or Financial Information"},
    {"code": "(b)(5)", "title": "Inter-Agency or Intra-Agency Privileged Communications"},
    {"code": "(b)(6)", "title": "Personnel, Medical, and Similar Files (Personal Privacy)"},
    {"code": "(b)(7)(A)", "title": "Law Enforcement Records: Interference with Enforcement Proceedings"},
    {"code": "(b)(7)(B)", "title": "Law Enforcement Records: Fair Trial or Impartial Adjudication"},
    {"code": "(b)(7)(C)", "title": "Law Enforcement Records: Unwarranted Invasion of Personal Privacy"},
    {"code": "(b)(7)(D)", "title": "Law Enforcement Records: Confidential Source Identity"},
    {"code": "(b)(7)(E)", "title": "Law Enforcement Records: Techniques, Procedures, or Guidelines"},
    {"code": "(b)(7)(F)", "title": "Law Enforcement Records: Danger to Life or Physical Safety"},
    {"code": "(b)(8)", "title": "Regulation or Supervision of Financial Institutions"},
    {"code": "(b)(9)", "title": "Geological and Geophysical Information Concerning Wells"},
]

CUI_CATEGORIES: list[dict[str, Any]] = [
    {"code": "AG", "name": "Agriculture", "basic_allowed": True, "specified_allowed": False},
    {"code": "BUDG", "name": "Budget", "basic_allowed": False, "specified_allowed": True},
    {"code": "CONTRACT", "name": "Contract Use", "basic_allowed": False, "specified_allowed": True},
    {"code": "CRIT", "name": "General Critical Infrastructure Information", "basic_allowed": True, "specified_allowed": False},
    {"code": "CTI", "name": "Controlled Technical Information", "basic_allowed": False, "specified_allowed": True},
    {"code": "EMGT", "name": "Emergency Management", "basic_allowed": True, "specified_allowed": False},
    {"code": "EXPT", "name": "Export Controlled", "basic_allowed": True, "specified_allowed": True},
    {"code": "EXPTR", "name": "Export Controlled Research", "basic_allowed": True, "specified_allowed": False},
    {"code": "FNC", "name": "General Financial Information", "basic_allowed": True, "specified_allowed": True},
    {"code": "HLTH", "name": "Health Information", "basic_allowed": True, "specified_allowed": True},
    {"code": "INTEL", "name": "General Intelligence", "basic_allowed": True, "specified_allowed": True},
    {"code": "ISVI", "name": "Information Systems Vulnerability Information", "basic_allowed": True, "specified_allowed": False},
    {"code": "LEI", "name": "General Law Enforcement", "basic_allowed": True, "specified_allowed": False},
    {"code": "NNPI", "name": "Naval Nuclear Propulsion Information", "basic_allowed": True, "specified_allowed": True},
    {"code": "OPSEC", "name": "Operations Security", "basic_allowed": True, "specified_allowed": False},
    {"code": "PCII", "name": "Protected Critical Infrastructure Information", "basic_allowed": False, "specified_allowed": True},
    {"code": "PROCURE", "name": "General Procurement and Acquisition", "basic_allowed": False, "specified_allowed": True},
    {"code": "PROPIN", "name": "General Proprietary Business Information", "basic_allowed": True, "specified_allowed": True},
    {"code": "PRVCY", "name": "General Privacy", "basic_allowed": True, "specified_allowed": True},
    {"code": "SSEL", "name": "Source Selection", "basic_allowed": True, "specified_allowed": True},
    {"code": "SSI", "name": "Sensitive Security Information", "basic_allowed": False, "specified_allowed": True},
    {"code": "STAT", "name": "Statistical Information", "basic_allowed": True, "specified_allowed": True},
    {"code": "TAX", "name": "Federal Taxpayer Information", "basic_allowed": False, "specified_allowed": True},
    {"code": "UCNI", "name": "Unclassified Controlled Nuclear Information - Energy (DOE)", "basic_allowed": True, "specified_allowed": True},
]

NARA_LDCS: list[str] = [
    "DL ONLY",
    "FED ONLY",
    "FEDCON",
    "NOCON",
    "NOFORN",
]

FEDERAL_AGENCIES: list[str] = [
    "CISA", "DHS", "DOC", "DOD", "DOE", "DOI", "DOJ", "DOL",
    "DOT", "ED", "EPA", "FCC", "FTC", "GSA", "HHS", "HUD",
    "NARA", "NASA", "NIST", "NRC", "NSF", "OMB", "OPM", "SBA",
    "SEC", "SSA", "STATE", "TREAS", "USAID", "USDA", "USPS", "VA",
]

UPPER_ALNUM_RE = re.compile(r"^[A-Z0-9]+$")


def verify_against_snapshot(
    categories: list[dict[str, Any]],
    snapshot: dict[str, Any],
) -> None:
    """Verify catalog CUI entries and cardinalities against pinned NARA snapshot."""
    if len(FOIA_EXEMPTIONS) != 14:
        raise ValueError(f"Expected 14 FOIA exemptions, got {len(FOIA_EXEMPTIONS)}")
    if len(categories) != 24:
        raise ValueError(f"Expected 24 CUI categories, got {len(categories)}")
    if len(NARA_LDCS) != 5:
        raise ValueError(f"Expected 5 NARA LDCs, got {len(NARA_LDCS)}")
    if len(FEDERAL_AGENCIES) != 32:
        raise ValueError(f"Expected 32 federal agencies, got {len(FEDERAL_AGENCIES)}")

    seen_ex = [e["code"] for e in FOIA_EXEMPTIONS]
    if len(set(seen_ex)) != len(seen_ex) or seen_ex != sorted(seen_ex):
        raise ValueError("FOIA exemptions must be unique and sorted")

    seen_ag = list(FEDERAL_AGENCIES)
    if len(set(seen_ag)) != len(seen_ag) or seen_ag != sorted(seen_ag):
        raise ValueError("Federal agencies must be unique and sorted")
    for ag in seen_ag:
        if not UPPER_ALNUM_RE.match(ag):
            raise ValueError(f"Agency code must be uppercase alphanumeric: {ag!r}")

    seen_ldc = list(NARA_LDCS)
    if len(set(seen_ldc)) != len(seen_ldc) or seen_ldc != sorted(seen_ldc):
        raise ValueError("NARA LDCs must be unique and sorted")

    snap_cats = snapshot.get("categories")
    if not isinstance(snap_cats, list) or len(snap_cats) != 24:
        raise ValueError("Snapshot must contain exactly 24 categories")
    snap_by_code = {c["code"]: c for c in snap_cats}
    if len(snap_by_code) != 24:
        raise ValueError("Snapshot contains duplicate category codes")

    cat_codes = [c["code"] for c in categories]
    if len(set(cat_codes)) != 24 or cat_codes != sorted(cat_codes):
        raise ValueError("CUI categories must be unique and sorted by code")

    basic_only = 0
    specified_only = 0
    both = 0
    for cat in categories:
        code = cat["code"]
        if not UPPER_ALNUM_RE.match(code):
            raise ValueError(f"CUI code must be uppercase alphanumeric (no _): {code!r}")
        if code not in snap_by_code:
            raise ValueError(f"CUI code {code!r} missing from NARA snapshot")
        snap = snap_by_code[code]
        for key in ("code", "name", "basic_allowed", "specified_allowed"):
            if cat.get(key) != snap.get(key):
                raise ValueError(
                    f"NARA snapshot mismatch for {code!r}.{key}: "
                    f"catalog={cat.get(key)!r} != snapshot={snap.get(key)!r}"
                )
        b = cat["basic_allowed"]
        s = cat["specified_allowed"]
        if not b and not s:
            raise ValueError(f"CUI code {code!r} allows neither Basic nor Specified")
        if b and not s:
            basic_only += 1
        elif s and not b:
            specified_only += 1
        else:
            both += 1

    if (basic_only, specified_only, both) != (7, 7, 10):
        raise ValueError(
            f"Expected (7, 7, 10) Basic-only/Specified-only/Both split, "
            f"got {(basic_only, specified_only, both)}"
        )


def build_catalog_doc(snapshot: dict[str, Any]) -> dict[str, Any]:
    verify_against_snapshot(CUI_CATEGORIES, snapshot)
    return {
        "schema_version": 1,
        "catalog_id": "keel-foia-cui-core-v1",
        "foia_cui_spec_version": "32-cfr-2002-foia-v1",
        "nara_registry_last_reviewed": snapshot["last_reviewed"],
        "license": "US Public Domain (17 U.S.C. 105)",
        "foia_exemptions": FOIA_EXEMPTIONS,
        "cui_categories": CUI_CATEGORIES,
        "nara_ldcs": NARA_LDCS,
        "federal_agencies": FEDERAL_AGENCIES,
    }


def render_rust_module(catalog_sha256: str, package_schema_sha256: str) -> str:
    def rust_str(s: str) -> str:
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    lines: list[str] = [
        "// @generated by tools/generate_foia_catalog.py — DO NOT EDIT BY HAND.",
        "",
        "/// Exact SHA-256 of raw `packs/gov-foia-cui-v1/catalog-v1.json` bytes.",
        f'pub const CATALOG_SHA256: &str = "{catalog_sha256}";',
        "",
        "/// Exact SHA-256 of raw `schemas/keel-foia-triage-package-v1.schema.json` bytes.",
        f'pub const PACKAGE_SCHEMA_SHA256: &str = "{package_schema_sha256}";',
        "",
        "/// Statutory 5 U.S.C. 552(b) FOIA exemption entry.",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct FoiaExemptionEntry {",
        "    pub code: &'static str,",
        "    pub title: &'static str,",
        "}",
        "",
        "/// Official NARA CUI Registry category entry (32 CFR Part 2002).",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct CuiCategoryEntry {",
        "    pub code: &'static str,",
        "    pub name: &'static str,",
        "    pub basic_allowed: bool,",
        "    pub specified_allowed: bool,",
        "}",
        "",
        "/// 14 pinned statutory FOIA exemption codes (sorted by ASCII `code`).",
        "pub const FOIA_EXEMPTIONS: &[FoiaExemptionEntry] = &[",
    ]
    for ex in FOIA_EXEMPTIONS:
        lines.append(
            f"    FoiaExemptionEntry {{ code: {rust_str(ex['code'])}, title: {rust_str(ex['title'])} }},"
        )
    lines.extend([
        "];",
        "",
        "/// 24 pinned official NARA CUI Registry categories (sorted by ASCII `code`).",
        "pub const CUI_CATEGORIES: &[CuiCategoryEntry] = &[",
    ])
    for cat in CUI_CATEGORIES:
        b = "true" if cat["basic_allowed"] else "false"
        s = "true" if cat["specified_allowed"] else "false"
        lines.append(
            "    CuiCategoryEntry { "
            f"code: {rust_str(cat['code'])}, "
            f"name: {rust_str(cat['name'])}, "
            f"basic_allowed: {b}, "
            f"specified_allowed: {s} }},"
        )
    lines.extend([
        "];",
        "",
        "/// 5 pinned official NARA Limited Dissemination Controls (sorted ASCII).",
        "pub const NARA_LDCS: &[&str] = &[",
    ])
    for ldc in NARA_LDCS:
        lines.append(f"    {rust_str(ldc)},")
    lines.extend([
        "];",
        "",
        "/// 32 pinned Federal Agency / Component codes (sorted ASCII).",
        "pub const FEDERAL_AGENCIES: &[&str] = &[",
    ])
    for ag in FEDERAL_AGENCIES:
        lines.append(f"    {rust_str(ag)},")
    lines.extend([
        "];",
        "",
        "/// Exact case-sensitive lookup for a statutory FOIA exemption code.",
        "#[must_use]",
        "pub fn lookup_foia_exemption(code: &str) -> Option<&'static FoiaExemptionEntry> {",
        "    FOIA_EXEMPTIONS",
        "        .binary_search_by_key(&code, |e| e.code)",
        "        .ok()",
        "        .and_then(|idx| FOIA_EXEMPTIONS.get(idx))",
        "}",
        "",
        "/// Exact case-sensitive lookup for an official NARA CUI Registry category code.",
        "#[must_use]",
        "pub fn lookup_cui_category(code: &str) -> Option<&'static CuiCategoryEntry> {",
        "    CUI_CATEGORIES",
        "        .binary_search_by_key(&code, |e| e.code)",
        "        .ok()",
        "        .and_then(|idx| CUI_CATEGORIES.get(idx))",
        "}",
        "",
        "/// Exact case-sensitive membership check for a pinned NARA LDC.",
        "#[must_use]",
        "pub fn is_valid_nara_ldc(code: &str) -> bool {",
        "    NARA_LDCS.binary_search(&code).is_ok()",
        "}",
        "",
        "/// Exact case-sensitive membership check for a pinned Federal agency code.",
        "#[must_use]",
        "pub fn is_valid_agency_code(code: &str) -> bool {",
        "    FEDERAL_AGENCIES.binary_search(&code).is_ok()",
        "}",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify checked-in files match generator output.")
    args = parser.parse_args()

    snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    catalog_doc = build_catalog_doc(snapshot)
    catalog_bytes = (json.dumps(catalog_doc, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    catalog_sha256 = hashlib.sha256(catalog_bytes).hexdigest()

    schema_bytes = PACKAGE_SCHEMA_PATH.read_bytes()
    package_schema_sha256 = hashlib.sha256(schema_bytes).hexdigest()

    rust_src = render_rust_module(catalog_sha256, package_schema_sha256)

    if args.check:
        if not CATALOG_PATH.exists() or CATALOG_PATH.read_bytes() != catalog_bytes:
            print("ERROR: packs/gov-foia-cui-v1/catalog-v1.json is out of date", file=sys.stderr)
            return 1
        if not RUST_OUT_PATH.exists() or RUST_OUT_PATH.read_text(encoding="utf-8") != rust_src:
            print("ERROR: crates/keel-foia/src/catalog_data.rs is out of date", file=sys.stderr)
            return 1
        print(f"OK CATALOG_SHA256={catalog_sha256}")
        print(f"OK PACKAGE_SCHEMA_SHA256={package_schema_sha256}")
        return 0

    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_bytes(catalog_bytes)
    RUST_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUST_OUT_PATH.write_text(rust_src, encoding="utf-8")
    print(f"Wrote {CATALOG_PATH.relative_to(REPO_ROOT)} (sha256={catalog_sha256})")
    print(f"Wrote {RUST_OUT_PATH.relative_to(REPO_ROOT)} (package_schema_sha256={package_schema_sha256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
