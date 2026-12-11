#!/usr/bin/env python3
"""Unit, golden-vector, and mutation tests for `tools/foia_oracle.py` (gov-foia-cui-v1)."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from jsonschema import Draft7Validator, Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import build_foia_pool  # noqa: E402
import build_release  # noqa: E402
import foia_oracle  # noqa: E402

VECTORS_PATH = REPO_ROOT / "schemas" / "foia-golden-vectors-v1.json"
PACKAGE_SCHEMA_PATH = REPO_ROOT / "schemas" / "keel-foia-triage-package-v1.schema.json"
RELEASE_SCHEMA_PATH = REPO_ROOT / "schemas" / "keel-foia-release-v1.schema.json"
ORACLE_PATH = REPO_ROOT / "tools" / "foia_oracle.py"

FER = "foia_exemption_review"
CMT = "cui_marking_triage"
RBT = "redaction_boundary_triage"


def _style4(doc_type: str, scalars: list[str], rows: list[list[str]]) -> str:
    """Rust `escape_sweep` Style(4): CRLF, pipe table without divider, `Name:` heading."""
    labels = {f: opts[0] for f, opts in build_foia_pool.LABELS[doc_type].items()}
    order = list(build_foia_pool.LABELS[doc_type])
    m = build_foia_pool.DocModel(
        doc_type, dict(zip(order, scalars)), labels, order, rows,
        layout="A", divider=False, heading=0, eol="\r\n",
    )
    return build_foia_pool.render(m)


RUST_BASES = {
    FER: (
        ["FOIA-2026-0001234", "DOC-918273645", "DOJ", "March 3, 2026", "partial release"],
        [
            ["RED-001", "(b)(6)", "PRVCY", "email", "redact", "p.2-4"],
            ["RED-002", "(b)(1)", "NONE", "none", "withhold", "p.5"],
            ["RED-003", "(b)(5)", "NONE", "none", "segregate release", "p.7-9"],
        ],
        "69093b19-6d7c-5d9e-98b1-d427e7bc2a52", 0, "abcd3fea-4039-5e33-978d-867d735ab542",
    ),
    CMT: (
        ["CUI-2026-0042", "DOD", "specified", "CUI//SP-TAX/AG//NOFORN", "2026-03-03", "2030-01-01"],
        [
            ["SEC-01", "TAX", "specified", "NOFORN", "redact for public"],
            ["SEC-02", "AG", "basic", "NONE", "mark only"],
            ["SEC-03", "TAX", "specified", "NONE", "withhold full"],
        ],
        "45ab2247-7cd3-5394-8318-da03daf00d75", 0, "2e1fe081-bab1-5995-b8d1-4d0576af2e01",
    ),
    RBT: (
        ["FOIA-2025-55555", "DOC-000123456", "DHS", "15 January 2026", "requires human review"],
        [
            ["SEG-001", "1", "5", "NONE", "clear", "release"],
            ["SEG-002", "6", "12", "(b)(5)", "ambiguous", "escalate human"],
            ["SEG-003", "13", "20", "(b)(6)", "clear", "redact"],
        ],
        "b7bd20ba-58e7-51dc-bd44-0edaea1f5017", 1, "236c9cc9-0f68-52a7-99ae-1587404cc7a1",
    ),
}


def _emit_response(doc_type: str, ext: dict, pkg: dict, ver: dict, catalog, validator,
                   score_bp: int = 9000) -> bytes:
    """Compact `KeelFoiaResponseV1` exactly as the Rust server serializes it."""
    c = foia_oracle.compact_json_dumps
    prov = {"pack_id": foia_oracle.PACK_ID, "catalog_sha256": catalog.sha256,
            "package_schema_sha256": validator.sha256}
    body = (
        '{"status":"extract","schema_version":1,"doc_type":' + json.dumps(doc_type)
        + ',"extraction":' + c(ext) + ',"triage_package":' + c(pkg)
        + ',"verification":' + c(ver) + ',"score_bp":' + str(score_bp)
        + ',"provenance":' + c(prov) + "}"
    )
    return body.encode("utf-8")


class FoiaOracleTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = foia_oracle.FoiaCatalog.load()
        cls.validator = foia_oracle.FoiaPackageSchemaValidator()
        cls.vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
        schema = json.loads(PACKAGE_SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft7Validator.check_schema(schema)
        cls.draft7 = Draft7Validator(schema)

    # --- Pinned inputs -----------------------------------------------------------------

    def test_pinned_catalog_and_package_schema_raw_byte_sha256(self) -> None:
        cat_raw = foia_oracle.DEFAULT_CATALOG_PATH.read_bytes()
        sch_raw = PACKAGE_SCHEMA_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(cat_raw).hexdigest(), foia_oracle.CATALOG_SHA256)
        self.assertEqual(hashlib.sha256(sch_raw).hexdigest(), foia_oracle.PACKAGE_SCHEMA_SHA256)
        self.assertTrue(foia_oracle.CATALOG_SHA256.startswith("3a9d0b61"))
        self.assertTrue(foia_oracle.CATALOG_SHA256.endswith("c79d1f"))
        self.assertTrue(foia_oracle.PACKAGE_SCHEMA_SHA256.startswith("d4a3238b"))
        self.assertTrue(foia_oracle.PACKAGE_SCHEMA_SHA256.endswith("da5774"))
        self.assertEqual(self.vectors["catalog_sha256"], self.catalog.sha256)
        self.assertEqual(self.vectors["package_schema_sha256"], self.validator.sha256)
        self.assertEqual(self.vectors["uuidv5_namespace"], "7e2a94c1-6b18-5f0d-9c3a-41d8e5f2b609")
        self.assertEqual(str(foia_oracle.KEEL_FOIA_UUIDV5_NAMESPACE), self.vectors["uuidv5_namespace"])

    def test_tampered_catalog_and_schema_bytes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cat = Path(td) / "catalog-v1.json"
            cat.write_bytes(foia_oracle.DEFAULT_CATALOG_PATH.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                foia_oracle.FoiaCatalog.load(cat)
            sch = Path(td) / "schema.json"
            sch.write_bytes(PACKAGE_SCHEMA_PATH.read_bytes().replace(b"\n", b"\r\n", 1))
            with self.assertRaises(ValueError):
                foia_oracle.FoiaPackageSchemaValidator(sch)

    # --- Golden vectors ----------------------------------------------------------------

    def test_golden_vector_coverage_matches_spec_list(self) -> None:
        pos = {v["case_id"] for v in self.vectors["positive_vectors"]}
        neg = {v["expected_reason_code"] for v in self.vectors["negative_vectors"]}
        texts = [v["document_text"] for v in self.vectors["positive_vectors"]]
        self.assertTrue(any("\r\n" in t for t in texts))
        self.assertTrue(any("\r\n" not in t for t in texts))
        self.assertTrue(any("March 3, 2026" in t for t in texts))
        self.assertTrue(any("| ---" in t for t in texts) and any("\n- " in t for t in texts))
        self.assertIn("fer_cell_256_bytes_accepted", pos)
        self.assertIn("rbt_mixed_clear_then_ambiguous_order", pos)
        self.assertIn("rbt_mixed_ambiguous_then_clear_order", pos)
        for code in ("exemption_cui_conflict", "invalid_exemption_code", "pii_floor_violation",
                     "invalid_cui_banner", "cui_banner_mismatch", "cui_authority_conflict",
                     "overlapping_redaction_boundary", "ambiguous_boundary_unhandled",
                     "disposition_conflict", "classified_marking_detected", "raw_pii_detected",
                     "invalid_case_id", "resource_limit_exceeded"):
            self.assertIn(code, neg)
        neg_texts = [v["document_text"] for v in self.vectors["negative_vectors"]]
        self.assertTrue(any("FOIA-2026-SMITH" in t for t in neg_texts))
        s0 = {v["case_id"] for v in self.vectors["stage0_vectors"]}
        self.assertIn("validate_dup_key_top_level", s0)
        self.assertIn("validate_json_number_value", s0)

    def test_all_positive_vectors_byte_identical_and_draft7_valid(self) -> None:
        self.assertGreaterEqual(len(self.vectors["positive_vectors"]), 20)
        for vec in self.vectors["positive_vectors"]:
            with self.subTest(case_id=vec["case_id"]):
                self.assertEqual(vec["expected_status"], "extract")
                ext, pkg, ver = foia_oracle.parse_and_synthesize(
                    vec["doc_type"], vec["document_text"], self.catalog
                )
                self.assertNotIn("doc_type", ext)
                ext_json = foia_oracle.compact_json_dumps(ext)
                pkg_json = foia_oracle.compact_json_dumps(pkg)
                self.assertEqual(ext_json, vec["expected_extraction_json"])
                self.assertEqual(pkg_json, vec["expected_triage_package_json"])
                self.assertEqual(ver, vec["expected_verification"])
                self.assertEqual(list(self.draft7.iter_errors(json.loads(pkg_json))), [])
                self.assertEqual(self.validator.validate_package_json(pkg_json.encode()), [])

    def test_all_negative_vectors_refuse_at_stage_a_with_exact_reason(self) -> None:
        self.assertGreaterEqual(len(self.vectors["negative_vectors"]), 50)
        for vec in self.vectors["negative_vectors"]:
            with self.subTest(case_id=vec["case_id"]):
                self.assertEqual(vec["expected_status"], "refuse")
                self.assertEqual(vec["expected_stage"], "stage_a")
                with self.assertRaises(foia_oracle.FoiaRefusal) as ctx:
                    foia_oracle.parse_and_synthesize(
                        vec["doc_type"], vec["document_text"], self.catalog
                    )
                self.assertEqual(ctx.exception.reason_code, vec["expected_reason_code"])

    def test_policy_vectors_refuse_with_exact_reason(self) -> None:
        for vec in self.vectors["policy_vectors"]:
            with self.subTest(case_id=vec["case_id"]):
                with self.assertRaises(foia_oracle.FoiaRefusal) as ctx:
                    foia_oracle.parse_and_synthesize(
                        vec["doc_type"], vec["document_text"], self.catalog,
                        tuple(vec["allowed_doc_types"]), vec["max_document_bytes"],
                        vec["max_items_per_section"],
                    )
                self.assertEqual(ctx.exception.reason_code, vec["expected_reason_code"])
                # The same text passes under the full default policy.
                foia_oracle.parse_and_synthesize(vec["doc_type"], vec["document_text"], self.catalog)

    def test_stage0_vectors_decide_exactly(self) -> None:
        for vec in self.vectors["stage0_vectors"]:
            with self.subTest(case_id=vec["case_id"]):
                got = foia_oracle.decide_request(
                    vec["request_json"].encode("utf-8"), vec["route"], self.catalog
                )
                self.assertEqual(got["stage"], vec["expected_stage"])
                if vec["expected_stage"] == "stage0":
                    self.assertEqual(got["code"], vec["expected_code"])
                    continue
                self.assertEqual(got["status"], vec["expected_status"])
                if vec["expected_status"] == "refuse":
                    self.assertEqual(got["reason_code"], vec["expected_reason_code"])
                if vec["expected_status"] == "extract":
                    self.assertEqual(foia_oracle.compact_json_dumps(got["extraction"]),
                                     vec["expected_extraction_json"])
                    self.assertEqual(foia_oracle.compact_json_dumps(got["triage_package"]),
                                     vec["expected_triage_package_json"])
                    self.assertEqual(got["verification"], vec["expected_verification"])

    def test_mcp_frame_vectors_reject_duplicate_keys_at_every_level(self) -> None:
        for vec in self.vectors["mcp_frame_vectors"]:
            with self.subTest(case_id=vec["case_id"]):
                with self.assertRaises(foia_oracle.Stage0Error) as ctx:
                    foia_oracle.strict_json_loads_bytes(vec["frame"].encode("utf-8"))
                self.assertEqual(ctx.exception.code, vec["expected_code"])

    def test_mcp_handshake_tools_call_arguments_reach_validate(self) -> None:
        frames = self.vectors["mcp_handshake"]
        self.assertEqual([f["expect_reply"] for f in frames], [True, False, True, True])
        self.assertEqual(frames[2]["expected_tools"], ["keel_extract_foia", "keel_validate_foia"])
        call = foia_oracle.strict_json_loads_bytes(frames[3]["frame"].encode("utf-8"))
        self.assertEqual(call["params"]["name"], "keel_validate_foia")
        args = foia_oracle.compact_json_dumps(call["params"]["arguments"]).encode("utf-8")
        got = foia_oracle.decide_request(args, "validate", self.catalog)
        self.assertEqual(got["status"], frames[3]["expected_status"])

    # --- Rust cross-implementation pins ------------------------------------------------

    def test_uuidv5_matches_rust_escape_sweep_golden_ids(self) -> None:
        for dt, (scalars, rows, package_id, idx, entry_id) in RUST_BASES.items():
            with self.subTest(doc_type=dt):
                doc = _style4(dt, scalars, rows)
                self.assertIn("\r\n", doc)
                self.assertNotIn("---", doc)
                _, pkg, _ = foia_oracle.parse_and_synthesize(dt, doc, self.catalog)
                self.assertEqual(pkg["package_id"], package_id)
                self.assertEqual(pkg["entries"][idx]["entry_id"], entry_id)

    def test_uuidv5_name_tuple_encoding(self) -> None:
        parts = ["v1", "gov-foia-cui-v1", FER, "FOIA-2026-0001234", "DOC-918273645", "DOJ",
                 "2026-03-03"]
        payload = b"".join(len(p).to_bytes(4, "big") + p.encode() for p in parts)
        digest = bytearray(hashlib.sha1(foia_oracle.KEEL_FOIA_UUIDV5_NAMESPACE.bytes + payload).digest()[:16])
        digest[6] = (digest[6] & 0x0F) | 0x50
        digest[8] = (digest[8] & 0x3F) | 0x80
        import uuid
        self.assertEqual(foia_oracle.uuidv5_tuple(parts), str(uuid.UUID(bytes=bytes(digest))))
        self.assertEqual(foia_oracle.uuidv5_tuple(parts), RUST_BASES[FER][2])
        with self.assertRaises(ValueError):
            foia_oracle.uuidv5_tuple(parts[:6])

    def test_english_and_iso_dates_and_lf_crlf_yield_identical_package(self) -> None:
        scalars, rows = RUST_BASES[FER][0], RUST_BASES[FER][1]
        base = _style4(FER, scalars, rows)
        iso = _style4(FER, scalars[:3] + ["2026-03-03"] + scalars[4:], rows)
        day_first = _style4(FER, scalars[:3] + ["3 Mar 2026"] + scalars[4:], rows)
        lf = base.replace("\r\n", "\n")
        pkgs = [foia_oracle.compact_json_dumps(foia_oracle.parse_and_synthesize(FER, d, self.catalog)[1])
                for d in (base, iso, day_first, lf)]
        self.assertEqual(len(set(pkgs)), 1)

    def test_none_code_serializes_null_names(self) -> None:
        scalars, rows = RUST_BASES[FER][0], RUST_BASES[FER][1]
        _, pkg, _ = foia_oracle.parse_and_synthesize(FER, _style4(FER, scalars, rows), self.catalog)
        b1 = pkg["entries"][1]
        self.assertEqual(b1["cui_category"], "NONE")
        self.assertIsNone(b1["cui_category_name"])
        scalars, rows = RUST_BASES[RBT][0], RUST_BASES[RBT][1]
        _, pkg, _ = foia_oracle.parse_and_synthesize(RBT, _style4(RBT, scalars, rows), self.catalog)
        self.assertEqual(pkg["entries"][0]["exemption_code"], "NONE")
        self.assertIsNone(pkg["entries"][0]["exemption_title"])
        self.assertIn('"exemption_title":null', foia_oracle.compact_json_dumps(pkg))
        self.assertEqual(type(pkg["entries"][0]["start_line"]), int)

    # --- Package schema and Gate 2 -----------------------------------------------------

    def test_schema_rejects_mutated_packages(self) -> None:
        vec = self.vectors["positive_vectors"][0]
        pkg = json.loads(vec["expected_triage_package_json"])
        mutations = []
        m = copy.deepcopy(pkg); m["extra"] = 1; mutations.append(m)
        m = copy.deepcopy(pkg); m["entries"] = []; mutations.append(m)
        m = copy.deepcopy(pkg); m["package_id"] = "not-a-uuid"; mutations.append(m)
        m = copy.deepcopy(pkg); m["entries"][0]["entry_id"] = m["package_id"]; mutations.append(m)
        m = copy.deepcopy(pkg); m["authority_framework"] = "other"; mutations.append(m)
        for i, mut in enumerate(mutations):
            with self.subTest(mutation=i):
                errs = self.validator.validate_package_json(
                    foia_oracle.compact_json_dumps(mut).encode("utf-8"))
                self.assertNotEqual(errs, [])

    def test_gate2_accepts_exact_response_and_detects_mutations(self) -> None:
        vec = self.vectors["positive_vectors"][0]
        dt, text = vec["doc_type"], vec["document_text"]
        ext, pkg, ver = foia_oracle.parse_and_synthesize(dt, text, self.catalog)
        good = _emit_response(dt, ext, pkg, ver, self.catalog, self.validator)
        self.assertEqual(
            foia_oracle.verify_emitted_extract_response(dt, text, good, self.catalog, self.validator),
            (True, "ok"),
        )
        cases = {
            "extraction_byte_mismatch": good.replace(b'"value":"DOJ"', b'"value": "DOJ"', 1),
            "triage_package_byte_mismatch": good.replace(b'"action":"redact"', b'"action":"withhold"', 1),
            "verification_mismatch": good.replace(b'"item_count":4', b'"item_count":3', 1),
            "score_bp_out_of_range": good.replace(b'"score_bp":9000', b'"score_bp":10001', 1),
            "doc_type_mismatch": good.replace(b'"doc_type":"foia_exemption_review"',
                                              b'"doc_type":"cui_marking_triage"', 1),
            "response_json_error:duplicate_json_key": good.replace(
                b'"status":"extract",', b'"status":"extract","status":"extract",', 1),
            "provenance_catalog_sha256_mismatch": good.replace(
                self.catalog.sha256.encode(), b"0" * 64, 1),
        }
        for reason, mutated in cases.items():
            with self.subTest(reason=reason):
                self.assertNotEqual(mutated, good)
                ok, got = foia_oracle.verify_emitted_extract_response(
                    dt, text, mutated, self.catalog, self.validator)
                self.assertFalse(ok)
                self.assertTrue(got.startswith(reason), got)

    def test_cli_gate2_jsonl_and_check_response(self) -> None:
        items = []
        for vec in self.vectors["positive_vectors"]:
            ext, pkg, ver = foia_oracle.parse_and_synthesize(
                vec["doc_type"], vec["document_text"], self.catalog)
            resp = _emit_response(vec["doc_type"], ext, pkg, ver, self.catalog, self.validator)
            items.append({"case_id": vec["case_id"], "doc_type": vec["doc_type"],
                          "document_text": vec["document_text"], "response_json": resp.decode()})
        py = sys.executable
        jsonl = "\n".join(json.dumps(i) for i in items) + "\n"
        run = subprocess.run([py, str(ORACLE_PATH), "--verify-gate2-jsonl", "-"],
                             input=jsonl.encode(), capture_output=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr.decode())
        out = json.loads(run.stdout)
        self.assertEqual((out["checked"], out["valid"], out["failures"]), (len(items), len(items), []))
        self.assertEqual(out["catalog_sha256"], self.catalog.sha256)
        self.assertEqual(out["package_schema_sha256"], self.validator.sha256)

        bad = dict(items[0])
        bad["response_json"] = bad["response_json"].replace('"redact"', '"withhold"', 1)
        run = subprocess.run([py, str(ORACLE_PATH), "--check-response"],
                             input=json.dumps(bad).encode(), capture_output=True, check=False)
        self.assertEqual(run.returncode, 1)
        out = json.loads(run.stdout)
        self.assertFalse(out["valid"])
        self.assertEqual(out["case_id"], items[0]["case_id"])

        run = subprocess.run([py, str(ORACLE_PATH), "--check-response"],
                             input=json.dumps(items[1]).encode(), capture_output=True, check=False)
        self.assertEqual(run.returncode, 0)
        self.assertEqual(json.loads(run.stdout)["reason"], "ok")

    # --- Stage B2 model target ---------------------------------------------------------

    def test_model_target_binding_and_ordered_mismatch_table(self) -> None:
        vec = self.vectors["positive_vectors"][0]
        dt, text = vec["doc_type"], vec["document_text"]
        ext = json.loads(vec["expected_extraction_json"])
        target = build_foia_pool.extraction_to_model_target(dt, text, ext)
        self.assertNotIn("doc_type", target["extraction"])
        b_ext, b_pkg, _ = foia_oracle.validate_model_target(dt, text, target, self.catalog)
        self.assertEqual(foia_oracle.compact_json_dumps(b_ext), vec["expected_extraction_json"])
        self.assertEqual(foia_oracle.compact_json_dumps(b_pkg), vec["expected_triage_package_json"])

        def refuse(mut: dict) -> str:
            with self.assertRaises(foia_oracle.FoiaRefusal) as ctx:
                foia_oracle.validate_model_target(dt, text, mut, self.catalog)
            return ctx.exception.reason_code

        m = copy.deepcopy(target)
        m["extraction"]["agency_code"]["anchor"] = "| none |"   # occurs on several rows
        m["extraction"]["agency_code"]["quote"] = "none"
        self.assertEqual(refuse(m), "span_ambiguous")
        m = copy.deepcopy(target)
        m["extraction"]["agency_code"]["anchor"] = "Agency Code: XYZ"
        self.assertEqual(refuse(m), "span_mismatch")
        m = copy.deepcopy(target)
        m["extraction"]["agency_code"]["quote"] = ""
        self.assertEqual(refuse(m), "span_mismatch")
        m = copy.deepcopy(target)
        m["extraction"]["redactions"] = m["extraction"]["redactions"][:-1]
        self.assertEqual(refuse(m), "row_binding_failed")
        m = copy.deepcopy(target)
        m["extraction"]["agency_code"]["value"] = "doj"
        self.assertEqual(refuse(m), "span_mismatch")
        m = copy.deepcopy(target)
        m["extraction"]["case_id"] = copy.deepcopy(m["extraction"]["document_id"])
        self.assertEqual(refuse(m), "span_reuse")
        m = copy.deepcopy(target)
        m["extraction"]["doc_type"] = dt
        with self.assertRaises(foia_oracle.Stage0Error):
            foia_oracle.validate_model_target(dt, text, m, self.catalog)

    def test_single_line_boundary_anchor_resolves_exact_span(self) -> None:
        vec = next(v for v in self.vectors["positive_vectors"]
                   if v["case_id"] == "rbt_non_segregable_all_withhold")
        ext = json.loads(vec["expected_extraction_json"])
        row = next(r for r in ext["boundaries"] if r["start_line"]["value"] == r["end_line"]["value"])
        target = build_foia_pool.extraction_to_model_target(vec["doc_type"], vec["document_text"], ext)
        i = ext["boundaries"].index(row)
        for key in ("start_line", "end_line"):
            g = target["extraction"]["boundaries"][i][key]
            self.assertNotEqual(g["anchor"], g["quote"])
            self.assertEqual(foia_oracle.classify_span(vec["document_text"], g["anchor"], g["quote"]),
                             row[key]["span"])

    # --- Guards ------------------------------------------------------------------------

    def test_guards_have_zero_false_positives_over_closed_vocabularies(self) -> None:
        # Document-side vocabularies only. Exemption titles are package output, never input;
        # "Confidential Source Identity" (b)(7)(D) is a deliberate classified-token hit.
        vocab = (list(self.catalog.exemptions) + list(self.catalog.cui) + list(self.catalog.ldcs)
                 + list(self.catalog.agencies)
                 + [e["name"] for e in self.catalog.cui.values()])
        for maps in (foia_oracle.OVERALL_DISPOSITION_MAP, foia_oracle.PII_CLASS_MAP,
                     foia_oracle.ACTION_MAP, foia_oracle.DESIGNATION_LEVEL_MAP,
                     foia_oracle.REDACTION_ACTION_MAP, foia_oracle.SEGREGABILITY_STATUS_MAP,
                     foia_oracle.DISPOSITION_MAP):
            vocab += list(maps) + list(maps.values())
        for dt, specs in foia_oracle.SCALAR_SPECS.items():
            for _, labels in specs:
                vocab += list(labels)
            vocab += list(foia_oracle.SECTION_SPECS[dt][1])
        for word in vocab:
            with self.subTest(word=word):
                for form in (word, word.upper(), word.lower(), f"x {word} y"):
                    self.assertFalse(foia_oracle.has_classified_marking(form), form)
                    self.assertFalse(foia_oracle.has_forbidden_pii_label(form), form)
                    self.assertFalse(foia_oracle.has_pii_pattern(form), form)

    def test_guard_true_positives(self) -> None:
        for s in ("TOP SECRET", "x ts//sci y", "S//NF", "SECRET//NOFORN", "Restricted Data"):
            self.assertTrue(foia_oracle.has_classified_marking(s.lower()), s)
        for s in ("123-45-6789", "a.b@example.gov", "(202) 555-0143", "202-555-0143"):
            self.assertTrue(foia_oracle.has_pii_pattern(s), s)

    # --- Strict JSON -------------------------------------------------------------------

    def test_strict_json_decoding(self) -> None:
        loads = foia_oracle.strict_json_loads_bytes
        self.assertEqual(loads(b'{"a":1.5}'), {"a": Decimal("1.5")})
        for raw, code in ((b'{"a":1,"a":2}', "duplicate_json_key"), (b'{"a":NaN}', "parse_error"),
                          (b'{"a":Infinity}', "parse_error"), (b'{"a":1} x', "parse_error"),
                          (b'\xff', "parse_error")):
            with self.subTest(raw=raw):
                with self.assertRaises(foia_oracle.Stage0Error) as ctx:
                    loads(raw)
                self.assertEqual(ctx.exception.code, code)
        deep = b'{"schema_version":1,"x":' + b"[" * 40 + b"]" * 40 + b"}"
        self.assertEqual(foia_oracle.decide_request(deep, "extract", self.catalog),
                         {"stage": "stage0", "code": "parse_error"})
        big = b'{"schema_version":1,"doc_type":"foia_exemption_review","document_text":"' + b"a" * 65536 + b'"}'
        self.assertEqual(foia_oracle.decide_request(big, "extract", self.catalog),
                         {"stage": "stage0", "code": "payload_too_large"})

    # --- Release manifest --------------------------------------------------------------

    def test_foia_release_manifest_matches_schema(self) -> None:
        version, cat_sha, pkg_sha = build_release.foia_repo_versions(str(REPO_ROOT))
        self.assertEqual((cat_sha, pkg_sha), (self.catalog.sha256, self.validator.sha256))
        schema = json.loads(RELEASE_SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        with tempfile.TemporaryDirectory() as td:
            Path(td, build_release.WEIGHTS_FILE).write_bytes(b"GGUF-test-weights")
            release = build_release.write_release(
                "Q8_0", td, "google/gemma-3-270m", "rev123", b"{}", b"{}", b"{}",
                (version, cat_sha, pkg_sha), build_release.GOV_FOIA_CUI_PACK_ID,
                train_max_seq_len=2600,
            )
            self.assertEqual(list(Draft202012Validator(schema).iter_errors(release)), [])
            self.assertEqual(list(release), schema["required"])
            on_disk = json.loads(Path(td, "release.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk, release)
        with tempfile.TemporaryDirectory() as td:
            Path(td, build_release.WEIGHTS_FILE).write_bytes(b"x")
            with self.assertRaises(build_release.BuildError):
                build_release.write_release(
                    "Q8_0", td, "m", "r", b"{}", b"{}", b"{}", (version, cat_sha, pkg_sha),
                    build_release.GOV_FOIA_CUI_PACK_ID, train_max_seq_len=2048,
                )
        self.assertIn(build_release.GOV_FOIA_CUI_PACK_ID, build_release.SUPPORTED_PACK_IDS)
        self.assertEqual(len(build_release.SUPPORTED_PACK_IDS), 5)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    unittest.main(verbosity=2)
