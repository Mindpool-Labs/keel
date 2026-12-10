#!/usr/bin/env python3
"""Unit and mutation tests for `tools/fhir_oracle.py` and `tools/generate_fhir_terminology.py`."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import fhir_oracle  # noqa: E402
import generate_fhir_terminology  # noqa: E402

VECTORS_PATH = REPO_ROOT / "schemas" / "fhir-golden-vectors-v1.json"
TERMINOLOGY_PATH = REPO_ROOT / "packs" / "healthcare-fhir-v1" / "terminology-v1.json"
V3_PATH = Path("/tmp/hl7-fhir-r4-ref/v3-codesystems.json")
ICD10_ORDER_PATH = Path("/tmp/hl7-fhir-r4-ref/icd10cm/icd10cm-order-2025.txt")
NLM_REF_PATH = Path("/tmp/hl7-fhir-r4-ref/nlm_verified_ref.json")


class FhirOracleTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = fhir_oracle.TerminologyCatalog.load(TERMINOLOGY_PATH)
        cls.r4 = fhir_oracle.OfficialFhirR4Validator()
        cls.vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))

    def test_golden_vectors_terminology_sha256_matches(self) -> None:
        self.assertEqual(self.vectors["terminology_sha256"], self.catalog.sha256)

    def test_all_positive_golden_vectors_match_and_pass_hl7_r4_schema(self) -> None:
        for vec in self.vectors["positive_vectors"]:
            with self.subTest(case_id=vec["case_id"]):
                ext, bundle, ver = fhir_oracle.parse_and_synthesize(
                    vec["doc_type"], vec["document_text"], self.catalog
                )
                ext_json = fhir_oracle.compact_json_dumps(ext)
                bundle_json = fhir_oracle.compact_json_dumps(bundle)
                self.assertEqual(ext_json, vec["expected_extraction_json"])
                self.assertEqual(bundle_json, vec["expected_fhir_bundle_json"])
                self.assertEqual(ver, vec["expected_verification"])
                errs = self.r4.validate_bundle_json(bundle_json.encode("utf-8"))
                self.assertEqual(errs, [])

    def test_all_negative_golden_vectors_refuse_with_exact_reason(self) -> None:
        for vec in self.vectors["negative_vectors"]:
            with self.subTest(case_id=vec["case_id"]):
                with self.assertRaises(fhir_oracle.FhirRefusal) as ctx:
                    fhir_oracle.parse_and_synthesize(
                        vec["doc_type"], vec["document_text"], self.catalog
                    )
                self.assertEqual(ctx.exception.reason_code, vec["expected_reason_code"])

    def test_gate2_and_gate3_mutation_detection(self) -> None:
        vec = self.vectors["positive_vectors"][0]
        ext, bundle, ver = fhir_oracle.parse_and_synthesize(
            vec["doc_type"], vec["document_text"], self.catalog
        )
        good_resp = (
            '{"status":"extract","schema_version":1,"doc_type":"lab_result_panel",'
            '"fhir_version":"4.0.1","extraction":'
            + fhir_oracle.compact_json_dumps(ext)
            + ',"fhir_bundle":'
            + fhir_oracle.compact_json_dumps(bundle)
            + ',"verification":'
            + fhir_oracle.compact_json_dumps(ver)
            + ',"score_bp":9800,"provenance":{"pack_id":"healthcare-fhir-v1","quantization":"Q8_0",'
            '"release_sha256":"' + "a" * 64 + '","acceptance_sha256":"' + "b" * 64
            + '","fit_sha256":"' + "c" * 64 + '","terminology_sha256":"' + self.catalog.sha256 + '"}}'
        )
        ok, reason = fhir_oracle.verify_emitted_extract_response(
            vec["doc_type"], vec["document_text"], good_resp.encode("utf-8"), self.catalog, self.r4
        )
        self.assertTrue(ok, reason)

        # Mutation 1: decimal spelling 12.0 -> 12 inside fhir_bundle MUST fail byte-exact check
        mut_dec = good_resp.replace('"value":12.0,"unit":"g/dL"', '"value":12,"unit":"g/dL"', 1)
        self.assertNotEqual(mut_dec, good_resp)
        ok, _ = fhir_oracle.verify_emitted_extract_response(
            vec["doc_type"], vec["document_text"], mut_dec.encode("utf-8"), self.catalog, self.r4
        )
        self.assertFalse(ok)

        # Mutation 2: flag mutation N -> H inside bundle MUST fail
        mut_flag = good_resp.replace('"code":"N"', '"code":"H"', 1)
        ok, _ = fhir_oracle.verify_emitted_extract_response(
            vec["doc_type"], vec["document_text"], mut_flag.encode("utf-8"), self.catalog, self.r4
        )
        self.assertFalse(ok)

        # Mutation 3: span mutation MUST fail
        mut_span = good_resp.replace('"start":13', '"start":14', 1)
        ok, _ = fhir_oracle.verify_emitted_extract_response(
            vec["doc_type"], vec["document_text"], mut_span.encode("utf-8"), self.catalog, self.r4
        )
        self.assertFalse(ok)

        # Mutation 4: UUIDv5 ID mutation MUST fail
        orig_id = bundle["id"]
        bad_id = ("0" if orig_id[0] != "0" else "1") + orig_id[1:]
        mut_id = good_resp.replace(orig_id, bad_id, 1)
        ok, _ = fhir_oracle.verify_emitted_extract_response(
            vec["doc_type"], vec["document_text"], mut_id.encode("utf-8"), self.catalog, self.r4
        )
        self.assertFalse(ok)

        # Mutation 5: route coding mutation on medication_order MUST fail
        med_vec = self.vectors["positive_vectors"][2]
        m_ext, m_bundle, m_ver = fhir_oracle.parse_and_synthesize(
            med_vec["doc_type"], med_vec["document_text"], self.catalog
        )
        m_good = (
            '{"status":"extract","schema_version":1,"doc_type":"medication_order",'
            '"fhir_version":"4.0.1","extraction":'
            + fhir_oracle.compact_json_dumps(m_ext)
            + ',"fhir_bundle":'
            + fhir_oracle.compact_json_dumps(m_bundle)
            + ',"verification":'
            + fhir_oracle.compact_json_dumps(m_ver)
            + ',"score_bp":9800,"provenance":{"pack_id":"healthcare-fhir-v1","quantization":"Q8_0",'
            '"release_sha256":"' + "a" * 64 + '","acceptance_sha256":"' + "b" * 64
            + '","fit_sha256":"' + "c" * 64 + '","terminology_sha256":"' + self.catalog.sha256 + '"}}'
        )
        m_mut_route = m_good.replace('"code":"IPINHL"', '"code":"INH"', 1)
        ok, reason = fhir_oracle.verify_emitted_extract_response(
            med_vec["doc_type"],
            med_vec["document_text"],
            m_mut_route.encode("utf-8"),
            self.catalog,
            self.r4,
        )
        self.assertFalse(ok)
        self.assertIn("v3-route", reason)

    def test_stage0_duplicate_key_and_nonstandard_constants_rejected(self) -> None:
        with self.assertRaises(fhir_oracle.Stage0Error) as ctx:
            fhir_oracle.strict_json_loads_bytes(b'{"a":1,"a":2}')
        self.assertEqual(ctx.exception.code, "duplicate_json_key")

        with self.assertRaises(fhir_oracle.Stage0Error) as ctx2:
            fhir_oracle.strict_json_loads_bytes(b'{"a":NaN}')
        self.assertEqual(ctx2.exception.code, "parse_error")

    def test_generator_rejects_unapproved_ucum_alias_g_to_mg(self) -> None:
        raw = json.loads(TERMINOLOGY_PATH.read_text(encoding="utf-8"))
        mutated = copy.deepcopy(raw)
        # Deliberately inject scale-changing alias "g" onto a "mg" medication
        for entry in mutated["active_rxnorm_codes"]:
            if entry["ucum_unit"] == "mg":
                entry["unit_synonyms"] = ["g"]
                break
        with self.assertRaises(ValueError) as ctx:
            generate_fhir_terminology.validate_terminology(mutated)
        self.assertIn("unapproved UCUM alias", str(ctx.exception))

    def test_generator_rejects_swapped_code_to_display_against_upstream(self) -> None:
        if not (V3_PATH.exists() and ICD10_ORDER_PATH.exists() and NLM_REF_PATH.exists()):
            self.skipTest("offline upstream reference files not cached in /tmp/hl7-fhir-r4-ref")
        raw = json.loads(TERMINOLOGY_PATH.read_text(encoding="utf-8"))

        # Swap two LOINC displays
        mut_loinc = copy.deepcopy(raw)
        mut_loinc["active_loinc_codes"][0]["display"], mut_loinc["active_loinc_codes"][1]["display"] = (
            mut_loinc["active_loinc_codes"][1]["display"],
            mut_loinc["active_loinc_codes"][0]["display"],
        )
        with self.assertRaises(ValueError) as ctx1:
            generate_fhir_terminology.validate_terminology(
                mut_loinc,
                v3_path=V3_PATH,
                icd10_order_path=ICD10_ORDER_PATH,
                nlm_ref_path=NLM_REF_PATH,
            )
        self.assertIn("display mismatch", str(ctx1.exception))

        # Swap two ICD-10-CM displays
        mut_icd = copy.deepcopy(raw)
        mut_icd["active_icd10_codes"][0]["display"], mut_icd["active_icd10_codes"][1]["display"] = (
            mut_icd["active_icd10_codes"][1]["display"],
            mut_icd["active_icd10_codes"][0]["display"],
        )
        with self.assertRaises(ValueError) as ctx2:
            generate_fhir_terminology.validate_terminology(
                mut_icd,
                v3_path=V3_PATH,
                icd10_order_path=ICD10_ORDER_PATH,
                nlm_ref_path=NLM_REF_PATH,
            )
        self.assertIn("display mismatch", str(ctx2.exception))

    def test_zero_false_positives_for_direct_identifiers_across_all_164_entries(self) -> None:
        raw = json.loads(TERMINOLOGY_PATH.read_text(encoding="utf-8"))
        all_texts: list[str] = []
        for group in (
            "active_loinc_codes",
            "active_rxnorm_codes",
            "retired_rxnorm_codes",
            "active_icd10_codes",
            "non_billable_icd10_headers",
        ):
            for entry in raw[group]:
                all_texts.append(entry["code"])
                all_texts.append(entry["display"])
        for text in all_texts:
            lines = fhir_oracle.check_ascii_and_split_lines(text)
            fhir_oracle.check_direct_identifiers(text, lines)


if __name__ == "__main__":
    unittest.main()
