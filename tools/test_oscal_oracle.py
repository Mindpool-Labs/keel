#!/usr/bin/env python3
"""Unit tests for the independent Python OSCAL 1.1.2 oracle and pool generator."""

from __future__ import annotations

import copy
import json
import os
import pathlib
import sys
import tempfile
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

from build_oscal_pool import build_all  # noqa: E402
from oscal_oracle import OracleParseError, OscalOracle  # noqa: E402

NIST_REF_DIR = pathlib.Path(os.environ.get("KEEL_NIST_REF_DIR", "/tmp/nist-oscal-ref"))


@unittest.skipUnless(
    (NIST_REF_DIR / "NIST_SP-800-53_rev5_catalog.json").exists(),
    "NIST reference directory not present (set KEEL_NIST_REF_DIR)",
)
class TestOscalOracleAndPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.oracle = OscalOracle(NIST_REF_DIR)
        cls.vectors = json.loads(
            (REPO_ROOT / "schemas" / "oscal-golden-vectors-v1.json").read_text(encoding="utf-8")
        )

    def test_golden_positive_vectors_exact_and_schema_valid(self) -> None:
        for vec in self.vectors["positive_vectors"]:
            with self.subTest(vector=vec["id"]):
                res = self.oracle.parse_and_synthesize(vec["doc_type"], vec["document_text"])
                self.assertEqual(res["extraction"], vec["expected_extraction"])
                self.assertEqual(res["oscal_fragment"], vec["expected_oscal_fragment"])
                g2, g3, errs = self.oracle.verify_emitted_response(
                    vec["doc_type"],
                    vec["document_text"],
                    vec["expected_extraction"],
                    vec["expected_oscal_fragment"],
                )
                self.assertTrue(g2, errs)
                self.assertTrue(g3, errs)
                self.assertEqual(errs, [])

    def test_golden_negative_vectors_rejected_with_expected_reason(self) -> None:
        for vec in self.vectors["negative_vectors"]:
            with self.subTest(vector=vec["id"]):
                with self.assertRaises(OracleParseError) as ctx:
                    self.oracle.parse_and_synthesize(vec["doc_type"], vec["document_text"])
                self.assertEqual(ctx.exception.reason_code, vec["expected_reason_code"])

    def test_gate3_swapped_collected_timestamp_fails_exact_equivalence(self) -> None:
        """Spec 02 §6.3 Gate 3 negative test: swapping collected between two valid observations MUST fail."""
        ar_vec = next(
            v
            for v in self.vectors["positive_vectors"]
            if v["id"] == "assessment_finding_two_timestamps_other_than_satisfied"
        )
        tampered_frag = copy.deepcopy(ar_vec["expected_oscal_fragment"])
        obs = tampered_frag["observations"]
        self.assertEqual(len(obs), 2)
        self.assertNotEqual(obs[0]["collected"], obs[1]["collected"])
        obs[0]["collected"], obs[1]["collected"] = obs[1]["collected"], obs[0]["collected"]

        # Fragment alone still passes OSCAL 1.1.2 JSON Schema (Gate 2),
        # because both timestamps are valid RFC 3339 UTC strings...
        self.assertEqual(self.oracle.validate_fragment(ar_vec["doc_type"], tampered_frag), [])
        # ...but Gate 3 exact fragment verification MUST fail closed!
        g2, g3, errs = self.oracle.verify_emitted_response(
            ar_vec["doc_type"],
            ar_vec["document_text"],
            ar_vec["expected_extraction"],
            tampered_frag,
        )
        self.assertTrue(g2)
        self.assertFalse(g3)
        self.assertIn("oscal_fragment_mismatch", errs)

    def test_poam_closed_fragment_has_no_remediations_assembly(self) -> None:
        vec = next(
            v
            for v in self.vectors["positive_vectors"]
            if v["id"] == "poam_closed_milestones_no_remediations"
        )
        frag = vec["expected_oscal_fragment"]
        self.assertNotIn("remediations", frag["risk"])
        milestone_props = [p for p in frag["poam-item"]["props"] if p["name"] == "milestone"]
        self.assertEqual([p["class"] for p in milestone_props], ["milestone-0", "milestone-1"])

    def test_pool_builder_deterministic_and_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            m1 = build_all(NIST_REF_DIR, pathlib.Path(td1), seed=20260409)
            m2 = build_all(NIST_REF_DIR, pathlib.Path(td2), seed=20260409)
            self.assertEqual(m1, m2)
            self.assertEqual(m1["counts"]["train_total"], 1200)
            self.assertEqual(m1["counts"]["calibration_total"], 208)
            self.assertEqual(m1["counts"]["sealed_test_extractable"], 330)
            self.assertEqual(m1["counts"]["sealed_test_per_doc_type"], 110)
            self.assertEqual(m1["counts"]["sealed_test_abstain"], 102)
            self.assertEqual(m1["counts"]["sealed_test_total"], 432)
            self.assertLess(m1["max_cross_split_masked_jaccard"], 0.25)


if __name__ == "__main__":
    unittest.main()
