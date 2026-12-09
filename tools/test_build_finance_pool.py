#!/usr/bin/env python3
"""Unit tests for tools/build_finance_pool.py and shared golden-vector parity."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from build_finance_pool import (
    CAL_DOMAINS,
    TEST_DOMAINS,
    TRAIN_DOMAINS,
    build_all,
    check_text_boundary_oracle,
    mul_round_half_even_oracle,
    parse_canonical_money_oracle,
    parse_canonical_quantity_oracle,
    parse_source_date_oracle,
    parse_source_decimal_oracle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class FinanceOracleGoldenVectorTests(unittest.TestCase):
    def test_shared_golden_vectors_match_python_oracle_exactly(self) -> None:
        golden_path = REPO_ROOT / "schemas" / "finance-golden-vectors-v1.json"
        golden = json.loads(golden_path.read_text(encoding="utf-8"))

        for case in golden["decimal_canonical_cases"]:
            if case["kind"] == "money":
                res = parse_canonical_money_oracle(case["input"], case["scale"])
            else:
                res = parse_canonical_quantity_oracle(case["input"])
            self.assertEqual(res is not None, case["valid"], case["name"])

        for case in golden["half_even_cases"]:
            got = mul_round_half_even_oracle(
                case["qty"], case["unit_price"], case["currency_scale"]
            )
            self.assertEqual(got, case["expected"], case["name"])

        for case in golden["source_decimal_cases"]:
            doc = case["doc"]
            tok = case["token"]
            c_idx = doc.index(tok)
            b_start = len(doc[:c_idx].encode("utf-8"))
            b_end = b_start + len(tok.encode("utf-8"))
            got = parse_source_decimal_oracle(doc, b_start, b_end, case["currency"])
            self.assertEqual(got, case["expected"], case["name"])

        for case in golden["date_cases"]:
            doc = case["doc"]
            tok = case["token"]
            c_idx = doc.index(tok)
            b_start = len(doc[:c_idx].encode("utf-8"))
            b_end = b_start + len(tok.encode("utf-8"))
            got = parse_source_date_oracle(doc, b_start, b_end)
            self.assertEqual(got, case["expected"], case["name"])

        for case in golden["text_boundary_cases"]:
            doc = case["doc"]
            tok = case["token"]
            c_idx = doc.index(tok)
            b_start = len(doc[:c_idx].encode("utf-8"))
            b_end = b_start + len(tok.encode("utf-8"))
            got = check_text_boundary_oracle(doc, b_start, b_end, tok)
            self.assertEqual(got, case["valid"], case["name"])

    def test_domains_are_disjoint_and_pool_builds_under_jaccard_gate(self) -> None:
        self.assertEqual(len(TRAIN_DOMAINS), 20)
        self.assertEqual(len(CAL_DOMAINS), 4)
        self.assertEqual(len(TEST_DOMAINS), 6)
        self.assertTrue(set(TRAIN_DOMAINS).isdisjoint(CAL_DOMAINS))
        self.assertTrue(set(TRAIN_DOMAINS).isdisjoint(TEST_DOMAINS))
        self.assertTrue(set(CAL_DOMAINS).isdisjoint(TEST_DOMAINS))

        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_all(Path(tmp), seed=20260401)
            self.assertLess(manifest["max_cross_split_masked_jaccard"], 0.25)
            self.assertGreaterEqual(manifest["counts"]["sealed_test_extractable"], 320)
            self.assertGreaterEqual(manifest["counts"]["sealed_test_abstain"], 96)
            self.assertNotEqual(manifest["calibration_sha256"], manifest["sealed_test_sha256"])


if __name__ == "__main__":
    unittest.main()
