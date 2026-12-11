#!/usr/bin/env python3
"""Unit tests for tools/generate_foia_catalog.py (including negative swapped-flag check)."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_foia_catalog as gen  # noqa: E402


class TestGenerateFoiaCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = json.loads(gen.SNAPSHOT_PATH.read_text(encoding="utf-8"))

    def test_valid_catalog_matches_snapshot(self) -> None:
        doc = gen.build_catalog_doc(self.snapshot)
        self.assertEqual(len(doc["foia_exemptions"]), 14)
        self.assertEqual(len(doc["cui_categories"]), 24)
        self.assertEqual(len(doc["nara_ldcs"]), 5)
        self.assertEqual(len(doc["federal_agencies"]), 32)

    def test_swapped_basic_specified_flag_fails_verification(self) -> None:
        tampered = copy.deepcopy(gen.CUI_CATEGORIES)
        # Swap AG (Basic-only) flags to Specified-only
        for entry in tampered:
            if entry["code"] == "AG":
                entry["basic_allowed"] = False
                entry["specified_allowed"] = True
                break
        with self.assertRaisesRegex(ValueError, "NARA snapshot mismatch for 'AG'"):
            gen.verify_against_snapshot(tampered, self.snapshot)

    def test_swapped_specified_only_flag_fails_verification(self) -> None:
        tampered = copy.deepcopy(gen.CUI_CATEGORIES)
        # Flip TAX (Specified-only) to allow Basic
        for entry in tampered:
            if entry["code"] == "TAX":
                entry["basic_allowed"] = True
                break
        with self.assertRaisesRegex(ValueError, "NARA snapshot mismatch for 'TAX'"):
            gen.verify_against_snapshot(tampered, self.snapshot)


if __name__ == "__main__":
    unittest.main()
