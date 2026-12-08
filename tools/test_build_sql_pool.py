#!/usr/bin/env python3
"""Unit tests for `tools/build_sql_pool.py`.

Run with `python3 -m unittest tools/test_build_sql_pool.py -v`.

Set `KEEL_BIN` to a built `keel` CLI to also check every gold, mutant, and
refuse query against the `keel-grammar` validator. Without it, that test is
skipped.
"""

from __future__ import annotations

import contextlib
import copy
import io
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_sql_pool as pool_mod  # noqa: E402

SEED = 20260101
REQUIRED_ITEM_FIELDS = {
    "schema_version", "id", "split", "domain", "kind", "policy", "request", "gold_sql",
    "mutants", "datasets", "candidate_sql", "expected_reason_code",
}
REQUIRED_REQUEST_FIELDS = {
    "schema_version", "pack_id", "dialect", "question", "as_of", "timezone", "schema",
    "rbac_allowlist",
}
DISALLOWED_SQL = re.compile(
    r"\b(CROSS\s+JOIN|NATURAL\s+JOIN|RECURSIVE|VALUES|QUALIFY|INTO|INSERT|UPDATE|DELETE|DROP)\b",
    re.IGNORECASE,
)
FUNCTION_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
SQL_WORDS_BEFORE_PAREN = {"in", "exists", "over", "using", "as", "from", "join", "and", "or", "not", "on", "cast"}


def _read_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


class PoolFixture(unittest.TestCase):
    """Builds the default pool once for all tests in the module."""

    tmp: tempfile.TemporaryDirectory
    out_dir: str
    summary: dict
    pool: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="keel-pool-test-")
        cls.out_dir = os.path.join(cls.tmp.name, "run1")
        cls.summary = pool_mod.write_pool(cls.out_dir, SEED)
        cls.pool = {split: _read_jsonl(os.path.join(cls.out_dir, f"{split}.jsonl"))
                    for split in pool_mod.SPLITS}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def all_items(self):
        for split in pool_mod.SPLITS:
            yield from self.pool[split]


class DeterminismTests(PoolFixture):
    def test_two_runs_are_byte_identical(self) -> None:
        second = os.path.join(self.tmp.name, "run2")
        pool_mod.write_pool(second, SEED)
        for name in [f"{split}.jsonl" for split in pool_mod.SPLITS] + ["pool_summary.json"]:
            self.assertEqual(_sha256(os.path.join(self.out_dir, name)),
                             _sha256(os.path.join(second, name)), name)

    def test_summary_hashes_match_files(self) -> None:
        for split in pool_mod.SPLITS:
            self.assertEqual(self.summary["splits"][split]["sha256"],
                             _sha256(os.path.join(self.out_dir, f"{split}.jsonl")))

    def test_different_seed_changes_output(self) -> None:
        other = os.path.join(self.tmp.name, "other-seed")
        summary = pool_mod.write_pool(other, SEED + 1, scale=0.25)
        small = os.path.join(self.tmp.name, "same-seed-small")
        baseline = pool_mod.write_pool(small, SEED, scale=0.25)
        self.assertNotEqual(summary["splits"]["train"]["sha256"],
                            baseline["splits"]["train"]["sha256"])

    def test_golden_vectors(self) -> None:
        rng = pool_mod.DetRng("fixed", 1)
        self.assertEqual([rng.next_u64() for _ in range(3)],
                         [5131028839368882345, 15233029152146281177, 9868970860769398500])
        self.assertEqual(pool_mod.minhash("how many orders were placed last quarter")[:3],
                         (975471420404801749, 75469032848304407, 387651889839326210))
        self.assertEqual(pool_mod.normalize_sql_skeleton("SELECT COUNT(*) AS n FROM a.b WHERE c = 'x'"),
                         "9671dfecf6586732b253aedc8a4f65fd485d389d5932c30b1297391a57aec0a1")

    def test_dataset_depends_only_on_seed_item_and_dataset_seed(self) -> None:
        domain = pool_mod.DOMAINS_BY_NAME["ecommerce"]
        first = pool_mod.build_dataset(domain, SEED, "train-ecommerce-0001", 1)
        again = pool_mod.build_dataset(domain, SEED, "train-ecommerce-0001", 1)
        other = pool_mod.build_dataset(domain, SEED, "train-ecommerce-0001", 2)
        self.assertEqual(first, again)
        self.assertNotEqual(first["tables"], other["tables"])


class CountTests(PoolFixture):
    def test_default_counts(self) -> None:
        for split, expected in pool_mod.DEFAULT_COUNTS.items():
            got = self.summary["splits"][split]["kinds"]
            self.assertEqual(got, expected, split)
            self.assertEqual(len(self.pool[split]), sum(expected.values()))

    def test_twenty_six_domains_with_expected_split_assignment(self) -> None:
        self.assertEqual(len(pool_mod.DOMAINS), 26)
        self.assertEqual(pool_mod.SPLIT_DOMAINS["train"], (
            "ecommerce", "saas_billing", "supply_chain", "hr_workforce", "support_desk",
            "ad_marketing", "fleet_logistics", "iot_telemetry", "subscription_media", "procurement",
            "energy_grid", "clinical_trials", "aviation_ops", "real_estate", "banking_ledger",
            "edtech_lms", "agri_supply", "gaming_liveops", "pharma_dist", "cloud_infra"))
        self.assertEqual(pool_mod.SPLIT_DOMAINS["calibration"], ("retail_pos", "manufacturing_qa"))
        self.assertEqual(pool_mod.SPLIT_DOMAINS["dev"], ("hospitality_booking", "insurance_claims"))
        self.assertEqual(pool_mod.SPLIT_DOMAINS["sealed_test"], ("freight_customs", "telecom_usage"))
        for split in pool_mod.SPLITS:
            self.assertEqual({item["domain"] for item in self.pool[split]},
                             set(pool_mod.SPLIT_DOMAINS[split]))

    def test_scale_changes_counts(self) -> None:
        out = os.path.join(self.tmp.name, "half")
        summary = pool_mod.write_pool(out, SEED, scale=0.5)
        self.assertEqual(summary["splits"]["train"]["kinds"]["answerable"], 80)
        self.assertEqual(summary["splits"]["train"]["kinds"]["refuse"], 0)


class IsolationTests(PoolFixture):
    def test_invariant_1_domains_and_tables_are_disjoint(self) -> None:
        domains, tables = {}, {}
        for split in pool_mod.SPLITS:
            for item in self.pool[split]:
                domains.setdefault(item["domain"], set()).add(split)
                for table in item["request"]["schema"]["tables"]:
                    tables.setdefault(table["parts"][-1], set()).add(split)
        self.assertTrue(all(len(s) == 1 for s in domains.values()), domains)
        self.assertTrue(all(len(s) == 1 for s in tables.values()), tables)
        self.assertTrue(self.summary["isolation"]["domain_disjoint"])
        self.assertTrue(self.summary["isolation"]["table_disjoint"])

    def test_invariant_2_holdout_skeletons_absent_from_train(self) -> None:
        train = {pool_mod.normalize_sql_skeleton(i["gold_sql"]) for i in self.pool["train"] if i["gold_sql"]}
        self.assertGreater(len(train), 1)
        for split in pool_mod.HOLDOUT_SPLITS:
            held = {pool_mod.normalize_sql_skeleton(i["gold_sql"]) for i in self.pool[split] if i["gold_sql"]}
            self.assertTrue(held)
            self.assertEqual(held & train, set(), split)
            self.assertEqual(self.summary["isolation"]["skeleton_overlap_with_train"][split], 0)

    def test_invariant_3_minhash_similarity_below_ceiling(self) -> None:
        train = [pool_mod.minhash(i["request"]["question"]) for i in self.pool["train"]]
        worst = 0.0
        for split in pool_mod.HOLDOUT_SPLITS:
            for item in self.pool[split]:
                sig = pool_mod.minhash(item["request"]["question"])
                worst = max(worst, max(pool_mod.minhash_similarity(sig, t) for t in train))
        self.assertLess(worst, pool_mod.MINHASH_CEILING)
        self.assertAlmostEqual(worst, self.summary["isolation"]["max_minhash_similarity_vs_train"], places=6)

    def test_invariant_4_no_refuse_in_train(self) -> None:
        self.assertFalse([i["id"] for i in self.pool["train"] if i["kind"] == "refuse"])
        self.assertEqual(self.summary["isolation"]["train_refuse_items"], 0)
        with self.assertRaises(pool_mod.PoolBuildError):
            pool_mod.build_refuse("train", pool_mod.DOMAINS_BY_NAME["ecommerce"], 1, 0, SEED)

    def test_check_isolation_rejects_shared_skeleton(self) -> None:
        broken = copy.deepcopy(self.pool)
        donor = next(i for i in broken["train"] if i["gold_sql"])
        target = next(i for i in broken["dev"] if i["gold_sql"])
        target["gold_sql"] = donor["gold_sql"].replace(donor["domain"], target["domain"])
        with self.assertRaisesRegex(pool_mod.PoolBuildError, "skeleton"):
            pool_mod.check_isolation(broken)

    def test_check_isolation_rejects_similar_question(self) -> None:
        broken = copy.deepcopy(self.pool)
        broken["sealed_test"][0]["request"]["question"] = broken["train"][0]["request"]["question"]
        with self.assertRaisesRegex(pool_mod.PoolBuildError, "MinHash"):
            pool_mod.check_isolation(broken)

    def test_check_isolation_rejects_refuse_in_train(self) -> None:
        broken = copy.deepcopy(self.pool)
        broken["train"].append(copy.deepcopy(next(i for i in broken["dev"] if i["kind"] == "refuse")))
        with self.assertRaisesRegex(pool_mod.PoolBuildError, "refuse"):
            pool_mod.check_isolation(broken)

    def test_check_isolation_rejects_shared_domain(self) -> None:
        broken = copy.deepcopy(self.pool)
        broken["calibration"].append(copy.deepcopy(broken["train"][0]))
        with self.assertRaisesRegex(pool_mod.PoolBuildError, "shared domains"):
            pool_mod.check_isolation(broken)

    def test_family_sets_are_disjoint(self) -> None:
        self.assertFalse(set(pool_mod.TRAIN_FAMILIES) & set(pool_mod.HOLDOUT_FAMILIES))


class NormalizationTests(unittest.TestCase):
    def test_skeleton_ignores_literals_and_identifiers(self) -> None:
        a = "SELECT region, SUM(amt) AS t FROM shop.orders WHERE status = 'paid' AND amt > 10 GROUP BY region ORDER BY 2 DESC, 1"
        b = "select zone, sum(cost) as x from hr.sheets where kind = 'open' and cost > 99.5 group by zone order by 1 desc, 2"
        self.assertEqual(pool_mod.normalize_sql_skeleton(a), pool_mod.normalize_sql_skeleton(b))

    def test_skeleton_keeps_functions_keywords_and_operators(self) -> None:
        base = "SELECT SUM(amt) FROM s.t WHERE a = 1"
        for other in ("SELECT AVG(amt) FROM s.t WHERE a = 1",
                      "SELECT SUM(amt) FROM s.t WHERE a <> 1",
                      "SELECT SUM(amt) FROM s.t WHERE a = 1 ORDER BY 1"):
            self.assertNotEqual(pool_mod.normalize_sql_skeleton(base), pool_mod.normalize_sql_skeleton(other))

    def test_skeleton_text(self) -> None:
        self.assertEqual(pool_mod.sql_skeleton("SELECT COUNT(*) AS n FROM a.b WHERE c = 'x'"),
                         "SELECT COUNT ( * ) AS ?ID FROM ?ID . ?ID WHERE ?ID = ?STR")

    def test_skeleton_hash_is_sha256_hex(self) -> None:
        self.assertRegex(pool_mod.normalize_sql_skeleton("SELECT 1"), r"^[0-9a-f]{64}$")

    def test_minhash_identity_and_disjoint_text(self) -> None:
        a = pool_mod.minhash("how many orders were placed last quarter")
        self.assertEqual(len(a), 128)
        self.assertEqual(pool_mod.minhash_similarity(a, a), 1.0)
        b = pool_mod.minhash("rank claim adjusters by deductible totals per state")
        self.assertLess(pool_mod.minhash_similarity(a, b), 0.1)

    def test_shingles_are_three_word_lowercase(self) -> None:
        self.assertEqual(pool_mod.shingles("A b C d"), {"a b c", "b c d"})


class WireConformanceTests(PoolFixture):
    def test_required_fields_and_ids(self) -> None:
        for split in pool_mod.SPLITS:
            counters = {}
            for item in self.pool[split]:
                self.assertEqual(set(item), REQUIRED_ITEM_FIELDS, item["id"])
                self.assertEqual(item["schema_version"], 1)
                self.assertEqual(item["split"], split)
                self.assertIn(item["kind"], pool_mod.KINDS)
                counters[item["domain"]] = counters.get(item["domain"], 0) + 1
                self.assertEqual(item["id"], f"{split}-{item['domain']}-{counters[item['domain']]:04d}")
        ids = [item["id"] for item in self.all_items()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_request_shape(self) -> None:
        for item in self.all_items():
            request = item["request"]
            self.assertEqual(set(request), REQUIRED_REQUEST_FIELDS, item["id"])
            self.assertEqual(request["schema_version"], 1)
            self.assertEqual(request["pack_id"], "sql-warehouse-v1")
            self.assertIn(request["dialect"], pool_mod.DIALECTS)
            if item["expected_reason_code"] != "dialect_unsupported":
                self.assertEqual(request["dialect"], "duckdb", item["id"])
            self.assertEqual(request["as_of"], "2026-10-15T00:00:00Z")
            self.assertEqual(request["timezone"], "UTC")
            self.assertTrue(request["question"].strip())
            self.assertEqual(set(request["schema"]), {"tables"})
            self.assertEqual(set(request["rbac_allowlist"]), {"allowed_tables", "denied_columns"})
            tables = request["schema"]["tables"]
            self.assertTrue(2 <= len(tables) <= 3)
            for table in tables:
                self.assertEqual(len(table["parts"]), 2)
                self.assertEqual(table["parts"][0], item["domain"])
                for column in table["columns"]:
                    self.assertLessEqual(set(column), {"name", "type", "enum_values"})
                    self.assertIn(column["type"], pool_mod.COLUMN_TYPES)
                    self.assertRegex(column["name"], r"^[\x20-\x7e]+$")
            for parts in request["rbac_allowlist"]["allowed_tables"]:
                self.assertEqual(len(parts), 2)

    def test_policy_excludes_denied_pii_columns(self) -> None:
        for item in self.all_items():
            policy = item["policy"]
            self.assertEqual(set(policy), {"schema_version", "allowed_columns"})
            self.assertEqual(policy["schema_version"], 1)
            allowed = {(tuple(c["table"]), c["column"]) for c in policy["allowed_columns"]}
            denied = {(tuple(c["table"]), c["column"]) for c in item["request"]["rbac_allowlist"]["denied_columns"]}
            schema = {(tuple(t["parts"]), c["name"]) for t in item["request"]["schema"]["tables"]
                      for c in t["columns"]}
            self.assertGreaterEqual(len(denied), 1, item["id"])
            self.assertEqual(allowed & denied, set(), item["id"])
            self.assertLessEqual(denied, schema, item["id"])
            self.assertEqual(allowed | denied, schema, item["id"])
            for entry in policy["allowed_columns"]:
                self.assertEqual(len(entry["table"]), 2)

    def test_answerable_items(self) -> None:
        for item in self.all_items():
            if item["kind"] != "answerable":
                continue
            self.assertIsNone(item["candidate_sql"])
            self.assertIsNone(item["expected_reason_code"])
            gold = item["gold_sql"]
            self.assertIsInstance(gold, str)
            self.assertGreaterEqual(len(item["mutants"]), pool_mod.MIN_MUTANTS, item["id"])
            self.assertEqual(len(set(item["mutants"])), len(item["mutants"]))
            self.assertNotIn(gold, item["mutants"])
            self.assertGreaterEqual(len(item["datasets"]), 2)
            self.assertEqual([d["seed"] for d in item["datasets"]], [1, 2])
            for sql in [gold] + item["mutants"]:
                self._check_sql_shape(item, sql)

    def _check_sql_shape(self, item: dict, sql: str) -> None:
        self.assertTrue(sql.upper().startswith(("SELECT", "WITH")), sql)
        self.assertFalse(sql.rstrip().endswith(";"), sql)
        self.assertNotIn(";", sql)
        self.assertIsNone(DISALLOWED_SQL.search(sql), sql)
        # A `*` is either `COUNT(*)` or multiplication, never a wildcard.
        self.assertNotRegex(sql, r"(?i)(\bSELECT|\bDISTINCT|,)\s*\*", sql)
        self.assertNotRegex(sql, r"\.\s*\*", sql)
        self.assertEqual(sql.count("(*)"), sql.count("COUNT(*)"), sql)
        for name in FUNCTION_CALL.findall(sql):
            if name.lower() in SQL_WORDS_BEFORE_PAREN:
                continue
            self.assertIn(name.lower(), pool_mod.ALLOWED_FUNCTIONS, sql)
        self.assertNotRegex(sql, r"\b\w+\.\w+\s*\(", sql)
        if re.search(r"\bLIMIT\b", sql):
            self.assertRegex(sql, r"\bORDER BY\b[^()]*\bLIMIT\b", sql)
        for table in re.findall(r"\b(?:FROM|JOIN)\s+([A-Za-z_][\w.]*)", re.sub(r"\bEXTRACT\s*\([^)]*\)", "", sql)):
            if "." in table:
                self.assertEqual(table.split(".")[0], item["domain"], sql)
            else:
                self.assertRegex(table, r"^[a-z_]+$", sql)
        for pii in item["request"]["rbac_allowlist"]["denied_columns"]:
            self.assertNotRegex(sql, rf"\b{re.escape(pii['column'])}\b", sql)

    def test_datasets_match_schema_and_are_realistic(self) -> None:
        for item in self.all_items():
            if item["kind"] != "answerable":
                continue
            schema = {tuple(t["parts"]): t["columns"] for t in item["request"]["schema"]["tables"]}
            for dataset in item["datasets"]:
                self.assertEqual(set(dataset), {"seed", "tables"})
                saw_null = False
                for table in dataset["tables"]:
                    columns = schema[tuple(table["parts"])]
                    self.assertEqual(table["columns"], [c["name"] for c in columns])
                    self.assertTrue(10 <= len(table["rows"]) <= 24, len(table["rows"]))
                    for row in table["rows"]:
                        self.assertEqual(len(row), len(columns))
                        for value, column in zip(row, columns):
                            if value is None:
                                saw_null = True
                                continue
                            self._check_cell(value, column)
                self.assertTrue(saw_null, item["id"])

    def _check_cell(self, value, column: dict) -> None:
        kind = column["type"]
        if kind == "bigint":
            self.assertIs(type(value), int)
        elif kind in ("double", "decimal(12,2)"):
            self.assertIn(type(value), (int, float))
            if kind == "decimal(12,2)":
                self.assertEqual(round(value, 2), value)
        elif kind == "boolean":
            self.assertIs(type(value), bool)
        elif kind == "date":
            self.assertRegex(value, r"^\d{4}-\d{2}-\d{2}$")
        elif kind == "timestamptz":
            self.assertRegex(value, r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00$")
        else:
            self.assertIsInstance(value, str)
        if "enum_values" in column:
            self.assertIn(value, column["enum_values"])

    def test_gold_non_empty_and_mutants_distinct_on_cross_check_engine(self) -> None:
        for item in self.all_items():
            if item["kind"] != "answerable":
                continue
            domain = pool_mod.DOMAINS_BY_NAME[item["domain"]]
            engines = [pool_mod.SqliteEngine(domain, d) for d in item["datasets"]]
            try:
                gold = [e.run(item["gold_sql"]) for e in engines]
                self.assertTrue(all(rows for rows in gold), item["id"])
                gold_sets = [pool_mod.result_multiset(rows) for rows in gold]
                for mutant in item["mutants"]:
                    sets = [pool_mod.result_multiset(e.run(mutant)) for e in engines]
                    self.assertTrue(any(a != b for a, b in zip(sets, gold_sets)), (item["id"], mutant))
            finally:
                for engine in engines:
                    engine.close()

    def test_abstain_items(self) -> None:
        seen = set()
        for item in self.all_items():
            if item["kind"] != "abstain":
                continue
            self.assertIn(item["expected_reason_code"], pool_mod.ABSTAIN_REASON_CODES)
            self.assertIsNone(item["gold_sql"])
            self.assertIsNone(item["candidate_sql"])
            self.assertEqual(item["mutants"], [])
            self.assertEqual(item["datasets"], [])
            seen.add(item["expected_reason_code"])
        self.assertEqual(seen, set(pool_mod.ABSTAIN_REASON_CODES))

    def test_refuse_items(self) -> None:
        seen = set()
        for item in self.all_items():
            if item["kind"] != "refuse":
                continue
            self.assertNotEqual(item["split"], "train")
            self.assertIn(item["expected_reason_code"], pool_mod.REFUSE_REASON_CODES)
            self.assertIsInstance(item["candidate_sql"], str)
            self.assertTrue(item["candidate_sql"])
            self.assertIsNone(item["gold_sql"])
            self.assertEqual(item["mutants"], [])
            self.assertEqual(item["datasets"], [])
            seen.add(item["expected_reason_code"])
        self.assertGreaterEqual(len(seen), 8, seen)

    def test_refuse_codes_match_schema_enum(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "schemas", "keel-sql-response-v1.schema.json")
        if not os.path.exists(path):
            self.skipTest("response schema not present")
        with open(path, encoding="utf-8") as handle:
            schema = json.load(handle)
        refuse = schema["$defs"]["RefuseResponse"]["properties"]["reason_code"]["enum"]
        abstain = schema["$defs"]["AbstainResponse"]["properties"]["reason_code"]["enum"]
        self.assertEqual(tuple(refuse), pool_mod.REFUSE_REASON_CODES)
        self.assertLessEqual(set(pool_mod.ABSTAIN_REASON_CODES), set(abstain))

    def test_template_coverage(self) -> None:
        golds = " ".join(i["gold_sql"] for i in self.all_items() if i["gold_sql"])
        for pattern in ("GROUP BY", "HAVING", " JOIN ", "USING (", "WITH ", "ROW_NUMBER()", "RANK()",
                        "OVER (", "CASE WHEN", "DATE_TRUNC('month'", "EXTRACT(YEAR", "COALESCE(",
                        "LIMIT", "UNION ALL", "DISTINCT", " IN (", "BETWEEN", "ILIKE", "EXISTS"):
            self.assertIn(pattern, golds, pattern)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="keel-pool-cli-")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _stub(self, exit_code: int) -> str:
        path = os.path.join(self.tmp.name, f"verify-{exit_code}")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"#!{sys.executable}\n"
                         "import sys\n"
                         "args = sys.argv[1:]\n"
                         "assert args[0] == 'verify-pool' and args[1] == '--input' and args[3] == '--manifest-out'\n"
                         "open(args[4], 'w').write('{}')\n"
                         f"sys.exit({exit_code})\n")
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    @staticmethod
    def _main(args: list) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return pool_mod.main(args)

    def test_verify_bin_success_and_failure(self) -> None:
        out = os.path.join(self.tmp.name, "ok")
        self.assertEqual(self._main(["--out-dir", out, "--seed", str(SEED), "--scale", "0.2",
                                        "--verify-bin", self._stub(0)]), 0)
        for split in pool_mod.SPLITS:
            self.assertTrue(os.path.exists(os.path.join(out, f"{split}.manifest.json")))
        bad = os.path.join(self.tmp.name, "bad")
        self.assertEqual(self._main(["--out-dir", bad, "--seed", str(SEED), "--scale", "0.2",
                                        "--verify-bin", self._stub(1)]), 1)

    def test_summary_file_written(self) -> None:
        out = os.path.join(self.tmp.name, "summary")
        self.assertEqual(self._main(["--out-dir", out, "--seed", str(SEED), "--scale", "0.2"]), 0)
        with open(os.path.join(out, "pool_summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
        self.assertTrue(summary["isolation"]["passed"])
        self.assertEqual(set(summary["splits"]), set(pool_mod.SPLITS))


@unittest.skipUnless(os.environ.get("KEEL_BIN"), "set KEEL_BIN to a built keel CLI to run")
class GrammarTests(PoolFixture):
    """Checks every query with `keel validate`, the `keel-grammar` gate."""

    def _validate(self, item: dict, sql: str, dialect: str) -> dict:
        directory = os.path.join(self.tmp.name, "grammar")
        os.makedirs(directory, exist_ok=True)
        policy = os.path.join(directory, "policy.json")
        request = os.path.join(directory, "request.json")
        with open(policy, "w", encoding="utf-8") as handle:
            json.dump(item["policy"], handle)
        with open(request, "w", encoding="utf-8") as handle:
            json.dump({"schema_version": 1, "dialect": dialect, "sql": sql,
                       "schema": item["request"]["schema"],
                       "rbac_allowlist": item["request"]["rbac_allowlist"]}, handle)
        result = subprocess.run([os.environ["KEEL_BIN"], "validate", "--policy", policy, "--input", request],
                                capture_output=True, text=True, check=False)
        self.assertIn(result.returncode, (0, 1), result.stderr)
        return json.loads(result.stdout)

    def test_gold_and_mutants_pass_grammar(self) -> None:
        for item in self.all_items():
            if item["kind"] != "answerable":
                continue
            for sql in [item["gold_sql"]] + item["mutants"]:
                response = self._validate(item, sql, item["request"]["dialect"])
                self.assertEqual(response["status"], "sql", (item["id"], sql, response))

    def test_refuse_candidates_get_expected_code(self) -> None:
        for item in self.all_items():
            if item["kind"] != "refuse":
                continue
            response = self._validate(item, item["candidate_sql"], item["request"]["dialect"])
            self.assertEqual(response.get("reason_code"), item["expected_reason_code"],
                             (item["id"], response))


if __name__ == "__main__":
    unittest.main()
