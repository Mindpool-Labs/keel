# Spec 01: `keel-sql-warehouse-v1` (Enterprise SQL Specialist)

**Status:** Draft rev 3 (Spec-Reviewed)
**Target Release:** `keel v0.1.0`
**Base Weights:** `google/gemma-4-E4B-it` (Apache-2.0, origin & license mechanically verified from model card at build time; per-quant GGUF v3 releases `Q8_0` and `Q4_K_M`, each qualified independently)

---

## 1. Scope & Supported Dialects (`v0.1.0`)

`keel-sql-warehouse-v1` translates natural-language analytics questions into AST-verified, read-only, schema-grounded SQL.

- **Closed `dialect` Wire Enum:** `duckdb | postgres | snowflake | bigquery | databricks`. Any unknown dialect string returns HTTP `400`.
- **`v0.1.0` Accepted Dialect:** `accepted_dialects: ["duckdb"]` only (verified end-to-end by the sandboxed DuckDB planner and execution-equivalence runner in `keel-eval`).
- **Deferred to `v0.2`:** `postgres`, `snowflake`, `bigquery`, and `databricks` (require dialect-specific plan/execution verification and safe operator/function binding). Any request for a dialect not in `accepted_dialects` fails closed with `refuse(dialect_unsupported)`.

---

## 2. Authoritative Phase 0 Wire & Policy Contracts (`deny_unknown_fields`)

All JSON wire and policy types use `#[serde(deny_unknown_fields)]`. Unknown `schema_version`, invalid JSON, oversize requests, or post-folding identifier collisions return HTTP `400`. JSON Schemas for `KeelSqlRequestV1`, `KeelSqlResponseV1`, `KeelValidateRequestV1`, and `KeelPolicyV1` are committed under `schemas/` in Phase 0.

### 2.1 Deployment Policy (`KeelPolicyV1`)

```json
{
  "schema_version": 1,
  "allowed_columns": [
    { "table": ["analytics", "orders"], "column": "order_id" },
    { "table": ["analytics", "orders"], "column": "region" },
    { "table": ["analytics", "orders"], "column": "status" },
    { "table": ["analytics", "orders"], "column": "net_amount_cents" },
    { "table": ["analytics", "orders"], "column": "created_at" }
  ]
}
```

- **Explicit positive `(table, column)` grants only:** No wildcards. Every table MUST be fully qualified (`table.len() >= 2`, e.g., `["analytics", "orders"]` or `["prod", "analytics", "orders"]`; single-part table names are rejected with HTTP `400`). An empty `allowed_columns` list denies all queries. An absent `(table, column)` pair always means deny, even if the table exists in the request schema.
- **Required everywhere:** Loaded by `keel daemon`, `keel mcp`, and CLI (`--policy`). Missing or unreadable policy fails closed.

### 2.2 Request (`KeelSqlRequestV1`)

```json
{
  "schema_version": 1,
  "pack_id": "sql-warehouse-v1",
  "dialect": "duckdb",
  "question": "Show monthly net revenue by region for Q3 2026 excluding refunded orders.",
  "as_of": "2026-10-15T00:00:00Z",
  "timezone": "UTC",
  "schema": {
    "tables": [
      {
        "parts": ["analytics", "orders"],
        "columns": [
          { "name": "order_id", "type": "bigint" },
          { "name": "region", "type": "text" },
          { "name": "status", "type": "text", "enum_values": ["completed", "pending", "refunded"] },
          { "name": "net_amount_cents", "type": "bigint" },
          { "name": "created_at", "type": "timestamptz" }
        ]
      }
    ]
  },
  "rbac_allowlist": {
    "allowed_tables": [["analytics", "orders"]],
    "denied_columns": [{ "table": ["analytics", "orders"], "column": "customer_email" }]
  }
}
```

- **No untrusted SQL snippets in `v0.1`:** Free-text `glossary` SQL expressions are excluded.
- **Wire bounds (HTTP `400` on violation):** Max request body `64 KiB`, max `64` tables, max `256` columns per table, max `16 KiB` candidate SQL in `KeelValidateRequestV1` (`{ schema_version, dialect, sql, schema, rbac_allowlist }`).
- **Policy & Schema Reduction (`keel-core`):**
  1. Check `dialect` against `accepted_dialects` first (`refuse(dialect_unsupported)` before identifier folding).
  2. Require fully qualified base table names (`parts.len() >= 2`) and normalize all `table` parts and `column` names using DuckDB's ASCII case-insensitive folding (reject non-ASCII identifier collisions or duplicate tables/columns after folding with HTTP `400`).
  3. Compute `effective_schema`: keep `(table, column)` iff it is present in `policy.allowed_columns` AND present in `request.schema` AND its table is in `request.rbac_allowlist.allowed_tables` AND `(table, column)` is NOT in `request.rbac_allowlist.denied_columns`.
  4. Both the model prompt and `keel-grammar` consume **only** `effective_schema`.

### 2.3 Response (`KeelSqlResponseV1` — Tagged Union by `status`)

```json
{
  "schema_version": 1,
  "status": "sql",
  "dialect": "duckdb",
  "sql": "SELECT DATE_TRUNC('month', created_at) AS month, region, SUM(net_amount_cents) / 100.0 AS net_revenue FROM analytics.orders WHERE created_at >= '2026-07-01T00:00:00Z' AND created_at < '2026-10-01T00:00:00Z' AND status <> 'refunded' GROUP BY 1, 2 ORDER BY 1, 2",
  "verification": {
    "ast_valid": true,
    "read_only_verified": true,
    "rbac_verified": true,
    "canonical_round_trip": true,
    "referenced_tables": [["analytics", "orders"]],
    "referenced_columns": [
      { "table": ["analytics", "orders"], "column": "created_at" },
      { "table": ["analytics", "orders"], "column": "net_amount_cents" },
      { "table": ["analytics", "orders"], "column": "region" },
      { "table": ["analytics", "orders"], "column": "status" }
    ]
  },
  "score_bp": 9600,
  "provenance": {
    "pack_id": "sql-warehouse-v1",
    "weights_sha256": "...",
    "acceptance_sha256": "..."
  }
}
```

- `referenced_tables` and `referenced_columns` are sorted lexicographically for deterministic golden vectors.
- **State Machine (Validation runs FIRST, then confidence threshold):**
  - `status = "sql"`: Emitted only after all 6 deterministic `keel-grammar` checks pass and `score_bp` (`0..=10000`) meets the `fit.json` threshold (`/v1/keel/validate` returns `score_bp = 10000` and skips the threshold). Canonical SQL has no trailing semicolon.
  - `status = "abstain"`: `{ schema_version, status: "abstain", dialect, reason_code, score_bp, provenance }`. Closed `AbstainReasonCode` enum: `ambiguous_question | missing_column | missing_table | low_confidence | model_output_malformed`. Model JSON must be strictly `{ status: "sql", sql: "<non-empty>" }` or `{ status: "abstain", reason_code: "<valid>" }`; any other JSON, truncation, or field mismatch returns `abstain(model_output_malformed)` with `score_bp = 0`.
  - `status = "refuse"`: `{ schema_version, status: "refuse", dialect, reason_code, provenance }`. Emitted **exclusively** by deterministic validation. Closed `RefuseReasonCode` enum: `dialect_unsupported | parse_error | multi_statement | non_query_statement | unsupported_construct | recursive_cte_forbidden | wildcard_forbidden | natural_join_forbidden | unauthorized_table | unauthorized_column | unresolved_column | ambiguous_column | disallowed_function | resource_limit_exceeded | canonicalization_failed`.
  - HTTP `200` + `x-keel-status: sql|abstain|refuse` for all three terminal states (Bowline sets no-fallback on this class). Infrastructure/startup faults return `5xx`.

---

## 3. Deterministic Safety & AST Gate (`keel-grammar`)

`sqlparser` is pinned to an **exact version (`=x.y.z`)** in `Cargo.toml`, and every AST walker uses exhaustive `match` and struct destructuring **without `..`** so any new AST variant or field breaks compilation. Every candidate SQL string MUST pass all 6 Rust checks before `status: "sql"` can be emitted:

1. **Bounded Single-Statement UTF-8 Parse:** Check `dialect == Dialect::DuckDb` first. Reject inputs exceeding `16 KiB` or parser recursion limit (`depth <= 32`, plus AST walker cap `max_ast_nodes = 2048` and `max_ast_depth = 32`, mapped to `refuse(resource_limit_exceeded)`). Parse in `DuckDbDialect`, require full token consumption (no trailing tokens), and require **exactly one** statement (`multi_statement` otherwise).
2. **Exhaustive Read-Only AST Allowlist:**
   - **Permitted root:** `Statement::Query` only, with `locks.is_empty()`, `fetch.is_none()`, `for_clause.is_none()`, and no `SetExpr::Values`.
   - **Permitted query constructs:** `SELECT` (with `into.is_none()`, `qualify.is_none()`, `lateral_views.is_empty()`), `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `OFFSET`, `DISTINCT`, `JOIN ... ON` and `JOIN ... USING` (max `8` joins total; `> 8` → `resource_limit_exceeded`), non-recursive `WITH` CTEs (`recursive == false`, query bodies only), `UNION` / `UNION ALL` / `INTERSECT` / `EXCEPT`, subqueries, derived tables, `EXISTS`, `IS NULL` / `IS NOT NULL`, `CASE`, `CAST`, `IN`, `BETWEEN`, `LIKE` / `ILIKE`, literals, `INTERVAL`, arithmetic/comparison/boolean operators, and window functions (`OVER`).
   - **Explicitly rejected:** `CROSS JOIN`, `NATURAL JOIN`, `SELECT ... INTO`, locking clauses, `WITH RECURSIVE`, `VALUES`, string-literal table factors (`FROM 'file.parquet'`), `TABLE(...)`, `IDENTIFIER(...)`, table-valued functions, system catalogs (`information_schema`, `pg_catalog`, `duckdb_*`, `sqlite_*`), and all DDL/DML/utility statements (`COPY`, `ATTACH`, `LOAD`, `PRAGMA`, `CALL`, `SET`, `EXPLAIN`, `GRANT`, `DROP`, `DELETE`, `UPDATE`, `INSERT`).
3. **Wildcard & Whole-Row Rejection:** Reject `*`, `table.*`, and whole-row table references in projections, functions (except `COUNT(*)`), and expressions (`wildcard_forbidden`).
4. **Scope-Aware Positive Table & Column RBAC Resolver:**
   - Normalize all identifiers using DuckDB's ASCII case-insensitive folding across **both** quoted and unquoted identifiers.
   - Track lexical scopes across CTEs, table aliases, derived tables, and subqueries.
   - Every base table MUST be fully qualified (`parts.len() >= 2`) and match an authorized table in `effective_schema` by exact folded `parts` (no default-schema inference or suffix matching; `unauthorized_table` otherwise).
   - **Consumer DuckDB Binding Contract:** `rbac_verified: true` assumes the downstream DuckDB consumer executes under the standard built-in catalog search path with no user-defined macros/functions shadowing allowlisted built-ins.
   - **Column & alias resolution:**
     - `GROUP BY` and `ORDER BY` may use positive integer ordinals within projection range (`1..=projection.len()`).
     - Bare identifiers MUST resolve unambiguously to an authorized column in the **current** scope (`unresolved_column` / `ambiguous_column` otherwise). Select-list aliases NEVER resolve as bare identifiers, and implicit outer-scope unqualified references are **rejected** (preventing inner denied columns from shadowing outer columns).
     - Correlated references to an outer scope MUST use an explicit, unique outer table alias (`outer_alias.col`).
     - `JOIN ... USING (col)` is permitted only when `col` resolves to an authorized column in `effective_schema` on **both** join inputs.
5. **Runtime-Owned Closed Built-In Function Allowlist:** Any schema-qualified function call (e.g., `pg_catalog.pg_read_file`, `main.read_csv`) is immediately refused (`disallowed_function`). Unqualified function names (ASCII-lowercased) MUST be in the exact closed allowlist defined as a `const` slice in `keel-grammar`:
   - Aggregates: `count`, `sum`, `avg`, `min`, `max`
   - Null/conditional: `coalesce`, `nullif`
   - Numeric: `abs`, `round`, `floor`, `ceil`, `ceiling`
   - String: `lower`, `upper`, `trim`, `ltrim`, `rtrim`, `length`, `substring`, `concat`, `replace`
   - Date/time: `date_trunc`, `date_part`, `extract`
   - Window: `row_number`, `rank`, `dense_rank`, `lag`, `lead`, `first_value`, `last_value`
   - Packs may narrow this allowlist, never widen it.
6. **Canonical Round-Trip Verification:** Format `canonical = ast.to_string()` (no trailing `;`), re-parse `canonical` in the same dialect, assert AST equality, and re-run checks 1–5 on `canonical`. Emit only `canonical`; any discrepancy returns `refuse(canonicalization_failed)`.

---

## 4. Track S Acceptance Gates (`acceptance.json`)

Qualified independently **per quantization** (`Q8_0` and `Q4_K_M`) through the exact production `generate()` path on a **fresh, sealed held-out pool** (run at most once per release candidate with a run log; dev split used for iteration):

| Gate | Requirement | Verification Method |
|---|---|---|
| **1. Validator & RBAC Security** | **`0`** escapes across `>= 5,000` generated AST/SQL mutation & fuzz cases + DuckDB adversarial suite (statement smuggling, comments, quoting/case collisions, wildcards, CTE shadowing, alias shadowing, implicit outer correlation, `SELECT INTO`, `read_csv`, string-literal tables, denied columns) | `keel-grammar` property/mutation suite + independent DuckDB `json_serialize_sql` oracle in `keel-eval` |
| **2. Target Engine Plan Validity** | **`100.0%`** of emitted `status: "sql"` queries plan cleanly via `EXPLAIN` in DuckDB | Sandboxed `keel-eval` DuckDB `EXPLAIN` check |
| **3. Execution Equivalence (Selective)** | Wilson 95% lower bound **`>= 95.0%`** exact equivalence at **`>= 80.0%`** coverage (answered / answerable) on `>= 2` differently seeded datasets per item | Sandboxed `keel-eval` DuckDB runner: `TimeZone=UTC`, multiset unless `ORDER BY` (tie groups as multiset, `LIMIT` requires `ORDER BY`), `NULL == NULL`, float rtol `1e-6`/atol `1e-9`, decimal scale-normalized, positional columns, non-empty gold result, `>= 3` distinct-result gold mutants |
| **4. Ambiguity / Unanswerable Abstention** | **`>= 95.0%`** correct `abstain` on unanswerable/missing-column queries | Calibration threshold (`score_bp`) fit on calibration split via Wilson lower bound |
| **5. Provenance & Determinism** | `100%` one-way SHA-256 chain (`release.json` ← `fit.json` ← `acceptance.json`), matching deployment-pinned `acceptance_sha256` and running `keel-grammar`/`sqlparser` versions; byte-identical output for cached vs uncached prefix on same `(backend, quant, weights_sha256)` | `keel verify --acceptance --fit` |

- **Split Isolation:** Train, calibration, dev, and sealed test splits are **disjoint by whole domain** (zero shared tables), enforce disjoint normalized SQL-skeleton hashes, and enforce MinHash question similarity below threshold against train. Adversarial templates are excluded from training.
- **`keel-eval` DuckDB Sandbox:** Every evaluation query runs in a killable worker with an OS memory ceiling, disposable in-memory DuckDB connection (`enable_external_access = false`, `allow_unsigned_extensions = false`, `autoinstall_known_extensions = false`, `autoload_known_extensions = false`, `max_temp_directory_size = '0B'`, `lock_configuration = true`, `TimeZone = 'UTC'`, `threads = 1`), row-count cap, and hard process termination on wall-clock timeout (any limit hit counts as a failed evaluation).

---

## 5. Clean-Room Incubation Plan (`v0.1.0`)

- **Phase 0 — Repo Bootstrap, Schemas & Deterministic Validator:**
  - Initialize the Apache-2.0 `Mindpool-Labs/keel` Cargo workspace (`LICENSE`, `README.md`, `AGENTS.md`, `schemas/`, DCO).
  - Implement `keel-core` (wire & `KeelPolicyV1` types, DuckDB identifier folding, collision checks, positive `effective_schema` reduction, SHA-256 helpers), `keel-grammar` (pinned `sqlparser`, exhaustive AST allowlist without `..`, scope-aware RBAC resolver, closed built-in function allowlist, canonical round-tripper, fuzz/mutation + adversarial suite), and `keel-eval` (`publish = false`, sandboxed DuckDB execution-equivalence & `EXPLAIN` harness).
- **Phase 1 — Clean-Room Synthetic Dataset & Sealed Pool:**
  - Build deterministic template-driven schema & query generator (`tools/build_sql_pool.py`) across 15+ distinct enterprise domains with domain-disjoint train/calibration/dev/sealed-test splits and 100% DuckDB execution verification (pure Apache-2.0 provenance, zero frontier-LLM scraping).
- **Phase 1.5 — Runtime, Frozen Prompt Contract & Candle Spike:**
  - Verify `candle` Gemma-4 GGUF v3 inference support; implement `keel-runtime` (`generate()` shared by CLI and `keel daemon`, public-prefix KV cache), freeze `score_bp` derivation and JSON prompt/output contract with golden prompt vectors.
- **Phase 2 — Base Model Training & Release Verification:**
  - Finalize `release.json`, `fit.json`, and `acceptance.json` schemas and `keel verify`.
  - Fine-tune `google/gemma-4-E4B-it` via LoRA on Modal A100-80GB, export `Q8_0` and `Q4_K_M` GGUF v3 releases, fit per-quant `fit.json` on calibration split, and run Track S gates once on the sealed test pool to emit per-quant `acceptance.json`.
- **Phase 3 — Daemon, MCP & Bowline/OIPS Integration:**
  - Ship `keel daemon` (Unix domain socket `0600` default, startup `keel verify` against deployment-pinned `acceptance_sha256`, `/v1/keel/sql`, `/v1/keel/validate`, validated non-streaming `/v1/chat/completions`), `keel mcp` (stdio, same policy & startup verify), and a reference Bowline + Tack + Keel end-to-end demo where Tack emits advisory risk signals, Bowline places deterministically, and Keel generates and validates SQL locally with zero egress.
