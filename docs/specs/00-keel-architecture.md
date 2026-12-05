# Keel — Architecture Specification

**Status:** Draft rev 3 (Spec-Reviewed · OSS Incubation)
**License Target:** Apache-2.0 (`Mindpool-Labs/keel`)
**Companion Specs:** `01-keel-sql-warehouse-v1-spec.md` (authoritative Phase 0 wire/policy types & Track S gates), OIPS `v1.0.0-draft`, Bowline `v0.2.0`, Tack `v1.2.0`

---

## 1. Position in the Mindpool Labs Stack

Keel is the **Local System 2 Vertical Specialist** layer that pairs with **Bowline** (Control Plane), **Tack** (System 1), and **OIPS** (Open Standard):

```text
  Enterprise App / BI Tool / Coding Agent
                     │
                     ▼
     Edge Gateway (Envoy ext_proc / LiteLLM)
     - Scrubs prompts/headers/trailers for OIPS
                     │
        ┌────────────┴────────────────────────────┐
        ▼ (content-free metadata only)            ▼ (stays inside VPC content boundary)
  Bowline (Control Plane · OIPS)           Tack (System 1 · <90 ms)
  - Deterministic policy placement         - Advisory signals (`bowline-tack-signals-v1`)
  - Supply tiers: owned → hosted → public  - Fail-closed `uncertain` abstention
        │                                         │
        └───────── (advisory signals only) ───────┘
                           ▼ (deterministic Bowline placement decision)
         ┌─────────────────┴──────────────────────┐
         ▼ (sensitive / standard vertical work)   ▼ (cleared, high-complexity work)
  Keel (Local Rust Vertical SLM · VPC)      Frontier / Hosted Model
  - Local inference + AST/RBAC validation
  - Zero data egress · zero warehouse exec
  - Packs: SQL Warehouse · Finance · Healthcare
```

Tack signals are strictly advisory inputs via `bowline-tack-signals-v1` and never select Keel or hold dispatch authority.

---

## 2. Hard Trust Boundaries (Non-Negotiable)

1. **Zero Data Egress:** Keel runs 100% locally (Apple Silicon Metal, Linux CUDA, or CPU) inside the caller's trust boundary. Schemas, prompts, and generated queries never leave the host/VPC. `keel daemon` defaults to a permission-restricted Unix domain socket (`0600`, one policy per caller trust domain), `keel mcp` runs over stdio, and both log zero prompt/schema/SQL content by default. Verified in CI under a no-network sandbox.
2. **Zero Production Execution Authority:** Keel **never executes SQL against production warehouses** and never holds warehouse credentials. `keel daemon` and `keel mcp` perform local inference and deterministic validation only. Embedded execution exists solely inside `keel-eval` (`publish = false`, isolated synthetic fixtures), and CI enforces that `cargo tree -p keel` never depends on `keel-eval` or any database driver crate.
3. **Zero Training on Customer Data:** All vertical specialist weights and evaluation pools are trained and qualified strictly on clean-room, execution-verified synthetic datasets. Customer schemas and queries are never retained or trained on.
4. **Deterministic Fail-Closed Validation Before Emission:** Model generation is **never trusted raw** and **never streamed before validation**. Every candidate output passes an exhaustive Rust AST allowlist (struct destructuring without `..`), dialect/RBAC scope resolver (`keel-grammar`), and canonical re-parse round-trip check. Validation always runs before confidence thresholding: any validator failure returns `refuse(<reason_code>)`, and malformed/truncated model output returns `abstain(model_output_malformed)`.
5. **Deployment-Trusted Explicit `(table, column)` Grants:** Caller requests cannot add tables or columns to the deployment grant. `keel daemon`, `keel mcp`, and CLI commands (`--policy`) load a deployment-trusted `KeelPolicyV1` containing explicit `(table, column)` pairs; an absent pair always means deny. Effective access is the intersection of `policy.allowed_columns`, `request.schema`, and `request.rbac_allowlist` (which can only narrow). Both the prompt and `keel-grammar` consume only `effective_schema`.
6. **Calibrated Abstention Over Hallucination:** When a question is ambiguous, references missing columns/metrics, or falls below the calibrated integer `score_bp` threshold in `fit.json`, Keel emits `status: "abstain"` with a fixed `reason_code`. Both `abstain` and `refuse` return HTTP `200` with `x-keel-status` header and are terminal (Bowline policy sets no-fallback so regulated requests never fail over to hosted/public tiers).
7. **Deployment-Pinned Release Provenance & Safe Artifact Loading:** Reuses Tack's fail-closed verification contract (`keel verify --acceptance --fit`, exit `0` on verified, non-zero on failure). Deployment-owned configuration outside the bundle pins the approved per-quantization `acceptance_sha256` trust anchor (transitively authenticating `acceptance.json → fit.json → release.json → model.gguf/pack.json`). Both `keel daemon` and `keel mcp` run `keel verify` against that pinned `acceptance_sha256`, verify running `keel-grammar` and `sqlparser` versions match `release.json`, and refuse to serve on any mismatch. One-way hash DAG: `release.json` pins `weights_sha256`, `pack_sha256`, `keel_grammar_version`, and `sqlparser_version`; per-quant `fit.json` pins `release_sha256`; per-quant `acceptance.json` pins `release_sha256`, `fit_sha256`, `pool_sha256`, and `accepted_dialects`. Loaders reject absolute paths, path traversal, symlinks, and unlisted files, and hash the exact immutable bytes loaded into memory.
8. **Clean Separation from Tack:** Keel never takes dispatch authority from Bowline and does not replace Tack's `<90 ms` System 1 signal engine.

---

## 3. Rust Workspace Layout (`Mindpool-Labs/keel`)

Modeled directly on `Mindpool-Labs/tack` for contributor crossover and shared `candle` GGUF v3 infrastructure:

```text
keel/
├── crates/
│   ├── keel-core/          # Wire & policy types, effective_schema builder, policy intersection, SHA-256 helpers
│   ├── keel-grammar/       # Exhaustive AST allowlist validator, scope resolver, canonical round-tripper
│   │   ├── sql.rs          # sqlparser-rs allowlist walker (exact version pin), read-only guard, positive RBAC
│   │   └── dialect.rs      # Per-dialect identifier folding & closed built-in function allowlists
│   ├── keel-runtime/       # Candle GGUF v3 inference (Metal / CUDA / CPU), public-prefix KV cache, generate()
│   ├── keel-eval/          # `publish = false`; sandboxed DuckDB execution-equivalence & mutation harness
│   └── keel/               # Unified CLI (`keel sql`, `keel validate`, `keel verify`, `keel daemon`, `keel mcp`)
├── packs/
│   └── sql-warehouse-v1/   # Apache-2.0 vertical pack definition + frozen prompt contract + golden vectors
├── schemas/                # Phase 0 JSON Schemas (`KeelSqlRequestV1`, `KeelSqlResponseV1`, `KeelValidateRequestV1`, `KeelPolicyV1`)
├── tools/
│   ├── train_specialist.py # Clean-room LoRA training (MPS / CUDA / Modal A100)
│   ├── build_release.py    # Merge LoRA → GGUF v3 + per-quant release.json
│   └── build_sql_pool.py   # Deterministic domain-disjoint schema & query pool generator
└── docs/
```

---

## 4. Inference & Validation Pipeline

Phase 0 wire and policy types (`KeelSqlRequestV1`, `KeelSqlResponseV1`, `KeelValidateRequestV1`, `KeelPolicyV1`) are defined authoritatively in `01-keel-sql-warehouse-v1-spec.md` and `schemas/`. Release artifact schemas (`release.json`, `fit.json`, `acceptance.json`) are finalized in Phase 2 alongside `keel verify`.

For each stateless request:

1. **Policy & Schema Reduction (`keel-core`):** Enforce wire limits, fold identifiers per dialect, reject post-folding collisions with HTTP `400`, intersect with `KeelPolicyV1.allowed_columns` and `request.rbac_allowlist`, and emit `effective_schema`.
2. **Public-Prefix KV Caching (`keel-runtime`):** In v0.1, `keel daemon` caches **only** the public static system instruction prefix (keyed by `(pack_id, weights_sha256, prefix_sha256)`). Tenant schemas are never cached across requests in v0.1.
3. **Bounded Deterministic Generation (`generate()`):**
   - Greedy decoding (`temperature = 0.0`) with strict `max_tokens` budget.
   - Model emits a single JSON object `{status: "sql" | "abstain", sql, reason_code}`, buffered completely before parsing.
   - Optional token-level grammar masking is deferred to v0.2 (`llguidance` / GBNF) and never replaces the post-parse AST gate.
4. **Deterministic AST, RBAC & Canonical Round-Trip Gate (`keel-grammar`):**
   - Strictly parse the model JSON (malformed/truncated/invalid field combination → `abstain(model_output_malformed)` with `score_bp = 0`).
   - If model emits `sql`, run all 6 deterministic checks (exhaustive AST allowlist, scope-aware RBAC against `effective_schema`, closed built-in function allowlist, canonical `Display` → re-parse → AST-equality round-trip). Any failure returns `refuse(<reason_code>)`.
   - Apply the calibrated integer `score_bp` threshold from `fit.json` (below threshold → `abstain(low_confidence)`).

---

## 5. Integration with Bowline & OIPS

- **Native & OpenAI-Compatible Endpoints (`keel daemon`):**
  - `POST /v1/keel/sql`: Accepts `KeelSqlRequestV1`, returns `KeelSqlResponseV1`.
  - `POST /v1/keel/validate`: Accepts `KeelValidateRequestV1`, runs `keel-grammar` without inference, returns `KeelSqlResponseV1` (`score_bp = 10000`, skips confidence threshold).
  - `POST /v1/chat/completions`: Accepts **only** `{ model, messages, stream?, temperature?, max_tokens? }` (`deny_unknown_fields`), where `messages` contains **exactly one** `user` message whose `content` is a strict `KeelSqlRequestV1` JSON string, and `stream` is omitted or `false` (`temperature` and `max_tokens` are ignored in favor of deterministic pack settings). Any other field, extra message, or `stream: true` returns HTTP `400`. Runs the exact same `generate()` + `keel-grammar` pipeline and returns serialized `KeelSqlResponseV1` as the assistant message content.
- **MCP Tool Server (`keel mcp`, stdio):**
  - Exposes `keel_generate_sql` (input: `KeelSqlRequestV1`) and `keel_validate_sql` (input: `KeelValidateRequestV1`) under the same local `KeelPolicyV1` and pinned `acceptance_sha256` startup verification.
- **Content-Free OIPS Supply Metadata:**
  - `keel daemon` publishes a fixed content-free metadata schema (`tier: "owned"`, `origin`, `license`, `pack_id`, `weights_sha256`, `acceptance_sha256`, `accepted_dialects`). Request/response bodies, SQL text, table/column names (`referenced_tables` / `referenced_columns`), raw parser errors, and tenant labels are strictly excluded from logs, traces, and Bowline/OIPS telemetry.
