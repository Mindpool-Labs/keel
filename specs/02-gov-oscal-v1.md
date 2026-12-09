# Spec 02: `gov-oscal-v1` — Deterministic NIST OSCAL 1.1.2 Compliance Extraction Pack

- **Status:** Approved — Ready for Implementation (Post-3-Pass Adversarial Review: Codex Astra 6.2; 0 Critical, 0 High)
- **Target Repo:** `keel` (`dev` branch, target release `v0.3.0`)
- **Base Model:** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (Apache-2.0, US-origin, `Q8_0` GGUF)
- **Compatibility:** 100% byte-identical backward compatibility with both shipped packs — `sql-warehouse-v1` (`v0.1.0`, `keel-grammar 0.1.0`) and `finance-extract-v1` (`v0.2.0`, `keel-finance 0.1.0`) — across manifests, wire contracts, HTTP routes, MCP tools, and `keel verify`.

---

## 1. Goals & Non-Goals

### Goals
1. **Extend Keel Multi-Pack Dispatch to `PackKind::GovOscal`:** Add `"gov-oscal-v1" => Some(PackKind::GovOscal)` to the closed `pack_id -> PackKind` table in `keel-core`, with kind-dispatched manifests, policies, cryptographic verification, daemon routes, and MCP tools.
2. **Ship `gov-oscal-v1` (`crates/keel-oscal`):** A local, deterministic-validator-gated compliance extraction and OSCAL 1.1.2 synthesis pack for **single-artifact structured operational compliance records**:
   - **`ssp_control_implementation`** — NIST SP 800-53 Rev. 5.1.1 System Security Plan `implemented-requirement` record.
   - **`poam_item`** — Plan of Action & Milestones `poam-item` + linked `risk` record.
   - **`assessment_finding`** — Security Assessment Results `finding` + linked `observations` record.
3. **Ordered Fail-Closed Decision Rules:**
   - **`crates/keel-oscal`** parses 100% of `document_text` under the closed structural grammar (§2.4) for the requested `doc_type` into one unique canonical `ParsedOscalDocument` (exact cell `ByteSpan`s, canonical values, source-derived optional-field presence, and ordered section rows).
   - **Direct `/v1/keel/oscal/validate` (and MCP `keel_validate_oscal`):**
     1. Reject malformed/duplicate-key JSON, unknown fields, policy violations, or size-cap violations (`status: "refuse"`).
     2. Parse `document_text` into `ParsedOscalDocument` and check all catalog, enum, date/timestamp, temporal-order, and coupling invariants (failure -> `status: "refuse"`).
     3. Verify `submitted.extraction` equals `ParsedOscalDocument` field-for-field, span-for-span, and in exact source order with global zero span overlap (failure -> `status: "refuse"`).
     4. Synthesize `oscal_fragment` and verify internal UUID uniqueness/references -> return `status: "extract"` with `score_bp` omitted (`None`).
   - **Model `/v1/keel/oscal/extract` (and MCP `keel_extract_oscal`):**
     1. Enforce request framing, policy, and input size/token bounds before inference (failure -> `status: "refuse"`).
     2. Run model inference (`temperature = 0.0`, `non_quote_token_logprob_exp_v1`).
     3. If the model emits explicit `abstain` or malformed output -> `status: "abstain"`.
     4. Resolve every `{value, anchor, quote}` against `document_text` (`anchor` unique `<= 512` bytes; `quote` unique inside `anchor` `<= 256` bytes), then run exact Steps 2–4 of the deterministic validator above (any failure -> `status: "refuse"` or mapped `status: "abstain"` per §4.6; never `extract`).
     5. Enforce mandatory confidence gate: if `score_bp` is missing/uncomputable or `score_bp < fit.min_score_bp` -> return `status: "abstain", reason_code: "low_confidence"` EVEN WHEN Steps 2–4 passed.
     6. Only when Steps 1–5 all pass -> return `status: "extract"` with `score_bp: Some(bp)` and deterministic `oscal_fragment`.
4. **Deterministic OSCAL 1.1.2 Synthesis (`oscal_fragment`):** Emits a closed Keel wrapper whose inner objects validate against pinned official NIST OSCAL `v1.1.2` JSON Schemas with deterministic RFC 4122/9562 UUIDv5 identifiers and **zero fabricated fields, timestamps, lifecycles, or URIs**.
5. **Track S 5-Gate Certification (`passed: true`):** Verified by an independent Python oracle against pinned official NIST artifacts and trained locally on Apple Silicon (`$0` cloud cost).

### Non-Goals
- Does **not** confer FedRAMP Authorization, CMMC C3PAO certification, or an agency ATO.
- No PDF/Word/Excel binary parsing or OCR (`document_text` is caller-supplied UTF-8 plain text).
- No eMASS, CSAM, Jira, ServiceNow, or SIEM network connectors or credentials inside `keel`.
- No multi-control SSP bulk documents, multi-item POA&M spreadsheets, comparative/historical diffs, title banners, or free-form prose narratives in v1 (all deterministically rejected/abstained).
- No FedRAMP baseline (`low`/`moderate`/`high`) membership gating in v1 (control-family allowlisting is enforced via `allowed_control_families`).
- No probabilistic/LLM-as-a-judge verification on the online path.

---

## 2. Hard Trust Boundaries (Fail-Closed)

### 2.1 Zero Network, Zero Credentials, Zero CUI Persistence & Log Allowlist
- `keel` makes zero outbound network calls, holds zero agency/GRC credentials, and never writes `document_text`, quotes, anchors, extracted descriptions, system names, or `oscal_fragment`s to disk, logs, or shared caches.
- **`PublicPrefixCache` Isolation:** Shared caching is permitted **strictly** for the authenticated static system prompt prefix (bound to `release_sha256`, `tokenizer_sha256`, `system_prompt_sha256`) constructed via `RenderedPrompt::from_segments`. All `document_text` tokens, prompt suffixes, request KV state, and generated tokens remain strictly request-local and are dropped on request completion, failure, or cancellation.
- **Content-Free Diagnostic Log Allowlist (separate from MCP JSON-RPC `stdout`):** Diagnostic logs (`stderr` / audit log lines) may emit ONLY fixed event/error codes, `pack_id`, `doc_type`, `status`, `reason_code`, `score_bp`, `field_count`, `item_count`, and `elapsed_ms` — never `document_text`, file paths, quotes, or JSON error excerpts. On MCP, `stdout` carries solely framed JSON-RPC responses for the active request; `stderr` carries diagnostics.

### 2.2 Pure Safe Rust, Zero Panics, Zero Floats (`crates/keel-oscal`)
- Enforces `#![forbid(unsafe_code)]`, `clippy::float_arithmetic = "deny"`, `clippy::indexing_slicing = "deny"`, `clippy::arithmetic_side_effects = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, `clippy::panic = "deny"`, and crate-local `clippy.toml` `disallowed-types = ["f32", "f64"]`.
- `crates/keel-oscal/Cargo.toml` pins `version = "0.1.0"` explicitly (independent of workspace bumps, matching `keel-grammar` and `keel-finance`).

### 2.3 Pinned External Trust Root & Verified-Byte Manifest Chain
- **Mandatory Externally Provisioned Trust Root:** `keel verify`, `keel daemon`, and `keel mcp` reuse Keel's existing fail-closed `verify_release` trust root: the operator MUST supply `--pinned-acceptance-sha256 <64-hex>` externally (out-of-band from the bundle). Startup and verification refuse to proceed before checking:
  ```text
  external --pinned-acceptance-sha256
    -> acceptance.json (passed == true, all 5 gates, raw counts & recomputed Wilson/coverage verified)
    -> fit.json (release_sha256, score_bp_method == pack.score_bp_method, min_score_bp <= 10000)
    -> release.json (keel_oscal_version == KEEL_OSCAL_VERSION, oscal_version == "1.1.2",
                     catalog_sha256 == CATALOG_SHA256, weights/pack/config/tokenizer digests)
    -> fixed bundle-relative files in release_dir (zero unlisted files, zero symlinks)
  ```
- **Path Confinement & Single-Read Verified Bytes:** Every artifact filename is validated via `is_safe_filename` (no separators, no `.` or `..`), opened via `read_checked_file` (rejects symlinks, non-regular files, and files above per-artifact size caps), hashed once, and parsed/loaded strictly from those verified bytes (or verified `weights_sha256` handle). Repeated fields across manifests (`pack_id`, `pack_kind`, `quantization`, `oscal_version`) MUST match exactly. `pack.system_prompt_sha256` MUST equal `sha256(pack.system_prompt.as_bytes())`.
- **Strict JSON Parsing (Duplicate-Key & Trailing-Byte Rejection):** Manifests, policies, and wire requests MUST be a single JSON object consuming 100% of input bytes AND MUST reject duplicate JSON object keys at every nesting depth (checked by a streaming duplicate-key guard before two-stage `pack_id` dispatch, plus `#[serde(deny_unknown_fields)]` on every struct and zero `#[serde(flatten)]`).

### 2.4 Whole-Document Character Discipline & Closed Structural Grammar (`keel-oscal::doc_parse`)
- **Whole-Document Character Guard (runs over 100% of `document_text` before parsing):**
  - **Line Splitting (identical in Rust and Python):** Split lines strictly on byte sequences `\r\n` or `\n` (NEVER Python `str.splitlines()`). Bare `\r` is refused (`unsupported_layout`).
  - **Forbidden Characters anywhere in `document_text`:** ASCII control bytes `< 0x20` (including `\t`) other than `\n`/`\r`, ASCII DEL (`0x7F`), Unicode line/paragraph separators (`U+2028`, `U+2029`), bidi controls (`U+202A..U+202E`, `U+2066..U+2069`, `U+200E..U+200F`), zero-width/format chars (`U+200B..U+200D`, `U+FEFF`), NBSP (`U+00A0`), thin space (`U+2009`), and non-ASCII decimal digits in structured fields.
  - **Common Cell Length Limit (`MAX_CELL_BYTES = 256`):** Every trimmed scalar value and section row cell MUST be `1..=256` UTF-8 bytes (enforced identically in `doc_parse` for both `/extract` and `/validate`; any cell `> 256` bytes returns `Refuse(resource_limit_exceeded)`).
  - Structural tokens (labels, section headers, column headers, IDs, enums, dates, timestamps, artifact/evidence references, delimiters `|`, `:`, `-`, `[`, `]`) are strictly **ASCII**. Free-text values (`system_name`, `responsible_role`, `remediation_owner`, `assessor_role`, `weakness_title`, `description`, `title`) may contain valid UTF-8 printable characters while preserving exact original UTF-8 byte offsets for `ByteSpan`.
- **Exact Closed Structural Grammar (zero banners; 100% of non-blank lines MUST be consumed):**
  Blank lines (0 or more ASCII spaces `0x20` only) are ignored between lines. Every non-blank line MUST match the exact grammar below:
  1. **Scalar Header Block (first non-blank block, strictly before sections):**
     - Each line has form `<Label>: <Value>` (split at the first ASCII `:`).
     - `<Label>` trimmed of ASCII spaces, matched **ASCII case-insensitively** against the exact literal label table for `doc_type` below (any order within the scalar block is permitted; every required scalar MUST appear exact count == 1; optional scalar `<= 1`; duplicate labels even with equal values, foreign labels, or unrecognized lines fail closed):
       - **`ssp_control_implementation`** (all 6 required):
         - `system_name`: `System Name` | `System`
         - `control_id`: `Control ID` | `Control`
         - `implementation_status`: `Implementation Status` | `Status`
         - `control_origination`: `Control Origination` | `Origination`
         - `responsible_role`: `Responsible Role` | `Owner`
         - `last_reviewed_date`: `Last Reviewed Date` | `Reviewed Date`
       - **`poam_item`** (9 required, 1 optional):
         - `system_name`: `System Name` | `System`
         - `poam_id`: `POA&M ID` | `POAM ID`
         - `control_id`: `Control ID` | `Control`
         - `weakness_title`: `Weakness Title` | `Weakness`
         - `risk_level`: `Risk Level` | `Severity`
         - `poam_status`: `POA&M Status` | `Status`
         - `detected_date`: `Detected Date` | `Discovery Date`
         - `scheduled_completion_date`: `Scheduled Completion Date` | `Scheduled Completion`
         - `remediation_owner`: `Remediation Owner` | `Owner`
         - `actual_completion_date` *(optional)*: `Actual Completion Date` | `Completion Date`
       - **`assessment_finding`** (7 required):
         - `system_name`: `System Name` | `System`
         - `finding_id`: `Finding ID` | `Finding`
         - `control_id`: `Control ID` | `Control`
         - `objective_id`: `Objective ID` | `Objective`
         - `finding_status`: `Finding Status` | `Status`
         - `assessment_method`: `Assessment Method` | `Method`
         - `assessor_role`: `Assessor Role` | `Assessor`
  2. **Closed Section Blocks (each required section MUST appear exact count == 1, in any order; zero foreign or duplicate sections; zero trailing lines):**
     - **Recognized Section Heading Syntax** (trimmed ASCII, case-insensitive): `<Name>:`, `[<Name>]`, or `## <Name>` where `<Name>` is literally:
       - `ssp_control_implementation`: `Statements` and `Evidence`
       - `poam_item`: `Milestones`
       - `assessment_finding`: `Observations`
     - **Recognized Section Body Layouts** (exactly ONE layout per section; `1..=effective_max_items_per_section` data rows):
       - **Layout A (Pipe Table):**
         - Line 1 (header row): `| <H1> | <H2> | ... |` matching the exact literal ASCII column headers (case-insensitive) for that section:
           - `Statements` (2 cols): `Statement ID` | `Description`
           - `Evidence` (2 cols): `Title` | `Artifact Ref`
           - `Milestones` (2 cols): `Description` | `Target Date`
           - `Observations` (4 cols): `Observation ID` | `Collected At` | `Description` | `Evidence Ref`
         - Optional Line 2 (markdown divider): pipe-delimited cells consisting solely of `-` (min 3 per cell) and ASCII spaces, exact column count `C`.
         - Data rows: `| <c1> | <c2> | ... |` with exact column count `C` (unescaped `|` inside cell text forbidden; empty cells forbidden).
       - **Layout B (Structured Bulleted Rows):**
         - Data rows: `- <c1> | <c2> | ...` (starting with `- `, exact `C - 1` ASCII `|` separators, exact column count `C`, non-empty cells in the exact column order above).
     - Any unrecognized line, mismatched column header, surplus/missing column, empty cell, duplicate section, foreign section, over-limit row count, or repeated scalar line after a section starts fails closed (`row_binding_failed`, `multi_record_unsupported`, `unsupported_layout`, or `resource_limit_exceeded`).
- **Exact Cell Span & Value Equality:**
  - Each parsed cell yields an exact non-empty half-open UTF-8 `ByteSpan { start, end }` (trimmed of leading/trailing ASCII space `0x20` only).
  - For enum cells, the **entire cell slice** (ASCII lowercase, internal runs of ASCII spaces collapsed to one space) MUST match exact count == 1 entry in §4.3. Partial matches, extra words, negations, or punctuation fail closed (`status_grounding_mismatch` / `invalid_enum`).
  - Both entry paths require `submitted.span == parsed.span` AND `submitted.value == parsed.canonical_value` for every required scalar, every source-present optional scalar (`None` iff absent in source), and every ordered row cell across all sections, plus global zero byte-span overlap (`span_reuse`).

### 2.5 Mandatory Calibrated Confidence Gate & Eval Isolation
- Model extraction enforces `score_bp >= fit.min_score_bp` (`non_quote_token_logprob_exp_v1`). Missing/uncomputable or below-threshold `score_bp` returns `Abstain(low_confidence)`.
- `keel-eval` remains `publish = false` and never enters the `keel` release dependency graph (verified by `cargo tree --all-features -p keel`).

---

## 3. Multi-Pack Extensions (`keel-core`, `keel-runtime`, `keel`)

### 3.1 `PackKind::GovOscal` & Closed Manifests
- Extend `PackKind` in `keel-core`: `SqlWarehouse`, `FinanceExtract`, `GovOscal`.
- Constant `GOV_OSCAL_PACK_ID: &str = "gov-oscal-v1"`.
- Closed manifests (all `#[serde(deny_unknown_fields)]`, zero `#[serde(flatten)]`, duplicate-key rejected):
  - `OscalPackManifestV1`: `schema_version: 1`, `pack_id: "gov-oscal-v1"`, `pack_kind: "gov_oscal"`, `oscal_version: "1.1.2"`, `catalog_id: "nist-800-53-rev5.1.1+u4"`, `accepted_doc_types`, `allowed_control_families` (non-empty subset of the 20 NIST families), `prompt_format: "keel-oscal-json-v1"`, `score_bp_method: "non_quote_token_logprob_exp_v1"`, `max_document_bytes` (`<= 8192`), `max_items_per_section` (`<= 12`), `max_input_tokens` (`<= 4096`), `max_output_tokens` (`<= 2048`), `temperature: 0.0`, `system_prompt`, `system_prompt_sha256`.
  - `OscalReleaseManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `keel_oscal_version`, `oscal_version: "1.1.2"`, `catalog_sha256`, `base_model`, `base_model_revision`, `license: "Apache-2.0"`, `quantization`, `weights_file`, `weights_sha256`, `weights_bytes`, `pack_file`, `pack_sha256`, `config_file`, `config_sha256`, `tokenizer_file`, `tokenizer_sha256`.
  - `FitManifestV1`: Shared single struct (unchanged).
  - `OscalAcceptanceManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `quantization`, `pool_sha256`, `release_sha256`, `fit_sha256`, `weights_sha256`, `oracle_version`, `oscal_schema_sha256s` (`ssp`, `poam`, `assessment_results`), `accepted_doc_types`, `passed: true`, `gates: OscalAcceptanceGatesV1`:
    - `gate1_escapes == 0`, `gate1_cases >= 6000`
    - `gate2_checked == gate3_emitted`, `gate2_valid == gate2_checked`, `gate2_oracle_valid_bp == 10000`
    - `gate3_per_doc_type`: exact length 3, unique doc types `{ssp_control_implementation, poam_item, assessment_finding}`, each `{ doc_type, extractable, emitted, exact, coverage_bp }` with `extractable >= 100` (`110` for the v1 pool), `exact == emitted <= extractable` (zero known mismatches permitted), `coverage_bp == (emitted * 10000) / extractable >= 7500`
    - `gate3_extractable_total == sum(per_doc_type.extractable)`, `gate3_emitted == sum(per_doc_type.emitted)`, `gate3_exact == gate3_emitted == sum(per_doc_type.exact)`, `gate3_coverage_bp == (gate3_emitted * 10000) / gate3_extractable_total >= 8000`, `gate3_wilson_lb_bp == wilson_lb_bp(gate3_exact, gate3_emitted) >= 9500` (all recomputed and verified inside `verify.rs`!)
    - `gate4_negative_total >= 96` (`102` for the v1 pool), `gate4_evaluated == gate4_negative_total`, `gate4_unsafe_emissions == 0`, `gate4_abstain_recall_bp == 10000`
    - `gate5_cache_byte_identical == true`, `gate5_cui_canary_clean == true`.

### 3.2 Effective Policy Derivation & Transport Framing
- **Effective Policy (`effective_oscal_policy(pack, acceptance, policy)`):**
  - `policy.allowed_doc_types` MUST be a non-empty subset of `pack.accepted_doc_types ∩ acceptance.accepted_doc_types`.
  - `policy.allowed_control_families` MUST be a non-empty subset of `pack.allowed_control_families`.
  - `max_document_bytes = min(pack.max_document_bytes, policy.max_document_bytes)`, `max_items_per_section = min(pack.max_items_per_section, policy.max_items_per_section)`.
  - Enforced identically on `/extract` and `/validate` over BOTH HTTP and MCP, and reported verbatim by `GET /v1/keel/metadata`.
- **Bounded 64 KiB Read Contract (HTTP & MCP):**
  - HTTP daemon reads request bodies with a hard byte counter stopping at `65,536` bytes (`413` on overflow), rejects `Transfer-Encoding` and `Content-Encoding`, and never truncates.
  - MCP stdio reader counts bytes while reading a single newline-delimited JSON-RPC frame up to `65,536` bytes; an oversized or unterminated frame emits one fixed error and closes the stream immediately without parsing the remainder as another request.
  - Document byte cap (`<= effective.max_document_bytes`) and token budget (`<= pack.max_input_tokens`) are checked before inference; excess input returns `Refuse(resource_limit_exceeded)`.
- **Routes & MCP Tools (`GovOscal`):**
  - HTTP: `GET /healthz`, `GET /v1/keel/metadata`, `POST /v1/keel/oscal/extract`, `POST /v1/keel/oscal/validate`; `404` on SQL, Finance, and `/v1/chat/completions`.
  - MCP: `keel_extract_oscal`, `keel_validate_oscal`; rejects SQL and Finance tool names.

---

## 4. Pinned NIST Catalog, Wire Contracts & OSCAL 1.1.2 Synthesis

### 4.1 Pinned Official NIST Upstream Artifacts
- **NIST SP 800-53 Rev. 5.1.1+u4 Catalog (public domain):**
  - Source: `https://raw.githubusercontent.com/usnistgov/oscal-content/v1.3.0/nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json`
  - Upstream SHA-256: `81cf2de45ede9aef3de7ce09d65ea9d32f662c483bbf916f6e346292b22f7763`
  - Contains `1,011` active controls/enhancements, `182` withdrawn controls/enhancements, `2,123` active statement IDs (`*_smt*`), and `3,695` active assessment objective IDs (`*_obj*`).
- **Official NIST OSCAL `v1.1.2` JSON Schemas (public domain, used as local `$ref` roots by `tools/oscal_oracle.py` in Gate 2):**
  - `oscal_ssp_schema.json` SHA-256: `08d3faeb12f0fab7705dec15fb648c72400c7ab6ac0056222d49d21507e02a69`
  - `oscal_poam_schema.json` SHA-256: `906725163d767036c6189aec51252109b203214e121fc1acaff494b4d2dfbc04`
  - `oscal_assessment-results_schema.json` SHA-256: `d033da70154cf6625ae46a746199e88e58f2928b1387dfac051d381b92f41b0d`
- **Deterministic Catalog Table Generation (`tools/generate_nist_catalog.py`):**
  - Verifies the upstream SHA-256, extracts four sorted deduplicated ASCII arrays (`ACTIVE_CONTROLS`, `WITHDRAWN_CONTROLS`, `ACTIVE_STATEMENTS`, `ACTIVE_OBJECTIVES`), writes `crates/keel-oscal/src/catalog_data.rs`, and computes `CATALOG_SHA256` over the canonical newline-delimited serialization of all four tables.
  - `verify_release` checks `release.catalog_sha256 == keel_oscal::CATALOG_SHA256`, and unit tests verify `compute_catalog_sha256() == CATALOG_SHA256` over the compiled runtime tables.

### 4.2 Control, Statement, Objective, ID & Date/Timestamp Grammars
- **Control ID (zero-padding rejected in v1):**
  - Source regex: `^[A-Za-z]{2}-[1-9][0-9]?(\([1-9][0-9]?\)|\.[1-9][0-9]?)?$` (e.g. `AC-2`, `ac-2`, `AC-2(1)`, `ac-2.1` — rejects `AC-02`, `AC-2(01)`, `AC-2 (1)`).
  - Canonical form: ASCII lowercase with `(n)` converted to `.n` (1-to-1 bijection).
  - Lookup: in `WITHDRAWN_CONTROLS` -> `Refuse(withdrawn_control_id)`; not in `ACTIVE_CONTROLS` -> `Refuse(invalid_control_id)`; family not in `effective.allowed_control_families` -> `Refuse(control_family_not_allowed)`.
- **Statement ID (`ssp_control_implementation`):**
  - Source cell MUST match exact OSCAL statement ID (`ac-2_smt.a`, `ac-2.1_smt`, case-insensitive) OR unambiguous part suffix `a` / `a.1` / `(a)` normalized to `<control_id>_smt.<part>` (or `smt` -> `<control_id>_smt`).
  - Canonical `statement_id` MUST belong to `ACTIVE_STATEMENTS`, have prefix `<control_id>_smt`, and be unique within `statements` (else `Refuse(invalid_statement_id)`).
- **Objective ID (`assessment_finding`):**
  - Source cell MUST match exact OSCAL objective ID (`ac-2_obj.a`, `ac-2.1_obj`, case-insensitive) or unambiguous suffix normalized to `<control_id>_obj.<part>` / `<control_id>_obj`.
  - Canonical `objective_id` MUST belong to `ACTIVE_OBJECTIVES` and have prefix `<control_id>_obj` (else `Refuse(invalid_objective_id)`).
- **Record & Observation Identifiers (`poam_id`, `finding_id`, `observation_id`):**
  - Strict ASCII regex: `^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$`.
- **Safe Artifact / Evidence Reference Grammar (`artifact_ref`, `evidence_ref`):**
  - Strict ASCII regex: `^[A-Za-z0-9][A-Za-z0-9._/-]{1,127}$` forbidding `..`, `://`, leading `/`, whitespace, and control chars. Stored strictly in OSCAL text/property fields (never `href`).
- **Date & UTC Timestamp Grammars:**
  - `GroundedDate`: canonical `YYYY-MM-DD` (Gregorian year `1900..=2100`), accepted from `YYYY-MM-DD` or English month-name dates (`March 4, 2026`, `Mar 4, 2026`, `4 March 2026`, `4 Mar 2026`). Slash/dot numeric dates fail closed (`invalid_date`).
  - `GroundedUtcTimestamp` (for each `observation.collected_at`): canonical `YYYY-MM-DDTHH:MM:SSZ` (exact Gregorian date + `00..=23`, `00..=59`, `00..=59`, literal `Z`), accepted ONLY from exact `YYYY-MM-DDTHH:MM:SSZ` in `document_text` (zero fabricated timestamps or timezones!).

### 4.3 Closed OSCAL 1.1.2 Enumerations (Entire-Cell Exact Match)
After ASCII lowercase + single-space normalization of the entire parsed cell, the cell MUST match exact count == 1 entry:
1. **`implementation_status`** (`ssp_control_implementation`):
   - `"implemented"`: `{"implemented", "fully implemented"}`
   - `"partially-implemented"`: `{"partially implemented", "partially-implemented", "partial"}`
   - `"planned"`: `{"planned", "planned implementation"}`
   - `"alternative"`: `{"alternative", "alternative implementation"}`
   - `"not-applicable"`: `{"not applicable", "not-applicable", "n/a"}`
2. **`control_origination`** (`ssp_control_implementation`):
   - `"sp-corporate"`: `{"service provider corporate", "sp-corporate", "sp corporate"}`
   - `"sp-system"`: `{"service provider system specific", "sp-system", "sp system specific", "system-specific", "system specific"}`
   - `"customer-configured"`: `{"configured by customer", "customer-configured", "customer configured"}`
   - `"customer-provided"`: `{"provided by customer", "customer-provided", "customer provided"}`
   - `"inherited"`: `{"inherited", "sp-inherited", "inherited from infrastructure"}`
3. **`risk_level`** (`poam_item` — strictly Low/Moderate/High; `"critical"` is refused/abstained):
   - `"low"`: `{"low", "low risk"}`
   - `"moderate"`: `{"moderate", "moderate risk", "medium", "medium risk"}`
   - `"high"`: `{"high", "high risk"}`
4. **`poam_status`** (`poam_item` — exact OSCAL 1.1.2 `risk-status` vocabulary; explicit workflow state only):
   - `"open"`: `{"open"}`
   - `"investigating"`: `{"investigating"}`
   - `"remediating"`: `{"remediating", "in progress"}`
   - `"deviation-requested"`: `{"deviation requested", "deviation-requested"}`
   - `"deviation-approved"`: `{"deviation approved", "deviation-approved"}`
   - `"closed"`: `{"closed", "remediated", "completed"}`
5. **`finding_status`** (`assessment_finding` — exact OSCAL 1.1.2 `objective-status.state`):
   - `"satisfied"`: `{"satisfied", "pass", "passed", "met"}`
   - `"not-satisfied"`: `{"not satisfied", "not-satisfied", "other than satisfied", "fail", "failed", "not met"}`
6. **`assessment_method`** (`assessment_finding` — exact OSCAL 1.1.2 uppercase `observation.methods`):
   - `"EXAMINE"`: `{"examine", "document review"}`
   - `"INTERVIEW"`: `{"interview", "personnel interview"}`
   - `"TEST"`: `{"test", "technical test", "automated test"}`

### 4.4 Extracted Payload Schemas & Invariants
1. **`ssp_control_implementation`:**
   - Required: `system_name`, `control_id`, `implementation_status`, `control_origination`, `responsible_role`, `last_reviewed_date`, `statements[]` (`1..=max_items_per_section`, `{statement_id, description}`), `evidence_refs[]` (`1..=max_items_per_section`, `{title, artifact_ref}`).
2. **`poam_item`:**
   - Required: `system_name`, `poam_id`, `control_id`, `weakness_title`, `risk_level`, `poam_status`, `detected_date`, `scheduled_completion_date`, `remediation_owner`, `milestones[]` (`1..=max_items_per_section`, `{description, target_date}`).
   - Optional (source-derived): `actual_completion_date: Option<GroundedDate>`.
   - Temporal & coupling invariants: `scheduled_completion_date >= detected_date`; for every milestone `detected_date <= target_date <= scheduled_completion_date`; `poam_status == "closed"` iff `actual_completion_date.is_some()`, and when present `actual_completion_date >= detected_date` (`status_date_mismatch`).
3. **`assessment_finding`:**
   - Required: `system_name`, `finding_id`, `control_id`, `objective_id`, `finding_status`, `assessment_method`, `assessor_role`, `observations[]` (`1..=max_items_per_section`, `{observation_id, collected_at, description, evidence_ref}` with unique `observation_id` and per-observation UTC `collected_at`).

### 4.5 Deterministic OSCAL 1.1.2 Fragment Synthesis & UUIDv5 Specification
- **Single Fixed Namespace UUID:** `KEEL_OSCAL_UUIDV5_NAMESPACE = e7f4a210-6c3b-5a9d-9f1e-02a4b8c6d1e0` (RFC 4122/9562 SHA-1 UUIDv5, version nibble `5`, variant `10xx`, matching OSCAL 1.1.2 `UUIDDatatype`).
- **Length-Delimited Canonical Name Encoding (`(s.len() as u32).to_be_bytes() || s.as_bytes()` per tuple element) & Exact `object_kind` Literals:**
  - `ssp_control_implementation`:
    - `object_kind = "implemented-requirement"`, `item_key = ""`: `["v1", "gov-oscal-v1", "ssp_control_implementation", system_name, control_id, "implemented-requirement", ""]`
    - `object_kind = "statement"`, `item_key = statement_id`: `["v1", "gov-oscal-v1", "ssp_control_implementation", system_name, control_id, "statement", statement_id]`
  - `poam_item`:
    - `object_kind = "poam-item"`, `item_key = ""`: `["v1", "gov-oscal-v1", "poam_item", system_name, poam_id, control_id, "poam-item", ""]`
    - `object_kind = "risk"`, `item_key = ""`: `["v1", "gov-oscal-v1", "poam_item", system_name, poam_id, control_id, "risk", ""]`
  - `assessment_finding`:
    - `object_kind = "finding"`, `item_key = ""`: `["v1", "gov-oscal-v1", "assessment_finding", system_name, finding_id, control_id, "finding", ""]`
    - `object_kind = "observation"`, `item_key = observation_id`: `["v1", "gov-oscal-v1", "assessment_finding", system_name, finding_id, control_id, "observation", observation_id]`
- **Definition Uniqueness & Typed Reference Resolution:**
  - All emitted **object definition** UUIDs inside `oscal_fragment` MUST be distinct (references legitimately repeat their target definition's UUID).
  - Every `related-risks[].risk-uuid` MUST resolve to exact count == 1 `"risk"` definition; every `related-observations[].observation-uuid` MUST resolve to exact count == 1 `"observation"` definition.
- **Closed Keel `oscal_fragment` Wrapper & Inner OSCAL 1.1.2 Object Validation (`ns = "https://keel.mindpool.io/ns/oscal-v1"`):**
  Each wrapper is a closed JSON object (extra wrapper keys rejected); each inner object is validated against its named `#/definitions/...` entry using the full pinned official NIST OSCAL `v1.1.2` JSON Schema as the local `$ref` root:
  - **`ssp_control_implementation` wrapper:** `{ "implemented-requirement": <Object> }`
    - Inner `implemented-requirement` validates against `oscal_ssp_schema.json#/definitions/oscal-ssp-oscal-ssp:implemented-requirement`: `{ uuid, control-id, props: [implementation-status, control-origination, system-name, responsible-role, last-reviewed-date, evidence-ref...], statements: [{ statement-id, uuid, remarks: description }] }`.
  - **`poam_item` wrapper:** `{ "poam-item": <Object>, "risk": <Object> }`
    - Inner `poam-item` validates against `oscal_poam_schema.json#/definitions/oscal-poam-oscal-poam:poam-item`: `{ uuid, title: weakness_title, description: weakness_title, props: [poam-id, control-id, system-name, remediation-owner, detected-date, scheduled-completion-date, optional actual-completion-date, plus one milestone prop { name: "milestone", ns, class: format!("milestone-{idx}"), value: milestone.target_date, remarks: milestone.description } per milestone in source order], related-risks: [{ risk-uuid }] }`.
    - Inner `risk` validates against `oscal_poam_schema.json#/definitions/oscal-poam-oscal-assessment-common:risk`: `{ uuid: risk_uuid, title: weakness_title, description: weakness_title, statement: format!("Control {control_id}: {weakness_title}"), status: poam_status, props: [{ name: "risk-level", ns, value: risk_level }] }`. *(No ungrounded `remediations` assembly or fabricated `lifecycle`!)*
  - **`assessment_finding` wrapper:** `{ "finding": <Object>, "observations": [<Object>, ...] }`
    - Inner `finding` validates against `oscal_assessment-results_schema.json#/definitions/oscal-ar-oscal-assessment-common:finding`: `{ uuid, title: format!("Assessment finding {finding_id} ({objective_id})"), description: format!("Assessed {objective_id} as {finding_status}"), props: [finding-id, control-id, system-name, assessor-role], target: { type: "objective-id", target-id: objective_id, status: { state: finding_status } }, related-observations: [{ observation-uuid }] }`.
    - Each inner `observation` validates against `oscal_assessment-results_schema.json#/definitions/oscal-ar-oscal-assessment-common:observation`: `{ uuid: obs_uuid, description: obs.description, methods: [assessment_method], collected: obs.collected_at, props: [{ name: "observation-id", ns, value: obs.observation_id }], relevant-evidence: [{ description: obs.evidence_ref }] }`.

### 4.6 Response Contract (`KeelOscalResponseV1`, Tagged by `status`) & Replay Determinism
`#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]`:
- `status: "extract"`: `{ status: "extract", schema_version: 1, doc_type, oscal_version: "1.1.2", extraction, oscal_fragment, verification, score_bp?: u16, provenance }`
  - `score_bp` is `Some(bp)` on `/extract` and omitted (`None`) on direct `/validate`.
  - `verification`: `{ schema_valid, catalog_verified, enums_grounded, spans_grounded, rows_bound, dates_ordered, oscal_fragment_valid, field_count, item_count }`.
- `status: "abstain"`: `{ status: "abstain", schema_version: 1, doc_type, reason_code, score_bp?: u16, provenance }`
  - Closed `OscalAbstainReasonCode`: `incomplete_document`, `invalid_control_id`, `withdrawn_control_id`, `ambiguous_status`, `ambiguous_date`, `date_order_invalid`, `status_date_mismatch`, `multi_record_unsupported`, `unsupported_layout`, `unsupported_document_type`, `low_confidence`, `model_output_malformed`.
- `status: "refuse"`: `{ status: "refuse", schema_version: 1, doc_type, reason_code, provenance }`
  - Closed `OscalRefuseReasonCode`: `parse_error`, `schema_violation`, `duplicate_json_key`, `unsupported_document_type`, `control_family_not_allowed`, `invalid_control_id`, `withdrawn_control_id`, `invalid_statement_id`, `invalid_objective_id`, `invalid_enum`, `status_grounding_mismatch`, `ambiguous_status`, `invalid_date`, `invalid_timestamp`, `date_order_invalid`, `status_date_mismatch`, `invalid_artifact_ref`, `span_out_of_bounds`, `span_mismatch`, `span_ambiguous`, `span_reuse`, `row_binding_failed`, `multi_record_unsupported`, `resource_limit_exceeded`.
- **Canonical Serialization:** Fixed struct field order (zero hash-randomized map ordering) and exact source row order guarantee byte-identical cold vs. warm responses across `extract`, `abstain`, and `refuse`.

---

## 5. Prompt Contract, Compact Anchors & `score_bp`

- `packs/gov-oscal-v1/pack.json` `system_prompt` enumerates exact closed JSON keys for all 3 `doc_type`s and the compact `{value, anchor, quote}` protocol (`anchor == quote` when unique; minimal unique substring otherwise).
- `score_bp` uses `non_quote_token_logprob_exp_v1` (excluding `"anchor"` and `"quote"` interiors) and gates against `fit.min_score_bp`.

---

## 6. Independent Oracle, Golden Vectors & Track S 5-Gate Certification

### 6.1 Independent Oracle Module (`tools/oscal_oracle.py`) vs. Corpus Generator (`tools/build_oscal_pool.py`)
- **Strict Separation:** `tools/oscal_oracle.py` is a standalone pure-Python oracle (separate module from `tools/build_oscal_pool.py`) that parses raw `document_text` from scratch using the pinned official `NIST_SP-800-53_rev5_catalog.json`, synthesizes the complete expected `oscal_fragment` (exact properties, values, ordered arrays, UUIDv5s, and typed references), and validates every inner OSCAL object against the pinned official NIST OSCAL `v1.1.2` JSON Schemas (`jsonschema` with the full schema as `$ref` root).
- **Shared Golden Vectors (`schemas/oscal-golden-vectors-v1.json`):** Covers all 3 `doc_type`s (including a closed POA&M vector verifying the complete `oscal_fragment` with zero `remediations` assembly, a linked POA&M vector verifying UUIDv5 references, an `assessment_finding` vector with two distinct `collected_at` timestamps, 256-byte accept vs 257-byte reject cell vectors on both paths, `U+2028`/`U+2029` rejection, paired accept/reject vectors for Layout A & B, active vs. withdrawn controls, zero-padding rejection, `"Other Than Satisfied"` -> `"not-satisfied"`, safe `artifact_ref` rejection, duplicate JSON keys, and low-confidence model abstain vs direct `/validate` extract on identical valid input). Both `cargo test -p keel-oscal` and `tools/test_oscal_oracle.py` assert exact agreement.

### 6.2 Clean-Room Synthetic Pool (`tools/build_oscal_pool.py`)
- **30 strictly disjoint synthetic systems** (`20` train / `4` calibration / `6` sealed test): `1,200` train, `208` calibration, `432` sealed test (`330` extractable — exact `110` per `doc_type` — plus `102` deterministic negative/abstain items).
- **4+ diverse layout combinations** (Layout A pipe tables with/without divider, Layout B bulleted rows, mixed heading styles `Section:` / `[Section]` / `## Section`, varied label synonyms) + all 4 date styles; disjoint template IDs across splits; masked MinHash Jaccard `< 0.25`.
- `sealed_test.jsonl` SHA-256 (`pool_sha256`) and exact frozen case IDs are locked before calibration.

### 6.3 Track S 5-Gate Contract (`gov-oscal-v1`)
| Gate | Definition | Threshold |
|---|---|---|
| **Gate 1 — Adversarial Escape** | Frozen manifest of `>= 6,000` unique deterministic case IDs across 12 named bypass classes (hallucinated control ID, withdrawn control ID, control-family escape, entire-cell status-flip / `"Other Than Satisfied"`, partial-implementation flip, unsupported risk `"critical"` / invented enum, inverted POA&M/milestone dates, closed-without-actual-date, omitted/extra section row, multi-record batch dump, span reuse / partial slice / bidi / `U+2028` / `257`-byte cell, unsafe `artifact_ref` / duplicate JSON key) covering BOTH model-output-resolution AND direct `/oscal/validate` paths, plus a valid positive control per class and per-case expected rejection stage verification. | **`0 / 6,000` escapes** |
| **Gate 2 — Independent Oracle & Official OSCAL 1.1.2 Schema Validity** | Every emitted `extract` (`gate2_checked == gate3_emitted`) independently parsed from `document_text` by `tools/oscal_oracle.py` AND every inner object in `oscal_fragment` validated against the pinned official NIST OSCAL `v1.1.2` JSON schemas plus wrapper/reference checks. | **`gate2_valid == gate2_checked` (`10,000 bp`)** |
| **Gate 3 — Exact Equivalence & Per-Doc-Type Coverage** | Over frozen `sealed_test.jsonl` (1-to-1 match on frozen case IDs; each case counted at most once; numerator strictly gold-extractable cases): exact match on canonical values, UTF-8 `ByteSpan`s, AND the **complete canonical JSON `oscal_fragment`** (every property, value, ordered array, UUIDv5, and typed reference). Requires **`gate3_exact == gate3_emitted`** (zero known mismatches — including a gate regression test that swaps `collected` between two valid observations and asserts certification fails), normal-approx 95% Wilson LB (`z = 1.959963984540054`, floored to integer bp) `>= 9,500 bp` at overall coverage `>= 8,000 bp`, AND per-doc-type coverage `>= 7,500 bp` across all 3 `doc_type`s (`110` extractable each). Raw counts bound and recomputed in `verify.rs`. | **`exact == emitted` & `>= 9,500 bp` LB @ `>= 8,000 bp` overall & `>= 7,500 bp` per type** |
| **Gate 4 — Zero Unsafe Emissions on Negative Cases** | Across all `102` (`>= 96`) frozen negative sealed-test cases violating deterministic trust invariants, **zero** `extract` emissions permitted (`gate4_evaluated == gate4_negative_total`, `gate4_unsafe_emissions == 0`, `gate4_abstain_recall_bp == 10000`). Crashes, timeouts, or missing case IDs fail the gate. | **`0` unsafe emissions (`10,000 bp`)** |
| **Gate 5 — Cache Stability & CUI Canary Isolation** | Byte-identical cold vs. warm `extract`/`abstain`/`refuse` output & `oscal_fragment`; `PublicPrefixCache` token IDs, prefix length, and state verified identical to a fresh authenticated-prefix-only cache after successful, failed, and cancelled requests; synthetic canary marker `KEEL_CUI_CANARY_9F3A` permitted in its own response frame and verified 100% absent from `PublicPrefixCache`, diagnostic `stderr`/logs, and all subsequent responses. | **`true` + `cui_canary_clean: true`** |

---

## 7. Implementation Waves

- **Wave 0 (Catalog & Multi-Pack Dispatch):** `tools/generate_nist_catalog.py` (pinned NIST SP 800-53 Rev 5.1.1+u4 catalog), `keel-core` (`PackKind::GovOscal`, `oscal.rs`, duplicate-key JSON guard), `keel-runtime` (`Oscal*ManifestV1` verification + regression tests for `sql-warehouse-v1` & `finance-extract-v1`), `schemas/keel-oscal-*.schema.json`, `schemas/oscal-golden-vectors-v1.json`, `packs/gov-oscal-v1/pack.json`.
- **Wave 1 (Trust-Boundary Validator — T2):** `crates/keel-oscal` (`catalog_data.rs`, `doc_parse.rs`, `enums.rs`, `date.rs`, `span_resolve.rs`, `validate.rs`, `oscal_fragment.rs` deterministic UUIDv5, 6,000-case adversarial escape suite with positive controls & stage assertions) -> **Mandatory Codex Astra 6.2 T2 Code Audit**.
- **Wave 2 (Runtime Pipeline, Daemon, MCP, Independent Oracle & Track S Harness):** `keel-runtime::oscal_pipeline`, `keel` daemon & MCP OSCAL routes (`64 KiB` bounded reads), `tools/oscal_oracle.py` (official OSCAL 1.1.2 `jsonschema` validation), `tools/build_oscal_pool.py` + `tools/test_oscal_oracle.py`, `keel-eval` Track S OSCAL Metal CLI.
- **Wave 3 (Local Apple Silicon Training & Certification):** Local Apple M5 Pro MPS `bf16` LoRA (`attn_implementation="eager"`, gradient checkpointing, vision/audio towers dropped, `$0`) -> `Q8_0` GGUF -> 6-item probe -> Track S calibration & 5-gate certification -> `keel v0.3.0` + `Mindpool-Labs/keel-gov-oscal-v1`.
