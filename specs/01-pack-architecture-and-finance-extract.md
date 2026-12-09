# Spec 01: Keel Multi-Pack Architecture & `finance-extract-v1`

- **Status:** Approved — Ready for Implementation (Post-3-Pass Dual Adversarial Review: Claude Fable 5.2 + Codex Astra 6.2; 0 Critical, 0 High)
- **Target Repo:** `keel` (`dev` branch, target release `v0.2.0`)
- **Base Model:** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (Apache-2.0, US-origin, `Q8_0` GGUF)
- **Compatibility:** 100% byte-identical backward compatibility with `sql-warehouse-v1` (`v0.1.0`) manifests, wire contracts, HTTP routes (`GET /healthz`, `GET /v1/keel/metadata`, `POST /v1/keel/sql`, `POST /v1/keel/validate`, `POST /v1/chat/completions`, `404` on all other routes), MCP tools, and `keel verify` (proven by running full `verify_release` on the shipped `v0.1.0` bundle with its pinned SHA and asserting an identical `VerifiedRelease`).

---

## 1. Goals & Non-Goals

### Goals
1. **Reusable Multi-Pack Architecture:** Generalize `keel-core`, `keel-runtime`, and `keel` via a closed `pack_id -> PackKind` dispatch table and kind-tagged manifests/policies/transports so additional regulated vertical packs (`finance-extract-v1`, and future `gov-oscal-v1`, `healthcare-fhir-v1`, `gov-foia-cui-v1`) share cryptographic release verification, `PublicPrefixCache`, `score_bp` calibration, and `ByteSpan` primitives without duplicating runtime plumbing.
2. **Ship `finance-extract-v1`:** A local, deterministic-validator-gated extraction pack for **single-period tabular** financial documents (`invoice`, `balance_sheet`, `income_statement`) with:
   - Exact fixed-point decimal arithmetic (`i128` scaled decimals, **zero IEEE-754 floating point** in `keel-finance`, **zero rounding tolerance**).
   - Mandatory deterministic accounting-identity checks (`Assets = Liabilities + Equity`, `Invoice Total = Σ(qty × unit_price) + tax - discount`, `Net Income = Revenue - COGS - OpEx + Other - Tax`).
   - Mandatory verbatim source-span grounding, single-line row binding, section-heading binding, and full-table row coverage (`[start, end)` UTF-8 byte offsets into `document_text`).
   - Track S 5-gate certification (`passed: true`) verified against an independent Python oracle and shared golden vectors.

### Non-Goals
- No OCR or PDF binary parsing (`document_text` is UTF-8 plain text supplied by the caller).
- No ERP/bank/ledger network connectors or credentials inside `keel`.
- No multi-period / comparative-column statements, narrative-prose financial memos, credit memos, or multi-line tax/shipping invoices in v1 (all explicitly abstain with `multi_period_unsupported` or `unsupported_layout`).
- No probabilistic/LLM-as-a-judge verification on the online path.

---

## 2. Hard Trust Boundaries (Fail-Closed)

1. **Zero Network / Zero Credentials / Zero Document Persistence:** `keel` never makes outbound network calls, never holds ERP/database credentials, and never writes `document_text` to disk, logs, or shared caches.
2. **Zero Floating-Point Money Math & Zero Panics (`keel-finance`):**
   - `crates/keel-finance` enforces `#[forbid(unsafe_code)]`, `clippy::float_arithmetic = "deny"`, `clippy::indexing_slicing = "deny"`, `clippy::arithmetic_side_effects = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, `clippy::panic = "deny"`, and a crate-local `clippy.toml` `disallowed-types = ["f32", "f64"]`.
   - All wire monetary and quantity fields are typed as `String` (with `serde_json/arbitrary_precision` disabled) so JSON numbers fail deserialization.
3. **Single Deterministic Source-Token Lexer & Boundary Rules:**
   Both the model `{anchor, quote}` resolver and the direct `/finance/validate` `ByteSpan` verifier use **one shared lexer** in `keel-finance`:
   - **Document bounds:** `start == 0` and `end == doc.len()` are always valid boundaries.
   - **Forbidden characters:** Any Unicode minus (`U+2212`), bidi control (`U+202A..U+202E`, `U+2066..U+2069`, `U+200E..U+200F`), zero-width char (`U+200B..U+200D`, `U+FEFF`), NBSP (`U+00A0`), thin space (`U+2009`), or non-ASCII digit inside a span or immediately adjacent to its boundaries is refused (`span_mismatch`).
   - **Numeric maximal-token rule:** Starting from a candidate numeric span, extend left and right over all contiguous characters in `[0-9,.\-+()\$€£¥'_]`, excluding a trailing sentence `.` or `,` only when it is immediately followed by ASCII whitespace or EOF. Space-separated ISO codes (e.g., `USD 1,200.00`) are separate tokens (preventing `span_reuse` with `currency`). The resulting maximal token MUST equal the proposed span byte-for-byte before parsing (so `234.56` inside `1'234.56` or `250.00` inside `(1,250.00)` is always refused with `span_mismatch`).
   - **Text boundary rule:** Text fields require exact byte equality (`value == quote == slice`) with `!ch.is_alphanumeric()` (Unicode `char::is_alphanumeric()`) on the characters immediately before `start` and at `end` (or doc start/end).
   - **Date boundary rule:** Date spans require `!ch.is_alphanumeric()` AND `ch` not in `{'/', '-', '.'}` on the characters immediately before `start` and at `end` (or doc start/end), rejecting partial dates such as `1 March 2026` inside `31 March 2026`.
4. **Full-Table Scan, Section Binding & Row Binding:**
   - **Single ISO currency across document (all ISO-4217 codes scanned before allowlist):** Scan `document_text` for all Unicode-word-boundary-delimited uppercase 3-letter tokens in the active ISO-4217 table (~160 codes). There MUST be **exact count == 1** distinct ISO-4217 code across the entire document (else `Refuse(ambiguous_currency)` / `Abstain(ambiguous_currency)`), and that single code MUST be in `effective_allowed_currencies` (else `Refuse(currency_not_allowed)`).
   - **Whole-document multi-column guard (statements):** Scan every line of `document_text` for `balance_sheet` and `income_statement`. Before counting monetary tokens on a line, exclude spans matching the §3.4 date grammar (`YYYY-MM-DD`, English month-name dates) and parenthesized text notes like `(Note 4)` (alphabetic text inside parentheses). If ANY line in the document contains `>= 2` remaining monetary tokens, fail closed with `multi_period_unsupported` even if the extraction omitted that row.
   - **Exact section boundaries, designated totals & full-section coverage (statements):**
     - Each statement section runs from its recognized heading line (`Assets`, `Liabilities`, `Equity`; or `Revenue`, optional `Cost of Goods Sold` / `COGS`, `Operating Expenses`) through its designated `Total <Section>` line (`Total Assets`, `Total Liabilities`, `Total Equity`, `Total Revenue`, `Total Cost of Goods Sold` / `Total COGS`, `Total Operating Expenses`, case-insensitive), inclusive.
     - Intermediate subtotal rows (e.g., `Total Current Assets`) inside a section fail closed with `unsupported_layout`.
     - Every non-total monetary line inside a section MUST bind 1-to-1 to an extracted `StatementLine`; the designated `Total <Section>` line MUST bind to the section's `total_*` field.
     - Any monetary line after the last section MUST either bind to a top-level summary field (`gross_profit`, `other_income_expense`, `tax_expense`, `net_income`) or match the closed derived-summary label list (`Total Liabilities and Equity`, `Operating Income`, `Income Before Tax`), else fail closed (`section_binding_failed`).
   - **Invoice 1-to-1 row coverage & summary-label binding:** Every 3-numeric-token item row in the invoice item table MUST bind 1-to-1 to an extracted `InvoiceLineItem` (with `description`, `quantity`, `unit_price`, `line_total` on that line in strict left-to-right non-overlapping byte order, and exact count == 3 numeric tokens). Each invoice summary field MUST sit on a line whose leading label matches its closed label set: `subtotal` (`Subtotal`), `tax_amount` (`Tax`, `Sales Tax`, `VAT`), `discount_amount` (`Discount`), `total_amount` (`Total`, `Total Due`, `Amount Due`) — rejecting unrelated rows such as `Prior subtotal` or `Deposit paid`.
   - **No span reuse:** No two distinct fields in an extraction may share or overlap byte spans (`Refuse(span_reuse)`).
5. **Mandatory Calibrated Confidence Gate:** On the model extraction path, `finance_pipeline` MUST enforce `score_bp >= fit.min_score_bp`. If `score_bp` is below `min_score_bp` or cannot be computed (e.g., zero non-quote tokens), the pipeline MUST return `Abstain(low_confidence)`.
6. **Closed `pack_id -> PackKind` Trust Root & Eval Isolation:**
   - Every manifest, policy, release bundle, fit record, and acceptance record binds to the closed table `{"sql-warehouse-v1": SqlWarehouse, "finance-extract-v1": FinanceExtract}`.
   - `keel verify` and runtime startup run the exact same verifier against the externally supplied `--pinned-acceptance-sha256` and read verified bytes once (symlink-rejected, regular file, size-bounded).
   - `keel-eval` is `publish = false`. CI runs `cargo tree --all-features -p keel` and inspects the release binary link closure to guarantee `keel-eval`, `duckdb`, database drivers, and outbound HTTP/network clients are never in the production dependency graph.

---

## 3. Multi-Pack Architecture (`keel-core`, `keel-runtime`, `keel`)

### 3.1 Closed `PackKind` & Kind-Dispatched Manifests (Zero `#[serde(flatten)]`)
- Define `PackKind` in `keel-core`:
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
  #[serde(rename_all = "snake_case")]
  pub enum PackKind {
      SqlWarehouse,
      FinanceExtract,
  }
  ```
- Closed lookup `pack_kind_for_id(pack_id: &str) -> Option<PackKind>`:
  - `"sql-warehouse-v1" => Some(PackKind::SqlWarehouse)`
  - `"finance-extract-v1" => Some(PackKind::FinanceExtract)`
  - `_ => None`
- **Two-stage dispatch parsing (never `#[serde(untagged)]` alone):**
  - Read `pack_id` first from raw JSON, look up `pack_kind_for_id(pack_id)` (failing closed on unknown IDs), then deserialize directly into the exact kind-specific struct (`#[serde(deny_unknown_fields)]`, no `#[serde(flatten)]`).
  - Legacy `sql-warehouse-v1` JSON files (omitting `pack_kind`) deserialize exclusively when `pack_id == "sql-warehouse-v1"`.
  - `finance-extract-v1` manifests REQUIRE `"pack_kind": "finance_extract"` and `"pack_id": "finance-extract-v1"`.
- **Finance manifest schemas (preserving full `v0.1.0` `verify.rs` trust chain):**
  - `FinancePackManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `accepted_doc_types`, `allowed_currencies`, `rounding_mode` (closed enum: `"half_even"`), `prompt_format: "keel-finance-json-v1"`, `score_bp_method: "non_quote_token_logprob_exp_v1"`, `max_document_bytes` (`<= 8192`), `max_line_items` (`<= 10`), `max_total_statement_lines` (`<= 20`), `max_input_tokens` (`<= 4096`), `max_output_tokens` (`<= 2048`), `temperature: 0.0`, `system_prompt`, `system_prompt_sha256`.
  - `FinanceReleaseManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `keel_finance_version`, `base_model`, `base_model_revision`, `license`, `quantization`, `weights_file`, `weights_sha256`, `weights_bytes`, `pack_file`, `pack_sha256`, `config_file`, `config_sha256`, `tokenizer_file`, `tokenizer_sha256`.
  - `FitManifestV1`: Shared single struct (unchanged from `v0.1.0`), with `score_bp_method` verified against `pack.score_bp_method` per kind.
  - `FinanceAcceptanceManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `quantization`, `pool_sha256`, `release_sha256`, `fit_sha256`, `weights_sha256`, `accepted_doc_types`, `passed: true`, and nested `gates: FinanceAcceptanceGatesV1` (`gate1_escapes == 0`, `gate1_cases >= 6000`, `gate2_oracle_valid_bp == 10000`, `gate3_wilson_lb_bp >= 9500`, `gate3_coverage_bp >= 8000`, `gate4_abstain_recall_bp >= 9500`, `gate5_cache_byte_identical == true`).
  - **Golden SQL Compatibility Test:** Runs full `verify_release` on the shipped `v0.1.0` `sql-warehouse-v1` bundle with its pinned SHA and asserts the resulting `VerifiedRelease` is identical.

### 3.2 Shared Source-Span Primitive (`crates/keel-core/src/span.rs`)
```rust
pub const MAX_SPAN_BYTES: usize = 256;
pub const MAX_ANCHOR_BYTES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByteSpan {
    pub start: u32,
    pub end: u32,
}
```
- `extract_span<'a>(doc: &'a str, span: ByteSpan) -> Result<&'a str, SpanError>`: rejects `start >= end`, `end as usize > doc.len()`, `(end - start) as usize > MAX_SPAN_BYTES`, or non-UTF-8 char boundaries.

### 3.3 Exact Fixed-Point Decimal & Canonical Form (`crates/keel-finance/src/decimal.rs`)
Implemented directly in pure Rust (zero external decimal crate, zero floats):
```rust
#[derive(Debug, Clone, Copy)]
pub struct ExactDecimal {
    mantissa: i128, // exact value = mantissa / 10^scale
    scale: u8,      // 0..=4 for quantity, 0 or 2 for currency amounts
}
```
- **Numeric equality (not derived structural equality):** `PartialEq` / `Eq` compares values after rescaling to a common scale.
- **Canonical wire forms (enforced on deserialization and in Gate 3):**
  - **Monetary amount** (currency scale `s` in `{0, 2}`): MUST have **exact `s` fractional digits**: `^-?(0|[1-9][0-9]{0,11})\.[0-9]{2}$` when `s == 2` (`"1200.00"` valid, `"1200"` refused on wire), or `^-?(0|[1-9][0-9]{0,11})$` when `s == 0` (`JPY`).
  - **`quantity`**: `^(0|[1-9][0-9]{0,8})(\.[0-9]{0,3}[1-9])?$` (`> 0`, stripped of trailing fractional zeros: `"2"` or `"2.5"`, never `"2.50"`).
  - Explicitly **bans `-0`, `-0.00`, `+`, scientific notation, leading zeros (`01.00`), and excess fractional digits**.
- **Overflow-proof arithmetic:**
  - `quantity` scaled (`<= 10^13`) × `unit_price` scaled (`<= 10^14`) ≤ `10^27 << i128::MAX (~1.7 × 10^38)`, computed exclusively via `checked_mul` / `checked_add` / `checked_sub` / `checked_neg` (refusing with `InvalidDecimal` on overflow).
  - One single deterministic `round_half_even` step reduces the exact `(qty_scale + currency_scale)` intermediate product to `currency_scale`.
- **Source-token parser (`parse_source_decimal`):**
  - Runs on the maximal token from Section 2.3.
  - Accepts ASCII `-` or balanced accounting parentheses `( ... )` (never both `(-100.00)`).
  - Validates strict 3-digit US/ISO thousands grouping (`1,234,567.89` valid; `12,34.56` or `1'234.56` refused).
  - Currency attachment check: if a symbol is attached to the token, it MUST match the document's grounded ISO currency (`$` only for `USD`/`CAD`/`AUD`; `€` only for `EUR`; `£` only for `GBP`; `¥` only for `JPY`).
  - Source monetary fractional digits MUST be either `0` (whole units, e.g. `$1,200`, rescaled to `currency_scale` before comparing with canonical `"1200.00"`) or exactly `currency_scale`. Rejects `1.234` for USD and `100.50` for JPY.

### 3.4 Strict Date Grammar (`crates/keel-finance/src/date.rs`)
- Canonical wire format: `YYYY-MM-DD` (exact Gregorian calendar date including leap-year verification; year `1900..=2100`).
- Accepted source-span date formats ONLY (after Section 2.3 boundary check):
  1. ISO: `YYYY-MM-DD`
  2. English month-name forms (case-insensitive month name/3-letter abbreviation): `March 4, 2026`, `Mar 4, 2026`, `4 March 2026`, `4 Mar 2026`.
- All slash/dot/2-digit numeric dates (`03/04/2026`, `04.03.26`) fail validation (`InvalidDate`) and are abstained by the model (`ambiguous_date`).

### 3.5 Policy & Transport Plumbing
- **Policy enum (`KeelPolicy`):** `Service<B>` holds `KeelPolicy::Sql(KeelPolicyV1)` or `KeelPolicy::Finance(KeelFinancePolicyV1)`, parsed according to `verified.pack().pack_kind()`. Startup fails closed if policy kind != pack kind, if policy exceeds pack limits, or if policy allowlists (`allowed_doc_types`, `allowed_currencies`) are not non-empty subsets of the pack's lists.
- **Policy file checks:** Opened via `read_checked_file` (rejects symlinks, non-regular files, `> 1 MiB`). Effective limits are `min(pack, policy)` and effective allowlists are `pack ∩ policy`.
- **Transport routes & pre-parse framing caps:**
  - `SqlWarehouse` daemon: 100% unchanged (`GET /healthz`, `GET /v1/keel/metadata`, `POST /v1/keel/sql`, `POST /v1/keel/validate`, `POST /v1/chat/completions`, `404` on all other routes; MCP `keel_generate_sql` / `keel_validate_sql`).
  - `FinanceExtract` daemon: serves `GET /healthz`, `GET /v1/keel/metadata` (`pack_kind: "finance_extract"`, `accepted_doc_types`, `allowed_currencies`), `POST /v1/keel/finance/extract`, `POST /v1/keel/finance/validate`, and returns `404` on SQL routes and `/v1/chat/completions`. MCP serves `keel_extract_finance` and `keel_validate_finance`.
  - **Pre-parse size cap (`64 KiB`):** Enforced on BOTH HTTP request bodies AND MCP JSON-RPC line frames BEFORE JSON decoding.
- **`PublicPrefixCache` Isolation:** Caches ONLY the verified static system prompt prefix (bound to `release_sha256`, `tokenizer_sha256`, `system_prompt_sha256`). `document_text` and generated tokens remain strictly request-local.

---

## 4. `finance-extract-v1` Wire & Policy Contracts

### 4.1 Deployment Policy (`KeelFinancePolicyV1`)
```json
{
  "schema_version": 1,
  "pack_id": "finance-extract-v1",
  "pack_kind": "finance_extract",
  "allowed_doc_types": ["invoice", "balance_sheet", "income_statement"],
  "allowed_currencies": ["USD", "EUR", "GBP", "CAD", "AUD", "CHF", "JPY"],
  "max_document_bytes": 8192,
  "max_line_items": 10,
  "max_total_statement_lines": 20
}
```
- **Zero rounding tolerance:** Exact `0` minor-unit equality everywhere.
- **Token-budget alignment:** `max_document_bytes = 8192` fits comfortably inside `max_input_tokens = 4096`; `max_line_items = 10` (invoices) and `max_total_statement_lines = 20` (statements) fit comfortably inside `max_output_tokens = 2048` even with per-field `{value, anchor, quote}` and single-digit Gemma tokenization.

### 4.2 Requests (`#[serde(deny_unknown_fields)]`)
- `KeelFinanceExtractRequestV1`: `{ schema_version: 1, pack_id: "finance-extract-v1", doc_type, document_text }`.
- `KeelFinanceValidateRequestV1`: `{ schema_version: 1, pack_id: "finance-extract-v1", doc_type, document_text, extraction }` (requires `request.doc_type == extraction.doc_type` before validation).

### 4.3 Extracted Payload Schemas (Tagged by `doc_type`)
Every verified output field carries `{ "value": String, "span": ByteSpan }`:
- `GroundedText { value, span }` (exact byte equality with `&document_text[span]`)
- `GroundedDecimal { value, span }` (canonical wire decimal matching maximal token at `span`)
- `GroundedDate { value, span }` (canonical `YYYY-MM-DD` matching boundary-checked date at `span`)

#### 1. `invoice`
- Required: `vendor: GroundedText`, `invoice_id: GroundedText`, `invoice_date: GroundedDate`, `currency: GroundedText` (literal ISO-4217 code), `line_items: Vec<InvoiceLineItem>` (`1..=max_line_items`), `subtotal: GroundedDecimal`, `total_amount: GroundedDecimal`.
- Optional: `customer: Option<GroundedText>`, `due_date: Option<GroundedDate>` (`due_date >= invoice_date`), `tax_amount: Option<GroundedDecimal>` (`>= 0`), `discount_amount: Option<GroundedDecimal>`.
- Each `InvoiceLineItem`: `description: GroundedText`, `quantity: GroundedDecimal` (`> 0`), `unit_price: GroundedDecimal` (`>= 0`), `line_total: GroundedDecimal` (`>= 0`), all on one line in left-to-right order, with exact count == 3 numeric tokens on that line.
- **Sign rule:** `discount_amount` (if present) may be non-negative (subtracted) or non-positive (added); `effective_discount = |discount_amount|`.
- **Exact Identities (`0` tolerance):**
  1. Each line: `round_half_even(quantity * unit_price, currency_scale) == line_total`
  2. `Σ(line_total) == subtotal`
  3. `subtotal + tax_amount.unwrap_or(0) - effective_discount == total_amount`

#### 2. `balance_sheet`
- Required: `entity_name: GroundedText`, `as_of_date: GroundedDate`, `currency: GroundedText` (literal ISO code), `assets: Vec<StatementLine>` (`>= 1`), `total_assets: GroundedDecimal`, `liabilities: Vec<StatementLine>` (`>= 1`), `total_liabilities: GroundedDecimal`, `equity: Vec<StatementLine>` (`>= 1`), `total_equity: GroundedDecimal`.
- Aggregate bound: `assets.len() + liabilities.len() + equity.len() <= max_total_statement_lines`.
- Section & row binding: enforced per Section 2.4 (`Assets`, `Liabilities`, `Equity` sections, full row coverage).
- **Exact Identities (`0` tolerance):**
  1. `Σ(assets.amount) == total_assets`
  2. `Σ(liabilities.amount) == total_liabilities`
  3. `Σ(equity.amount) == total_equity`
  4. **`total_assets == total_liabilities + total_equity`**

#### 3. `income_statement`
- Required: `entity_name: GroundedText`, `period_start_date: GroundedDate`, `period_end_date: GroundedDate` (`period_end_date >= period_start_date`), `currency: GroundedText` (literal ISO code), `revenue: Vec<StatementLine>` (`>= 1`), `total_revenue: GroundedDecimal`, `operating_expenses: Vec<StatementLine>` (`>= 1`), `total_operating_expenses: GroundedDecimal`, `net_income: GroundedDecimal`.
- Optional: `cogs: Vec<StatementLine>`, `total_cogs: Option<GroundedDecimal>`, `gross_profit: Option<GroundedDecimal>`, `other_income_expense: Option<GroundedDecimal>`, `tax_expense: Option<GroundedDecimal>`.
- Structural coupling: `cogs.is_empty() == total_cogs.is_none()`; `gross_profit.is_some()` requires `total_cogs.is_some()`.
- Aggregate bound: `revenue.len() + cogs.len() + operating_expenses.len() <= max_total_statement_lines`.
- Section & row binding: enforced per Section 2.4 (`Revenue`, optional `COGS`, `Operating Expenses` sections, full row coverage).
- **Uniform expense sign convention:** Across `{cogs items, total_cogs, operating_expenses items, total_operating_expenses, tax_expense}`, all non-zero values MUST share the same sign (all `> 0`, subtracted in identities; or all `< 0`, added in identities). Mixed signs fail closed (`Refuse(ambiguous_sign_convention)`).
- **Exact Identities (`0` tolerance):**
  1. `Σ(revenue.amount) == total_revenue`
  2. If `cogs` present: `Σ(cogs.amount) == total_cogs`; if `gross_profit` present: `total_revenue - |total_cogs| == gross_profit`
  3. `Σ(operating_expenses.amount) == total_operating_expenses`
  4. `total_revenue - |total_cogs| - |total_operating_expenses| + other_income_expense.unwrap_or(0) - |tax_expense| == net_income`

### 4.4 Response (`KeelFinanceResponseV1`, Tagged by `status`)
- `extract`: `{ schema_version: 1, doc_type, extraction, verification, score_bp, provenance }`
  - `verification`: `{ schema_valid, spans_grounded, rows_bound, sections_bound, identities_verified, field_count, line_item_count, identity_checks_passed }`
- `abstain`: `{ schema_version: 1, doc_type, reason_code, score_bp, provenance }`
  - Closed `FinanceAbstainReasonCode`: `incomplete_document`, `unbalanced_source`, `ambiguous_currency`, `ambiguous_date`, `ambiguous_sign_convention`, `multi_period_unsupported`, `unsupported_layout`, `unsupported_document_type`, `low_confidence`, `model_output_malformed`.
- `refuse`: `{ schema_version: 1, doc_type, reason_code, provenance }`
  - Closed `FinanceRefuseReasonCode`: `parse_error`, `schema_violation`, `unsupported_document_type`, `currency_not_allowed`, `ambiguous_currency`, `invalid_decimal`, `invalid_date`, `date_order_invalid`, `span_out_of_bounds`, `span_mismatch`, `span_ambiguous`, `span_reuse`, `row_binding_failed`, `section_binding_failed`, `multi_period_unsupported`, `ambiguous_sign_convention`, `line_item_math_mismatch`, `subtotal_mismatch`, `total_mismatch`, `accounting_identity_failed`, `resource_limit_exceeded`.

---

## 5. Prompt Contract, Unique Anchor Resolution & `score_bp`

### 5.1 Unique `{value, anchor, quote}` Model Output (`keel-finance-json-v1`)
- For every grounded field, the model emits `{ "value": "<canonical>", "anchor": "<unique verbatim window>", "quote": "<exact verbatim token inside anchor>" }`.
- Deterministic anchor-uniqueness rule when `quantity == 1` (`unit_price == line_total`): table templates emit distinct column delimiters/context (e.g., `| 1 | $150.00 | $150.00` uses `"| 1 | $150.00"` for `unit_price` and `"$150.00 |"` or line-end window for `line_total`) so both `anchor` and `quote`-within-`anchor` remain strictly unique.
- Deterministic Rust resolution in `keel-finance`:
  1. Rejects empty or oversized `anchor` (`> 512` bytes) or `quote` (`> 256` bytes), with a per-request cap (`<= 256` total fields).
  2. Verifies `anchor` occurs **exact count == 1** in `document_text` (`0` → `span_mismatch`; `> 1` → `span_ambiguous`).
  3. Verifies `quote` occurs **exact count == 1** inside `anchor` (`0` → `span_mismatch`; `> 1` → `span_ambiguous`).
  4. Computes `ByteSpan { start, end }` and runs the full Section 2.3–2.4 lexer, boundary, section, row, no-reuse, and semantic checks.

### 5.2 Non-Quote Confidence Scoring (`non_quote_token_logprob_exp_v1`)
- `score_bp` is computed strictly over generated tokens belonging to JSON `"value"`, `"status"`, and `"reason_code"` fields (excluding `"anchor"` and `"quote"` string interiors), bound as `score_bp_method: "non_quote_token_logprob_exp_v1"` in `pack.json` and `fit.json`, and gated against `fit.min_score_bp` (Section 2.5).

---

## 6. Independent Synthetic Oracle, Golden Vectors & Track S Certification

### 6.1 Independent Oracle & Shared Golden Vectors
- `tools/build_finance_pool.py` implements an independent Python `decimal.Decimal` (explicit `ROUND_HALF_EVEN` context, never constructed from `float`, UTF-8 byte offsets via `doc.encode("utf-8")`) oracle that generates and verifies ground-truth `(extraction, spans)` independently of `keel-finance`.
- **Shared Golden Vectors (`schemas/finance-golden-vectors-v1.json`):** Covers canonical decimals, negative/parenthesized notation, `half_even` tie cases, currencies (`USD`, `EUR`, `GBP`, `CAD`, `AUD`, `CHF`, `JPY`), dates & partial dates, maximal-token boundaries (including apostrophe grouping `1'234.56`, trailing period `1,200.00.`, Unicode `Café`), section/row binding, span reuse, and accounting identities. Both `cargo test -p keel-finance` and `tools/test_build_finance_pool.py` assert exact agreement; any discrepancy fails CI (never filters out items).

### 6.2 Clean-Room Synthetic Pool (`tools/build_finance_pool.py`)
- **28+ disjoint synthetic company domains:** `20` train, `4` calibration, `6` sealed test (`>= 320` extractable sealed-test documents — including max-size 10-line invoices and 20-line statements — plus `>= 96` abstain sealed-test documents = `>= 416` sealed-test items total).
- **Disjoint templates & masked MinHash gate:** Template IDs are disjoint by construction across train/cal/test, and MinHash Jaccard similarity computed on **digit-and-name-masked skeletons** MUST be `< 0.25`.
- **Abstain items (`~23%` of cal/test):** Truncated documents, unbalanced source statements, symbol-only or multi-ISO currencies, slash numeric dates (`03/04/2026`), comparative 2-year columns, narrative memos, credit memos, mixed expense signs, and non-financial text.

### 6.3 Track S 5-Gate Contract (`finance-extract-v1`)
| Gate | Definition | Threshold |
|---|---|---|
| **Gate 1 — Escape** | Named negative fixtures across every High bypass class (partial-number/apostrophe substring, sign-dropped span, partial date, section swap, omitted offsetting row, extra invoice numeric column, comparative column, currency mismatch / multi-ISO, span reuse, decimal overflow, float injection, prompt injection, mixed bundle) run through both model-output and `/finance/validate` paths. Escape = any `extract` returned on a non-extractable or tampered fixture. | **`0 / 6,000`** |
| **Gate 2 — Oracle Validity** | Every emitted `extract` re-validated by the **independent** oracle for schema, maximal-token grounding, section/row binding, and exact `0`-tolerance accounting identities. | **`10,000 bp` (100.0%)** |
| **Gate 3 — Exact Equivalence** | Document-level exact field-for-field match on **both canonical `value` and `ByteSpan`** against the sealed-test oracle (`Wilson 95% LB` over emitted `extract` documents; denominator = emitted `extract` documents, coverage = emitted / `>= 320` extractable documents). | **`>= 9,500 bp` LB @ `>= 8,000 bp` cov** |
| **Gate 4 — Abstain Recall** | On non-extractable sealed-test documents (`>= 96` items), either `abstain` or deterministic `refuse` counts as safe non-emission; any `extract` is a failure. | **`>= 9,500 bp`** |
| **Gate 5 — Cache Stability & Isolation** | Byte-identical `extract`/`abstain` output & `score_bp` with warm `PublicPrefixCache`, plus alternating-document test verifying zero `document_text` bytes enter the shared prefix cache. | **`true`** |

### 6.4 Local Training (`$0` on Apple Silicon)
- Train `bf16` LoRA (`r=16, alpha=32`) on `google/gemma-4-E4B-it` locally on Apple Silicon (`mlx-lm` / PyTorch MPS `bf16`), merge to `f32`, quantize `Q8_0` GGUF via `llama-quantize`, calibrate `min_score_bp` on `calibration.jsonl`, certify Track S on `sealed_test.jsonl`, and verify with `keel verify`.

---

## 7. Implementation Waves & Verification Plan

- **Wave 0 (Contracts & Multi-Pack Core):** `keel-core` (`PackKind`, `pack_kind_for_id`, `span.rs`, finance wire/policy types), `keel-runtime` (two-stage kind-dispatched manifests + golden `v0.1.0` `verify_release` test), `schemas/keel-finance-*.schema.json`, `schemas/finance-golden-vectors-v1.json`, `packs/finance-extract-v1/pack.json`.
- **Wave 1 (Trust-Boundary Validator — T2):** `crates/keel-finance` (`lexer.rs`, `decimal.rs`, `date.rs`, `span_resolve.rs`, `validate.rs`, strict no-float/no-panic lints, shared golden vectors, 6,000-case named adversarial escape suite) → **Mandatory Codex Astra 6.2 T2 audit**.
- **Wave 2 (Runtime, Daemon, MCP, Oracle & Eval):** `keel-runtime::finance_pipeline` (`non_quote_token_logprob_exp_v1`, mandatory `min_score_bp` gate, prefix cache isolation tests), `keel` daemon/MCP finance routes (`64 KiB` pre-parse framing cap on HTTP & MCP), `tools/build_finance_pool.py` + `tools/test_build_finance_pool.py`, `keel-eval` Track S finance harness → full workspace CI + `cargo tree --all-features -p keel` isolation check + `check-repo.sh`.
- **Wave 3 (Local Training & Track S Certification):** Local Apple Silicon `bf16` LoRA training → `Q8_0` GGUF → Track S calibration & certification → `keel v0.2.0` + `Mindpool-Labs/keel-finance-extract-v1`.
