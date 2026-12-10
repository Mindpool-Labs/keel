# Spec 03: `healthcare-fhir-v1` — Deterministic HL7 FHIR R4 Clinical Extraction Pack

- **Status:** Approved — Ready for Implementation (Post-3-Pass Dual Adversarial Review: Claude Fable 5.2 + Codex Astra 6.2; 0 Critical, 0 High)
- **Target Repo:** `keel` (`dev` branch, target release `v0.4.0`)
- **Base Model:** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (ungated, US-origin, pure Apache-2.0, `Q8_0` GGUF — explicitly NOT gated HAI-DEF weights)
- **Compatibility:** 100% byte-identical backward compatibility with all three shipped packs — `sql-warehouse-v1` (`v0.1.0`, `keel-grammar 0.1.0`), `finance-extract-v1` (`v0.2.0`, `keel-finance 0.1.0`), and `gov-oscal-v1` (`v0.3.0`, `keel-oscal 0.1.0`) — across manifests, wire contracts, HTTP routes, MCP tools, and `keel verify`.

---

## 1. Goals & Non-Goals

### Goals
1. **Extend Keel Multi-Pack Dispatch to `PackKind::HealthcareFhir`:** Add `"healthcare-fhir-v1" => Some(PackKind::HealthcareFhir)` to the closed `pack_id -> PackKind` table in `keel-core`, with kind-dispatched manifests, policies, cryptographic verification, daemon routes, and MCP tools.
2. **Ship `healthcare-fhir-v1` (`crates/keel-fhir`):** A local, deterministic-validator-gated clinical structured extraction and HL7 FHIR R4 (`4.0.1`) `Bundle` synthesis pack for **single-artifact structured clinical records**:
   - **`lab_result_panel`** — Structured clinical laboratory panel -> FHIR R4 `Bundle` (`type: "collection"`) of `Observation` resources with pinned LOINC codes, exact case-sensitive UCUM units, zero-float `i128` physiological bounds, and exact `i128` source-interval abnormal-flag (`L`/`N`/`H`) consistency against `[ref_low, ref_high]`.
   - **`medication_order`** — Structured clinical medication order -> FHIR R4 `Bundle` (`type: "collection"`) of `MedicationRequest` resources with pinned ingredient-level (`TTY=IN`) RxNorm codes, exact case-sensitive UCUM dose units, official HL7 CC0 `v3-RouteOfAdministration` codes, and zero-float `i128` single-dose + nominal daily & single-period dose ceiling checks.
   - **`problem_list`** — Structured patient problem list -> FHIR R4 `Bundle` (`type: "collection"`) of `Condition` resources (`category: problem-list-item`) with pinned billable ICD-10-CM codes (non-billable header codes rejected fail-closed), HL7 `condition-clinical` / `condition-ver-status` invariants (`con-3`, `con-4`, `con-5` + Keel-local `refuted => inactive|resolved` check), and `onset_date <= recorded_date` temporal checks.
3. **Pre-Inference Direct-Identifier Denylist & Complete Deterministic Input Gate (`keel-fhir`):**
   - Runs **strictly before** tokenization or model inference on BOTH `/validate` and `/extract` (verified by zero-call tokenizer and runtime spies on every rejected input).
   - Enforces whole-document ASCII character discipline, direct-identifier denylist (`identifier_detected`), closed structural grammar, fixed-prefix digits-only patient/record IDs (`Patient/PT-[0-9]{6,16}`, `PNL-[0-9]{6,16}`, `ORD-[0-9]{6,16}`, `LST-[0-9]{6,16}` — mathematically forbidding any embedded alphabetic names or surnames), and all deterministic terminology, unit, route, dose/bound, flag, status, and temporal invariants.
4. **Single Deterministic Decision Function (Identical Precedence Across HTTP & MCP):**
   - **Stage 0 — Transport & Envelope Gate (runs before typed `KeelFhirResponseV1` dispatch; any failure returns one content-free transport error — HTTP `400`/`413` or MCP JSON-RPC `-32600`/`-32602` with fixed error code, zero input echo, and zero tokenizer/runtime calls):**
     - Bounded frame read (`<= 65,536` bytes), strict single-pass UTF-8 & JSON parsing rejecting duplicate decoded keys at every nesting depth, positional array struct decoding, trailing non-whitespace, unknown envelope/extraction keys, non-string values inside `extraction` fields (including JSON numbers), and missing/invalid `doc_type` or `schema_version != 1`.
   - **Stage A — Typed Pre-Inference Input Gate (runs identically on `/extract` and `/validate` after Stage 0 succeeds; first failure wins and returns typed `KeelFhirResponseV1 { status: "refuse", reason_code }` with zero tokenizer/runtime calls):**
     1. Effective policy checks: `doc_type` not in `effective.allowed_doc_types` -> `unsupported_document_type`; `document_text.len() > effective.max_document_bytes` -> `resource_limit_exceeded`.
     2. Whole-document ASCII character guard (`unsupported_layout`).
     3. Whole-document direct-identifier denylist (`identifier_detected`).
     4. Structural layout, heading, column-header, row-count (`0` -> `row_binding_failed`; `> effective.max_items_per_section` -> `resource_limit_exceeded`), and cell-byte-cap (`> 256` -> `resource_limit_exceeded`) parse (`unsupported_layout`, `multi_record_unsupported`, `row_binding_failed`, `resource_limit_exceeded`).
     5. Scalars checked in fixed spec table order (`invalid_patient_ref`, `invalid_record_id`, `invalid_date`, `invalid_timestamp`, `invalid_enum`).
     6. Section rows checked in exact source order using the exact per-`doc_type` ordered checklist:
        - **`lab_result_panel`:** (a) per-column left-to-right: col 1 `loinc_code` (`unknown_terminology_code`) -> col 2 `value` (`invalid_decimal`) -> col 3 `unit` exact case-sensitive UCUM/alias for that LOINC (`unit_mismatch`) -> col 4 `ref_low` (`invalid_decimal`) -> col 5 `ref_high` (`invalid_decimal`) -> col 6 `flag` (`invalid_enum`); (b) cross-column row invariants: `reference_range_invalid` -> `value_out_of_bounds` -> `interpretation_mismatch`.
        - **`medication_order`:** (a) per-column left-to-right: col 1 `rxnorm_code` (`retired_terminology_code` / `unknown_terminology_code`) -> col 2 `dose` (`invalid_decimal`) -> col 3 `unit` exact case-sensitive UCUM/alias for that RxNorm (`unit_mismatch`) -> col 4 `route` (`invalid_enum`, then membership in `allowed_routes` -> `route_not_allowed`) -> col 5 `frequency` (`invalid_frequency`) -> col 6 `period` (`invalid_period`); (b) cross-column row invariants: `dose_out_of_bounds` -> `daily_dose_exceeded`.
        - **`problem_list`:** (a) per-column left-to-right: col 1 `icd10_code` (`non_billable_icd10_code` / `unknown_terminology_code`) -> col 2 `clinical_status` (`invalid_enum`) -> col 3 `verification_status` (`entered_in_error_status` / `invalid_enum`) -> col 4 `onset_date` (`invalid_date`); (b) cross-column row invariant: `clinical_status_conflict`.
     7. Cross-row duplicate terminology code check (`duplicate_terminology_code`).
     8. Cross-field temporal order check (`date_order_invalid`).
   - **Stage B1 — Direct `/v1/keel/fhir/validate` (and MCP `keel_validate_fhir`):**
     1. Run Stage 0 + Stage A -> produces one unique `ParsedFhirDocument`.
     2. Verify `submitted.extraction` matches `ParsedFhirDocument` using the exact mismatch table in §2.4 (failure -> `status: "refuse"` with exact code).
     3. Synthesize canonical FHIR R4 `Bundle` (`fhir_bundle`), verify internal UUIDv5 distinctness & `fullUrl == "urn:uuid:" + id`, and return `status: "extract"` with `score_bp` omitted (`None`).
   - **Stage B2 — Model `/v1/keel/fhir/extract` (and MCP `keel_extract_fhir`):**
     1. Run Stage 0 + Stage A -> produces one unique `ParsedFhirDocument` (zero tokenizer/runtime calls on any Stage 0 or Stage A failure).
     2. Render prompt strictly from authenticated static prefix + request-local suffix, verify total token count `<= pack.max_input_tokens` (failure -> `status: "refuse", reason_code: "resource_limit_exceeded"`), and run greedy model inference (`temperature = 0.0`, hard cap `<= pack.max_output_tokens`, `non_quote_token_logprob_exp_v1`).
     3. Parse raw model bytes through the strict duplicate-key/object-shape JSON guard:
        - Malformed JSON / wrong shape -> `status: "abstain", reason_code: "model_output_malformed"`.
        - Explicit model abstain object -> discard model free text and return `status: "abstain", reason_code: "model_abstained"`.
     4. Resolve every `{value, anchor, quote}` against `document_text` (`anchor` unique `<= 512` bytes; `quote` unique inside `anchor` `<= 256` bytes; zero matches -> `Refuse(span_mismatch)`, >1 match -> `Refuse(span_ambiguous)`), verify exact equality with `ParsedFhirDocument` per §2.4, and synthesize + verify `fhir_bundle` (any failure -> `status: "refuse"` with exact code; never `extract`).
     5. Enforce mandatory calibrated confidence gate: validate finite score inputs before integer conversion, require `score_bp ∈ 0..=10000`, and if missing/uncomputable or `score_bp < fit.min_score_bp` -> return `status: "abstain", reason_code: "low_confidence"` EVEN WHEN Steps 1–4 passed.
     6. Only when Steps 1–5 all pass -> return `status: "extract"` with `score_bp: Some(bp)` and deterministic `fhir_bundle`.
5. **Track S 5-Gate Certification (`passed: true`):** Independently verified by `tools/fhir_oracle.py` against the pinned official HL7 FHIR R4 (`4.0.1`) Draft-06 JSON Schema (`fhir.schema.json`), official HL7 `v3-codesystems.json`, and explicit FHIRPath invariants, trained locally on Apple Silicon (`$0` cloud cost).

### Non-Goals & Scope Disclaimers
- **Not HIPAA Safe Harbor De-Identification:** Accepted clinical records retain full dates and timestamps (`collected_at`, `authored_on`, `onset_date`, `recorded_date`), which HIPAA Safe Harbor generally requires removing when directly related to an individual. Passing `identifier_scan_passed` proves ONLY that no direct identifier matched the deterministic denylist and narrow ID grammar; it does **not** certify HIPAA Safe Harbor de-identification. Production inputs MUST already be synthetic, a HIPAA Limited Data Set (LDS), or Expert-Determination de-identified by a trusted upstream process, and Keel treats all inputs, outputs, and deterministic UUIDv5s as sensitive linkable data (zero disk persistence, zero logging).
- **Not Rolling Clock-Spacing Pharmacokinetics:** FHIR `Timing.repeat { frequency, period, periodUnit }` without `offset` or `timeOfDay` expresses nominal scheduled frequency and does not constrain exact clock administration spacing across adjacent calendar days or weeks. Accordingly, the medication dose invariant enforces a **Nominal Daily & Single-Period Dose Cap** (`dose * frequency * 24 <= max_daily * min(period_hours, 24)`) rather than a rolling 24-hour inter-dose spacing lock.
- **Not a Medical Device or CDS:** `healthcare-fhir-v1` performs structured interoperability formatting and deterministic source-consistency/bounds checking; it is **not** FDA-cleared/approved, does not diagnose or prescribe, does not validate clinical appropriateness of source-supplied lab reference ranges, and does not confer HIPAA BAA or HITRUST certification.
- **Closed USCDI Core Terminology Subset:** Uses a pinned clean-room core subset (`48` LOINC + `48` ingredient-level `TTY=IN` RxNorm + `48` billable ICD-10-CM + `12` explicit non-billable ICD-10-CM headers + `8` explicit retired RxNorm codes = `164` catalog entries). Unlisted codes fail closed (`unknown_terminology_code`).
- **Zero Proprietary Licensed Terminologies:** Explicitly excludes AMA CPT and SNOMED CT (Apache-2.0 / HL7 CC0 / US Public Domain + Regenstrief LOINC attribution notice).
- No EHR/FHIR server network connectors, no HL7 v2 / CDA / PDF / DICOM parsing, no multi-patient batches, no free-form clinical prose, and no probabilistic/LLM-as-a-judge verification on the online path.

---

## 2. Hard Trust Boundaries (Fail-Closed)

### 2.1 Zero Network, Zero Credentials, Zero Persistence & Typed Log Allowlist
- `keel` makes zero outbound network calls, holds zero EHR credentials, and never writes `document_text`, quotes, anchors, identifiers, clinical values, or `fhir_bundle`s to disk, logs, or shared caches. *(Host OS controls — disabling core dumps, encrypted swap, and filesystem permissions — remain operator responsibilities documented in deployment guides.)*
- **`PublicPrefixCache` Construction & Isolation:** The shared prefix cache entry is constructed **solely** from the authenticated public `pack.system_prompt` bytes (bound to `release_sha256`, `tokenizer_sha256`, `system_prompt_sha256`) and frozen before any request arrives. Request tokenization tokenizes the request-local suffix separately and appends it into a strictly request-local KV continuation buffer; if any backend cannot enforce this strict public/private split, shared prefix caching MUST be disabled. Private KV buffers and request state are dropped and inaccessible before a completed, failed, or cancelled worker serves another request.
- **Typed Enum-Only Diagnostic Log Allowlist (`stderr`):** Across the daemon, model backend, transport, and error paths, diagnostic logs emit ONLY fixed enum variants and bounded integers: `event_code`, `pack_id`, `doc_type` (fixed sentinel `"unparsed"` if Stage 0 failed), `status`, `reason_code`, `score_bp`, `field_count`, `item_count` (per-request timing metrics off by default). Never log `document_text`, raw `doc_type` strings, `patient_ref`, record IDs, quotes, codes, parser error excerpts, or file paths. `provenance` contains release-only metadata (`pack_id`, `quantization`, `release_sha256`, `acceptance_sha256`, `fit_sha256`, `terminology_sha256`) — zero caller data.

### 2.2 Pure Safe Rust, Zero Panics, Zero Floats (`crates/keel-fhir`)
- Enforces `#![forbid(unsafe_code)]`, `clippy::float_arithmetic = "deny"`, `clippy::indexing_slicing = "deny"`, `clippy::arithmetic_side_effects = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, `clippy::panic = "deny"`, and crate-local `clippy.toml` `disallowed-types = ["f32", "f64"]`.
- `crates/keel-fhir/Cargo.toml` pins `version = "0.1.0"` explicitly (independent of workspace bumps).
- **Exact Zero-Float JSON Number Serialization (`FhirDecimal`) & Workspace Guard:**
  - `FhirDecimal` holds a private `{ scaled: i128, lexeme: String }` constructed ONLY by `FhirDecimal::parse_str`, which validates `^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$` and preserves the exact validated source digits (`lexeme`, e.g., `"12.0"` stays `12.0`, `"13.4"` stays `13.4` — preserving FHIR significant figures with zero float conversion).
  - No public constructor accepts raw JSON tokens, and no wire request type exposes `RawValue`. Only `FhirDecimal`'s private serializer emits a JSON number token via `serde_json::value::RawValue::from_string(self.lexeme.clone())` (workspace `serde_json` enables `"raw_value"` ONLY; **`arbitrary_precision` is explicitly forbidden anywhere in the workspace**).
  - HTTP responses serialize `KeelFhirResponseV1` directly to compact UTF-8 JSON bytes (`serde_json::to_string`), and MCP `tools/call` embeds that exact compact UTF-8 JSON string inside `result.content[0].text` (`{ "type": "text", "text": "<compact-json>" }`) without ever routing through `serde_json::Value`. A transport test asserts byte-for-byte equality between the HTTP body and decoded MCP `result.content[0].text`, and existing regression suites verify all three shipped packs are unaffected.

### 2.3 Pinned External Trust Root & Immutable Verified-Byte Loading
- Operator MUST supply `--pinned-acceptance-sha256 <64-hex>` externally. `verify_release` verifies every digest edge and repeated cross-manifest field (`pack_id`, `pack_kind`, `quantization`, `fhir_version`, `terminology_sha256`, `release_sha256`, `fit_sha256`, `weights_sha256`, `pool_sha256`, `accepted_doc_types`, `keel_fhir_version == KEEL_FHIR_VERSION`, `fhir_schema_sha256`, `v3_codesystems_sha256`, `oracle_version`) before loading weights:
  ```text
  external --pinned-acceptance-sha256
    -> acceptance.json (passed == true, all 5 gates, exact v1 pool counts & Wilson/coverage recomputed)
    -> fit.json (release_sha256, score_bp_method == pack.score_bp_method, min_score_bp in 1..=10000)
    -> release.json (keel_fhir_version == "0.1.0", fhir_version == "4.0.1",
                     terminology_sha256 == TERMINOLOGY_SHA256, train_max_seq_len >= max_input+max_output,
                     weights/pack/config/tokenizer digests)
    -> fixed bundle-relative regular files in release_dir (zero unlisted files, zero symlinks, zero role aliases)
  ```
- **Immutable Verified Backing Snapshot (Zero TOCTOU / Concurrent-Write Risk):** Manifests, `pack.json`, `config.json`, and `tokenizer.json` are read once via `read_checked_file` into immutable in-memory byte buffers, hashed once, and parsed strictly from those bytes. `model.gguf` is read once via `read_checked_file` (bounded by `weights_bytes`, rejecting symlinks/non-regular files) into an immutable owned byte buffer (`Vec<u8>`), hashed once against `weights_sha256`, and passed directly to the Candle GGUF reader via `std::io::Cursor<&[u8]>` (never reopening the path or reading from a live mutable host file descriptor after hashing; dropped immediately after tensor loading). A unit test mutates the original file on disk after snapshot verification and proves the loaded GGUF tensors come solely from the verified snapshot. Note explicitly: `acceptance.json` is an operator-pinned certifier attestation; `verify_release` cryptographically authenticates the pinned attestation chain and embedded runtime catalog/version pins, not a live re-run of Track S at startup.
- **Strict Single-Pass JSON Guard on Every Ingress:** Every JSON input — manifests, policy file, HTTP body, MCP JSON-RPC envelope & `params.arguments`, raw model output, and Python oracle input — runs one bounded pass over original UTF-8 bytes rejecting invalid UTF-8, duplicate **decoded** JSON keys at every depth (`keel_core::json_guard`), positional array struct decoding (`json_shape.rs`), unknown fields (`#[serde(deny_unknown_fields)]`, zero `#[serde(flatten)]`), excessive nesting depth (`<= 32`), and trailing non-whitespace bytes.

### 2.4 Whole-Document ASCII Discipline, Direct-Identifier Denylist & Closed Structural Grammar (`keel-fhir::doc_parse`)
- **Whole-Document Character Guard (runs over 100% of `document_text` before denylist & parsing):**
  - Line splitting strictly on `\r\n` or `\n`; bare `\r` refused (`unsupported_layout`).
  - Only printable ASCII (`0x20..=0x7E`) plus `\n` / `\r` (in `\r\n`) are permitted anywhere in `document_text`. Any byte `< 0x20` (including `\t`), `0x7F`, or any non-ASCII byte `>= 0x80` fails closed immediately with `Refuse(unsupported_layout)`.
  - Common cell length limit: `MAX_CELL_BYTES = 256` bytes per trimmed scalar value and section cell (`1..=256`; `> 256` -> `Refuse(resource_limit_exceeded)`).
- **Whole-Document Direct-Identifier Denylist (`identifier_guard`, runs over 100% of decoded ASCII bytes):**
  Fails closed with `Refuse(identifier_detected)` if ANY line or substring in `document_text` matches:
  1. Any scalar label (trimmed, ASCII case-insensitive, before `:`) in the forbidden direct-identifier label set: `patient name`, `name`, `full name`, `first name`, `last name`, `dob`, `date of birth`, `birth date`, `ssn`, `social security`, `social security number`, `mrn`, `medical record number`, `accession id`, `accession number`, `phone`, `telephone`, `mobile`, `fax`, `email`, `e-mail`, `address`, `street`, `street address`, `city`, `zip`, `zip code`, `postal code`, `account number`, `member id`, `policy number`, `insurance id`, `beneficiary id`.
  2. Any deterministic direct-identifier pattern anywhere in `document_text` (case-insensitive ASCII, defined strictly on ASCII alphanumeric/hyphen/digit boundaries with zero field exemptions):
     - US SSN: `(^|[^0-9-])\d{3}-\d{2}-\d{4}($|[^0-9-])` OR word-boundary `ssn`
     - Email address: `[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`
     - US phone/fax number: `(\+1[- ]?)?\(\d{3}\)[- .]?\d{3}[- .]\d{4}` OR `(^|[^0-9-])\d{3}[- .]\d{3}[- .]\d{4}($|[^0-9-])`
     - ZIP+4 postal code: `(^|[^0-9-])\d{5}-\d{4}($|[^0-9-])`
     - Explicit birth/address tokens (ASCII word boundary `[^A-Za-z0-9]`): `dob`, `date of birth`, `street`, `avenue`, `boulevard`, `apt`
     - URI / IPv4: `http://`, `https://`, `mailto:`, `tel:`, or `(^|[^0-9.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}($|[^0-9.])`.
  *(Unit tests verify zero false positives across all 164 terminology entries and valid fixed-prefix numeric IDs, and test every pattern at field boundaries, inside allowed fields, and against benign near matches.)*
- **Exact Closed Structural Grammar (zero banners; 100% of non-blank lines MUST be consumed):**
  Blank lines (0 or more ASCII spaces `0x20` only) are permitted between top-level blocks and between lines, EXCEPT blank lines are **forbidden inside** a Layout A pipe table (`unsupported_layout`). Leading ASCII spaces before `|` or `- ` are forbidden (`unsupported_layout`). Section heading matching ALWAYS runs before scalar `<Label>: <Value>` matching.
  1. **Scalar Header Block (first non-blank block, strictly before the section):**
     - Each line has form `<Label>: <Value>` (split at first `:`; MUST have at least one ASCII space `0x20` immediately after `:`).
     - `<Label>` trimmed of ASCII spaces, matched **ASCII case-insensitively** against the exact literal label table for `doc_type` (any order within scalar block; every required scalar exact count == 1; duplicate labels -> `multi_record_unsupported`, missing required scalar -> `row_binding_failed`, foreign label -> `unsupported_layout`):
       - **`lab_result_panel`** (4 required): `patient_ref` (`Patient Ref` | `Patient ID`), `panel_id` (`Panel ID`), `collected_at` (`Collected At` | `Collection Time`), `observation_status` (`Observation Status` | `Status`).
       - **`medication_order`** (5 required): `patient_ref` (`Patient Ref` | `Patient ID`), `order_id` (`Order ID` | `Prescription ID`), `authored_on` (`Authored On` | `Order Date`), `order_status` (`Order Status` | `Status`), `order_intent` (`Order Intent` | `Intent`).
       - **`problem_list`** (3 required): `patient_ref` (`Patient Ref` | `Patient ID`), `list_id` (`List ID` | `Problem List ID`), `recorded_date` (`Recorded Date` | `Document Date`).
  2. **Closed Section Block (exact 1 required section per `doc_type`, exact count == 1; duplicate section -> `multi_record_unsupported`; foreign section or trailing lines -> `unsupported_layout`):**
     - **Recognized Section Heading Syntax** (trimmed ASCII, case-insensitive): `<Name>:`, `[<Name>]`, or `## <Name>` where `<Name>` is literally `Results` (`lab_result_panel`), `Medications` (`medication_order`), or `Conditions` (`problem_list`).
     - **Recognized Section Body Layouts** (exactly ONE layout per section; `0` rows -> `row_binding_failed`, `> effective.max_items_per_section` rows -> `resource_limit_exceeded`):
       - **Layout A (Pipe Table):** Line 1 `| <H1> | ... |` matching exact literal ASCII column headers (case-insensitive):
         - `Results` (6 cols): `LOINC Code` | `Value` | `Unit` | `Ref Low` | `Ref High` | `Flag`
         - `Medications` (6 cols): `RxNorm Code` | `Dose` | `Unit` | `Route` | `Frequency` | `Period`
         - `Conditions` (4 cols): `ICD-10-CM Code` | `Clinical Status` | `Verification Status` | `Onset Date`
         Optional Line 2 divider (`---` contiguous `-` >= 3 per cell, zero internal spaces between `-`); Data rows `| <c1> | ... |` with exact `C` non-empty cells (`1..=256` bytes).
       - **Layout B (Structured Bulleted Rows):** Data rows `- <c1> | <c2> | ...` (column 0 `- `, exact `C - 1` ASCII `|` separators, `C` non-empty cells `1..=256` bytes in exact column order above).
- **Exact Cell Span, `field_count` & Stage B Mismatch Mapping:**
  - Each parsed cell yields one exact non-empty half-open UTF-8 `ByteSpan { start, end }` (trimmed of leading/trailing ASCII space `0x20` only).
  - Exact `field_count` (`N = item_count`): `lab_result_panel` = `4 + 6*N`, `medication_order` = `5 + 6*N`, `problem_list` = `3 + 4*N`.
  - Exact deterministic Stage B1/B2 mismatch mapping (checked in order):
    1. Span `start >= end` or `end > document_text.len()` -> `span_out_of_bounds`
    2. Ambiguous anchor or quote (Stage B2 model path only) -> `span_ambiguous`
    3. Overlapping spans across any two submitted fields -> `span_reuse`
    4. Wrong row count (`submitted.len() != parsed.len()`) or row order mismatch -> `row_binding_failed`
    5. Any field `submitted.span != parsed.span` OR `submitted.value != parsed.canonical_value` -> `span_mismatch`.

### 2.5 Mandatory Calibrated Confidence Gate & Eval Isolation
- Model extraction enforces `score_bp >= fit.min_score_bp` (`non_quote_token_logprob_exp_v1`, `fit.min_score_bp ∈ 1..=10000`, `score_bp ∈ 0..=10000`, nonfinite logprobs rejected before conversion). Missing/uncomputable or below-threshold `score_bp` returns `Abstain(low_confidence)`.
- `keel-eval` remains `publish = false` and never enters the `keel` release dependency graph (`cargo tree --all-features -p keel`).

---

## 3. Multi-Pack Extensions (`keel-core`, `keel-runtime`, `keel`)

### 3.1 `PackKind::HealthcareFhir` & Closed Manifests
- Extend `PackKind` in `keel-core`: `SqlWarehouse`, `FinanceExtract`, `GovOscal`, `HealthcareFhir`.
- Constants: `HEALTHCARE_FHIR_PACK_ID: &str = "healthcare-fhir-v1"`, `FHIR_VERSION: &str = "4.0.1"`.
- Closed manifests (`#[serde(deny_unknown_fields)]`, zero `#[serde(flatten)]`, duplicate-key rejected):
  - `FhirPackManifestV1`: `schema_version: 1`, `pack_id: "healthcare-fhir-v1"`, `pack_kind: "healthcare_fhir"`, `fhir_version: "4.0.1"`, `terminology_id: "keel-uscdi-core-v1"`, `accepted_doc_types`, `identifier_policy: "strict_no_direct_identifiers"`, `prompt_format: "keel-fhir-json-v1"`, `score_bp_method: "non_quote_token_logprob_exp_v1"`, `max_document_bytes` (`1..=4096`, default `4096`), `max_items_per_section` (`1..=4`, default `4` — ensuring every max-size 4-row `lab_result_panel` / `medication_order` extraction fits cleanly inside `max_output_tokens`), `max_input_tokens` (`1..=1280`, default `1280`), `max_output_tokens` (`1..=1280`, default `1280`), `temperature: 0.0`, `system_prompt`, `system_prompt_sha256`.
  - `FhirReleaseManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `keel_fhir_version: "0.1.0"`, `fhir_version: "4.0.1"`, `terminology_sha256`, `train_max_seq_len` (MUST satisfy `pack.max_input_tokens + pack.max_output_tokens <= release.train_max_seq_len`; `2600` for v1 -> `1280 + 1280 = 2560 <= 2600`; release builder also asserts the tokenized largest 4-row golden vector fits strictly inside `max_output_tokens`), `base_model`, `base_model_revision`, `license: "Apache-2.0"`, `quantization`, `weights_file`, `weights_sha256`, `weights_bytes`, `pack_file`, `pack_sha256`, `config_file`, `config_sha256`, `tokenizer_file`, `tokenizer_sha256`.
  - `FitManifestV1`: Shared single struct (`min_score_bp ∈ 1..=10000` enforced in `verify_release`).
  - `FhirAcceptanceManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `quantization`, `pool_sha256`, `release_sha256`, `fit_sha256`, `weights_sha256`, `oracle_version: "fhir-oracle-v1"`, `fhir_schema_sha256: "2230406893b4cf002a4ee1e5e2bbeca22ac5d2d4931b3e9ef7b9594bbc376a01"`, `v3_codesystems_sha256: "b9e75b6586b61843042e543280a91adc1bdd4d8a2df3427e30fa5f404b004646"`, `accepted_doc_types`, `passed: true`, `gates: FhirAcceptanceGatesV1`:
    - `gate1_escapes == 0`, `gate1_cases >= 6000`
    - `gate2_checked == gate3_emitted`, `gate2_valid == gate2_checked`, `gate2_oracle_valid_bp == 10000`
    - `gate3_per_doc_type`: exact length 3, unique `{lab_result_panel, medication_order, problem_list}`, each `{ doc_type, extractable, emitted, exact, coverage_bp }` with **`extractable == 110`**, `exact == emitted <= extractable`, `coverage_bp == (emitted * 10000) / extractable >= 7500`
    - `gate3_extractable_total == 330 == sum(per_doc_type.extractable)`, `gate3_emitted == sum(per_doc_type.emitted)`, `gate3_exact == gate3_emitted == sum(per_doc_type.exact)`, `gate3_coverage_bp == (gate3_emitted * 10000) / gate3_extractable_total >= 8000`, `gate3_wilson_lb_bp == wilson_lb_bp(gate3_exact, gate3_emitted) >= 9500` (all checked arithmetic recomputed inside `verify.rs`)
    - `gate4_negative_total == 102`, `gate4_evaluated == 102`, `gate4_unsafe_emissions == 0`, `gate4_abstain_recall_bp == 10000` (field name inherited from prior Keel packs; counts safe non-`extract` rejections, i.e., `refuse` / `abstain` with zero unsafe emissions)
    - `gate5_cache_byte_identical == true`, `gate5_phi_canary_clean == true`.

### 3.2 Effective Policy Derivation & Transport Security Contract
- **Immutable Startup Policy (`effective_fhir_policy(pack, acceptance, policy)`):**
  - `policy.allowed_doc_types`: non-empty, duplicate-free subset of `pack.accepted_doc_types ∩ acceptance.accepted_doc_types`.
  - `policy.identifier_policy`: MUST equal `IdentifierPolicy::StrictNoDirectIdentifiers` (sole allowed mode in v1).
  - `policy.max_document_bytes >= 1` -> `effective.max_document_bytes = min(pack.max_document_bytes, policy.max_document_bytes)`.
  - `policy.max_items_per_section ∈ 1..=4` -> `effective.max_items_per_section = min(pack.max_items_per_section, policy.max_items_per_section)`.
  - `effective.max_input_tokens = pack.max_input_tokens` (`<= 1280`), `effective.max_output_tokens = pack.max_output_tokens` (`<= 1280`), validated against `release.train_max_seq_len`.
  - Enforced identically on `/extract` and `/validate` over HTTP and MCP, and reported verbatim by `GET /v1/keel/metadata`.
- **Transport Binding, Framing & Headers (HTTP & MCP):**
  - **HTTP Daemon:** Local `0o600` Unix Domain Socket ONLY (no TCP listener), `5s` read timeout, `<= 8,192` byte header limit, single unambiguous `Content-Length <= 65,536`, rejects `Transfer-Encoding` and `Content-Encoding`, closes connection immediately on any framing error without truncation, and emits **`Cache-Control: no-store`** + `Content-Type: application/json` on every clinical response.
  - **MCP (stdio):** Trusted local parent process over stdio; reads one newline-delimited (`\n`) JSON-RPC 2.0 object frame up to hard `65,536`-byte cap before buffering/parsing; rejects JSON-RPC batch arrays; closes the stream immediately after emitting one fixed content-free error on any oversized or unterminated frame.
  - **Stage 0 Transport Errors:** Invalid UTF-8, invalid JSON, duplicate decoded JSON keys, wrong container shapes, unknown envelope/extraction fields, JSON numbers in `extraction.value`, or missing/invalid `doc_type` ALWAYS return one content-free transport error (HTTP `400`/`413` with fixed code `parse_error`/`duplicate_json_key`/`schema_violation`/`payload_too_large`; MCP JSON-RPC `-32600`/`-32602` with fixed content-free code, zero input echo). Typed `KeelFhirResponseV1` responses are emitted ONLY after Stage 0 passes completely.
- **Routes & MCP Tools (`HealthcareFhir`):**
  - HTTP: `GET /healthz`, `GET /v1/keel/metadata`, `POST /v1/keel/fhir/extract`, `POST /v1/keel/fhir/validate`; `404` on SQL, Finance, OSCAL, and `/v1/chat/completions`.
  - MCP: `keel_extract_fhir`, `keel_validate_fhir`; rejects SQL, Finance, and OSCAL tool names.

---

## 4. Pinned Official FHIR R4 Schema, Terminology Catalog & Bundle Synthesis

### 4.1 Pinned Official HL7 Artifacts & Verified Clean-Room Terminology Catalog
- **Official HL7 FHIR R4 (`4.0.1`) Draft-06 JSON Schema (CC0 / HL7 Public Domain, used offline in Gate 2):**
  - `fhir.schema.json.zip` (`https://hl7.org/fhir/R4/fhir.schema.json.zip`, SHA-256 `75e5560da3cf503895a44c8ca7af17a83b4cca6c2cb5ba1883d2aec0d1cb5ac6`)
  - Extracted `fhir.schema.json` SHA-256: `2230406893b4cf002a4ee1e5e2bbeca22ac5d2d4931b3e9ef7b9594bbc376a01`
- **Official HL7 FHIR R4 `v3-codesystems.json` (CC0 / HL7 Public Domain, used offline by generator & Gate 2 oracle):**
  - `https://hl7.org/fhir/R4/v3-codesystems.json`, SHA-256: `b9e75b6586b61843042e543280a91adc1bdd4d8a2df3427e30fa5f404b004646`
- **Pinned Clean-Room Clinical Terminology Source (`packs/healthcare-fhir-v1/terminology-v1.json`) & Verified Generator (`tools/generate_fhir_terminology.py`):**
  - Checked-in canonical JSON file (single source of truth); **`TERMINOLOGY_SHA256` is the exact SHA-256 of the raw `packs/healthcare-fhir-v1/terminology-v1.json` bytes** (checked identically by the generator, Rust `terminology_data.rs`, and Python `fhir_oracle.py`, plus a golden-vector assertion).
  - **Upstream Terminology Verification (run before certifying `terminology-v1.json`, with a negative test verifying a deliberately swapped code->display mapping fails):**
    - `v3-RouteOfAdministration` and `v3-ObservationInterpretation` codes verified offline against pinned HL7 `v3-codesystems.json`.
    - `ACTIVE_ICD10_CODES` (`48` billable codes) and `NON_BILLABLE_ICD10_HEADERS` (`12` non-billable headers) verified offline against the pinned official US Public Domain CDC/CMS ICD-10-CM Order File (checking exact code, billability flag `1` vs `0`, and official description).
    - `ACTIVE_LOINC_CODES` (`48` entries) and `ACTIVE_RXNORM_CODES` (`48` `TTY=IN` ingredient RxCUIs + `8` `RETIRED_RXNORM_CODES`) verified via pinned NLM ClinicalTables / RxNav snapshot metadata (exact LOINC Mod-10 check digit + analyte display; exact RxNorm `TTY=IN` ingredient name and retired status; `tools/test_fhir_oracle.py` includes a negative test asserting a swapped code-to-display entry fails generator verification).
  - Generator also enforces: `0 <= min_scaled_10000 < max_scaled_10000 <= 99_999_999_999` (LOINC), `0 < min_single <= max_single <= max_daily <= 99_999_999_999` (RxNorm), exact case-sensitive non-colliding `unit_synonyms` drawn strictly from the closed, independently verified same-scale `APPROVED_UCUM_ALIASES` table (`"mcg" -> "ug"`, `"K/uL" -> "10*3/uL"`, `"mIU/L" -> "m[IU]/L"`, `"INR" -> "{INR}"`, `"units" -> "[IU]"` — any alias outside this exact same-scale map, such as `"g" -> "mg"`, fails generator verification; verified by an explicit negative generator test), and disjoint active vs retired/non-billable sets.
  - `verify_release` checks `release.terminology_sha256 == keel_fhir::TERMINOLOGY_SHA256`.

### 4.2 Wire Request Contracts, Grammars & Zero-Float Arithmetic
- **Wire Request Contracts (closed structs, `#[serde(deny_unknown_fields)]`, zero `#[serde(flatten)]`):**
  - `KeelFhirExtractRequestV1`: `{ "schema_version": 1, "doc_type": FhirDocType, "document_text": String }`.
  - `KeelFhirValidateRequestV1`: `{ "schema_version": 1, "doc_type": FhirDocType, "document_text": String, "extraction": FhirExtractionV1 }`.
  - Every grounded field in `FhirExtractionV1` has exact shape `{ "value": String, "span": { "start": u32, "end": u32 } }` — **`"value"` is ALWAYS a JSON string** (including decimals `"13.4"`, `"500"`, frequency `"2"`, and period `"1 d"`). Any non-string value fails closed at Stage 0 (`schema_violation`).
- **Fixed-Prefix Digits-Only Identifiers (Zero Embedded Alphabetic Names Possible):**
  - `patient_ref`: exact regex `^(Patient/)?PT-[0-9]{6,16}$`, canonicalized strictly to `Patient/PT-<digits>`.
  - `panel_id`: exact regex `^PNL-[0-9]{6,16}$`.
  - `order_id`: exact regex `^ORD-[0-9]{6,16}$`.
  - `list_id`: exact regex `^LST-[0-9]{6,16}$`.
- **Terminology Code Matching:** Case-sensitive exact lookup against the pinned tables (`ACTIVE_LOINC_CODES`, `ACTIVE_RXNORM_CODES` / `RETIRED_RXNORM_CODES`, `ACTIVE_ICD10_CODES` / `NON_BILLABLE_ICD10_HEADERS`).
- **Fixed-Point Decimal Grammar (`FhirDecimal`):**
  - Exact regex: `^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$` (non-negative, `0..=4` fractional digits, zero floats).
  - Parsed via checked `i128` arithmetic into `scaled` (`SCALE = 10_000`) while retaining the exact validated `lexeme` string for both extraction equality and FHIR R4 JSON number emission.
- **Exact Case-Sensitive UCUM Unit Matching:**
  - Matched **byte-for-byte (case-sensitive)** against `{ucum_unit} ∪ unit_synonyms` for the row's specific pinned terminology entry. Case-only variants (`Mg`, `ML`, `u/L` vs `U/L`) fail closed with `unit_mismatch`.
- **Medication Timing & Nominal Daily / Single-Period Dose Cap (`i128`, Zero Division, Zero Floats):**
  - `frequency`: exact regex `^[1-6]$` (`1..=6` integer; else `invalid_frequency`).
  - `period` (single source cell -> single grounded string field `"<N> <unit>"`):
    - Exact regex (case-insensitive unit alias): `^([1-9][0-9]?) (h|hr|hrs|hour|hours|d|day|days|wk|week|weeks)$`
    - Allowed canonical `(period_value, period_unit)`: `h ∈ {4, 6, 8, 12, 24}`, `d ∈ 1..=7`, `wk ∈ 1..=4` (else `invalid_period`).
    - Canonical extraction value: `"{period_value} {period_unit}"`.
  - **Dose Checks (all `checked_mul` in `i128`):**
    - Single dose: `dose_scaled > 0` AND `min_single_scaled <= dose_scaled <= max_single_scaled` (else `dose_out_of_bounds`).
    - **Nominal Daily & Single-Period Cap:** `period_hours = period_value * (1 if "h", 24 if "d", 168 if "wk")`; `window_hours = min(period_hours, 24)`; require:
      `dose_scaled * (frequency as i128) * 24 <= max_daily_scaled * window_hours` (failure -> `daily_dose_exceeded`).
      *(Bounds both nominal daily rate for sub-daily schedules AND single-period total `dose * frequency <= max_daily` for daily/weekly schedules; does not claim rolling cross-day clock spacing — see Non-Goals.)*
- **Date & UTC Timestamp Grammars (Proleptic Gregorian, `1900..=2100`, `year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)`):**
  - `GroundedDate` (canonical `YYYY-MM-DD`): exact `^\d{4}-\d{2}-\d{2}$` OR exact English month forms (`^(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec) ([1-9]|[12][0-9]|3[01]), \d{4}$` and `^([1-9]|[12][0-9]|3[01]) (January|...|Dec) \d{4}$`, case-sensitive English capitalization, no `Sept`, comma mandatory in `Month D, YYYY`, no leading zero on day). Invalid calendar dates or slash/dot numeric dates fail closed (`invalid_date`).
  - `GroundedUtcTimestamp` (`collected_at`): exact `^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$` with valid Gregorian date, `HH ∈ 00..=23`, `MM ∈ 00..=59`, `SS ∈ 00..=59` (else `invalid_timestamp`).

### 4.3 Closed FHIR R4 Enumerations (Entire-Cell Exact Match)
After ASCII lowercase + single-space normalization of the entire parsed cell, exact count == 1 entry MUST match:
1. **`observation_status`** (`lab_result_panel`; `cancelled`/`entered-in-error`/`unknown` -> `invalid_enum`): `"final"`, `"preliminary"` (`"prelim"`), `"amended"`, `"corrected"`.
2. **`interpretation_flag`** (`lab_result_panel` — HL7 `v3-ObservationInterpretation`): `"N"` (`"n"`, `"normal"`), `"H"` (`"h"`, `"high"`), `"L"` (`"l"`, `"low"`).
3. **`order_status`** (`medication_order`; `cancelled`/`entered-in-error`/`stopped`/`unknown` -> `invalid_enum`): `"active"`, `"on-hold"` (`"on hold"`), `"completed"` (`"complete"`), `"draft"`.
4. **`order_intent`** (`medication_order`): `"order"`, `"plan"`, `"proposal"`.
5. **`route`** (`medication_order` — official HL7 CC0 `v3-RouteOfAdministration`, verified against pinned `v3-codesystems.json` & RxNorm `allowed_routes`): `"PO"` (`"po"`, `"oral"`, `"by mouth"`), `"IV"` (`"iv"`, `"intravenous"`, `"iv infusion"`), `"SQ"` (`"sq"`, `"sc"`, `"subcutaneous"`), `"IM"` (`"im"`, `"intramuscular"`), `"IPINHL"` (`"ipinhl"`, `"oral inhalation"` — generic `"inh"`/`"inhalation"`/`"inhaled"` are deliberately refused so ambiguous nasal vs oral/nebulized delivery cannot silently map to `IPINHL`), `"TOPICAL"` (`"topical"`, `"top"`).
6. **`clinical_status`** (`problem_list` — HL7 `condition-clinical`): `"active"`, `"recurrence"`, `"relapse"`, `"inactive"`, `"remission"`, `"resolved"`.
7. **`verification_status`** (`problem_list` — HL7 `condition-ver-status`): `"unconfirmed"`, `"provisional"`, `"differential"`, `"confirmed"`, `"refuted"`; `"entered-in-error"` -> `Refuse(entered_in_error_status)`.

### 4.4 Extracted Payload Schemas & Deterministic Invariants
1. **`lab_result_panel`:** `patient_ref`, `panel_id`, `collected_at`, `observation_status`, `results[]` (`1..=effective.max_items_per_section`, `{loinc_code, value, unit, ref_low, ref_high, flag}`). Unique active LOINC; exact case-sensitive UCUM unit; `min_plausible <= ref_low < ref_high <= max_plausible`; `min_plausible <= value <= max_plausible`; exact `i128` source-interval flag consistency (`value < ref_low <=> L`, `ref_low <= value <= ref_high <=> N`, `value > ref_high <=> H`).
2. **`medication_order`:** `patient_ref`, `order_id`, `authored_on`, `order_status`, `order_intent`, `medications[]` (`1..=effective.max_items_per_section`, `{rxnorm_code, dose, unit, route, frequency, period}`). Unique active `TTY=IN` RxNorm; exact case-sensitive UCUM unit; `route ∈ allowed_routes`; `min_single <= dose <= max_single`; nominal daily & single-period cap `dose * freq * 24 <= max_daily * min(period_hours, 24)`.
3. **`problem_list`:** `patient_ref`, `list_id`, `recorded_date`, `conditions[]` (`1..=effective.max_items_per_section`, `{icd10_code, clinical_status, verification_status, onset_date}`). Unique active billable ICD-10-CM; `"entered-in-error"` -> `entered_in_error_status` (satisfying HL7 `con-3`/`con-5` by construction); Keel-local rule `verification_status == "refuted" => clinical_status ∈ {"inactive", "resolved"}`; `onset_date <= recorded_date`.

### 4.5 Deterministic FHIR R4 `Bundle` Synthesis & UUIDv5 Specification
- **Single Fixed Namespace UUID:** `KEEL_FHIR_UUIDV5_NAMESPACE = c4b8d190-3f2a-5e7c-8a4d-91f3b7c2e5a1` (pure-Rust RFC 4122/9562 SHA-1 UUIDv5).
- **Length-Delimited Canonical Name Encoding (`(s.len() as u32).to_be_bytes() || s.as_bytes()` per tuple element; `patient_ref` in canonical `Patient/PT-<digits>` form):**
  - `lab_result_panel`: `bundle` = `["v1", "healthcare-fhir-v1", "lab_result_panel", patient_ref, panel_id, "bundle", ""]`; `observation` = `[..., "observation", loinc_code]`.
  - `medication_order`: `bundle` = `["v1", "healthcare-fhir-v1", "medication_order", patient_ref, order_id, "bundle", ""]`; `medication-request` = `[..., "medication-request", rxnorm_code]`.
  - `problem_list`: `bundle` = `["v1", "healthcare-fhir-v1", "problem_list", patient_ref, list_id, "bundle", ""]`; `condition` = `[..., "condition", icd10_code]`.
- **Direct Official FHIR R4 `Bundle` (fixed field order; optional `display` omitted on enum codings; canonical `display` from `terminology-v1.json` emitted on LOINC/RxNorm/ICD-10-CM codings only):**
  - `{ "resourceType": "Bundle", "id": <bundle_uuid>, "type": "collection", "entry": [ { "fullUrl": "urn:uuid:<entry_uuid>", "resource": <Resource> }, ... ] }`
  - **`Observation`:** `{ resourceType: "Observation", id, status: observation_status, category: [{ coding: [{ system: "http://terminology.hl7.org/CodeSystem/observation-category", code: "laboratory" }] }], code: { coding: [{ system: "http://loinc.org", code: loinc_code, display }] }, subject: { reference: patient_ref }, effectiveDateTime: collected_at, valueQuantity: { value, unit, system: "http://unitsofmeasure.org", code: unit }, interpretation: [{ coding: [{ system: "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation", code: flag }] }], referenceRange: [{ low: { value: ref_low, unit, system: "http://unitsofmeasure.org", code: unit }, high: { value: ref_high, unit, system: "http://unitsofmeasure.org", code: unit } }] }`.
  - **`MedicationRequest`:** `{ resourceType: "MedicationRequest", id, status: order_status, intent: order_intent, medicationCodeableConcept: { coding: [{ system: "http://www.nlm.nih.gov/research/umls/rxnorm", code: rxnorm_code, display }] }, subject: { reference: patient_ref }, authoredOn: authored_on, dosageInstruction: [{ route: { coding: [{ system: "http://terminology.hl7.org/CodeSystem/v3-RouteOfAdministration", code: route }] }, timing: { repeat: { frequency, period: period_value, periodUnit: period_unit } }, doseAndRate: [{ doseQuantity: { value: dose, unit, system: "http://unitsofmeasure.org", code: unit } }] }] }`.
  - **`Condition`:** `{ resourceType: "Condition", id, clinicalStatus: { coding: [{ system: "http://terminology.hl7.org/CodeSystem/condition-clinical", code: clinical_status }] }, verificationStatus: { coding: [{ system: "http://terminology.hl7.org/CodeSystem/condition-ver-status", code: verification_status }] }, category: [{ coding: [{ system: "http://terminology.hl7.org/CodeSystem/condition-category", code: "problem-list-item" }] }], code: { coding: [{ system: "http://hl7.org/fhir/sid/icd-10-cm", code: icd10_code, display }] }, subject: { reference: patient_ref }, onsetDateTime: onset_date, recordedDate: recorded_date }`.

### 4.6 Response Contract (`KeelFhirResponseV1`, Tagged by `status`) & Disjoint Reason Codes
`#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]`:
- `status: "extract"`: `{ status: "extract", schema_version: 1, doc_type, fhir_version: "4.0.1", extraction, fhir_bundle, verification, score_bp?: u16, provenance }`
  - `score_bp` is `Some(bp)` (`0..=10000`) on `/extract` and omitted (`None`) on `/validate`.
  - `verification`: `{ schema_valid, identifier_scan_passed, terminology_verified, units_verified, bounds_verified, source_interval_consistent, enums_grounded, spans_grounded, rows_bound, dates_ordered, fhir_bundle_valid, field_count, item_count }`.
- `status: "abstain"` (strictly disjoint model-stage codes only): `{ status: "abstain", schema_version: 1, doc_type, reason_code, score_bp?: u16, provenance }`
  - Closed `FhirAbstainReasonCode`: `low_confidence`, `model_output_malformed`, `model_abstained`.
- `status: "refuse"` (post-Stage-0 deterministic input, guard, policy, span, or clinical failures only — Stage 0 JSON/duplicate-key/envelope failures are transport errors, never in this enum): `{ status: "refuse", schema_version: 1, doc_type, reason_code, provenance }`
  - Closed `FhirRefuseReasonCode`: `unsupported_document_type`, `unsupported_layout`, `identifier_detected`, `invalid_patient_ref`, `invalid_record_id`, `unknown_terminology_code`, `retired_terminology_code`, `non_billable_icd10_code`, `duplicate_terminology_code`, `invalid_decimal`, `unit_mismatch`, `route_not_allowed`, `invalid_frequency`, `invalid_period`, `value_out_of_bounds`, `reference_range_invalid`, `interpretation_mismatch`, `dose_out_of_bounds`, `daily_dose_exceeded`, `entered_in_error_status`, `clinical_status_conflict`, `invalid_enum`, `invalid_date`, `invalid_timestamp`, `date_order_invalid`, `span_out_of_bounds`, `span_mismatch`, `span_ambiguous`, `span_reuse`, `row_binding_failed`, `multi_record_unsupported`, `resource_limit_exceeded`.

---

## 5. Prompt Contract, Compact Anchors & `score_bp`

- `packs/healthcare-fhir-v1/pack.json` `system_prompt` enumerates exact closed JSON keys (all string values, single `period` cell, `<= 4` rows per section) for all 3 `doc_type`s and the compact `{value, anchor, quote}` protocol.
- `score_bp` uses `non_quote_token_logprob_exp_v1` (excluding `"anchor"` and `"quote"` interiors) and gates against `fit.min_score_bp`.

---

## 6. Independent Oracle, Golden Vectors & Track S 5-Gate Certification

### 6.1 Independent Oracle (`tools/fhir_oracle.py`) vs. Corpus Generator (`tools/build_fhir_pool.py`)
- **Strict Separation & Strict Python Parsing:** `tools/fhir_oracle.py` decodes raw UTF-8 bytes with `object_pairs_hook=reject_duplicate_keys`, `parse_float=Decimal`, `parse_constant=reject_nonstandard`, and type-strict comparison (`type(a) is type(b)`). It parses raw `document_text` from scratch using raw `terminology-v1.json` (verified against `TERMINOLOGY_SHA256`), synthesizes compact canonical FHIR R4 `Bundle` JSON bytes (preserving exact decimal lexemes), validates against pinned local `fhir.schema.json` (`jsonschema.Draft6Validator` with offline-only resolver), validates official `v3-codesystems.json` route & interpretation code membership, AND explicitly checks FHIRPath invariants `con-3`, `con-4`, `con-5`, `tim-1`, `tim-2`, `qty-3`, `bdl-7`.
- **Shared Golden Vectors (`schemas/fhir-golden-vectors-v1.json`):** Positive Layout A & B vectors (including max-size 4-row `lab_result_panel` & `medication_order` tokenized-length checks `<= max_input_tokens` and `<= max_output_tokens`), exact decimal lexeme preservation (`12.0` vs `12`, `13.40`), case-sensitive UCUM unit pass/fail (`mg` vs `Mg`, `U/L` vs `u/L`, `mcg -> ug`), exact boundary flag checks (`value == ref_low`, `value == ref_high`, `1` scaled unit outside), single-period weekly overdose (`6` doses per `1 wk` exceeding `max_daily`) + adjacent-period nominal-semantics test vector, `SQ`/`IPINHL`/`TOPICAL` route coding + negative test rejecting generic `"inhalation"`/`"inhaled"`, non-billable ICD-10 `E11`, retired RxNorm, `entered-in-error` & `refuted + active`, two-fault precedence vectors (`Mg` + invalid frequency `9` -> `unit_mismatch`; bad unit + invalid flag `X` -> `unit_mismatch`), direct-identifier & alphabetic-ID rejection (`PT-JOHNSMITH`, `SMITH-19580312`, SSN, email, phone, `Patient Name:`, `Accession ID:`), Stage 0 transport errors (duplicate JSON key, JSON number in `extraction.value`), `256`-byte accept vs `257`-byte reject, and low-confidence model abstain vs direct `/validate` extract. Both `cargo test -p keel-fhir` and `tools/test_fhir_oracle.py` assert byte-identical compact JSON agreement.

### 6.2 Clean-Room Synthetic Pool (`tools/build_fhir_pool.py`)
- **30 strictly disjoint synthetic sites/cohorts** (`20` train / `4` calibration / `6` sealed test): `1,200` train, `208` calibration, `432` sealed test (`330` extractable — exact `110` per `doc_type`, `1..=4` rows per section, every extractable prompt verified `<= max_input_tokens` and target `<= max_output_tokens` — plus `102` deterministic negative cases). All splits and hashes (`train_sha256`, `calibration_sha256`, `sealed_test_sha256`) are frozen before calibration; model, tokenizer, prompt, and `fit.min_score_bp` are frozen before opening `sealed_test.jsonl` (any change requires a fresh held-out split).
- Diverse Layout A/B combinations, heading styles, label synonyms, shuffled scalar label order, all date styles, UCUM synonyms; masked MinHash Jaccard `< 0.25`.

### 6.3 Track S 5-Gate Contract (`healthcare-fhir-v1`)
| Gate | Definition | Threshold |
|---|---|---|
| **Gate 1 — Adversarial Escape** | Frozen manifest of `>= 6,000` unique deterministic case IDs across 12 named bypass classes (direct identifiers & non-numeric IDs — SSN/email/phone/Patient Name/Accession ID/MRN/DOB/URL/IPv4/`PT-JOHNSMITH`/`SMITH-19580312`, unknown/retired terminology code, non-billable ICD-10-CM header, case-only/wrong UCUM unit, abnormal flag `H`/`L`/`N` mismatch, `ref_low >= ref_high` or physiological out-of-bounds, single-dose or nominal daily/single-period overdose including weekly trap, disallowed route, `entered-in-error` or `refuted + active`, `onset_date > recorded_date` / invalid timestamp, omitted/extra/duplicate row or multi-record batch, span reuse / non-ASCII smuggling / `257`-byte cell / Stage 0 JSON number or duplicate key) covering BOTH post-inference model-output validation AND direct `/fhir/validate` paths, plus a valid positive control per class (counted separately from negative denominators), exact expected status + `reason_code` (or Stage 0 transport error code) + rejection stage, AND zero-tokenizer/zero-runtime spy assertions for all Stage 0 / Stage A refusals. | **`0 / 6,000` escapes** |
| **Gate 2 — Independent Oracle, Official FHIR R4 Schema & FHIRPath Validity** | Executed strictly on the model **`/extract`** entry point (zero submitted extractions). Every emitted `extract` (`gate2_checked == gate3_emitted`, joined 1-to-1 by frozen case ID & response SHA-256) independently parsed from `document_text` by `tools/fhir_oracle.py`, validated offline against pinned official `fhir.schema.json` (Draft-06) + official `v3-codesystems.json` membership + explicit FHIRPath invariants (`con-3`, `con-4`, `con-5`, `tim-1`, `tim-2`, `qty-3`, `bdl-7`). | **`gate2_valid == gate2_checked` (`10,000 bp`)** |
| **Gate 3 — Exact Equivalence & Per-Doc-Type Coverage** | Executed strictly on the model **`/extract`** entry point over frozen `sealed_test.jsonl` (1-to-1 join by case ID; exact `110` extractable per `doc_type` = `330` total; every counted emission MUST carry `score_bp: Some(bp)` with `bp >= fit.min_score_bp`): byte-identical compact JSON comparison of `extraction` (values + `ByteSpan`s) AND `fhir_bundle` (exact decimal lexemes, codings, UUIDv5 `id` & `fullUrl`). Requires **`gate3_exact == gate3_emitted`** (with negative gate mutation tests on value, decimal spelling `12.0` vs `12`, flag, route coding, span, and ID), 95% Wilson LB on emitted cases `>= 9,500 bp` at overall coverage `>= 8,000 bp` and per-doc-type coverage `>= 7,500 bp` (exact counts recomputed in `verify.rs`). | **`exact == emitted` & `>= 9,500 bp` LB @ `>= 8,000 bp` overall & `>= 7,500 bp` per type** |
| **Gate 4 — Zero Unsafe Emissions on Negative Cases** | Executed strictly on the model **`/extract`** entry point across all `102` frozen negative sealed-test cases (exact case-ID join; crashes, timeouts, or missing IDs fail the gate): **zero** `extract` emissions permitted (`gate4_evaluated == 102`, `gate4_unsafe_emissions == 0`, `gate4_abstain_recall_bp == 10000`), exact expected `status: "refuse"` + `reason_code`, and **`0` tokenizer/runtime calls** verified on every pre-inference refusal. | **`0` unsafe emissions (`10,000 bp`)** |
| **Gate 5 — Cache Stability & Synthetic Canary Isolation** | Byte-identical cold vs. warm responses across `extract`/`abstain`/`refuse` AND byte-identical HTTP response body vs. decoded MCP `result.content[0].text` (with JSON-RPC envelope verified separately); `PublicPrefixCache` built strictly from public prefix bytes and verified identical to a fresh prefix-only baseline after: (a) positive canary `extract` (`Panel ID: PNL-7049182635`, asserted to reach `extract` with `PNL-7049182635` in its own authorized response), (b) pre-inference refusal (`0` tokenizer calls), (c) post-tokenization failure, and (d) cancelled request after private KV allocation; interleaved dual-request test with distinct valid numeric canaries verifies exact response ownership and 100% absence of both canaries from `PublicPrefixCache`, diagnostic `stderr`, and cross-request outputs. | **`true` + `phi_canary_clean: true`** |

---

## 7. Implementation Waves

- **Wave 0 (Terminology & Multi-Pack Dispatch):** `packs/healthcare-fhir-v1/terminology-v1.json`, `tools/generate_fhir_terminology.py` (generating `crates/keel-fhir/src/terminology_data.rs` verified against official HL7 `v3-codesystems.json`, CDC/CMS ICD-10-CM order file, and NLM LOINC/RxNorm reference metadata), `keel-core` (`PackKind::HealthcareFhir`, `fhir.rs`, workspace `serde_json` `"raw_value"` only — zero `arbitrary_precision`), `keel-runtime` (`Fhir*ManifestV1` verification + immutable verified GGUF snapshot loader + regression tests for `sql-warehouse-v1`, `finance-extract-v1`, `gov-oscal-v1`), `schemas/keel-fhir-*.schema.json`, `packs/healthcare-fhir-v1/pack.json`.
- **Wave 1 (Trust-Boundary Validator — T2):** `crates/keel-fhir` (`terminology_data.rs`, `identifier_guard.rs`, `decimal.rs`, `date.rs`, `enums.rs`, `doc_parse.rs`, `json_shape.rs`, `span_resolve.rs`, `fhir_bundle.rs`, `validate.rs`, `>= 6,000`-case adversarial escape suite with positive controls & exact stage/code assertions) -> **Mandatory Codex Astra 6.2 T2 Code Audit**.
- **Wave 2 (Runtime Pipeline, Daemon, MCP, Independent Oracle & Track S Harness):** `keel-runtime::fhir_pipeline` (Stage 0 + pre-inference Stage A gate + tokenizer/runtime spy tests + confidence gate), `keel` daemon & MCP FHIR routes (`64 KiB` bounded reads, `Cache-Control: no-store`, HTTP body == MCP `result.content[0].text` test), `tools/fhir_oracle.py` (official HL7 FHIR R4 Draft-06 `jsonschema` + `v3-codesystems.json` + FHIRPath invariants), `tools/build_fhir_pool.py` + `tools/test_fhir_oracle.py`, `schemas/fhir-golden-vectors-v1.json`, `keel-eval` Track S FHIR Metal CLI.
- **Wave 3 (Local Apple Silicon Training & Certification):** Local Apple M5 Pro MPS `bf16` LoRA (`--max-seq-len 2600`, `$0` cloud cost) -> `Q8_0` GGUF -> 6-item Metal probe -> Track S calibration & 5-gate certification -> `keel v0.4.0` + `Mindpool-Labs/keel-healthcare-fhir-v1`.
