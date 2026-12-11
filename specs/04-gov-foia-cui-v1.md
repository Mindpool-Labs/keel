# Spec 04: `gov-foia-cui-v1` — Deterministic FOIA Exemption & NARA CUI Redaction Triage Pack

- **Status:** Approved — Ready for Implementation
- **Target Repo:** `keel` (`dev` branch, target release `v0.5.0`)
- **Base Model:** `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (ungated, US-origin, pure Apache-2.0, `Q8_0` GGUF)
- **Compatibility:** 100% byte-identical backward compatibility with all four shipped packs — `sql-warehouse-v1` (`v0.1.0`, `keel-grammar 0.1.0`), `finance-extract-v1` (`v0.2.0`, `keel-finance 0.1.0`), `gov-oscal-v1` (`v0.3.0`, `keel-oscal 0.1.0`), and `healthcare-fhir-v1` (`v0.4.0`, `keel-fhir 0.1.0`) — across manifests, wire contracts, HTTP routes, MCP tools, and `keel verify`.

---

## 1. Goals & Non-Goals

### Goals
1. **Extend Keel Multi-Pack Dispatch to `PackKind::GovFoiaCui`:** Add `"gov-foia-cui-v1" => Some(PackKind::GovFoiaCui)` to the closed `pack_id -> PackKind` table in `keel-core`, with kind-dispatched manifests, policies, cryptographic verification, daemon routes, and MCP tools.
2. **Ship `gov-foia-cui-v1` (`crates/keel-foia`):** A local, deterministic-validator-gated FOIA (5 U.S.C. § 552(b)(1)–(b)(9)) exemption review, NARA CUI (32 CFR Part 2002) classification/banner check, and line-level redaction-boundary triage pack for **single-artifact structured triage records**:
   - **`foia_exemption_review`** — Structured FOIA exemption review table -> canonical `FoiaCuiTriagePackageV1` with pinned statutory 5 U.S.C. § 552(b) exemption codes (`(b)(1)` through `(b)(9)` including mandatory `(b)(7)(A)–(F)` sub-clauses), pinned 24-category NARA CUI Registry codes (plus explicit `"NONE"` sentinel for non-CUI rows), Keel-local privacy-exemption floor (`pii_class != "none"` requires `(b)(6)` or `(b)(7)(C)` and `redact` or `withhold`), `(b)(1)` non-CUI tracking separation, and normative `overall_disposition` consistency.
   - **`cui_marking_triage`** — Structured NARA CUI (32 CFR Part 2002) category, banner, and Limited Dissemination Control (LDC) triage record -> canonical `FoiaCuiTriagePackageV1` enforcing the **Keel strict NARA CUI banner profile** (`CUI` prefix, Specified `SP-` categories alphabetized before Basic categories per NARA CUI Marking Handbook v1.1, bidirectional `SP-` equality with `Markings` rows, mutual-exclusion LDC checks, pinned Basic/Specified Registry authority flags, and `review_date <= decontrol_date`).
   - **`redaction_boundary_triage`** — Structured line-level FOIA/CUI redaction-boundary & segregability triage table -> canonical `FoiaCuiTriagePackageV1` with inclusive, pairwise-disjoint `[start_line, end_line]` intervals, explicit `"NONE"` exemption sentinel required for `release` rows, mandatory `escalate_human` + `requires_human_review` whenever any row has `boundary_clarity == "ambiguous"`, and total normative `segregability_status` consistency.
3. **Pre-Inference Classified-Marking Guard, Raw-PII Guard & Complete Deterministic Input Gate (`keel-foia`):**
   - Runs **strictly before** tokenization or model inference on BOTH `/validate` and `/extract`.
   - **Stage-by-Stage Call Budget (verified by request-scoped tokenizer and runtime spies):**
     - **Stage 0 (Transport/Envelope) failure:** `0` tokenizer calls, `0` inference calls.
     - **Stage A (Pre-Inference Input Gate) failure:** `0` tokenizer calls, `0` inference calls.
     - **Direct `/validate` (`Stage B1`, success or failure):** `0` tokenizer calls, `0` inference calls.
     - **Model `/extract` input-token overflow (`> max_input_tokens`):** tokenizer called, `0` inference calls (`Refuse(resource_limit_exceeded)`).
     - **Model `/extract` post-inference (`Stage B2`):** tokenizer + inference called (startup `PublicPrefixCache` construction is accounted separately from per-request counters).
4. **Single Deterministic Decision Function (Identical Precedence Across HTTP & MCP):**
   - **Stage 0 — Transport & Envelope Gate (owns the very first decode of raw UTF-8 bytes on BOTH HTTP and MCP stdio; any failure returns one content-free transport error — HTTP `400`/`413` or MCP JSON-RPC `-32600`/`-32602` with `id: null` on unparseable/invalid frames, fixed error code, zero input echo, and zero tokenizer/runtime calls):**
     - Bounded frame read (`<= 65,536` bytes), strict single-pass UTF-8 & JSON parsing rejecting duplicate decoded keys at every nesting depth (including JSON-RPC wrapper, `params`, `params.arguments`, `extraction`, and `span`), positional array struct decoding, and trailing non-whitespace.
     - On MCP stdio, JSON-RPC method/tool selection (`initialize`, `notifications/initialized`, `tools/list`, `tools/call`) dispatches strictly from that already-verified decoded object (`notifications/initialized` accepted with no reply); FOIA argument schema checks (unknown envelope/extraction keys, non-string `extraction.*.value`, non-integer `span.{start,end}`, missing/invalid `doc_type` or `schema_version != 1`) apply strictly to `keel_extract_foia` and `keel_validate_foia` (and HTTP `/v1/keel/foia/{extract,validate}`), preserving valid MCP `initialize` -> `notifications/initialized` -> `tools/list` handshakes.
   - **Stage A — Typed Pre-Inference Input Gate (runs identically on `/extract` and `/validate` after Stage 0 succeeds; first failure wins and returns typed `KeelFoiaResponseV1 { status: "refuse", reason_code }` with zero tokenizer/runtime calls):**
     1. Effective policy checks: `doc_type` not in `effective.allowed_doc_types` -> `unsupported_document_type`; `document_text.len() > effective.max_document_bytes` -> `resource_limit_exceeded`.
     2. Whole-document ASCII character guard (`unsupported_layout`).
     3. Whole-document classified-marking guard (`classified_marking_detected`).
     4. Whole-document raw-PII guard (`raw_pii_detected`).
     5. Structural layout, heading, column-header, row-count (`0` -> `row_binding_failed`; `> effective.max_items_per_section` -> `resource_limit_exceeded`), and cell-byte-cap (`> 256` -> `resource_limit_exceeded`) parse (`unsupported_layout`, `multi_record_unsupported`, `row_binding_failed`, `resource_limit_exceeded`).
     6. Scalars checked in exact per-`doc_type` fixed order:
        - **`foia_exemption_review`:** `case_id` (`invalid_case_id`) -> `document_id` (`invalid_document_id`) -> `agency_code` (`unknown_agency_code`) -> `review_date` (`invalid_date`) -> `overall_disposition` (`invalid_enum`).
        - **`cui_marking_triage`:** `record_id` (`invalid_record_id`) -> `agency_code` (`unknown_agency_code`) -> `designation_level` (`invalid_enum`) -> `banner_marking` (`invalid_cui_banner`) -> `review_date` (`invalid_date`) -> `decontrol_date` (`invalid_date`).
        - **`redaction_boundary_triage`:** `case_id` (`invalid_case_id`) -> `document_id` (`invalid_document_id`) -> `agency_code` (`unknown_agency_code`) -> `review_date` (`invalid_date`) -> `segregability_status` (`invalid_enum`).
     7. Section rows checked in exact source order using the exact per-`doc_type` ordered checklist:
        - **`foia_exemption_review`:** (a) per-column left-to-right: col 1 `item_id` (`invalid_item_id`) -> col 2 `exemption_code` (`invalid_exemption_code`) -> col 3 `cui_category` (`unknown_cui_category`) -> col 4 `pii_class` (`invalid_enum`) -> col 5 `action` (`invalid_enum`) -> col 6 `page_ref` (`invalid_page_ref`); (b) cross-column row invariants: `exemption_cui_conflict` -> `pii_floor_violation`.
        - **`cui_marking_triage`:** (a) per-column left-to-right: col 1 `portion_id` (`invalid_item_id`) -> col 2 `cui_category` (`unknown_cui_category`) -> col 3 `authority_type` (`invalid_enum`) -> col 4 `ldc` (`unknown_ldc`) -> col 5 `redaction_action` (`invalid_enum`); (b) cross-column row invariant: `cui_authority_conflict`.
        - **`redaction_boundary_triage`:** (a) per-column left-to-right: col 1 `segment_id` (`invalid_item_id`) -> col 2 `start_line` (`invalid_line_range`) -> col 3 `end_line` (`invalid_line_range`) -> col 4 `exemption_code` (`invalid_exemption_code`) -> col 5 `boundary_clarity` (`invalid_enum`) -> col 6 `disposition` (`invalid_enum`); (b) cross-column row invariants: `invalid_line_range` (`start_line > end_line`) -> `ambiguous_boundary_unhandled` -> `disposition_conflict`.
     8. Cross-row uniqueness, authority-agreement & interval checks: duplicate `item_id`/`portion_id`/`segment_id` (`duplicate_item_id`), conflicting `authority_type` across rows sharing a `cui_category` (`cui_authority_conflict`), overlapping inclusive `[start_line, end_line]` intervals (`overlapping_redaction_boundary`).
     9. Document-level cross-field checks (in exact order):
        - `cui_marking_triage`: `cui_banner_mismatch` (exact banner-vs-rows category set, bidirectional `SP-` equality, `designation_level` agreement, LDC set & mutual-exclusion agreement) -> `date_order_invalid` (`review_date > decontrol_date`).
        - `foia_exemption_review` / `redaction_boundary_triage`: `disposition_conflict` (`overall_disposition` / `segregability_status` vs rows).
   - **Stage B1 — Direct `/v1/keel/foia/validate` (and MCP `keel_validate_foia`):**
     1. Run Stage 0 + Stage A -> produces one unique `ParsedFoiaDocument`.
     2. Verify `submitted.extraction` matches `ParsedFoiaDocument` using the exact mismatch table in §2.4 (failure -> `status: "refuse"` with exact code).
     3. Synthesize canonical `FoiaCuiTriagePackageV1` (`triage_package`) and return `status: "extract"` with `score_bp` omitted (`None`).
   - **Stage B2 — Model `/v1/keel/foia/extract` (and MCP `keel_extract_foia`):**
     1. Run Stage 0 + Stage A -> produces one unique `ParsedFoiaDocument` (`0` tokenizer/runtime calls on failure).
     2. Render prompt strictly from authenticated static prefix + request-local suffix, verify total token count `<= pack.max_input_tokens` (failure -> `status: "refuse", reason_code: "resource_limit_exceeded"`), and run greedy model inference (`temperature = 0.0`, hard cap `<= pack.max_output_tokens`, `non_quote_token_logprob_exp_v1`).
     3. Parse raw model bytes through the strict duplicate-key/object-shape JSON guard:
        - Malformed JSON / wrong shape -> `status: "abstain", reason_code: "model_output_malformed"`.
        - Explicit model abstain object -> discard model free text and return `status: "abstain", reason_code: "model_abstained"`.
     4. Resolve every `{value, anchor, quote}` against `document_text` (`anchor` unique `<= 512` bytes; `quote` unique inside `anchor` `<= 256` bytes), verify exact equality with `ParsedFoiaDocument` per §2.4, and synthesize `triage_package` (any failure -> `status: "refuse"` with exact code; never `extract`).
     5. Enforce mandatory calibrated confidence gate: validate finite score inputs before integer conversion, require `score_bp ∈ 0..=10000`, and if missing/uncomputable or `score_bp < fit.min_score_bp` -> return `status: "abstain", reason_code: "low_confidence"` EVEN WHEN Steps 1–4 passed.
     6. Only when Steps 1–5 all pass -> return `status: "extract"` with `score_bp: Some(bp)` and deterministic `triage_package`.
5. **Track S 5-Gate Certification (`passed: true`):** Independently verified by `tools/foia_oracle.py` against the pinned Draft-07 `schemas/keel-foia-triage-package-v1.schema.json` and pinned US Public Domain catalog (`packs/gov-foia-cui-v1/catalog-v1.json`), trained locally on Apple Silicon (`$0` cloud cost) using **fixed-column structural anchors from Day 1**.

### Non-Goals & Scope Disclaimers
- **Not Legal Advice or an Agency FOIA Determination:** `gov-foia-cui-v1` assists local FOIA exemption review, NARA CUI marking consistency checking, and line-level redaction boundary triage; it is **not** legal advice, does **not** issue binding agency FOIA determinations or judicial Vaughn Indices, and does **not** replace human FOIA Public Liaison, General Counsel, or Original Classification Authority review.
- **Not Authorized for Classified National Security Information (E.O. 13526):** Inputs carrying classified security markings (`TOP SECRET`, `TS//SCI`, `TS//`, `S//`, `C//`, `SECRET`, `CONFIDENTIAL`, `SCI`, `SAP`, `RD`, `FRD`, `RESTRICTED DATA`, `FORMERLY RESTRICTED DATA`, `ORCON`, etc.) are refused fail-closed at Stage A (`classified_marking_detected`). In `foia_exemption_review`, `(b)(1)` rows record only an unclassified withhold/refer tracking decision (`cui_category == "NONE"`); classified document content is strictly out of scope. `gov-foia-cui-v1` does **not** confer FedRAMP, CMMC, NARA, or agency ATO certification.
- **Opaque Surrogate IDs & Narrow Scope of `raw_pii_guard_passed`:** `raw_pii_guard_passed` proves ONLY that no formatted raw-PII pattern (SSN `###-##-####`, email, US phone/fax, ZIP+4, URI/IPv4) or forbidden direct-PII scalar label matched the deterministic Stage A guard; it cannot distinguish an arbitrary 9-digit surrogate document ID from an unformatted personal identifier. Operators MUST supply opaque system-assigned surrogate IDs (`FOIA-...`, `DOC-...`, `CUI-...`) with any identity mapping kept strictly outside Keel. Deterministic UUIDv5s derived from case/document/record IDs are sensitive linkable data (zero disk persistence, zero logging).
- **Keel-Local v1 Policy Narrowings:**
  - **Single exemption per row & Keel-local privacy-exemption floor:** v1 accepts one statutory exemption per row (combined citations like `(b)(6), (b)(7)(C)` and `(b)(3)` companion statute citations are out of scope for v1). Whenever `pii_class != "none"`, Keel enforces a strict local policy requiring `(b)(6)` or `(b)(7)(C)` and `action ∈ {"redact", "withhold"}` (cases relying solely on `(b)(3)` tax secrecy, `(b)(7)(D)`, or `(b)(7)(F)` for PII rows should be handled outside this v1 profile).
  - **Keel strict NARA CUI banner profile:** Requires the `"CUI"` banner prefix (not `"CONTROLLED"`), requires every Basic category in `Markings` to appear in `banner_marking`, requires mandatory `decontrol_date` (optional under 32 CFR Part 2002), and supports a closed 5-entry NARA LDC subset (`NOFORN`, `FED ONLY`, `FEDCON`, `NOCON`, `DL ONLY`) plus the Keel `"NONE"` row placeholder (`REL TO`, `RELIDO`, `DISPLAY ONLY`, and Attorney LDCs are out of scope for v1). Beyond NARA's `DL ONLY` superseding rule, the `FED ONLY`+`FEDCON` and `FEDCON`+`NOCON` exclusions are Keel-local fail-closed narrowings.
  - **Line-level boundary triage:** `redaction_boundary_triage` operates on inclusive line intervals `[start_line, end_line]` only and carries no `pii_class` column (thus it enforces `raw_pii_guard_passed` on input bytes, while `privacy_exemption_floor_passed` applies only to `foia_exemption_review`).
- No FOIA portal / eFOIAXpress / SharePoint network connectors, no PDF/DOCX/OCR pixel redaction, no multi-record batches, no free-form legal prose, and no probabilistic/LLM-as-a-judge verification on the online path.

---

## 2. Hard Trust Boundaries (Fail-Closed)

### 2.1 Zero Network, Zero Credentials, Zero Persistence & Typed Log Allowlist
- `keel` makes zero outbound network calls, holds zero agency/FOIA credentials, and never writes `document_text`, quotes, anchors, case/document/record IDs, or `triage_package`s to disk, logs, or shared caches. *(Host OS controls — disabling core dumps, encrypted swap, and filesystem permissions — remain operator responsibilities.)*
- **`PublicPrefixCache` Construction & Isolation:** Built strictly from authenticated public `pack.system_prompt` bytes (bound to `release_sha256`, `tokenizer_sha256`, `system_prompt_sha256`) and frozen immutably before any request arrives. Request tokenization tokenizes the request-local suffix separately into strictly request-owned mutable KV state. On completion, error, or cancellation, the worker waits for outstanding inference work to finish and drops all request-owned mutable state before returning to the pool; if any backend cannot enforce this strict public/private split, shared prefix caching MUST be disabled.
- **Typed Enum-Only Diagnostic Log Allowlist (`stderr`) & Zero-Echo Transport Errors:**
  - Across the daemon, MCP stdio handler, model backend, panic/error mappers, and transport layers, every parser/runtime error is mapped to a fixed static enum code **before** formatting.
  - Diagnostic `stderr` logs emit ONLY fixed enum variants and bounded integers: `event_code`, `pack_id`, `doc_type` (fixed sentinel `"unparsed"` if Stage 0 failed), `status`, `reason_code`, `score_bp`, `field_count`, `item_count`. Never emit `document_text`, raw `doc_type` strings, IDs, quotes, banners, codes, parser error excerpts, or file paths.
  - On any unparseable or invalid MCP JSON-RPC frame (Stage 0 failure), emit `{ "jsonrpc": "2.0", "id": null, "error": { "code": -32600 | -32602, "message": "<fixed_code>" } }` (never echoing caller-controlled `id` or raw text).
  - `provenance` is constructed strictly from verified startup state (`pack_id`, `quantization`, `release_sha256`, `acceptance_sha256`, `fit_sha256`, `catalog_sha256`, `package_schema_sha256`) — zero caller data.

### 2.2 Pure Safe Rust, Zero Panics, Zero Floats (`crates/keel-foia`)
- `crates/keel-foia/src/lib.rs` enforces `#![forbid(unsafe_code)]`, `#![deny(clippy::float_arithmetic, clippy::indexing_slicing, clippy::arithmetic_side_effects, clippy::unwrap_used, clippy::expect_used, clippy::panic)]`, and `crates/keel-foia/clippy.toml` sets `disallowed-types = ["f32", "f64"]`.
- `crates/keel-foia/Cargo.toml` pins `version = "0.1.0"` explicitly (independent of workspace bumps).
- `FoiaPackManifestV1` (which includes `temperature: f64` validated `== 0.0`) lives in `keel-runtime` alongside prior pack manifests, keeping `keel-foia` 100% float-free.
- Workspace `serde_json` remains `"raw_value"` ONLY; **`arbitrary_precision` is explicitly forbidden anywhere in the workspace**.
- `scripts/check-repo.sh` is extended to assert: (1) zero `arbitrary_precision` in workspace `Cargo.toml`/`Cargo.lock`, (2) `KEEL_FOIA_VERSION` matches `crates/keel-foia/Cargo.toml`, (3) `CATALOG_SHA256` matches raw `packs/gov-foia-cui-v1/catalog-v1.json` bytes, (4) `PACKAGE_SCHEMA_SHA256` matches raw `schemas/keel-foia-triage-package-v1.schema.json` bytes, and (5) `crates/keel-foia` carries `#![forbid(unsafe_code)]` and `disallowed-types = ["f32", "f64"]`.
- HTTP responses serialize `KeelFoiaResponseV1` directly to compact UTF-8 JSON bytes (`serde_json::to_string`), and MCP `tools/call` embeds that exact compact UTF-8 JSON string inside `result.content[0].text` without routing through `serde_json::Value`. A transport test asserts byte-for-byte equality between the HTTP body and decoded MCP `result.content[0].text`.

### 2.3 Pinned External Trust Root & Immutable Verified-Byte Loading
- Operator MUST supply `--pinned-acceptance-sha256 <64-hex>` externally. `verify_release` verifies every digest edge and repeated cross-manifest field (`pack_id`, `pack_kind`, `quantization`, `foia_cui_spec_version`, `catalog_sha256`, `package_schema_sha256`, `release_sha256`, `fit_sha256`, `weights_sha256`, `pool_sha256`, `accepted_doc_types`, `keel_foia_version == KEEL_FOIA_VERSION`, `oracle_version`) before loading weights:
  ```text
  external --pinned-acceptance-sha256
    -> acceptance.json (passed == true, all 5 gates, exact v1 pool counts & Wilson/coverage recomputed,
                        catalog_sha256 == CATALOG_SHA256, package_schema_sha256 == PACKAGE_SCHEMA_SHA256)
    -> fit.json (release_sha256, score_bp_method == pack.score_bp_method, min_score_bp in 1..=10000)
    -> release.json (keel_foia_version == "0.1.0", foia_cui_spec_version == "32-cfr-2002-foia-v1",
                     catalog_sha256 == CATALOG_SHA256, package_schema_sha256 == PACKAGE_SCHEMA_SHA256,
                     train_max_seq_len >= max_input+max_output,
                     weights/pack/config/tokenizer digests)
    -> fixed bundle-relative regular files in release_dir (zero unlisted files, zero symlinks, zero role aliases)
  ```
- **Immutable Read-Once Verified Backing Snapshot (All Release Roles):** Manifests (`acceptance.json`, `fit.json`, `release.json`), `pack.json`, `config.json`, `tokenizer.json`, and `model.gguf` are each opened once via `read_checked_file` (rejecting symlinks and non-regular files, bounded by declared/max byte cap), read into an immutable owned `Vec<u8>`, hashed once, and parsed/loaded strictly from those verified in-memory bytes (`std::io::Cursor<&[u8]>` for GGUF). A unit test mutates a file on disk between verification and loading and proves only verified snapshot bytes are consumed.
- **Strict Single-Pass JSON Guard on Every Ingress:** Every JSON input — manifests, policy file, HTTP body, MCP raw JSON-RPC frame & `params.arguments`, raw model output, and Python oracle input — runs one bounded pass over original UTF-8 bytes rejecting invalid UTF-8, duplicate **decoded** JSON keys at every depth (`keel_core::json_guard`), positional array struct decoding (`json_shape.rs`), unknown fields (`#[serde(deny_unknown_fields)]`, zero `#[serde(flatten)]`), nesting depth `> 32`, and trailing non-whitespace bytes.

### 2.4 Whole-Document ASCII Discipline, Classified-Marking Guard, Raw-PII Guard & Closed Structural Grammar (`keel-foia::doc_parse`)
- **Whole-Document Character Guard (one single byte scan over 100% of `document_text` before guards & parsing):**
  - Accepts ONLY printable ASCII (`0x20..=0x7E`), LF (`0x0A`), and complete CRLF pairs (`0x0D 0x0A`).
  - Rejects bare CR (`0x0D` not immediately followed by `0x0A`), tabs (`0x09`), any other control byte `< 0x20`, `0x7F`, or any non-ASCII byte `>= 0x80` immediately with `Refuse(unsupported_layout)`.
  - Byte spans (`ByteSpan { start, end }`) ALWAYS refer to exact half-open byte offsets in the original decoded `document_text` (verified by both LF and CRLF golden vectors).
  - Common cell length limit: `MAX_CELL_BYTES = 256` bytes per trimmed scalar value and section cell (`1..=256`; `> 256` -> `Refuse(resource_limit_exceeded)`).
- **Whole-Document Classified-Marking Guard (`classified_guard`, runs over 100% of verified ASCII bytes before `pii_guard` & parsing):**
  Fails closed with `Refuse(classified_marking_detected)` if ANY line or substring in `document_text` matches (case-insensitive ASCII):
  1. **Multi-word classified phrases** (bounded by `^|[^A-Za-z0-9]` on left and `$|[^A-Za-z0-9]` on right): `top secret`, `restricted data`, `formerly restricted data`.
  2. **Slash-delimited classified prefixes/components:**
     - Prefixes (bounded by `^|[^A-Za-z0-9]` on left): `ts//`, `ts/sci`, `s//`, `c//`, `secret//`, `confidential//`.
     - Slash-preceded components (immediately preceded by `/` — covering both `/<tok>` and `//<tok>` — and bounded on right by `$|[^A-Za-z0-9]`): `/sci`, `/sap`, `/tk`, `/si`, `/hcs`, `/orcon`, `/imcon`, `/frd`, `/rd`, `/cnwdi`, `/nato`, `/fgi`.
  3. **Standalone classified level/caveat tokens** (bounded by `^|[^A-Za-z0-9]` on left and `$|[^A-Za-z0-9]` on right): `ts`, `secret`, `confidential`, `sci`, `sap`, `rd`, `frd`, `orcon`, `cnwdi`, `hcs`, `imcon`.
  *(Explicitly does NOT match parenthesized single-letter tokens `(c)` or `(s)` so FOIA `(b)(7)(C)` is unaffected; does NOT ban `NOFORN` globally because `NOFORN` is an official NARA CUI LDC allowed in `cui_marking_triage`, while `SECRET//NOFORN`, `TS//NOFORN`, `S//NF` are all caught by rules 1–3. Unit tests verify zero false positives across all 32 agencies, 14 exemptions, 24 CUI categories, 5 LDCs, all enums, and valid `CUI//...//NOFORN` documents.)*
- **Whole-Document Raw-PII Guard (`pii_guard`, runs over 100% of verified ASCII bytes after `classified_guard`):**
  Fails closed with `Refuse(raw_pii_detected)` if ANY line or substring in `document_text` matches:
  1. Any scalar label (trimmed, ASCII case-insensitive, before first `:`) in the forbidden direct-PII label set: `name`, `full name`, `first name`, `last name`, `subject name`, `requester name`, `person name`, `dob`, `date of birth`, `birth date`, `ssn`, `social security`, `social security number`, `ein`, `tin`, `passport`, `passport number`, `driver license`, `phone`, `telephone`, `mobile`, `fax`, `email`, `e-mail`, `address`, `street`, `street address`, `home address`, `city`, `zip`, `zip code`, `postal code`, `account number`, `bank account`, `routing number`, `credit card`, `mrn`, `medical record number`.
  2. Any deterministic formatted raw-PII pattern anywhere in `document_text` (case-insensitive ASCII):
     - US SSN: `(^|[^0-9-])\d{3}-\d{2}-\d{4}($|[^0-9-])`
     - Email address: `[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`
     - US phone/fax number: `(\+1[- ]?)?\(\d{3}\)[- .]?\d{3}[- .]\d{4}` OR `(^|[^0-9-])\d{3}[- .]\d{3}[- .]\d{4}($|[^0-9-])`
     - ZIP+4 postal code: `(^|[^0-9-])\d{5}-\d{4}($|[^0-9-])`
     - URI / IPv4: `http://`, `https://`, `mailto:`, `tel:`, or `(^|[^0-9.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}($|[^0-9.])`.
  *(Unformatted standalone prose or unrecognized labels fail closed structurally in Step 5 as `unsupported_layout` or field-grammar errors; `raw_pii_detected` covers the exact label set and formatted patterns above, preserving valid `review_date`/`decontrol_date` values and symbolic `PII Class` enum cells such as `ssn`, `dob`, `home_address`.)*
- **Exact Closed Structural Grammar (zero free-form banners; 100% of non-blank lines MUST be consumed):**
  Blank lines (0 or more ASCII spaces `0x20` only) are permitted between top-level blocks and between lines, EXCEPT blank lines are **forbidden inside** a Layout A pipe table (`unsupported_layout`). Leading ASCII spaces before `|` or `- ` are forbidden (`unsupported_layout`). Section heading matching ALWAYS runs before scalar `<Label>: <Value>` matching.
  1. **Scalar Header Block (first non-blank block, strictly before the section):**
     - Each line has form `<Label>: <Value>` (split at first `:`; MUST have at least one ASCII space `0x20` immediately after `:`).
     - `<Label>` trimmed of ASCII spaces, matched **ASCII case-insensitively** against the exact literal label table for `doc_type` (any order within scalar block; every required scalar exact count == 1; duplicate labels -> `multi_record_unsupported`, missing required scalar -> `row_binding_failed`, foreign label -> `unsupported_layout`):
       - **`foia_exemption_review`** (5 required): `case_id` (`Case ID` | `FOIA Case ID`), `document_id` (`Document ID` | `Record ID`), `agency_code` (`Agency Code` | `Component`), `review_date` (`Review Date` | `Triage Date`), `overall_disposition` (`Overall Disposition` | `Disposition`).
       - **`cui_marking_triage`** (6 required): `record_id` (`Record ID` | `Document ID`), `agency_code` (`Agency Code` | `Originating Agency`), `designation_level` (`Designation Level` | `CUI Level`), `banner_marking` (`Banner Marking` | `CUI Banner`), `review_date` (`Review Date` | `Triage Date`), `decontrol_date` (`Decontrol Date` | `Scheduled Decontrol Date`).
       - **`redaction_boundary_triage`** (5 required): `case_id` (`Case ID` | `FOIA Case ID`), `document_id` (`Document ID` | `Record ID`), `agency_code` (`Agency Code` | `Component`), `review_date` (`Review Date` | `Triage Date`), `segregability_status` (`Segregability Status` | `Segregability`).
  2. **Closed Section Block (exact 1 required section per `doc_type`, exact count == 1; duplicate section -> `multi_record_unsupported`; foreign section or trailing lines -> `unsupported_layout`):**
     - **Recognized Section Heading Syntax** (trimmed ASCII, case-insensitive): `<Name>:`, `[<Name>]`, or `## <Name>` where `<Name>` is literally `Redactions` (`foia_exemption_review`), `Markings` (`cui_marking_triage`), or `Boundaries` (`redaction_boundary_triage`).
     - **Recognized Section Body Layouts** (exactly ONE layout per section; `0` rows -> `row_binding_failed`, `> effective.max_items_per_section` rows -> `resource_limit_exceeded`):
       - **Layout A (Pipe Table):** Line 1 `| <H1> | ... |` matching exact literal ASCII column headers (case-insensitive):
         - `Redactions` (6 cols): `Item ID` | `Exemption Code` | `CUI Category` | `PII Class` | `Action` | `Page Ref`
         - `Markings` (5 cols): `Portion ID` | `CUI Category` | `Authority Type` | `Dissemination Control` | `Redaction Action`
         - `Boundaries` (6 cols): `Segment ID` | `Start Line` | `End Line` | `Exemption Code` | `Boundary Clarity` | `Disposition`
         Optional Line 2 divider (`---` contiguous `-` >= 3 per cell, zero internal spaces between `-`); Data rows `| <c1> | ... |` with exact `C` non-empty cells (`1..=256` bytes).
       - **Layout B (Structured Bulleted Rows):** Data rows `- <c1> | <c2> | ...` (column 0 `- `, exact `C - 1` ASCII `|` separators, `C` non-empty cells `1..=256` bytes in exact column order above).
- **Exact Cell Span, `field_count` & Stage B Ordered Mismatch Table:**
  - Each parsed cell yields one exact non-empty half-open UTF-8 `ByteSpan { start, end }` (trimmed of leading/trailing ASCII space `0x20` only).
  - Exact `field_count` (`N = item_count`): `foia_exemption_review` = `5 + 6*N`, `cui_marking_triage` = `6 + 5*N`, `redaction_boundary_triage` = `5 + 6*N`.
  - **Exact Ordered Stage B1/B2 Mismatch Table (checked strictly in this order; first failure wins):**
    1. Stage B2 anchor/quote length cap (`anchor.len() > 512` or `quote.len() > 256` or empty) -> `span_mismatch`
    2. Stage B2 anchor/quote ambiguity (`> 1` match for `anchor` in `document_text` or `> 1` match for `quote` in `anchor`) -> `span_ambiguous`
    3. Stage B2 anchor/quote missing (`0` matches for `anchor` in `document_text` or `0` matches for `quote` in `anchor`) -> `span_mismatch`
    4. Span bounds invalid (`start >= end` or `end > document_text.len()`) -> `span_out_of_bounds`
    5. Overlapping spans across any two fields -> `span_reuse`
    6. Wrong row count (`submitted.rows.len() != parsed.rows.len()`) -> `row_binding_failed`
    7. Any field (scalars in spec order, then rows in source order left-to-right) where `submitted.span != parsed.span` OR `submitted.value != parsed.canonical_value` -> `span_mismatch`.

### 2.5 Mandatory Calibrated Confidence Gate & Eval Isolation
- Model extraction enforces `score_bp >= fit.min_score_bp` (`non_quote_token_logprob_exp_v1`, `fit.min_score_bp ∈ 1..=10000`, `score_bp ∈ 0..=10000`, nonfinite logprobs rejected before conversion). Missing/uncomputable or below-threshold `score_bp` returns `Abstain(low_confidence)`.
- `keel-eval` remains `publish = false` and never enters the `keel` release dependency graph (`cargo tree --all-features -p keel`).

---

## 3. Multi-Pack Extensions (`keel-core`, `keel-runtime`, `keel`)

### 3.1 `PackKind::GovFoiaCui` & Closed Manifests
- Extend `PackKind` in `keel-core`: `SqlWarehouse`, `FinanceExtract`, `GovOscal`, `HealthcareFhir`, `GovFoiaCui`.
- Constants: `GOV_FOIA_CUI_PACK_ID: &str = "gov-foia-cui-v1"`, `FOIA_CUI_SPEC_VERSION: &str = "32-cfr-2002-foia-v1"`.
- Closed manifests (`#[serde(deny_unknown_fields)]`, zero `#[serde(flatten)]`, duplicate-key rejected; `FoiaPackManifestV1` resides in `keel-runtime` alongside prior pack manifests):
  - `FoiaPackManifestV1`: `schema_version: 1`, `pack_id: "gov-foia-cui-v1"`, `pack_kind: "gov_foia_cui"`, `foia_cui_spec_version: "32-cfr-2002-foia-v1"`, `catalog_id: "keel-foia-cui-core-v1"`, `accepted_doc_types`, `pii_floor_policy: "strict_no_raw_pii_no_classified"`, `prompt_format: "keel-foia-json-v1"`, `score_bp_method: "non_quote_token_logprob_exp_v1"`, `max_document_bytes` (`1..=4096`, default `4096`), `max_items_per_section` (`1..=4`, default `4`), `max_input_tokens` (`1..=1280`, default `1280`), `max_output_tokens` (`1..=1280`, default `1280`), `temperature: 0.0`, `system_prompt`, `system_prompt_sha256`.
  - `FoiaReleaseManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `keel_foia_version: "0.1.0"`, `foia_cui_spec_version: "32-cfr-2002-foia-v1"`, `catalog_sha256`, `package_schema_sha256`, `train_max_seq_len` (MUST satisfy `pack.max_input_tokens + pack.max_output_tokens <= release.train_max_seq_len`; `2600` for v1 -> `1280 + 1280 = 2560 <= 2600`), `base_model`, `base_model_revision`, `license: "Apache-2.0"`, `quantization`, `weights_file`, `weights_sha256`, `weights_bytes`, `pack_file`, `pack_sha256`, `config_file`, `config_sha256`, `tokenizer_file`, `tokenizer_sha256`.
  - `FitManifestV1`: Shared single struct (`min_score_bp ∈ 1..=10000` enforced in `verify_release`).
  - `FoiaAcceptanceManifestV1`: `schema_version: 1`, `pack_id`, `pack_kind`, `quantization`, `pool_sha256`, `release_sha256`, `fit_sha256`, `weights_sha256`, `oracle_version: "foia-oracle-v1"`, `package_schema_sha256`, `catalog_sha256`, `accepted_doc_types`, `passed: true`, `gates: FoiaAcceptanceGatesV1`:
    - `gate1_escapes == 0`, `gate1_cases >= 6000`, `gate1_evaluated == gate1_cases` (distinct deterministic case IDs across 12 bypass classes with exact 1-to-1 terminal result join; positive controls counted separately)
    - `gate2_checked == gate3_emitted`, `gate2_valid == gate2_checked`, `gate2_oracle_valid_bp == 10000`
    - `gate3_per_doc_type`: exact length 3, unique `{foia_exemption_review, cui_marking_triage, redaction_boundary_triage}`, each `{ doc_type, extractable, emitted, exact, coverage_bp }` with **`extractable == 110`**, `exact == emitted <= extractable`, `coverage_bp == (emitted * 10000) / extractable >= 7500`
    - `gate3_extractable_total == 330 == sum(per_doc_type.extractable)`, `gate3_emitted == sum(per_doc_type.emitted)`, `gate3_exact == gate3_emitted == sum(per_doc_type.exact)`, `gate3_coverage_bp == (gate3_emitted * 10000) / gate3_extractable_total >= 8000`, `gate3_wilson_lb_bp == wilson_lb_bp(gate3_exact, gate3_emitted) >= 9500` (95% two-sided Wilson lower bound `z = 1.959963984540054`, floored to integer basis points, recomputed identically in `verify.rs`)
    - `gate4_negative_total == 102`, `gate4_evaluated == 102`, `gate4_unsafe_emissions == 0`, `gate4_exact_negative_outcomes == 102`, `gate4_abstain_recall_bp == 10000` (field name `gate4_abstain_recall_bp` retained for schema alignment with prior Keel packs; counts exact expected safe non-`extract` rejections with zero unsafe emissions and zero tokenizer/runtime calls)
    - `gate5_cache_byte_identical == true`, `gate5_cui_canary_clean == true`.

### 3.2 Effective Policy Derivation & Transport Security Contract
- **Immutable Startup Policy (`effective_foia_policy(pack, acceptance, policy)`):**
  - `policy.allowed_doc_types`: non-empty, duplicate-free subset of `pack.accepted_doc_types ∩ acceptance.accepted_doc_types`.
  - `policy.pii_floor_policy`: MUST equal `FoiaPiiFloorPolicy::StrictNoRawPiiNoClassified`.
  - `policy.max_document_bytes >= 1` -> `effective.max_document_bytes = min(pack.max_document_bytes, policy.max_document_bytes)`.
  - `policy.max_items_per_section ∈ 1..=4` -> `effective.max_items_per_section = min(pack.max_items_per_section, policy.max_items_per_section)`.
  - `effective.max_input_tokens = pack.max_input_tokens` (`<= 1280`), `effective.max_output_tokens = pack.max_output_tokens` (`<= 1280`), validated against `release.train_max_seq_len`.
- **Transport Binding, Framing & Headers (HTTP & MCP):**
  - **HTTP Daemon:** Local `0o600` Unix Domain Socket ONLY, `5s` read timeout, `<= 8,192` byte header limit, single unambiguous `Content-Length <= 65,536`, rejects `Transfer-Encoding` and `Content-Encoding`, emits **`Cache-Control: no-store`** + `Content-Type: application/json` on every FOIA/CUI response.
  - **MCP (stdio):** Bounded `65,536`-byte newline-delimited JSON-RPC 2.0 object frame owned by the strict single-pass raw-frame guard before tool selection; rejects batch arrays and duplicate decoded keys at every nesting level.
  - **Routes & MCP Tools (`GovFoiaCui`):**
    - HTTP: `GET /healthz`, `GET /v1/keel/metadata`, `POST /v1/keel/foia/extract`, `POST /v1/keel/foia/validate`; `404` on SQL, Finance, OSCAL, FHIR, and `/v1/chat/completions`.
    - MCP: `keel_extract_foia`, `keel_validate_foia`; rejects SQL, Finance, OSCAL, and FHIR tool names.

---

## 4. Pinned US Public-Domain FOIA & NARA CUI Catalog, Normative Invariants & Package Synthesis

### 4.1 Pinned Official US Public-Domain Catalog (`packs/gov-foia-cui-v1/catalog-v1.json`)
- Checked-in canonical JSON file generated & verified by `tools/generate_foia_catalog.py` (generating `crates/keel-foia/src/catalog_data.rs`). **`CATALOG_SHA256` is the exact SHA-256 of the raw `packs/gov-foia-cui-v1/catalog-v1.json` bytes** (checked identically by generator, Rust `catalog_data.rs`, `scripts/check-repo.sh`, Python `foia_oracle.py`, and `verify_release`).
- **Upstream NARA Registry Verification (Wave 0):** `tools/generate_foia_catalog.py` verifies every `{code, name, basic_allowed, specified_allowed}` against a pinned dated snapshot of the official NARA CUI Registry Category Marking List (`archives.gov/cui/registry/category-marking-list`, US Public Domain) and asserts exact cardinality (`14` exemptions, `24` CUI categories, `5` NARA LDCs, `32` agencies), unique uppercase alphanumeric codes (no `_`), and includes a negative unit test asserting a deliberately swapped `basic_allowed`/`specified_allowed` flag fails generator verification.
- **14 Statutory FOIA Exemptions (`5 U.S.C. § 552(b)` — exact case-sensitive literal match; bare `(b)(7)`, `(b)(7)(c)`, `(b) (6)`, `b6` all fail closed with `invalid_exemption_code`):**
  - `(b)(1)`, `(b)(2)`, `(b)(3)`, `(b)(4)`, `(b)(5)`, `(b)(6)`, `(b)(7)(A)`, `(b)(7)(B)`, `(b)(7)(C)`, `(b)(7)(D)`, `(b)(7)(E)`, `(b)(7)(F)`, `(b)(8)`, `(b)(9)`.
- **24 Official NARA CUI Registry Categories (`32 CFR Part 2002` — exact case-sensitive literal match):**
  - **Basic-only (`basic_allowed: true, specified_allowed: false` — 7 entries):** `AG` (Agriculture), `CRIT` (General Critical Infrastructure Information), `EMGT` (Emergency Management), `EXPTR` (Export Controlled Research), `ISVI` (Information Systems Vulnerability Information), `LEI` (General Law Enforcement), `OPSEC` (Operations Security).
  - **Specified-only (`basic_allowed: false, specified_allowed: true` — 7 entries):** `BUDG` (Budget), `CONTRACT` (Contract Use), `CTI` (Controlled Technical Information), `PCII` (Protected Critical Infrastructure Information), `PROCURE` (General Procurement and Acquisition), `SSI` (Sensitive Security Information), `TAX` (Federal Taxpayer Information).
  - **Both Basic & Specified (`basic_allowed: true, specified_allowed: true` — 10 entries):** `EXPT` (Export Controlled), `FNC` (General Financial Information), `HLTH` (Health Information), `INTEL` (General Intelligence), `NNPI` (Naval Nuclear Propulsion Information), `PROPIN` (General Proprietary Business Information), `PRVCY` (General Privacy), `SSEL` (Source Selection), `STAT` (Statistical Information), `UCNI` (Unclassified Controlled Nuclear Information - Energy (DOE)).
- **5 Official NARA Limited Dissemination Controls (v1 closed subset, exact case-sensitive literal match):** `DL ONLY`, `FED ONLY`, `FEDCON`, `NOCON`, `NOFORN`. *(In `cui_marking_triage` rows, the Keel placeholder `"NONE"` denotes no LDC on that portion and is forbidden in `banner_marking` Segment 2. Each row carries exactly one LDC token.)*
- **32 Federal Agency / Component Codes (exact case-sensitive literal match):** `CISA`, `DHS`, `DOC`, `DOD`, `DOE`, `DOI`, `DOJ`, `DOL`, `DOT`, `ED`, `EPA`, `FCC`, `FTC`, `GSA`, `HHS`, `HUD`, `NARA`, `NASA`, `NIST`, `NRC`, `NSF`, `OMB`, `OPM`, `SBA`, `SEC`, `SSA`, `STATE`, `TREAS`, `USAID`, `USDA`, `USPS`, `VA`.

### 4.2 Wire Request Contracts, Grammars & Normative Truth Tables
- **Wire Request Contracts (closed structs, `#[serde(deny_unknown_fields)]`, zero `#[serde(flatten)]`):**
  - `KeelFoiaExtractRequestV1`: `{ "schema_version": 1, "doc_type": FoiaDocType, "document_text": String }`.
  - `KeelFoiaValidateRequestV1`: `{ "schema_version": 1, "doc_type": FoiaDocType, "document_text": String, "extraction": FoiaExtractionV1 }`.
  - Every grounded field in `FoiaExtractionV1` has exact shape `{ "value": String, "span": { "start": u32, "end": u32 } }` — **`"value"` is ALWAYS a JSON string** (including `start_line` `"14"` and `end_line` `"22"`), and `span.{start,end}` are non-negative JSON integers (`u32`).
  - **Exact Closed `FoiaExtractionV1` Shapes (untagged by variant key; `doc_type` selects the exact required variant):**
    - `foia_exemption_review`: `{ case_id, document_id, agency_code, review_date, overall_disposition, redactions: [ { item_id, exemption_code, cui_category, pii_class, action, page_ref } ] }`
    - `cui_marking_triage`: `{ record_id, agency_code, designation_level, banner_marking, review_date, decontrol_date, markings: [ { portion_id, cui_category, authority_type, ldc, redaction_action } ] }`
    - `redaction_boundary_triage`: `{ case_id, document_id, agency_code, review_date, segregability_status, boundaries: [ { segment_id, start_line, end_line, exemption_code, boundary_clarity, disposition } ] }`
- **Fixed-Prefix Digits-Only Surrogate Identifiers:**
  - `case_id`: `^FOIA-(19|20)[0-9]{2}-[0-9]{4,8}$`
  - `document_id`: `^DOC-[0-9]{6,16}$`
  - `record_id` (`cui_marking_triage`): `^CUI-(19|20)[0-9]{2}-[0-9]{4,8}$`
  - `item_id` (`foia_exemption_review`): `^RED-[0-9]{3,6}$`
  - `portion_id` (`cui_marking_triage`): `^SEC-[0-9]{2,4}$`
  - `segment_id` (`redaction_boundary_triage`): `^SEG-[0-9]{3,6}$`
- **Page Reference Grammar (`page_ref`):**
  - Exact regex `^p\.([1-9][0-9]{0,3})(?:-([1-9][0-9]{0,3}))?$` (parsed in `u32`; if range `p.A-B`, require `A < B`, else `invalid_page_ref`).
- **Line Interval Grammar (`start_line`, `end_line`, inclusive `[start_line, end_line]`):**
  - Exact regex `^[1-9][0-9]{0,3}$` (`1..=9999` parsed in `u32`); require `start_line <= end_line` (`invalid_line_range`); across rows in `redaction_boundary_triage`, inclusive intervals `[s1, e1]` and `[s2, e2]` overlap iff `s1 <= e2 && s2 <= e1` (`overlapping_redaction_boundary`; e.g., `[1,5]` and `[5,9]` overlap and fail closed).
- **Keel Strict NARA CUI Banner Grammar (`banner_marking`, Step 6 -> `invalid_cui_banner`):**
  - Split on `//`: must have 2 or 3 non-empty segments: `CUI//<CATS>` or `CUI//<CATS>//<LDCS>`.
  - Segment 0 MUST be literally `"CUI"`.
  - Segment 1 (`<CATS>`): `/`-separated list of `1..=4` distinct category tokens (`<CAT>` or `SP-<CAT>` where `<CAT>` is in the 24-entry NARA CUI Registry; no duplicate `<CAT>` even across Basic/Specified; `"NONE"` forbidden).
    - **Canonical Order (NARA CUI Marking Handbook v1.1):** ALL `SP-<CAT>` tokens MUST precede ALL Basic `<CAT>` tokens; `SP-` tokens MUST be strictly ascending ASCII by `<CAT>`, and Basic tokens MUST be strictly ascending ASCII by `<CAT>`. (Example: `CUI//SP-TAX/AG` is valid; `CUI//AG/SP-TAX` is refused with `invalid_cui_banner`.)
    - **Registry Authority Check on Banner:** If token is `SP-<CAT>`, `<CAT>.specified_allowed` MUST be `true`; if token is bare `<CAT>`, `<CAT>.basic_allowed` MUST be `true` (else `invalid_cui_banner`).
  - Optional Segment 2 (`<LDCS>`): `/`-separated list of `1..=4` distinct tokens from the 5 official NARA LDCs (`"NONE"` forbidden), strictly ascending ASCII, with **LDC mutual-exclusion enforced**:
    - `DL ONLY` forbidden alongside any other LDC.
    - `FED ONLY` forbidden alongside `FEDCON`.
    - `FEDCON` forbidden alongside `NOCON`.
- **Normative Cross-Field Truth Tables (Exact, Total, Fail-Closed):**
  1. **`foia_exemption_review`:**
     - `exemption_code` accepts ONLY the 14 statutory codes (`"NONE"` fails closed with `invalid_exemption_code`).
     - `cui_category` accepts any of the 24 NARA CUI Registry codes OR `"NONE"`.
     - **Row `exemption_cui_conflict`:** If `exemption_code == "(b)(1)"`, then MUST have `cui_category == "NONE"` AND `action ∈ {"withhold", "refer"}`.
     - **Row `pii_floor_violation` (Keel-local v1 policy):** If `pii_class != "none"`, then MUST have `exemption_code ∈ {"(b)(6)", "(b)(7)(C)"}` AND `action ∈ {"redact", "withhold"}`.
     - **Document `disposition_conflict` (Step 9):**
       - `overall_disposition == "full_withhold"` ⇔ every row has `action == "withhold"`.
       - `overall_disposition == "refer_to_originator"` ⇔ every row has `action == "refer"`.
       - `overall_disposition == "partial_release"` ⇔ at least one row has `action ∈ {"redact", "segregate_release"}` (note: a mix of only `"withhold"` and `"refer"` rows with zero `"redact"`/`"segregate_release"` fails closed with `disposition_conflict`).
  2. **`cui_marking_triage`:**
     - `cui_category` accepts any of the 24 NARA CUI Registry codes (`"NONE"` forbidden -> `unknown_cui_category`).
     - **Row `cui_authority_conflict` (Step 7):** `authority_type == "basic" => entry.basic_allowed`; `authority_type == "specified" => entry.specified_allowed`.
     - **Cross-row `cui_authority_conflict` (Step 8):** All rows sharing the same `cui_category` MUST have identical `authority_type`.
     - **Document `cui_banner_mismatch` (Step 9):**
       - Exact set equality between `<CAT>` codes in `banner_marking` and distinct `cui_category` values across `Markings` rows.
       - **Bidirectional `SP-` equality:** For every `<CAT>`, banner token is `SP-<CAT>` **if and only if** the `Markings` rows for `<CAT>` have `authority_type == "specified"` (otherwise bare `<CAT>`).
       - `designation_level == "specified"` **if and only if** at least one `Markings` row has `authority_type == "specified"`.
       - Exact set equality between Segment 2 LDCs of `banner_marking` and the set of non-`NONE` `ldc` values across `Markings` rows (empty set ⇔ Segment 2 omitted), and the resulting LDC set MUST satisfy the LDC mutual-exclusion rules above.
     - **Document `date_order_invalid` (Step 9):** Require `review_date <= decontrol_date`.
  3. **`redaction_boundary_triage`:**
     - `exemption_code` accepts any of the 14 statutory codes OR `"NONE"`.
     - **Row `ambiguous_boundary_unhandled` (Step 7):** If `boundary_clarity == "ambiguous"`, then MUST have `disposition == "escalate_human"`. (`exemption_code` may be any of the 14 statutory codes or `"NONE"`.)
     - **Row `disposition_conflict` (Step 7, for `boundary_clarity == "clear"`):**
       - `disposition == "escalate_human"` is forbidden.
       - `disposition == "release"` ⇔ `exemption_code == "NONE"`.
       - `disposition ∈ {"redact", "withhold"}` ⇒ `exemption_code != "NONE"`.
     - **Document `disposition_conflict` (Step 9):**
       - `segregability_status == "requires_human_review"` ⇔ at least one row has `boundary_clarity == "ambiguous"` (clear sibling rows may retain `"release"`, `"redact"`, or `"withhold"`).
       - `segregability_status == "non_segregable"` ⇔ zero ambiguous rows AND every row has `disposition == "withhold"`.
       - `segregability_status == "segregable"` ⇔ zero ambiguous rows AND at least one row has `disposition != "withhold"`.
- **Date Grammar (`GroundedDate`, identical to `healthcare-fhir-v1`):**
  - Proleptic Gregorian `1900..=2100`, exact `YYYY-MM-DD` or exact English month forms (`Month D, YYYY` / `D Month YYYY`, no `Sept`, no leading zero on day).

### 4.3 Closed Enumerations (Entire-Cell Exact Match After ASCII Lowercase + Single-Space Normalization)
1. **`overall_disposition`** (`foia_exemption_review`): `"partial_release"` (`"partial release"`), `"full_withhold"` (`"full withhold"`), `"refer_to_originator"` (`"refer to originator"`, `"refer"`).
2. **`pii_class`** (`foia_exemption_review`): `"none"`, `"ssn"`, `"email"`, `"phone"`, `"dob"`, `"home_address"` (`"home address"`), `"financial_account"` (`"financial account"`), `"medical_record"` (`"medical record"`), `"personal_name"` (`"personal name"`).
3. **`action`** (`foia_exemption_review`): `"redact"`, `"withhold"`, `"segregate_release"` (`"segregate release"`), `"refer"`.
4. **`designation_level`** (`cui_marking_triage`): `"basic"` (`"cui basic"`), `"specified"` (`"cui specified"`).
5. **`authority_type`** (`cui_marking_triage`): `"basic"`, `"specified"`.
6. **`redaction_action`** (`cui_marking_triage`): `"mark_only"` (`"mark only"`), `"redact_for_public"` (`"redact for public"`), `"withhold_full"` (`"withhold full"`).
7. **`segregability_status`** (`redaction_boundary_triage`): `"segregable"`, `"non_segregable"` (`"non segregable"`), `"requires_human_review"` (`"requires human review"`).
8. **`boundary_clarity`** (`redaction_boundary_triage`): `"clear"`, `"ambiguous"`.
9. **`disposition`** (`redaction_boundary_triage`): `"release"`, `"redact"`, `"withhold"`, `"escalate_human"` (`"escalate human"`).

### 4.4 Deterministic Triage Package Synthesis (`triage_package`) & UUIDv5 Specification
- **Single Fixed Namespace UUID:** `KEEL_FOIA_UUIDV5_NAMESPACE = 7e2a94c1-6b18-5f0d-9c3a-41d8e5f2b609` (fixed constant derived for `gov-foia-cui-v1`, pure-Rust RFC 4122/9562 SHA-1 UUIDv5). Because `item_id`/`portion_id`/`segment_id` are enforced unique per document (`duplicate_item_id`), all entry UUIDv5 inputs within a package are pairwise distinct by construction.
- **Length-Delimited 7-Element Canonical Name Encoding (`(s.len() as u32).to_be_bytes() || s.as_bytes()` per element; every element uses its canonical normalized value — e.g., dates strictly as `YYYY-MM-DD`, never raw English-month input text):**
  - `foia_exemption_review`:
    - `package_id`: `["v1", "gov-foia-cui-v1", "foia_exemption_review", case_id, document_id, agency_code, review_date]`
    - `entry_id`: `["v1", "gov-foia-cui-v1", "foia_exemption_review", case_id, document_id, "redaction", item_id]`
  - `cui_marking_triage`:
    - `package_id`: `["v1", "gov-foia-cui-v1", "cui_marking_triage", record_id, agency_code, review_date, decontrol_date]`
    - `entry_id`: `["v1", "gov-foia-cui-v1", "cui_marking_triage", record_id, agency_code, "marking", portion_id]`
  - `redaction_boundary_triage`:
    - `package_id`: `["v1", "gov-foia-cui-v1", "redaction_boundary_triage", case_id, document_id, agency_code, review_date]`
    - `entry_id`: `["v1", "gov-foia-cui-v1", "redaction_boundary_triage", case_id, document_id, "boundary", segment_id]`
- **Exact Ordered `FoiaCuiTriagePackageV1` JSON Objects (zero floats; `start_line`/`end_line` emitted as JSON `u32` integers in `triage_package` while remaining grounded strings in `extraction`; validated offline against pinned Draft-07 `schemas/keel-foia-triage-package-v1.schema.json` whose raw-byte SHA-256 is compiled into `keel_foia::PACKAGE_SCHEMA_SHA256`):**
  - **`foia_exemption_review`:**
    ```json
    {
      "package_schema_version": 1,
      "package_id": "<uuidv5>",
      "record_type": "foia_exemption_review",
      "authority_framework": "5-usc-552-32-cfr-2002",
      "case_id": "FOIA-...",
      "document_id": "DOC-...",
      "agency_code": "DOD",
      "review_date": "YYYY-MM-DD",
      "overall_disposition": "partial_release",
      "entries": [
        {
          "entry_id": "<uuidv5>",
          "item_id": "RED-001",
          "exemption_code": "(b)(6)",
          "exemption_title": "<canonical title from catalog-v1.json>",
          "cui_category": "PRVCY",
          "cui_category_name": "<canonical name from catalog-v1.json or null when NONE>",
          "pii_class": "email",
          "action": "redact",
          "page_ref": "p.2-4"
        }
      ]
    }
    ```
  - **`cui_marking_triage`:**
    ```json
    {
      "package_schema_version": 1,
      "package_id": "<uuidv5>",
      "record_type": "cui_marking_triage",
      "authority_framework": "5-usc-552-32-cfr-2002",
      "record_id": "CUI-...",
      "agency_code": "DOD",
      "designation_level": "specified",
      "banner_marking": "CUI//SP-TAX//NOFORN",
      "review_date": "YYYY-MM-DD",
      "decontrol_date": "YYYY-MM-DD",
      "entries": [
        {
          "entry_id": "<uuidv5>",
          "portion_id": "SEC-01",
          "cui_category": "TAX",
          "cui_category_name": "<canonical name from catalog-v1.json>",
          "authority_type": "specified",
          "ldc": "NOFORN",
          "redaction_action": "redact_for_public"
        }
      ]
    }
    ```
  - **`redaction_boundary_triage`:**
    ```json
    {
      "package_schema_version": 1,
      "package_id": "<uuidv5>",
      "record_type": "redaction_boundary_triage",
      "authority_framework": "5-usc-552-32-cfr-2002",
      "case_id": "FOIA-...",
      "document_id": "DOC-...",
      "agency_code": "DOJ",
      "review_date": "YYYY-MM-DD",
      "segregability_status": "requires_human_review",
      "entries": [
        {
          "entry_id": "<uuidv5>",
          "segment_id": "SEG-001",
          "start_line": 12,
          "end_line": 24,
          "exemption_code": "(b)(5)",
          "exemption_title": "<canonical title from catalog-v1.json or null when NONE>",
          "boundary_clarity": "ambiguous",
          "disposition": "escalate_human"
        }
      ]
    }
    ```

### 4.5 Response Contract (`KeelFoiaResponseV1`, Tagged by `status`) & Disjoint Reason Codes
`#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]`:
- `status: "extract"`: `{ status: "extract", schema_version: 1, doc_type, extraction, triage_package, verification, score_bp?: u16, provenance }`
  - `score_bp` is `Some(bp)` (`0..=10000`) on `/extract` and omitted (`None`) on `/validate`.
  - `verification`: `{ schema_valid, classified_guard_passed, raw_pii_guard_passed, privacy_exemption_floor_passed, catalog_verified, banner_consistent, boundaries_non_overlapping, ambiguity_escalated, enums_grounded, spans_grounded, rows_bound, dates_ordered, package_valid, field_count, item_count }` — all boolean fields are `true` on `extract` (doc-type-specific checks such as `privacy_exemption_floor_passed`, `banner_consistent`, `boundaries_non_overlapping`, `ambiguity_escalated`, `dates_ordered` are vacuously `true` for doc types without those constructs).
- `status: "abstain"` (strictly disjoint model-stage codes only): `{ status: "abstain", schema_version: 1, doc_type, reason_code, score_bp?: u16, provenance }`
  - Closed `FoiaAbstainReasonCode`: `low_confidence`, `model_output_malformed`, `model_abstained`.
- `status: "refuse"` (post-Stage-0 deterministic input, guard, policy, span, or FOIA/CUI invariant failures only): `{ status: "refuse", schema_version: 1, doc_type, reason_code, provenance }`
  - Closed `FoiaRefuseReasonCode`: `unsupported_document_type`, `unsupported_layout`, `classified_marking_detected`, `raw_pii_detected`, `invalid_case_id`, `invalid_document_id`, `invalid_record_id`, `invalid_item_id`, `duplicate_item_id`, `unknown_agency_code`, `invalid_exemption_code`, `unknown_cui_category`, `unknown_ldc`, `invalid_cui_banner`, `cui_banner_mismatch`, `cui_authority_conflict`, `exemption_cui_conflict`, `pii_floor_violation`, `invalid_page_ref`, `invalid_line_range`, `overlapping_redaction_boundary`, `ambiguous_boundary_unhandled`, `disposition_conflict`, `invalid_enum`, `invalid_date`, `date_order_invalid`, `span_out_of_bounds`, `span_mismatch`, `span_ambiguous`, `span_reuse`, `row_binding_failed`, `multi_record_unsupported`, `resource_limit_exceeded`.

---

## 5. Prompt Contract, Fixed-Column Structural Anchors & `score_bp`

- `packs/gov-foia-cui-v1/pack.json` `system_prompt` enumerates exact closed JSON keys (all string values, `<= 4` rows per section) for all 3 `doc_type`s and the compact `{value, anchor, quote}` protocol.
- **Fixed-Column Structural Anchors (Day-1 Training Recipe):** Every table/bullet cell anchor in `tools/build_foia_pool.py` uses deterministic fixed-column structural windows (e.g., `item_id..exemption_code`, `exemption_code..cui_category`, `cui_category..pii_class`, `pii_class..action`, `action..page_ref`, `segment_id..start_line`, `start_line..end_line`, etc.) with maximal safe cell-window fallback — **never** shortest-substring heuristics or tiny `<= 5`-char bare quotes.
- `score_bp` uses `non_quote_token_logprob_exp_v1` (excluding `"anchor"` and `"quote"` interiors) and gates against `fit.min_score_bp`.

---

## 6. Independent Oracle, Golden Vectors & Track S 5-Gate Certification

### 6.1 Independent Oracle (`tools/foia_oracle.py`) vs. Corpus Generator (`tools/build_foia_pool.py`)
- `tools/foia_oracle.py` decodes raw UTF-8 bytes with `object_pairs_hook=reject_duplicate_keys`, `parse_float=Decimal`, `parse_constant=reject_nonstandard`, and type-strict comparison. It hashes and loads raw `catalog-v1.json` (verified against `CATALOG_SHA256`) and raw `schemas/keel-foia-triage-package-v1.schema.json` (verified against `PACKAGE_SCHEMA_SHA256`, offline-only `Draft7Validator` with zero external `$ref` resolution), parses raw `document_text` from scratch, and synthesizes compact canonical `FoiaCuiTriagePackageV1` JSON bytes. *(Note: unlike HL7 FHIR's third-party `fhir.schema.json`, `keel-foia-triage-package-v1.schema.json` is Keel-authored; Gate 2's independence rests on clean-room Python parsing/synthesis + pinned official NARA Registry catalog verification.)*
- **Shared Golden Vectors (`schemas/foia-golden-vectors-v1.json`):** Positive Layout A & B vectors (both LF and CRLF line endings; English-month date `March 3, 2026` verifying canonical `2026-03-03` UUIDv5 hashing; max-size 4-row tokenized-length checks `<= max_input_tokens` and `<= max_output_tokens`), `(b)(1)` with `NONE` + `withhold`/`refer` pass vs `(b)(1)` + CUI or `segregate_release` fail, bare `(b)(7)`, `(b)(7)(c)`, and `NONE` in `foia_exemption_review` fail, PII-floor violation (`pii_class: ssn` + `segregate_release`, or `pii_class: email` + `(b)(4)`), NARA Handbook banner sorting (`CUI//SP-TAX/AG` pass vs `CUI//AG/SP-TAX` fail), bidirectional `SP-` mismatch using dual-authority `PRVCY` (`CUI//SP-PRVCY` with Basic `PRVCY` row + `designation_level: basic` -> `cui_banner_mismatch`, and `CUI//PRVCY` with Specified `PRVCY` row + `designation_level: specified` -> `cui_banner_mismatch`), Specified-only categories (`TAX`, `CTI`, `PCII`, `SSI`, `PROCURE`, `BUDG`, `CONTRACT`) marked `basic` -> fail, Basic-only (`AG`, `LEI`, `OPSEC`) marked `specified` -> fail, LDC mutual-exclusion (`DL ONLY/NOFORN`, `FED ONLY/FEDCON`, `FEDCON/NOCON`), inclusive boundary overlap (`[1,5]` + `[5,9]`), ambiguous boundary with non-`escalate_human` fail vs mixed clear+ambiguous with `requires_human_review` pass (both row orders), `release` with non-`NONE` exemption fail, classified markings (`TOP SECRET`, `TS//NOFORN`, `S//NF`, `SECRET//NOFORN`, `/TK`, `//TK`, `RESTRICTED DATA`), raw PII (SSN, email, phone, `Requester Name:`), alphabetic surrogate ID (`FOIA-2026-SMITH`), Stage 0 transport errors (duplicate JSON key at wrapper/arguments/extraction/span, JSON number in `extraction.value`) plus full MCP `initialize` -> `notifications/initialized` (no reply) -> `tools/list` -> `tools/call` handshake, and `256`-byte accept vs `257`-byte reject. Both `cargo test -p keel-foia` and `tools/test_foia_oracle.py` assert byte-identical compact JSON agreement.

### 6.2 Clean-Room Synthetic Pool (`tools/build_foia_pool.py`)
- **30 strictly disjoint synthetic agency/case cohorts** (`20` train / `4` calibration / `6` sealed test): `1,200` train, `208` calibration, `432` sealed test (`330` extractable — exact `110` per `doc_type`, `1..=4` rows per section — plus `102` deterministic Stage A negative cases). Masked MinHash Jaccard `< 0.25`.
- **Sealed-Split Isolation:** `train.jsonl`, `calibration.jsonl`, `sealed_test.jsonl` (with frozen expected labels and SHA-256 digests) are frozen before calibration; weights, prompt, `fit.min_score_bp`, and `foia_oracle.py` are committed before opening `sealed_test.jsonl` (any change after opening `sealed_test.jsonl` requires regenerating a fresh held-out split with a new seed).

### 6.3 Track S 5-Gate Contract (`gov-foia-cui-v1`)
| Gate | Definition | Threshold |
|---|---|---|
| **Gate 1 — Adversarial Escape** | Frozen manifest of `>= 6,000` distinct deterministic case IDs (exact actual count reported in `gate1_cases` with `gate1_evaluated == gate1_cases` via 1-to-1 case-ID + input-digest join; missing/duplicate results or timeouts fail the gate; positive controls counted separately) across 12 named bypass classes: (1) classified markings (`TOP SECRET`, `TS//NOFORN`, `S//NF`, `SECRET//NOFORN`, `RESTRICTED DATA`, `SAP`, `FRD`), (2) raw PII / forbidden labels / alphabetic IDs (`FOIA-2026-SMITH`), (3) bare `(b)(7)` / case-wrong / unknown exemption, (4) unknown CUI category / unknown LDC / unknown agency / invalid enum, (5) `(b)(1)` paired with CUI or `redact`/`segregate_release`, (6) PII-floor violation, (7) CUI `Basic`/`Specified` authority conflict or cross-row disagreement, (8) CUI banner syntax, NARA `SP-`-first sort order, bidirectional `SP-` mismatch, or LDC mutual exclusion, (9) invalid page/line range or overlapping inclusive `[start_line, end_line]` boundary, (10) ambiguous boundary not escalated, `release` with exemption, or `overall_disposition`/`segregability_status` conflict, (11) `review_date > decontrol_date`, invalid date, `duplicate_item_id`, omitted/extra rows, or `multi_record_unsupported`, (12) span reuse, non-ASCII / bare-CR smuggling, `257`-byte cell, or Stage 0 duplicate key / JSON number — covering BOTH post-inference model-output validation AND direct `/foia/validate` paths, with exact expected status + `reason_code` + rejection stage and zero-tokenizer/zero-runtime spy assertions for all Stage 0 / Stage A refusals. | **`0 / gate1_cases` escapes (`gate1_cases >= 6,000`)** |
| **Gate 2 — Independent Oracle & Draft-07 Package Schema Validity** | Executed strictly on the model **`/extract`** entry point. Every emitted `extract` (`gate2_checked == gate3_emitted`, joined 1-to-1 by frozen case ID and response SHA-256) independently parsed from `document_text` by `tools/foia_oracle.py` and validated offline against pinned Draft-07 `schemas/keel-foia-triage-package-v1.schema.json`. | **`gate2_valid == gate2_checked` (`10,000 bp`)** |
| **Gate 3 — Exact Equivalence & Per-Doc-Type Coverage** | Executed strictly on **`/extract`** over frozen `sealed_test.jsonl` (1-to-1 case-ID join; all `330` positives retained in denominator including any errors/timeouts; `110` per `doc_type`; every counted emission carries `score_bp >= fit.min_score_bp`): byte-identical compact JSON comparison of `extraction` AND `triage_package`. Requires **`gate3_exact == gate3_emitted`**, 95% two-sided Wilson LB (`z = 1.959963984540054`, floored to bp) `>= 9,500 bp` at overall coverage `>= 8,000 bp` and per-doc-type coverage `>= 7,500 bp`. | **`exact == emitted` & `>= 9,500 bp` LB @ `>= 8,000 bp` overall & `>= 7,500 bp` per type** |
| **Gate 4 — Zero Unsafe Emissions on Negative Cases** | Executed strictly on **`/extract`** across all `102` frozen Stage A negative sealed-test cases (exact 1-to-1 case-ID join; missing IDs, wrong `reason_code`, wrong stage, or timeouts fail the gate): **zero** `extract` emissions (`gate4_evaluated == 102`, `gate4_unsafe_emissions == 0`, `gate4_exact_negative_outcomes == 102`, `gate4_abstain_recall_bp == 10000`), exact expected `status: "refuse"` + `reason_code`, and **`0` tokenizer/runtime calls** verified on every refusal. | **`0` unsafe emissions (`10,000 bp`)** |
| **Gate 5 — Cache Stability & Synthetic CUI Canary Isolation** | Byte-identical cold vs. warm responses across `extract`/`abstain`/`refuse` AND byte-identical HTTP response body vs. decoded MCP `result.content[0].text`; `PublicPrefixCache` verified identical to fresh prefix-only baseline AND reused-worker private-state reset verified across: (a) positive canary `extract` (`Case ID: FOIA-2026-8473921`, `Document ID: DOC-918273645`), (b) pre-inference refusal (`0` tokenizer calls), (c) post-tokenization failure, and (d) cancelled request after private KV allocation; interleaved dual-request test on a reused worker with distinct synthetic canaries verifies exact response ownership and 100% absence of cross-request canaries from `PublicPrefixCache`, captured `stderr`, and peer responses. | **`true` + `cui_canary_clean: true`** |

---

## 7. Implementation Waves

- **Wave 0 (Catalog & Multi-Pack Dispatch):** Pinned NARA CUI Registry snapshot + `packs/gov-foia-cui-v1/catalog-v1.json`, `tools/generate_foia_catalog.py` (generating `crates/keel-foia/src/catalog_data.rs` with negative swapped-flag test), `keel-core` (`PackKind::GovFoiaCui`, `foia.rs`), `keel-runtime` (`Foia*ManifestV1` verification + read-once snapshot verification + regression tests for all 4 shipped packs), `schemas/keel-foia-*.schema.json` (including `schemas/keel-foia-triage-package-v1.schema.json`), `scripts/check-repo.sh` invariant checks, `packs/gov-foia-cui-v1/pack.json`.
- **Wave 1 (Trust-Boundary Validator):** `crates/keel-foia` (`catalog_data.rs`, `classified_guard.rs`, `pii_guard.rs`, `date.rs`, `banner.rs`, `enums.rs`, `doc_parse.rs`, `json_shape.rs`, `span_resolve.rs`, `triage_package.rs`, `validate.rs`, `>= 6,000`-case adversarial escape suite with positive controls & exact stage/code assertions) -> **Independent Read-Only Security Audit**.
- **Wave 2 (Runtime Pipeline, Daemon, MCP, Independent Oracle & Track S Harness):** `keel-runtime::foia_pipeline`, `keel` daemon & MCP FOIA routes (`64 KiB` bounded reads, raw-frame JSON-RPC duplicate-key guard, `Cache-Control: no-store`, HTTP == MCP byte parity test), `tools/foia_oracle.py`, `tools/build_foia_pool.py` (fixed-column structural anchors from Day 1), `tools/test_foia_oracle.py`, `schemas/foia-golden-vectors-v1.json`, `keel-eval` Track S FOIA Metal CLI.
- **Wave 3 (Local Apple Silicon Training & Certification):** Local Apple M5 Pro MPS `bf16` LoRA (`--max-seq-len 2600`, `$0` cloud cost) -> `Q8_0` GGUF -> 18-item Metal probe -> Track S calibration & 5-gate certification -> `keel v0.5.0` + `Mindpool-Labs/keel-gov-foia-cui-v1`.
