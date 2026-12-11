# Keel

**Local System 2 Vertical Specialist SLM Runtime & Deterministic Validators (Apache-2.0)**

Keel pairs with [OIPS](https://github.com/Mindpool-Labs/oips) (governance standard), [Bowline](https://github.com/Mindpool-Labs/bowline) (deterministic control plane), and [Tack](https://github.com/Mindpool-Labs/tack) (`<90 ms` System 1 classifier) to run domain-specific vertical SLMs **100% locally inside your trust boundary** with zero data egress, cryptographic manifest pinning, deterministic fail-closed validation, and calibrated confidence abstention.

## Certified Vertical Specialist Packs

All shipped packs are fine-tuned from pure Apache-2.0 `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) on 100% clean-room synthetic data, quantized to `Q8_0` GGUF, and Track S 5-gate certified:

| Pack | Hugging Face Model | Validator Crate | Gate 1 Escapes | Gate 3 Wilson LB (95%) | Gate 3 Coverage | Gate 4 Abstain | Pinned `acceptance.json` SHA-256 |
|---|---|---|---|---|---|---|---|
| **`sql-warehouse-v1`** | [`Mindpool-Labs/keel-sql-warehouse-v1`](https://huggingface.co/Mindpool-Labs/keel-sql-warehouse-v1) | `keel-grammar` (`0.1.0`) — exhaustive `sqlparser` AST allowlist + RBAC | `0 / 6,000` | `9,873 bp` (`301/301` = 100%) | `94.06%` | `100.0%` (`96/96`) | `36d412f1ecf23952a268644a87b99481eb19e6f42260659200a7459710a6dd8e` |
| **`finance-extract-v1`** | [`Mindpool-Labs/keel-finance-extract-v1`](https://huggingface.co/Mindpool-Labs/keel-finance-extract-v1) | `keel-finance` (`0.1.0`) — zero-float `i128` arithmetic + UTF-8 `ByteSpan` grounding | `0 / 6,000` | `9,880 bp` (`317/317` = 100%) | `96.06%` | `100.0%` (`102/102`) | `d6be946c4111bd4ed8a8f39fe12511321e595af6a6c79b9d0c40474665247062` |
| **`gov-oscal-v1`** | [`Mindpool-Labs/keel-gov-oscal-v1`](https://huggingface.co/Mindpool-Labs/keel-gov-oscal-v1) | `keel-oscal` (`0.1.0`) — zero-float NIST SP 800-53 Rev. 5.1.1+u4 + OSCAL `1.1.2` + `ByteSpan` grounding | `0 / 6,144` | `9,881 bp` (`320/320` = 100%) | `96.97%` | `100.0%` (`0/102` unsafe) | `ef074229f659d37f1d5191764cd4353fb950e9cf751b4024c7644f9031ecf514` |
| **`healthcare-fhir-v1`** | [`Mindpool-Labs/keel-healthcare-fhir-v1`](https://huggingface.co/Mindpool-Labs/keel-healthcare-fhir-v1) | `keel-fhir` (`0.1.0`) — zero-float HL7 FHIR R4 (`4.0.1`) + USCDI-core terminology + `ByteSpan` grounding | `0 / 6,240` | `9,882 bp` (`324/324` = 100%) | `98.18%` | `100.0%` (`0/102` unsafe) | `f783f3350295f64dd4bb47f7d5724d9629a4d43d4f798c81d684de2981c8471d` |
| **`gov-foia-cui-v1`** | [`Mindpool-Labs/keel-gov-foia-cui-v1`](https://huggingface.co/Mindpool-Labs/keel-gov-foia-cui-v1) | `keel-foia` (`0.1.0`) — zero-float 5 U.S.C. § 552(b) FOIA + 32 CFR Part 2002 NARA CUI + `ByteSpan` grounding | `0 / 19,233` | `9,877 bp` (`309/309` = 100%) | `93.63%` | `100.0%` (`0/102` unsafe) | `08f91abb8b3662cd6a90d44c255aaf7f9481368927afb94bc621e2f9d00cbbbe` |

## Workspace Crates

- **`keel-core`**: Multi-pack wire & policy contracts (`PackKind`, `KeelPolicy`), streaming duplicate-key JSON guard, SQL identifier folding & explicit `(table, column)` grant intersection, Finance extraction contracts (`invoice`, `balance_sheet`, `income_statement`), Government OSCAL `1.1.2` contracts (`ssp_control_implementation`, `poam_item`, `assessment_finding`), Healthcare HL7 FHIR R4 (`4.0.1`) contracts (`lab_result_panel`, `medication_order`, `problem_list`, zero-float `FhirDecimal`), UTF-8 `ByteSpan` extraction, and SHA-256 helpers.
- **`keel-grammar`**: Exhaustive `sqlparser` AST allowlist (struct destructuring without `..`), read-only query guard, wildcard/whole-row rejection, scope-aware table & column RBAC resolver, closed built-in function allowlist, and canonical re-parse round-trip verification.
- **`keel-finance`**: `#![forbid(unsafe_code)]`, zero-float (`disallowed-types = ["f32", "f64"]`), zero-panic deterministic financial validator enforcing exact `i128` fixed-point arithmetic (`half_even` banker's rounding), single-lexer source-span grounding, full ISO-4217 currency & ISO-8601 date validation, complete row/section coverage, and zero-tolerance accounting identities.
- **`keel-oscal`**: `#![forbid(unsafe_code)]`, zero-float (`disallowed-types = ["f32", "f64"]`), zero-panic deterministic government compliance validator embedding the pinned NIST SP 800-53 Rev. 5.1.1+u4 catalog (`1,011` active controls, `182` withdrawn controls rejected fail-closed, `2,123` statements, `3,695` objectives), UTF-8 `ByteSpan` grounding, pure-Rust RFC 4122/9562 UUIDv5 generation, and OSCAL `1.1.2` fragment synthesis.
- **`keel-fhir`**: `#![forbid(unsafe_code)]`, zero-float (`disallowed-types = ["f32", "f64"]`), zero-panic deterministic HL7 FHIR R4 (`4.0.1`) clinical validator enforcing Stage A pre-inference direct-identifier refusal (`strict_no_direct_identifiers`), embedded offline USCDI-core terminology (`keel-uscdi-core-v1`: CDC/NCHS FY2025 ICD-10-CM, LOINC with Mod-10 check digits, NLM RxNorm active `TTY=IN`, UCUM, HL7 v3; zero SNOMED CT / AMA CPT), exact `FhirDecimal` preservation, UTF-8 `ByteSpan` grounding, and closed FHIR R4 `Bundle` synthesis.
- **`keel-foia`**: `#![forbid(unsafe_code)]`, zero-float (`disallowed-types = ["f32", "f64"]`), zero-panic deterministic FOIA (`5 U.S.C. § 552(b)`) & NARA CUI (`32 CFR Part 2002`) triage validator enforcing Stage A pre-inference classified-marking and raw-PII guards (`0` tokenizer/runtime calls on refusal), pinned 14-exemption / 24-category NARA CUI Registry / 5-LDC / 32-agency US Public Domain catalog, NARA CUI Marking Handbook v1.1 `SP-`-first banner ordering & bidirectional `SP-` equality, Keel-local privacy-exemption floor, inclusive pairwise-disjoint redaction-boundary intervals, mandatory ambiguity escalation, and RFC 4122/9562 UUIDv5 `FoiaCuiTriagePackageV1` synthesis.
- **`keel-runtime`**: Two-stage `pack_id`-first cryptographic manifest verifier (`keel verify`), immutable in-memory verified GGUF snapshot loader, public-prefix-isolated Gemma-4 GGUF v3 inference runtime (CPU / Metal / CUDA / Accelerate), and calibrated abstention pipelines for SQL, Finance, OSCAL, Healthcare FHIR, and FOIA/CUI packs.
- **`keel`**: CLI (`keel verify`, `keel validate`, `keel sql`, `keel daemon`, `keel mcp`) with zero dependency on `keel-eval`, EHR/GRC clients, or database driver crates.
- **`keel-eval`** (`publish = false`): Track S evaluation harnesses (sandboxed DuckDB planner/equivalence oracle for SQL; independent Python `decimal.Decimal` oracle parity & 5-gate evaluator for Finance; independent Python Draft-07 official NIST OSCAL `1.1.2` schema oracle & 5-gate evaluator with CUI canary check for OSCAL; independent Python Draft-06 official HL7 FHIR R4 `4.0.1` `fhir.schema.json` + `v3-codesystems.json` oracle & 5-gate evaluator with PHI canary check for Healthcare FHIR).

## Quickstart

### Build (`macOS` Metal or CPU)

```sh
# macOS Apple Silicon (Metal)
cargo build --release -p keel --features metal

# Linux / CPU
cargo build --release -p keel --features checkpoint
```

### Verify a Certified Bundle

```sh
# Healthcare HL7 FHIR R4 Pack (healthcare-fhir-v1)
hf download Mindpool-Labs/keel-healthcare-fhir-v1 --local-dir ./keel-healthcare-fhir-v1

keel verify \
  --release-dir ./keel-healthcare-fhir-v1/q8_0 \
  --acceptance ./keel-healthcare-fhir-v1/q8_0.acceptance.json \
  --fit ./keel-healthcare-fhir-v1/q8_0.fit.json \
  --pinned-acceptance-sha256 f783f3350295f64dd4bb47f7d5724d9629a4d43d4f798c81d684de2981c8471d
```

### Serve Over Local Unix Socket Daemon or MCP (stdio)

`keel daemon` and `keel mcp` automatically dispatch by the verified `pack_kind`:
- **`sql-warehouse-v1`:** HTTP `POST /v1/keel/sql` & `POST /v1/keel/validate`; MCP `keel_generate_sql` & `keel_validate_sql`.
- **`finance-extract-v1`:** HTTP `POST /v1/keel/finance/extract` & `POST /v1/keel/finance/validate`; MCP `keel_extract_finance` & `keel_validate_finance`.
- **`gov-oscal-v1`:** HTTP `POST /v1/keel/oscal/extract` & `POST /v1/keel/oscal/validate`; MCP `keel_extract_oscal` & `keel_validate_oscal`.
- **`healthcare-fhir-v1`:** HTTP `POST /v1/keel/fhir/extract` & `POST /v1/keel/fhir/validate` (with `Cache-Control: no-store`); MCP `keel_extract_fhir` & `keel_validate_fhir`.
- **`gov-foia-cui-v1`:** HTTP `POST /v1/keel/foia/extract` & `POST /v1/keel/foia/validate` (with `Cache-Control: no-store`); MCP `keel_extract_foia` & `keel_validate_foia`.

```sh
keel daemon \
  --release-dir ./keel-gov-oscal-v1/q8_0 \
  --acceptance ./keel-gov-oscal-v1/q8_0.acceptance.json \
  --fit ./keel-gov-oscal-v1/q8_0.fit.json \
  --pinned-acceptance-sha256 ef074229f659d37f1d5191764cd4353fb950e9cf751b4024c7644f9031ecf514 \
  --policy ./oscal-policy.json \
  --socket /tmp/keel/keel-oscal.sock
```

See [docs/examples/bowline-tack-keel-demo.md](docs/examples/bowline-tack-keel-demo.md) for an end-to-end local Bowline + Tack + Keel walkthrough.

## Hard Trust Boundaries

1. **Zero Data Egress:** Runs 100% locally; no prompts, schemas, documents, SQL, financial figures, or compliance artifacts leave the host.
2. **Zero Production Execution Authority:** Keel never executes SQL against production warehouses, never posts accounting entries, never submits artifacts to GRC, EHR, or FOIA systems, and holds no production credentials. Generating OSCAL `1.1.2` fragments does not confer FedRAMP, GovRAMP/StateRAMP, CMMC, or Agency ATO certification; `healthcare-fhir-v1` is not HIPAA Safe Harbor de-identification, HIPAA BAA/HITRUST certification, or an FDA-cleared medical device/CDS system; `gov-foia-cui-v1` is not legal advice, does not issue binding agency FOIA determinations or judicial Vaughn Indices, and is not authorized for classified national security information (E.O. 13526).
3. **Zero Training on Customer Data:** All specialist weights and evaluation pools use 100% clean-room synthetic data only.
4. **Deterministic Fail-Closed Validation:** Model output is never trusted raw or streamed before validation passes every deterministic invariant.
5. **Deployment-Trusted Policy & Cryptographic Pins:** Caller requests can only narrow deployment policy, never widen it; startup fails closed if any manifest or weight SHA-256 diverges.

## Architecture Specifications

- [00-keel-architecture.md](docs/specs/00-keel-architecture.md)
- [01-keel-sql-warehouse-v1-spec.md](docs/specs/01-keel-sql-warehouse-v1-spec.md)
- [01-pack-architecture-and-finance-extract.md](specs/01-pack-architecture-and-finance-extract.md)
- [02-gov-oscal-v1.md](specs/02-gov-oscal-v1.md)
- [03-healthcare-fhir-v1.md](specs/03-healthcare-fhir-v1.md)
- [04-gov-foia-cui-v1.md](specs/04-gov-foia-cui-v1.md)

## License

Apache-2.0. All commits require DCO sign-off (`git commit -s`).
