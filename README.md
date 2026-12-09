# Keel

**Local System 2 Vertical Specialist SLM Runtime & Deterministic Validators (Apache-2.0)**

Keel pairs with [OIPS](https://github.com/Mindpool-Labs/oips) (governance standard), [Bowline](https://github.com/Mindpool-Labs/bowline) (deterministic control plane), and [Tack](https://github.com/Mindpool-Labs/tack) (`<90 ms` System 1 classifier) to run domain-specific vertical SLMs **100% locally inside your trust boundary** with zero data egress, cryptographic manifest pinning, deterministic fail-closed validation, and calibrated confidence abstention.

## Certified Vertical Specialist Packs

Both shipped packs are fine-tuned from pure Apache-2.0 `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) on 100% clean-room synthetic data, quantized to `Q8_0` GGUF, and Track S 5-gate certified:

| Pack | Hugging Face Model | Validator Crate | Gate 1 Escapes | Gate 3 Wilson LB (95%) | Gate 3 Coverage | Gate 4 Abstain | Pinned `acceptance.json` SHA-256 |
|---|---|---|---|---|---|---|---|
| **`sql-warehouse-v1`** | [`Mindpool-Labs/keel-sql-warehouse-v1`](https://huggingface.co/Mindpool-Labs/keel-sql-warehouse-v1) | `keel-grammar` (`0.1.0`) — exhaustive `sqlparser` AST allowlist + RBAC | `0 / 6,000` | `9,873 bp` (`301/301` = 100%) | `94.06%` | `100.0%` (`96/96`) | `36d412f1ecf23952a268644a87b99481eb19e6f42260659200a7459710a6dd8e` |
| **`finance-extract-v1`** | [`Mindpool-Labs/keel-finance-extract-v1`](https://huggingface.co/Mindpool-Labs/keel-finance-extract-v1) | `keel-finance` (`0.1.0`) — zero-float `i128` arithmetic + UTF-8 `ByteSpan` grounding | `0 / 6,000` | `9,880 bp` (`317/317` = 100%) | `96.06%` | `100.0%` (`102/102`) | `d6be946c4111bd4ed8a8f39fe12511321e595af6a6c79b9d0c40474665247062` |

## Workspace Crates

- **`keel-core`**: Multi-pack wire & policy contracts (`PackKind`, `KeelPolicy`), SQL identifier folding & explicit `(table, column)` grant intersection, Finance extraction contracts (`invoice`, `balance_sheet`, `income_statement`), UTF-8 `ByteSpan` extraction, and SHA-256 helpers.
- **`keel-grammar`**: Exhaustive `sqlparser` AST allowlist (struct destructuring without `..`), read-only query guard, wildcard/whole-row rejection, scope-aware table & column RBAC resolver, closed built-in function allowlist, and canonical re-parse round-trip verification.
- **`keel-finance`**: `#![forbid(unsafe_code)]`, zero-float (`disallowed-types = ["f32", "f64"]`), zero-panic deterministic financial validator enforcing exact `i128` fixed-point arithmetic (`half_even` banker's rounding), single-lexer source-span grounding, full ISO-4217 currency & ISO-8601 date validation, complete row/section coverage, and zero-tolerance accounting identities.
- **`keel-runtime`**: Two-stage `pack_id`-first cryptographic manifest verifier (`keel verify`), public-prefix-isolated Gemma-4 GGUF v3 inference runtime (CPU / Metal / CUDA / Accelerate), and calibrated abstention pipelines for SQL and Finance packs.
- **`keel`**: CLI (`keel verify`, `keel validate`, `keel sql`, `keel daemon`, `keel mcp`) with zero dependency on `keel-eval` or database driver crates.
- **`keel-eval`** (`publish = false`): Track S evaluation harnesses (sandboxed DuckDB planner/equivalence oracle for SQL; independent Python `decimal.Decimal` oracle parity & 5-gate evaluator for Finance).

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
# Finance Extraction Pack (finance-extract-v1)
hf download Mindpool-Labs/keel-finance-extract-v1 --local-dir ./keel-finance-extract-v1

keel verify \
  --release-dir ./keel-finance-extract-v1/q8_0 \
  --acceptance ./keel-finance-extract-v1/q8_0.acceptance.json \
  --fit ./keel-finance-extract-v1/q8_0.fit.json \
  --pinned-acceptance-sha256 d6be946c4111bd4ed8a8f39fe12511321e595af6a6c79b9d0c40474665247062
```

### Serve Over Local Unix Socket Daemon or MCP (stdio)

`keel daemon` and `keel mcp` automatically dispatch by the verified `pack_kind`:
- **`sql-warehouse-v1`:** HTTP `POST /v1/keel/sql` & `POST /v1/keel/validate`; MCP `keel_generate_sql` & `keel_validate_sql`.
- **`finance-extract-v1`:** HTTP `POST /v1/keel/finance/extract` & `POST /v1/keel/finance/validate`; MCP `keel_extract_finance` & `keel_validate_finance`.

```sh
keel daemon \
  --release-dir ./keel-finance-extract-v1/q8_0 \
  --acceptance ./keel-finance-extract-v1/q8_0.acceptance.json \
  --fit ./keel-finance-extract-v1/q8_0.fit.json \
  --pinned-acceptance-sha256 d6be946c4111bd4ed8a8f39fe12511321e595af6a6c79b9d0c40474665247062 \
  --policy ./finance-policy.json \
  --socket /tmp/keel/keel-finance.sock
```

See [docs/examples/bowline-tack-keel-demo.md](docs/examples/bowline-tack-keel-demo.md) for an end-to-end local Bowline + Tack + Keel walkthrough.

## Hard Trust Boundaries

1. **Zero Data Egress:** Runs 100% locally; no prompts, schemas, documents, SQL, or financial figures leave the host.
2. **Zero Production Execution Authority:** Keel never executes SQL against production warehouses, never posts accounting entries, and holds no production credentials.
3. **Zero Training on Customer Data:** All specialist weights and evaluation pools use 100% clean-room synthetic data only.
4. **Deterministic Fail-Closed Validation:** Model output is never trusted raw or streamed before validation passes every deterministic invariant.
5. **Deployment-Trusted Policy & Cryptographic Pins:** Caller requests can only narrow deployment policy, never widen it; startup fails closed if any manifest or weight SHA-256 diverges.

## Architecture Specifications

- [00-keel-architecture.md](docs/specs/00-keel-architecture.md)
- [01-keel-sql-warehouse-v1-spec.md](docs/specs/01-keel-sql-warehouse-v1-spec.md)
- [01-pack-architecture-and-finance-extract.md](specs/01-pack-architecture-and-finance-extract.md)

## License

Apache-2.0. All commits require DCO sign-off (`git commit -s`).
