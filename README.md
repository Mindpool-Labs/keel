# Keel

**Local System 2 Vertical Specialist SLM Runtime & Deterministic SQL Validator (Apache-2.0)**

Keel pairs with [OIPS](https://github.com/Mindpool-Labs/oips) (governance standard), [Bowline](https://github.com/Mindpool-Labs/bowline) (deterministic control plane), and [Tack](https://github.com/Mindpool-Labs/tack) (`<90 ms` System 1 classifier) to run domain-specific vertical SLMs 100% locally inside your trust boundary with zero data egress and deterministic AST/RBAC validation.

## Status

**Phase 0 (Incubation — Deterministic Validator & Evaluation Harness):**
- `keel-core`: Authoritative wire & policy types (`KeelPolicyV1`, `KeelSqlRequestV1`, `KeelSqlResponseV1`, `KeelValidateRequestV1`), DuckDB ASCII case-insensitive identifier folding, collision detection, explicit positive `(table, column)` grant intersection, and SHA-256 helpers.
- `keel-grammar`: Exhaustive `sqlparser` AST allowlist (struct destructuring without `..`), read-only query guard, wildcard/whole-row rejection, scope-aware table & column RBAC resolver, runtime-owned closed built-in function allowlist, and canonical re-parse round-trip verification.
- `keel-eval` (`publish = false`): Sandboxed DuckDB `EXPLAIN` planner & execution-equivalence harness (`enable_external_access = false`, `lock_configuration = true`, `TimeZone = 'UTC'`).
- `keel`: CLI (`keel validate --policy <path> --input <path>`) with zero dependency on `keel-eval` or database driver crates.

## Hard Trust Boundaries

1. **Zero Data Egress:** Runs 100% locally; no prompts, schemas, or SQL leave the host.
2. **Zero Production Execution Authority:** Keel never executes SQL against production warehouses or holds warehouse credentials.
3. **Zero Training on Customer Data:** All specialist weights and pools use clean-room synthetic data only.
4. **Deterministic Fail-Closed Validation:** Model output is never trusted raw or streamed before validation.
5. **Deployment-Trusted Explicit `(table, column)` Grants:** Caller requests can only narrow `KeelPolicyV1`, never widen it.

## Architecture Specifications

- [00-keel-architecture.md](docs/specs/00-keel-architecture.md)
- [01-keel-sql-warehouse-v1-spec.md](docs/specs/01-keel-sql-warehouse-v1-spec.md)

## License

Apache-2.0. All commits require DCO sign-off (`git commit -s`).
