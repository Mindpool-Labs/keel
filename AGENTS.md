# Keel — Agent & Contributor Guide

## Hard Trust Boundaries
- Keel **never** executes SQL against production warehouses and never holds warehouse credentials.
- `keel-eval` is `publish = false`; `cargo tree -p keel` MUST NEVER include `keel-eval`, `duckdb`, or any database driver crate.
- `keel-grammar` pins `sqlparser` to an exact version (`=x.y.z`) and uses exhaustive `match` + struct destructuring **without `..`** so AST changes fail compilation.
- Caller requests can ONLY narrow `KeelPolicyV1.allowed_columns`; an absent `(table, column)` pair always means deny.
- Zero internal/commercial names or local paths anywhere in the repo.
- Every commit requires DCO sign-off (`git commit -s`).

## Verification Gates
```sh
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
! cargo tree -p keel | grep -E "keel-eval|duckdb|postgres|rusqlite"
```
