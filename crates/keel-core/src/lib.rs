//! Wire and policy types for Keel.
//!
//! This crate holds the `serde` types for the Phase 0 contracts, the
//! `DuckDB` identifier folding rules, the policy intersection that builds
//! `effective_schema`, and SHA-256 helpers. It has no SQL parser and no
//! database driver.

pub mod error;
pub mod hash;
pub mod identifier;
pub mod limits;
pub mod reduce;
pub mod wire;

pub use error::CoreError;
pub use reduce::{
    normalize_policy, reduce_schema, EffectiveColumn, EffectiveSchema, NormalizedPolicy, Reduction,
};
pub use wire::{
    AbstainReasonCode, ColumnRef, ColumnSpec, Dialect, KeelPolicyV1, KeelSqlRequestV1,
    KeelSqlResponseV1, KeelValidateRequestV1, Provenance, RbacAllowlist, RefuseReasonCode,
    SchemaSpec, TableSpec, Verification,
};
