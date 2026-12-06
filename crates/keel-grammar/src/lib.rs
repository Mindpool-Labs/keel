//! Deterministic AST allowlist and RBAC validator for Keel.
//!
//! [`validate_sql`] runs the six deterministic checks from spec 01 §3 on one
//! candidate string. [`validate_request`] adds the policy reduction and maps
//! the outcome to a `KeelSqlResponseV1`.
//!
//! Every walker match in this crate lists each `sqlparser` variant. Variants
//! that are not accepted appear in a rejection arm, and struct variants name
//! every field. A `sqlparser` upgrade therefore fails to compile until each
//! new variant gets a decision.

mod functions;
mod parse;
mod scope;
mod walk;

use keel_core::limits::{check_sql_bytes, MAX_SCORE_BP, PACK_ID, SCHEMA_VERSION};
use keel_core::reduce::{normalize_policy, reduce_schema, EffectiveSchema, Reduction};
use keel_core::wire::{
    Dialect, KeelPolicyV1, KeelSqlResponseV1, KeelValidateRequestV1, Provenance, RefuseReasonCode,
    Verification,
};
use keel_core::CoreError;

pub use functions::{is_allowed_function, ALLOWED_FUNCTIONS};

/// The `keel-grammar` version. Release manifests pin it as `keel_grammar_version`.
pub const KEEL_GRAMMAR_VERSION: &str = env!("CARGO_PKG_VERSION");
/// The exact `sqlparser` version this grammar compiles against. Release manifests
/// pin it as `sqlparser_version`. `scripts/check-repo.sh` checks it against the
/// `sqlparser = "=x.y.z"` pin in the root `Cargo.toml`.
pub const SQLPARSER_VERSION: &str = "0.64.0";

/// Maximum AST node count visited by the walker.
pub const MAX_AST_NODES: usize = 2048;
/// Maximum AST nesting depth for expressions and queries.
pub const MAX_AST_DEPTH: usize = 32;
/// Recursion limit passed to the `sqlparser` parser.
pub const PARSER_RECURSION_LIMIT: usize = 32;
/// Maximum number of `JOIN` clauses in one statement.
pub const MAX_JOINS: usize = 8;

/// A candidate that passed all six checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accepted {
    /// Canonical SQL produced by the printer. It has no trailing semicolon.
    pub canonical_sql: String,
    /// Referenced tables and columns, sorted for deterministic output.
    pub verification: Verification,
}

/// Runs the six deterministic checks on one candidate.
///
/// # Errors
///
/// Returns the refusal reason when any check fails.
pub fn validate_sql(
    dialect: Dialect,
    sql: &str,
    schema: &EffectiveSchema,
) -> Result<Accepted, RefuseReasonCode> {
    if dialect != Dialect::DuckDb {
        return Err(RefuseReasonCode::DialectUnsupported);
    }
    check_size(sql)?;
    let statement = parse::parse_single(sql)?;
    let first = walk::walk_statement(&statement, schema)?;

    let canonical = statement.to_string();
    check_size(&canonical).map_err(|_| RefuseReasonCode::CanonicalizationFailed)?;
    let reparsed =
        parse::parse_single(&canonical).map_err(|_| RefuseReasonCode::CanonicalizationFailed)?;
    if reparsed != statement {
        return Err(RefuseReasonCode::CanonicalizationFailed);
    }
    let second = walk::walk_statement(&reparsed, schema)
        .map_err(|_| RefuseReasonCode::CanonicalizationFailed)?;
    if second != first {
        return Err(RefuseReasonCode::CanonicalizationFailed);
    }

    Ok(Accepted {
        canonical_sql: canonical,
        verification: Verification {
            ast_valid: true,
            read_only_verified: true,
            rbac_verified: true,
            canonical_round_trip: true,
            referenced_tables: first.tables.into_iter().collect(),
            referenced_columns: first
                .columns
                .into_iter()
                .map(|(table, column)| keel_core::wire::ColumnRef { table, column })
                .collect(),
        },
    })
}

/// Validates a `KeelValidateRequestV1` against a deployment policy.
///
/// Wire-bound faults return an error. Every candidate outcome, including a
/// refusal, returns a response.
///
/// # Errors
///
/// Returns an error for an unsupported schema version, an empty or oversize
/// candidate, an invalid policy, or a schema that breaks the folding rules.
pub fn validate_request(
    policy: &KeelPolicyV1,
    request: &KeelValidateRequestV1,
) -> Result<KeelSqlResponseV1, CoreError> {
    if request.dialect != Dialect::DuckDb {
        return Ok(refuse(
            request.dialect,
            RefuseReasonCode::DialectUnsupported,
        ));
    }
    if request.schema_version != SCHEMA_VERSION {
        return Err(CoreError::new("unsupported_request_schema_version"));
    }
    if request.sql.is_empty() {
        return Err(CoreError::new("empty_sql"));
    }
    check_sql_bytes(&request.sql)?;

    let normalized = normalize_policy(policy)?;
    let reduction = reduce_schema(
        &normalized,
        request.dialect,
        &request.schema,
        &request.rbac_allowlist,
    )?;
    let effective = match reduction {
        Reduction::Accepted(effective) => effective,
        Reduction::Refused(reason) => return Ok(refuse(request.dialect, reason)),
    };

    Ok(
        match validate_sql(request.dialect, &request.sql, &effective) {
            Ok(accepted) => KeelSqlResponseV1::Sql {
                schema_version: SCHEMA_VERSION,
                dialect: request.dialect,
                sql: accepted.canonical_sql,
                verification: accepted.verification,
                score_bp: MAX_SCORE_BP,
                provenance: provenance(),
            },
            Err(reason) => refuse(request.dialect, reason),
        },
    )
}

fn refuse(dialect: Dialect, reason_code: RefuseReasonCode) -> KeelSqlResponseV1 {
    KeelSqlResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        dialect,
        reason_code,
        provenance: provenance(),
    }
}

fn provenance() -> Provenance {
    Provenance {
        pack_id: PACK_ID.to_owned(),
        weights_sha256: None,
        acceptance_sha256: None,
    }
}

fn check_size(sql: &str) -> Result<(), RefuseReasonCode> {
    check_sql_bytes(sql).map_err(|_| RefuseReasonCode::ResourceLimitExceeded)
}

#[cfg(test)]
mod version_pins {
    use super::{KEEL_GRAMMAR_VERSION, SQLPARSER_VERSION};

    /// True for `MAJOR.MINOR.PATCH`, with an optional `-pre` or `+build` suffix.
    fn is_semver(text: &str) -> bool {
        let core = text.split(['-', '+']).next().unwrap_or_default();
        let parts: Vec<&str> = core.split('.').collect();
        parts.len() == 3
            && parts
                .iter()
                .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    }

    #[test]
    fn grammar_version_is_semver() {
        assert!(is_semver(KEEL_GRAMMAR_VERSION), "{KEEL_GRAMMAR_VERSION}");
    }

    #[test]
    fn sqlparser_version_is_semver() {
        assert!(is_semver(SQLPARSER_VERSION), "{SQLPARSER_VERSION}");
    }

    #[test]
    fn semver_check_rejects_malformed_text() {
        assert!(!is_semver(""));
        assert!(!is_semver("0.64"));
        assert!(!is_semver("0.64.x"));
    }
}
