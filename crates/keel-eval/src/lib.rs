//! Sandboxed `DuckDB` evaluation harness for Keel (`publish = false`).
//!
//! Every query that reaches the sandbox first passes `keel-grammar`. The
//! [`Validated`] type carries that proof, and the sandbox methods accept only
//! it. The harness has three gates:
//!
//! 1. the planner gate ([`Sandbox::explain`]),
//! 2. the `json_serialize_sql` oracle ([`oracle::check_oracle`]), and
//! 3. execution equivalence ([`equiv::check_equivalence`]).
//!
//! [`gate3`] runs these gates over a seeded evaluation pool, and [`pool`]
//! verifies a whole JSONL pool for the `keel-eval verify-pool` command.

pub mod cell;
pub mod equiv;
pub mod error;
pub mod gate3;
pub mod oracle;
pub mod pool;
pub mod sandbox;
pub mod track_s;
pub mod track_s_fhir;
pub mod track_s_finance;
pub mod track_s_foia;
pub mod track_s_oscal;

mod column_type;

use keel_core::reduce::EffectiveSchema;
use keel_core::wire::{Dialect, Verification};
use keel_grammar::validate_sql;

pub use cell::{Cell, ResultSet};
pub use error::EvalError;
pub use sandbox::Sandbox;

/// A query that `keel-grammar` accepted, in canonical form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Validated {
    sql: String,
    verification: Verification,
    schema: EffectiveSchema,
}

impl Validated {
    /// Runs the grammar on `sql` and keeps the canonical form on success.
    ///
    /// The query is bound to `schema`. A sandbox accepts it only when the
    /// sandbox was built from an equal schema.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::Refused`] with the grammar's reason code.
    pub fn new(sql: &str, schema: &EffectiveSchema) -> Result<Self, EvalError> {
        let accepted = validate_sql(Dialect::DuckDb, sql, schema).map_err(EvalError::Refused)?;
        Ok(Self {
            sql: accepted.canonical_sql,
            verification: accepted.verification,
            schema: schema.clone(),
        })
    }

    /// Returns the schema this query was validated against.
    pub(crate) fn schema(&self) -> &EffectiveSchema {
        &self.schema
    }

    /// Returns the canonical SQL.
    #[must_use]
    pub fn sql(&self) -> &str {
        &self.sql
    }

    /// Returns the grammar's verification record.
    #[must_use]
    pub fn verification(&self) -> &Verification {
        &self.verification
    }
}
