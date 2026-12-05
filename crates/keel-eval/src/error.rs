//! Evaluation errors. Every limit hit is an error, and every error counts as a
//! failed evaluation.

use keel_core::wire::RefuseReasonCode;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EvalError {
    /// `DuckDB` rejected a statement, or the sandbox refused an operation.
    #[error("duckdb error: {0}")]
    Duckdb(#[from] duckdb::Error),
    /// The grammar refused a query before it reached the sandbox.
    #[error("query refused by keel-grammar: {0:?}")]
    Refused(RefuseReasonCode),
    /// A result set exceeded the row cap.
    #[error("row cap of {0} exceeded")]
    RowCapExceeded(usize),
    /// The wall-clock limit expired and the query was interrupted.
    #[error("wall-clock limit expired")]
    Timeout,
    /// The gold query returned no rows, so it proves nothing.
    #[error("gold query returned no rows")]
    EmptyGold,
    /// An `ORDER BY` key is neither an ordinal nor a plain output column.
    #[error("unsupported ORDER BY key in gold query")]
    UnsupportedOrderKey,
    /// The gold query has `LIMIT` without `ORDER BY`, so its rows are not fixed.
    #[error("gold query has LIMIT without ORDER BY")]
    LimitWithoutOrder,
    /// The `json_serialize_sql` oracle rejected or disagreed with the query.
    #[error("oracle disagreement: {0}")]
    Oracle(String),
    /// The sandbox failed its own startup check.
    #[error("sandbox check failed: {0}")]
    Sandbox(String),
    /// A schema column type is not one of the supported `DuckDB` types.
    #[error("column type is not a supported type: {0:?}")]
    InvalidColumnType(String),
    /// A validated query reached a sandbox built from a different schema.
    #[error("query was validated against a different schema")]
    SchemaMismatch,
    /// The collected result exceeded the byte cap.
    #[error("result exceeds {0} bytes")]
    ResultTooLarge(usize),
    /// A result set given to the comparison is malformed.
    #[error("malformed result set: {0}")]
    MalformedResult(&'static str),
}
