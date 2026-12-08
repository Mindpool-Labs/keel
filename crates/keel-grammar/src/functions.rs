//! The closed built-in function allowlist.
//!
//! The list belongs to the runtime. A pack may narrow it, never widen it.
//! Schema-qualified calls never match an entry, so they are refused.

/// Unqualified, ASCII-lowercase function names that candidate SQL may call.
pub const ALLOWED_FUNCTIONS: &[&str] = &[
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "coalesce",
    "nullif",
    "abs",
    "round",
    "floor",
    "ceil",
    "ceiling",
    "lower",
    "upper",
    "trim",
    "ltrim",
    "rtrim",
    "length",
    "substring",
    "concat",
    "replace",
    "date_trunc",
    "date_part",
    "extract",
    "row_number",
    "rank",
    "dense_rank",
    "lag",
    "lead",
    "first_value",
    "last_value",
];

/// Aggregate function names in [`ALLOWED_FUNCTIONS`] (when called without `OVER`).
pub const AGGREGATE_FUNCTIONS: &[&str] = &["count", "sum", "avg", "min", "max"];

/// Returns true when `name` is an entry of [`ALLOWED_FUNCTIONS`].
///
/// The caller passes the folded name. This function does no folding.
#[must_use]
pub fn is_allowed_function(name: &str) -> bool {
    ALLOWED_FUNCTIONS.contains(&name)
}

/// Returns true when `name` is an entry of [`AGGREGATE_FUNCTIONS`].
///
/// The caller passes the folded name. This function does no folding.
#[must_use]
pub fn is_aggregate_function(name: &str) -> bool {
    AGGREGATE_FUNCTIONS.contains(&name)
}
