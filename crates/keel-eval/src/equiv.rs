//! Execution-equivalence harness.
//!
//! The gold query sets the rules. A query with `ORDER BY` compares as a
//! sequence of tie groups. Gold ties are rows whose sort keys are exactly
//! equal, with no float tolerance. Each candidate window of the same size
//! must hold rows with those keys, and the rows in the window must form a
//! multiset. A query without `ORDER BY` compares as one multiset. Columns
//! compare by position. A candidate that fails any gate, hits the row cap,
//! or hits the timeout is not equivalent.

use std::time::Duration;

use keel_core::reduce::EffectiveSchema;
use serde_json::Value as Json;

use crate::cell::{multiset_equal, rows_exact_equal, Cell, ResultSet};
use crate::error::EvalError;
use crate::oracle;
use crate::sandbox::Sandbox;
use crate::Validated;

/// Resource limits for one evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum rows collected from one query.
    pub row_cap: usize,
    /// Wall-clock limit for one query.
    pub timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            row_cap: 10_000,
            timeout: Duration::from_secs(10),
        }
    }
}

/// Why a candidate is not equivalent to the gold query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mismatch {
    /// The candidate failed the planner, the oracle, or execution.
    CandidateRejected(String),
    ColumnCount,
    RowCount,
    /// Tie groups differ in number, order, or key values.
    OrderKeys,
    /// Rows differ as a multiset, within a tie group or overall.
    Rows,
}

/// The outcome of one equivalence check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Equivalent,
    NotEquivalent(Mismatch),
}

/// Checks a candidate against the gold query on one dataset.
///
/// `dataset` is trusted setup SQL, such as seeded `INSERT` statements. It runs
/// after the schema is created and before any query.
///
/// # Errors
///
/// Returns an error when the gold query cannot be evaluated: it fails the
/// oracle, fails to run, returns no rows, or has an `ORDER BY` key this
/// harness cannot read. A candidate failure is a verdict, not an error.
pub fn check_equivalence(
    schema: &EffectiveSchema,
    dataset: &str,
    gold: &Validated,
    candidate: &Validated,
    limits: Limits,
) -> Result<Verdict, EvalError> {
    let sandbox = Sandbox::with_schema(schema)?;
    sandbox.execute_trusted(dataset)?;

    oracle::check_oracle(&sandbox, gold, limits.timeout)?;
    let gold_tree = oracle::serialize(&sandbox, gold, limits.timeout)?;
    let gold_rows = sandbox.run(gold, limits.row_cap, limits.timeout)?;
    if gold_rows.rows.is_empty() {
        return Err(EvalError::EmptyGold);
    }
    let order = order_positions(&gold_tree, &gold_rows.columns)?;

    if let Err(error) = oracle::check_oracle(&sandbox, candidate, limits.timeout) {
        return Ok(Verdict::NotEquivalent(Mismatch::CandidateRejected(
            error.to_string(),
        )));
    }
    if let Err(error) = sandbox.explain(candidate, limits.timeout) {
        return Ok(Verdict::NotEquivalent(Mismatch::CandidateRejected(
            error.to_string(),
        )));
    }
    let candidate_rows = match sandbox.run(candidate, limits.row_cap, limits.timeout) {
        Ok(rows) => rows,
        Err(error) => {
            return Ok(Verdict::NotEquivalent(Mismatch::CandidateRejected(
                error.to_string(),
            )))
        }
    };

    compare(&gold_rows, &candidate_rows, order.as_deref())
}

/// Compares two result sets. `order` holds the `ORDER BY` column positions.
///
/// # Errors
///
/// Returns [`EvalError::EmptyGold`] for a gold set with no rows,
/// [`EvalError::MalformedResult`] for rows whose width differs from the column
/// count, and the same error for an `ORDER BY` position outside the columns.
/// A candidate that differs is a verdict, not an error.
pub fn compare(
    gold: &ResultSet,
    candidate: &ResultSet,
    order: Option<&[usize]>,
) -> Result<Verdict, EvalError> {
    if gold.rows.is_empty() {
        return Err(EvalError::EmptyGold);
    }
    if gold.rows.iter().any(|row| row.len() != gold.columns.len())
        || candidate
            .rows
            .iter()
            .any(|row| row.len() != candidate.columns.len())
    {
        return Err(EvalError::MalformedResult(
            "row width differs from column count",
        ));
    }
    if let Some(keys) = order {
        if keys.iter().any(|&position| position >= gold.columns.len()) {
            return Err(EvalError::MalformedResult("ORDER BY position out of range"));
        }
    }
    if gold.columns.len() != candidate.columns.len() {
        return Ok(Verdict::NotEquivalent(Mismatch::ColumnCount));
    }
    if gold.rows.len() != candidate.rows.len() {
        return Ok(Verdict::NotEquivalent(Mismatch::RowCount));
    }
    let Some(keys) = order else {
        return Ok(if multiset_equal(&gold.rows, &candidate.rows) {
            Verdict::Equivalent
        } else {
            Verdict::NotEquivalent(Mismatch::Rows)
        });
    };
    Ok(compare_tie_groups(&gold.rows, &candidate.rows, keys))
}

/// Compares rows in gold tie groups. Gold groups use exact key equality.
fn compare_tie_groups(gold: &[Vec<Cell>], candidate: &[Vec<Cell>], keys: &[usize]) -> Verdict {
    let mut start = 0;
    for (gold_key, members) in tie_groups(gold, keys) {
        let end = start + members.len();
        let Some(window) = candidate.get(start..end) else {
            return Verdict::NotEquivalent(Mismatch::OrderKeys);
        };
        for row in window {
            let row_key: Vec<Cell> = keys.iter().filter_map(|&k| row.get(k).cloned()).collect();
            if !rows_exact_equal(&gold_key, &row_key) {
                return Verdict::NotEquivalent(Mismatch::OrderKeys);
            }
        }
        if !multiset_equal(&members, window) {
            return Verdict::NotEquivalent(Mismatch::Rows);
        }
        start = end;
    }
    Verdict::Equivalent
}

type Group = (Vec<Cell>, Vec<Vec<Cell>>);

/// Splits gold rows into runs of consecutive rows with exactly equal keys.
fn tie_groups(rows: &[Vec<Cell>], keys: &[usize]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for row in rows {
        let key: Vec<Cell> = keys.iter().filter_map(|&k| row.get(k).cloned()).collect();
        match groups.last_mut() {
            Some((last_key, members)) if rows_exact_equal(last_key, &key) => {
                members.push(row.clone());
            }
            _ => groups.push((key, vec![row.clone()])),
        }
    }
    groups
}

/// Reads the `ORDER BY` column positions from the gold query's JSON tree.
///
/// Returns `None` when the query has no `ORDER BY`.
fn order_positions(tree: &Json, columns: &[String]) -> Result<Option<Vec<usize>>, EvalError> {
    let modifiers = tree
        .get("statements")
        .and_then(|statements| statements.get(0))
        .and_then(|statement| statement.get("node"))
        .and_then(|node| node.get("modifiers"))
        .and_then(Json::as_array)
        .cloned()
        .unwrap_or_default();

    let mut keys: Option<Vec<usize>> = None;
    let mut limited = false;
    for modifier in &modifiers {
        match modifier.get("type").and_then(Json::as_str) {
            Some("ORDER_MODIFIER") => {
                let orders = modifier
                    .get("orders")
                    .and_then(Json::as_array)
                    .ok_or(EvalError::UnsupportedOrderKey)?;
                for order in orders {
                    let expression = order
                        .get("expression")
                        .ok_or(EvalError::UnsupportedOrderKey)?;
                    let position = order_key_position(expression, columns)?;
                    keys.get_or_insert_with(Vec::new).push(position);
                }
            }
            Some("LIMIT_MODIFIER") => {
                let present = |field: &str| modifier.get(field).is_some_and(|v| !v.is_null());
                limited |= present("limit") || present("offset");
            }
            Some("DISTINCT_MODIFIER") => {}
            _ => return Err(EvalError::UnsupportedOrderKey),
        }
    }
    if limited && keys.is_none() {
        return Err(EvalError::LimitWithoutOrder);
    }
    Ok(keys)
}

fn order_key_position(expression: &Json, columns: &[String]) -> Result<usize, EvalError> {
    match expression.get("class").and_then(Json::as_str) {
        Some("CONSTANT") => {
            let literal = expression
                .get("literal")
                .ok_or(EvalError::UnsupportedOrderKey)?;
            if literal.get("kind").and_then(Json::as_str) != Some("INTEGER") {
                return Err(EvalError::UnsupportedOrderKey);
            }
            let ordinal: usize = literal
                .get("text")
                .and_then(Json::as_str)
                .and_then(|text| text.parse().ok())
                .ok_or(EvalError::UnsupportedOrderKey)?;
            if (1..=columns.len()).contains(&ordinal) {
                Ok(ordinal - 1)
            } else {
                Err(EvalError::UnsupportedOrderKey)
            }
        }
        Some("COLUMN_REF") => {
            let names = expression
                .get("column_names")
                .and_then(Json::as_array)
                .ok_or(EvalError::UnsupportedOrderKey)?;
            let [name] = names.as_slice() else {
                return Err(EvalError::UnsupportedOrderKey);
            };
            let name = name.as_str().ok_or(EvalError::UnsupportedOrderKey)?;
            columns
                .iter()
                .position(|column| column == name)
                .ok_or(EvalError::UnsupportedOrderKey)
        }
        _ => Err(EvalError::UnsupportedOrderKey),
    }
}
