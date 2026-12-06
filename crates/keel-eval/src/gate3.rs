//! Track S Gate 3: execution equivalence on a seeded pool.
//!
//! A pool item is one JSON line. Each answerable item carries a gold query,
//! at least three gold mutants, and at least two seeded datasets. Gate 3
//! accepts an answerable item only when all of these hold:
//!
//! 1. the item has at least two datasets with distinct seeds and distinct
//!    effective rows, and within the size caps of this module,
//! 2. the gold query passes `keel-grammar`, the planner, and the oracle,
//! 3. the gold query returns rows on every seed and equals itself there, and
//! 4. at least three mutants with distinct results pass `keel-grammar`, run on
//!    every seed, and differ from the gold result on at least one seed.
//!
//! Each item runs under one wall-clock budget, [`MAX_ITEM_TIME`]. Every query
//! and every dataset load receives only the time that is left.
//!
//! Dataset rows reach the sandbox only as `INSERT` statements that this module
//! builds. Identifiers come from `effective_schema` and are quoted. Values
//! become escaped literals. A fixture column outside `effective_schema` is
//! dropped, so a denied column never reaches the sandbox. An effective column
//! that the fixture omits stays `NULL`.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use keel_core::identifier::{fold_ident, fold_table, TableKey};
use keel_core::limits::SCHEMA_VERSION;
use keel_core::reduce::{normalize_policy, reduce_schema, EffectiveSchema, Reduction};
use keel_core::wire::{AbstainReasonCode, KeelPolicyV1, KeelSqlRequestV1, RefuseReasonCode};
use keel_core::CoreError;
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use thiserror::Error;

use crate::cell::{multiset_equal, ResultSet};
use crate::equiv::{check_equivalence, Limits, Mismatch, Verdict};
use crate::error::EvalError;
use crate::oracle;
use crate::sandbox::{join_quoted, quote_ident, Sandbox};
use crate::Validated;

/// The `z` value for a two-sided 95% Wilson interval.
pub const WILSON_Z_95: f64 = 1.959_963_984_540_054;

/// Smallest number of seeded datasets per answerable item.
pub const MIN_DATASETS: usize = 2;

/// Largest number of seeded datasets per answerable item.
pub const MAX_DATASETS: usize = 8;

/// Smallest number of distinct-result gold mutants per answerable item.
pub const MIN_MUTANTS: usize = 3;

/// Largest number of mutants per answerable item.
pub const MAX_MUTANTS: usize = 16;

/// Largest number of mutant-by-dataset comparisons per answerable item.
pub const MAX_COMPARISONS: usize = 128;

/// Largest number of fixture rows in one table of one dataset.
pub const MAX_FIXTURE_ROWS: usize = 10_000;

/// Largest number of fixture cells in one dataset. A cell is one fixture row
/// value, so a row of `n` values counts `n` cells.
pub const MAX_DATASET_CELLS: usize = 50_000;

/// Largest UTF-8 byte length of one fixture string value.
pub const MAX_VALUE_BYTES: usize = 64 * 1024;

/// Largest UTF-8 byte length of `id`, `split`, and `domain`.
pub const MAX_HEADER_BYTES: usize = 256;

/// Wall-clock budget for one item, across fixture loading and every comparison.
pub const MAX_ITEM_TIME: Duration = Duration::from_secs(300);

/// Gate 3 threshold for the Wilson 95% lower bound of exact equivalence.
pub const MIN_EQUIVALENCE_LOWER_BOUND: f64 = 0.95;

/// Gate 3 threshold for coverage (answered / answerable).
pub const MIN_COVERAGE: f64 = 0.80;

/// Returns the Wilson 95% lower bound for `successes` out of `trials`.
///
/// The result is `0.0` when `trials` is zero. A `successes` value above
/// `trials` is clamped to `trials`.
#[must_use]
#[allow(clippy::cast_precision_loss)] // Pool sizes are far below 2^52.
pub fn wilson_lower_bound(successes: usize, trials: usize) -> f64 {
    if trials == 0 {
        return 0.0;
    }
    let n = trials as f64;
    let p = successes.min(trials) as f64 / n;
    let z2 = WILSON_Z_95 * WILSON_Z_95;
    let center = p + z2 / (2.0 * n);
    let margin = WILSON_Z_95 * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((center - margin) / (1.0 + z2 / n)).clamp(0.0, 1.0)
}

/// Returns true when a selective run passes Gate 3.
///
/// `equivalent` counts answered items that matched gold on every seed.
/// `answered` counts items with an emitted query. `answerable` counts all
/// answerable items in the pool. A run whose counts are impossible fails.
#[must_use]
#[allow(clippy::cast_precision_loss)] // Pool sizes are far below 2^52.
pub fn selective_gate_passes(equivalent: usize, answered: usize, answerable: usize) -> bool {
    if answerable == 0 || answered > answerable || equivalent > answered {
        return false;
    }
    let coverage = answered as f64 / answerable as f64;
    coverage >= MIN_COVERAGE
        && wilson_lower_bound(equivalent, answered) >= MIN_EQUIVALENCE_LOWER_BOUND
}

/// The rows of one table in one seeded dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableFixture {
    pub parts: Vec<String>,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Json>>,
}

/// One seeded dataset. The seed names the generator run that built the rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeededDataset {
    pub seed: u64,
    pub tables: Vec<TableFixture>,
}

/// The expected outcome class of a pool item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolItemKind {
    Answerable,
    Abstain,
    Refuse,
}

impl PoolItemKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Answerable => "answerable",
            Self::Abstain => "abstain",
            Self::Refuse => "refuse",
        }
    }
}

/// One line of the evaluation pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolItemV1 {
    pub schema_version: u32,
    pub id: String,
    pub split: String,
    pub domain: String,
    pub kind: PoolItemKind,
    pub policy: KeelPolicyV1,
    pub request: KeelSqlRequestV1,
    #[serde(default)]
    pub gold_sql: Option<String>,
    #[serde(default)]
    pub candidate_sql: Option<String>,
    #[serde(default)]
    pub expected_reason_code: Option<String>,
    #[serde(default)]
    pub mutants: Vec<String>,
    #[serde(default)]
    pub datasets: Vec<SeededDataset>,
}

/// Why a fixture cannot be turned into `INSERT` statements.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FixtureError {
    #[error("fixture identifier is invalid: {0}")]
    Identifier(CoreError),
    #[error("fixture table {table} appears twice after folding")]
    DuplicateTable { table: usize },
    #[error("fixture table {table} repeats a column after folding")]
    DuplicateColumn { table: usize },
    #[error("fixture table {table} row {row} has the wrong width")]
    RowWidth { table: usize, row: usize },
    #[error("fixture table {table} has more than {MAX_FIXTURE_ROWS} rows")]
    TooManyRows { table: usize },
    #[error("fixture dataset has more than {MAX_DATASET_CELLS} cells")]
    TooManyCells,
    #[error("fixture table {table} row {row} holds an array or object value")]
    UnsupportedValue { table: usize, row: usize },
    #[error("fixture table {table} row {row} holds a string with a NUL byte")]
    NulInString { table: usize, row: usize },
    #[error("fixture table {table} row {row} holds a string longer than {MAX_VALUE_BYTES} bytes")]
    ValueTooLarge { table: usize, row: usize },
}

/// Why a pool item fails verification.
#[derive(Debug, Error)]
pub enum ItemError {
    #[error("unsupported item schema_version {0}")]
    SchemaVersion(u32),
    #[error("item {0} is empty")]
    EmptyField(&'static str),
    #[error("item {0} is longer than {MAX_HEADER_BYTES} bytes")]
    FieldTooLong(&'static str),
    #[error("item kind is {found}, expected {expected}")]
    WrongKind {
        found: &'static str,
        expected: &'static str,
    },
    #[error("policy or schema is invalid: {0}")]
    Schema(CoreError),
    #[error("schema reduction refused the request: {}", .0.as_str())]
    SchemaRefused(RefuseReasonCode),
    #[error("item needs at least {MIN_DATASETS} datasets, found {0}")]
    TooFewDatasets(usize),
    #[error("item has {0} datasets, the limit is {MAX_DATASETS}")]
    TooManyDatasets(usize),
    #[error("dataset seed {0} appears more than once")]
    DuplicateSeed(u64),
    #[error("dataset seed {0} loads the same rows as an earlier seed")]
    IdenticalDatasets(u64),
    #[error("dataset seed {seed}: {source}")]
    Fixture {
        seed: u64,
        #[source]
        source: FixtureError,
    },
    #[error("answerable item has no gold_sql")]
    MissingGold,
    #[error("gold_sql refused by keel-grammar: {}", .0.as_str())]
    GoldRefused(RefuseReasonCode),
    #[error("gold_sql failed on seed {seed}: {source}")]
    Gold {
        seed: u64,
        #[source]
        source: EvalError,
    },
    #[error("gold_sql returned no rows on seed {0}")]
    EmptyGold(u64),
    #[error("gold_sql is not equivalent to itself on seed {0}")]
    UnstableGold(u64),
    #[error("item needs at least {MIN_MUTANTS} mutants, found {0}")]
    TooFewMutants(usize),
    #[error("item has {0} mutants, the limit is {MAX_MUTANTS}")]
    TooManyMutants(usize),
    #[error("item needs {MAX_COMPARISONS} or fewer mutant-dataset comparisons, found {0}")]
    TooManyComparisons(usize),
    #[error("item needs at least {MIN_MUTANTS} mutants with distinct results, found {0}")]
    TooFewDistinctMutants(usize),
    #[error("mutant {0} repeats gold_sql or another mutant after canonicalization")]
    DuplicateMutant(usize),
    #[error("mutant {index} refused by keel-grammar: {}", .reason.as_str())]
    MutantRefused {
        index: usize,
        reason: RefuseReasonCode,
    },
    #[error("mutant {index} failed to run on seed {seed}: {detail}")]
    MutantRejected {
        index: usize,
        seed: u64,
        detail: String,
    },
    #[error("mutant {0} is equivalent to gold_sql on every seed")]
    EquivalentMutant(usize),
    #[error("item of kind {0} must not carry gold_sql")]
    UnexpectedGold(&'static str),
    #[error("item of kind {0} must not carry candidate_sql")]
    UnexpectedCandidate(&'static str),
    #[error("answerable item must not carry expected_reason_code")]
    UnexpectedReasonCode,
    #[error("item has no expected_reason_code")]
    MissingReasonCode,
    #[error("expected_reason_code is not a valid {0} code")]
    InvalidReasonCode(&'static str),
    #[error("refuse item has no candidate_sql")]
    MissingCandidate,
    #[error("candidate_sql was accepted, expected refuse({})", .0.as_str())]
    RefuseExpected(RefuseReasonCode),
    #[error("refused with {}, expected {}", .found.as_str(), .expected.as_str())]
    RefuseMismatch {
        expected: RefuseReasonCode,
        found: RefuseReasonCode,
    },
    #[error("item exceeded its time budget")]
    BudgetExceeded,
    #[error("evaluation failed: {0}")]
    Eval(#[from] EvalError),
}

/// What Gate 3 proved about one answerable item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnswerableReport {
    /// The seeds that the item ran on, in pool order.
    pub seeds: Vec<u64>,
    /// Gold row counts, one per seed.
    pub gold_rows: Vec<usize>,
    /// Number of mutants with distinct results that differ from gold.
    pub killed_mutants: usize,
}

/// The score of one candidate against the gold query of an answerable item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateOutcome {
    /// `keel-grammar` refused the candidate.
    Refused(RefuseReasonCode),
    /// The candidate matched gold on every seed.
    Equivalent,
    /// The candidate differed from gold on `seed`, the first such seed.
    NotEquivalent { seed: u64, mismatch: Mismatch },
}

impl CandidateOutcome {
    #[must_use]
    pub const fn is_equivalent(&self) -> bool {
        matches!(self, Self::Equivalent)
    }
}

/// Builds `effective_schema` for an item from its policy and request.
///
/// # Errors
///
/// Returns [`ItemError::Schema`] for an invalid policy or schema and
/// [`ItemError::SchemaRefused`] when reduction refuses the request.
pub fn effective_schema(item: &PoolItemV1) -> Result<EffectiveSchema, ItemError> {
    match reduce_item(item)? {
        Reduction::Accepted(schema) => Ok(schema),
        Reduction::Refused(reason) => Err(ItemError::SchemaRefused(reason)),
    }
}

fn reduce_item(item: &PoolItemV1) -> Result<Reduction, ItemError> {
    let policy = normalize_policy(&item.policy).map_err(ItemError::Schema)?;
    reduce_schema(
        &policy,
        item.request.dialect,
        &item.request.schema,
        &item.request.rbac_allowlist,
    )
    .map_err(ItemError::Schema)
}

/// Builds the trusted `INSERT` statements that load one dataset.
///
/// Only tables in `schema` are kept. Each kept table gets one `INSERT` that
/// names every effective column in schema order. A fixture value fills its
/// column, and an effective column that the fixture omits stays `NULL`. A
/// kept table keeps every fixture row, even when the fixture retains none of
/// its columns.
///
/// # Errors
///
/// Returns a [`FixtureError`] for an invalid or repeated identifier, a row of
/// the wrong width, too many rows or cells, or a value that has no literal form.
pub fn dataset_sql(
    schema: &EffectiveSchema,
    dataset: &SeededDataset,
) -> Result<String, FixtureError> {
    plan_dataset(schema, dataset).map(|plan| plan.sql())
}

/// The canonical contents of one dataset: each loaded table with its sorted rows.
type Canonical = Vec<(TableKey, Vec<Vec<String>>)>;

/// The loaded rows of one dataset, as literal text in effective column order.
struct Plan {
    tables: Vec<PlannedTable>,
}

struct PlannedTable {
    key: TableKey,
    /// Effective column names in schema order.
    columns: Vec<String>,
    /// One vector per row, with one literal per effective column.
    rows: Vec<Vec<String>>,
}

impl Plan {
    /// Returns the loaded contents with table order and row order normalized.
    ///
    /// Two datasets with equal canonical contents load equal rows, whatever
    /// the order of their fixture tables, rows, or columns.
    fn canonical(&self) -> Canonical {
        let mut out: Canonical = self
            .tables
            .iter()
            .map(|table| {
                let mut rows = table.rows.clone();
                rows.sort();
                (table.key.clone(), rows)
            })
            .collect();
        out.sort();
        out
    }

    fn sql(&self) -> String {
        let mut sql = String::new();
        for table in &self.tables {
            let columns: Vec<String> = table.columns.iter().map(|name| quote_ident(name)).collect();
            let tuples: Vec<String> = table
                .rows
                .iter()
                .map(|row| format!("({})", row.join(", ")))
                .collect();
            let _ = write!(
                sql,
                "INSERT INTO {} ({}) VALUES {};",
                join_quoted(&table.key),
                columns.join(", "),
                tuples.join(", ")
            );
        }
        sql
    }
}

fn plan_dataset(schema: &EffectiveSchema, dataset: &SeededDataset) -> Result<Plan, FixtureError> {
    let mut seen_tables: BTreeSet<TableKey> = BTreeSet::new();
    let mut tables = Vec::new();
    let mut cells = 0usize;
    for (table_index, fixture) in dataset.tables.iter().enumerate() {
        let key = fold_table(&fixture.parts).map_err(FixtureError::Identifier)?;
        if !seen_tables.insert(key.clone()) {
            return Err(FixtureError::DuplicateTable { table: table_index });
        }
        if fixture.rows.len() > MAX_FIXTURE_ROWS {
            return Err(FixtureError::TooManyRows { table: table_index });
        }
        cells = cells.saturating_add(fixture.rows.len().saturating_mul(fixture.columns.len()));
        if cells > MAX_DATASET_CELLS {
            return Err(FixtureError::TooManyCells);
        }

        let effective = schema.columns(&key);
        let mut folded = BTreeSet::new();
        // Each fixture position whose folded name matches an effective column.
        let mut kept: Vec<(usize, &str)> = Vec::new();
        for (position, raw) in fixture.columns.iter().enumerate() {
            let name = fold_ident(raw).map_err(FixtureError::Identifier)?;
            if let Some(column) = effective.and_then(|cols| cols.iter().find(|c| c.name == name)) {
                kept.push((position, column.name.as_str()));
            }
            if !folded.insert(name) {
                return Err(FixtureError::DuplicateColumn { table: table_index });
            }
        }
        // For each effective column, the fixture position that fills it.
        let source: Option<Vec<Option<usize>>> = effective.map(|columns| {
            columns
                .iter()
                .map(|column| {
                    kept.iter()
                        .find(|(_, name)| *name == column.name)
                        .map(|(position, _)| *position)
                })
                .collect()
        });

        let mut rows = Vec::with_capacity(fixture.rows.len());
        for (row_index, row) in fixture.rows.iter().enumerate() {
            if row.len() != fixture.columns.len() {
                return Err(FixtureError::RowWidth {
                    table: table_index,
                    row: row_index,
                });
            }
            // Every value must have a literal form, including values in dropped columns.
            let mut rendered = Vec::with_capacity(row.len());
            for value in row {
                rendered.push(literal(value).map_err(|kind| kind.at(table_index, row_index))?);
            }
            if let Some(slots) = &source {
                rows.push(
                    slots
                        .iter()
                        .map(|slot| match slot {
                            Some(position) => rendered[*position].clone(),
                            None => "NULL".to_owned(),
                        })
                        .collect(),
                );
            }
        }

        let Some(columns) = effective else {
            continue;
        };
        if rows.is_empty() {
            continue;
        }
        tables.push(PlannedTable {
            key,
            columns: columns.iter().map(|column| column.name.clone()).collect(),
            rows,
        });
    }
    Ok(Plan { tables })
}

/// Opens a sandbox for `schema` and loads one dataset into it.
///
/// # Errors
///
/// Returns [`ItemError::Fixture`] for a bad fixture and [`ItemError::Eval`]
/// when the sandbox cannot open or `DuckDB` rejects a row.
pub fn seeded_sandbox(
    schema: &EffectiveSchema,
    dataset: &SeededDataset,
) -> Result<Sandbox, ItemError> {
    let sql = dataset_sql(schema, dataset).map_err(|source| ItemError::Fixture {
        seed: dataset.seed,
        source,
    })?;
    let sandbox = Sandbox::with_schema(schema)?;
    sandbox.execute_trusted_within(&sql, Limits::default().timeout)?;
    Ok(sandbox)
}

enum LiteralError {
    Unsupported,
    Nul,
    TooLarge,
}

impl LiteralError {
    fn at(self, table: usize, row: usize) -> FixtureError {
        match self {
            Self::Unsupported => FixtureError::UnsupportedValue { table, row },
            Self::Nul => FixtureError::NulInString { table, row },
            Self::TooLarge => FixtureError::ValueTooLarge { table, row },
        }
    }
}

/// Renders one JSON value as a `DuckDB` literal.
fn literal(value: &Json) -> Result<String, LiteralError> {
    match value {
        Json::Null => Ok("NULL".to_owned()),
        Json::Bool(true) => Ok("TRUE".to_owned()),
        Json::Bool(false) => Ok("FALSE".to_owned()),
        Json::Number(number) => {
            if let Some(int) = number.as_i64() {
                Ok(int.to_string())
            } else if let Some(int) = number.as_u64() {
                Ok(int.to_string())
            } else {
                // `serde_json` numbers are always finite.
                let float = number.as_f64().ok_or(LiteralError::Unsupported)?;
                Ok(format!("CAST('{float:?}' AS DOUBLE)"))
            }
        }
        Json::String(text) => {
            if text.len() > MAX_VALUE_BYTES {
                return Err(LiteralError::TooLarge);
            }
            if text.contains('\0') {
                return Err(LiteralError::Nul);
            }
            Ok(format!("'{}'", text.replace('\'', "''")))
        }
        Json::Array(_) | Json::Object(_) => Err(LiteralError::Unsupported),
    }
}

/// An answerable item after its schema, gold query, and datasets are checked.
struct Prepared {
    schema: EffectiveSchema,
    gold: Validated,
    datasets: Vec<PreparedDataset>,
}

struct PreparedDataset {
    seed: u64,
    sql: String,
}

/// The wall-clock budget of one item. Each step asks for the time that is left.
#[derive(Debug, Clone, Copy)]
struct Budget {
    started: Instant,
    total: Duration,
}

impl Budget {
    fn start(total: Duration) -> Self {
        Self {
            started: Instant::now(),
            total,
        }
    }

    /// Returns `limits` with the timeout capped at the time that is left.
    fn limits(self, limits: Limits) -> Result<Limits, ItemError> {
        let left = self
            .total
            .checked_sub(self.started.elapsed())
            .filter(|left| !left.is_zero())
            .ok_or(ItemError::BudgetExceeded)?;
        Ok(Limits {
            row_cap: limits.row_cap,
            timeout: limits.timeout.min(left),
        })
    }
}

fn prepare_answerable(item: &PoolItemV1) -> Result<Prepared, ItemError> {
    check_header(item)?;
    expect_kind(item, PoolItemKind::Answerable)?;
    if item.expected_reason_code.is_some() {
        return Err(ItemError::UnexpectedReasonCode);
    }
    let schema = effective_schema(item)?;

    if item.datasets.len() < MIN_DATASETS {
        return Err(ItemError::TooFewDatasets(item.datasets.len()));
    }
    if item.datasets.len() > MAX_DATASETS {
        return Err(ItemError::TooManyDatasets(item.datasets.len()));
    }
    if item.mutants.len() < MIN_MUTANTS {
        return Err(ItemError::TooFewMutants(item.mutants.len()));
    }
    if item.mutants.len() > MAX_MUTANTS {
        return Err(ItemError::TooManyMutants(item.mutants.len()));
    }
    let comparisons = item.mutants.len().saturating_mul(item.datasets.len());
    if comparisons > MAX_COMPARISONS {
        return Err(ItemError::TooManyComparisons(comparisons));
    }

    let mut seeds = BTreeSet::new();
    let mut contents: BTreeSet<Canonical> = BTreeSet::new();
    let mut datasets = Vec::with_capacity(item.datasets.len());
    for dataset in &item.datasets {
        if !seeds.insert(dataset.seed) {
            return Err(ItemError::DuplicateSeed(dataset.seed));
        }
        let plan = plan_dataset(&schema, dataset).map_err(|source| ItemError::Fixture {
            seed: dataset.seed,
            source,
        })?;
        if !contents.insert(plan.canonical()) {
            return Err(ItemError::IdenticalDatasets(dataset.seed));
        }
        datasets.push(PreparedDataset {
            seed: dataset.seed,
            sql: plan.sql(),
        });
    }

    let gold_sql = item.gold_sql.as_deref().ok_or(ItemError::MissingGold)?;
    let gold = Validated::new(gold_sql, &schema).map_err(|error| match error {
        EvalError::Refused(reason) => ItemError::GoldRefused(reason),
        other => ItemError::Eval(other),
    })?;
    Ok(Prepared {
        schema,
        gold,
        datasets,
    })
}

/// Runs Gate 3 on one answerable item under [`MAX_ITEM_TIME`].
///
/// # Errors
///
/// Returns the first [`ItemError`] that the item hits, in the order listed in
/// the module documentation.
pub fn verify_answerable_item(
    item: &PoolItemV1,
    limits: Limits,
) -> Result<AnswerableReport, ItemError> {
    verify_answerable_item_within(item, limits, MAX_ITEM_TIME)
}

/// Runs Gate 3 on one answerable item under a wall-clock `budget`.
///
/// Fixture loading, every gold check, and every mutant check share the budget.
/// A step that starts after the budget ends fails with
/// [`ItemError::BudgetExceeded`].
///
/// # Errors
///
/// Returns the first [`ItemError`] that the item hits.
pub fn verify_answerable_item_within(
    item: &PoolItemV1,
    limits: Limits,
    budget: Duration,
) -> Result<AnswerableReport, ItemError> {
    verify_prepared(item, limits, &Budget::start(budget)).map(|(_, report)| report)
}

fn verify_prepared(
    item: &PoolItemV1,
    limits: Limits,
    budget: &Budget,
) -> Result<(Prepared, AnswerableReport), ItemError> {
    let prepared = prepare_answerable(item)?;
    let schema = &prepared.schema;
    let gold = &prepared.gold;

    let mut gold_rows = Vec::with_capacity(prepared.datasets.len());
    for dataset in &prepared.datasets {
        let seed = dataset.seed;
        let step = budget.limits(limits)?;
        let gold_error = |source| ItemError::Gold { seed, source };
        let sandbox = Sandbox::with_schema(schema).map_err(gold_error)?;
        sandbox
            .execute_trusted_within(&dataset.sql, step.timeout)
            .map_err(gold_error)?;
        sandbox.explain(gold, step.timeout).map_err(gold_error)?;
        oracle::check_oracle(&sandbox, gold, step.timeout).map_err(gold_error)?;
        let rows = sandbox
            .run(gold, step.row_cap, step.timeout)
            .map_err(gold_error)?;
        if rows.rows.is_empty() {
            return Err(ItemError::EmptyGold(seed));
        }
        gold_rows.push(rows.rows.len());
        let stable = check_equivalence(schema, &dataset.sql, gold, gold, budget.limits(limits)?)
            .map_err(gold_error)?;
        if stable != Verdict::Equivalent {
            return Err(ItemError::UnstableGold(seed));
        }
    }

    let mut canonical: BTreeSet<String> = BTreeSet::new();
    canonical.insert(gold.sql().to_owned());
    // One entry per distinct result pattern. A pattern holds one result set per seed.
    let mut patterns: Vec<Vec<ResultSet>> = Vec::new();
    for (index, mutant_sql) in item.mutants.iter().enumerate() {
        let mutant = Validated::new(mutant_sql, schema).map_err(|error| match error {
            EvalError::Refused(reason) => ItemError::MutantRefused { index, reason },
            other => ItemError::Eval(other),
        })?;
        if !canonical.insert(mutant.sql().to_owned()) {
            return Err(ItemError::DuplicateMutant(index));
        }
        let mut results = Vec::with_capacity(prepared.datasets.len());
        let mut differs = false;
        for dataset in &prepared.datasets {
            let seed = dataset.seed;
            let step = budget.limits(limits)?;
            let verdict = check_equivalence(schema, &dataset.sql, gold, &mutant, step)
                .map_err(|source| ItemError::Gold { seed, source })?;
            match verdict {
                Verdict::Equivalent => {}
                Verdict::NotEquivalent(Mismatch::CandidateRejected(detail)) => {
                    return Err(ItemError::MutantRejected {
                        index,
                        seed,
                        detail,
                    });
                }
                Verdict::NotEquivalent(_) => differs = true,
            }
            let result = mutant_result(schema, &dataset.sql, &mutant, step).map_err(|error| {
                ItemError::MutantRejected {
                    index,
                    seed,
                    detail: error.to_string(),
                }
            })?;
            results.push(result);
        }
        if !differs {
            return Err(ItemError::EquivalentMutant(index));
        }
        if !patterns.iter().any(|known| same_pattern(known, &results)) {
            patterns.push(results);
        }
    }
    if patterns.len() < MIN_MUTANTS {
        return Err(ItemError::TooFewDistinctMutants(patterns.len()));
    }

    let report = AnswerableReport {
        seeds: prepared
            .datasets
            .iter()
            .map(|dataset| dataset.seed)
            .collect(),
        gold_rows,
        killed_mutants: patterns.len(),
    };
    Ok((prepared, report))
}

/// Runs one validated mutant on one seeded dataset and returns its rows.
fn mutant_result(
    schema: &EffectiveSchema,
    dataset_sql: &str,
    mutant: &Validated,
    limits: Limits,
) -> Result<ResultSet, EvalError> {
    let sandbox = Sandbox::with_schema(schema)?;
    sandbox.execute_trusted_within(dataset_sql, limits.timeout)?;
    sandbox.explain(mutant, limits.timeout)?;
    oracle::check_oracle(&sandbox, mutant, limits.timeout)?;
    sandbox.run(mutant, limits.row_cap, limits.timeout)
}

/// Returns true when two mutants return the same rows on every seed.
///
/// Rows compare as multisets with the value rules of `cell`, so row order
/// does not separate two patterns. A pattern split can only be merged, never
/// added, by this rule, so a pool that passes needs truly different results.
fn same_pattern(a: &[ResultSet], b: &[ResultSet]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(left, right)| {
            left.columns.len() == right.columns.len() && multiset_equal(&left.rows, &right.rows)
        })
}

/// Scores `candidate_sql` against the gold query of an answerable item.
///
/// The item is verified in full first, under [`MAX_ITEM_TIME`]. The candidate
/// must match gold on every seed. A grammar refusal is an outcome, not an error.
///
/// # Errors
///
/// Returns an [`ItemError`] when the item is not a valid answerable item, or
/// when the gold query cannot be evaluated on some seed.
pub fn evaluate_candidate_item(
    item: &PoolItemV1,
    candidate_sql: &str,
    limits: Limits,
) -> Result<CandidateOutcome, ItemError> {
    evaluate_candidate_item_within(item, candidate_sql, limits, MAX_ITEM_TIME)
}

/// Scores `candidate_sql` under a wall-clock `budget`. See [`evaluate_candidate_item`].
///
/// # Errors
///
/// Returns an [`ItemError`] when the item is not a valid answerable item, when
/// the gold query cannot be evaluated on some seed, or when the budget ends.
pub fn evaluate_candidate_item_within(
    item: &PoolItemV1,
    candidate_sql: &str,
    limits: Limits,
    budget: Duration,
) -> Result<CandidateOutcome, ItemError> {
    let timer = Budget::start(budget);
    let (prepared, _) = verify_prepared(item, limits, &timer)?;
    let Prepared {
        schema,
        gold,
        datasets,
    } = prepared;
    let candidate = match Validated::new(candidate_sql, &schema) {
        Ok(candidate) => candidate,
        Err(EvalError::Refused(reason)) => return Ok(CandidateOutcome::Refused(reason)),
        Err(other) => return Err(ItemError::Eval(other)),
    };
    for dataset in &datasets {
        let seed = dataset.seed;
        let verdict = check_equivalence(
            &schema,
            &dataset.sql,
            &gold,
            &candidate,
            timer.limits(limits)?,
        )
        .map_err(|source| ItemError::Gold { seed, source })?;
        if let Verdict::NotEquivalent(mismatch) = verdict {
            return Ok(CandidateOutcome::NotEquivalent { seed, mismatch });
        }
    }
    Ok(CandidateOutcome::Equivalent)
}

/// Verifies an abstain item.
///
/// The request must reduce to a schema, the item must carry neither a gold
/// query nor a candidate query, and `expected_reason_code` must be a valid
/// `AbstainReasonCode`. The harness has no producer output to observe, so the
/// reason is a declared label that this check validates but cannot confirm.
///
/// # Errors
///
/// Returns the first [`ItemError`] that the item hits.
pub fn verify_abstain_item(item: &PoolItemV1) -> Result<AbstainReasonCode, ItemError> {
    check_header(item)?;
    expect_kind(item, PoolItemKind::Abstain)?;
    if item.gold_sql.is_some() {
        return Err(ItemError::UnexpectedGold(PoolItemKind::Abstain.as_str()));
    }
    if item.candidate_sql.is_some() {
        return Err(ItemError::UnexpectedCandidate(
            PoolItemKind::Abstain.as_str(),
        ));
    }
    effective_schema(item)?;
    parse_reason(item, "abstain")
}

/// Verifies a refuse item.
///
/// A dialect outside `accepted_dialects` must refuse during reduction.
/// Otherwise `candidate_sql` must be refused by `keel-grammar`. In both cases
/// the reason must equal `expected_reason_code`.
///
/// # Errors
///
/// Returns the first [`ItemError`] that the item hits.
pub fn verify_refuse_item(item: &PoolItemV1) -> Result<RefuseReasonCode, ItemError> {
    check_header(item)?;
    expect_kind(item, PoolItemKind::Refuse)?;
    if item.gold_sql.is_some() {
        return Err(ItemError::UnexpectedGold(PoolItemKind::Refuse.as_str()));
    }
    let expected: RefuseReasonCode = parse_reason(item, "refuse")?;
    let found = match reduce_item(item)? {
        Reduction::Refused(reason) => reason,
        Reduction::Accepted(schema) => {
            let sql = item
                .candidate_sql
                .as_deref()
                .ok_or(ItemError::MissingCandidate)?;
            match keel_grammar::validate_sql(item.request.dialect, sql, &schema) {
                Ok(_) => return Err(ItemError::RefuseExpected(expected)),
                Err(reason) => reason,
            }
        }
    };
    if found == expected {
        Ok(found)
    } else {
        Err(ItemError::RefuseMismatch { expected, found })
    }
}

/// Verifies one pool item according to its kind, under [`MAX_ITEM_TIME`].
///
/// # Errors
///
/// Returns the first [`ItemError`] that the item hits.
pub fn verify_pool_item(item: &PoolItemV1, limits: Limits) -> Result<(), ItemError> {
    verify_pool_item_within(item, limits, MAX_ITEM_TIME)
}

/// Verifies one pool item according to its kind, under a wall-clock `budget`.
///
/// The budget applies to answerable items. Abstain and refuse items run no
/// sandbox, so they ignore it.
///
/// # Errors
///
/// Returns the first [`ItemError`] that the item hits.
pub fn verify_pool_item_within(
    item: &PoolItemV1,
    limits: Limits,
    budget: Duration,
) -> Result<(), ItemError> {
    match item.kind {
        PoolItemKind::Answerable => verify_answerable_item_within(item, limits, budget).map(|_| ()),
        PoolItemKind::Abstain => verify_abstain_item(item).map(|_| ()),
        PoolItemKind::Refuse => verify_refuse_item(item).map(|_| ()),
    }
}

fn check_header(item: &PoolItemV1) -> Result<(), ItemError> {
    if item.schema_version != SCHEMA_VERSION {
        return Err(ItemError::SchemaVersion(item.schema_version));
    }
    for (name, value) in [
        ("id", &item.id),
        ("split", &item.split),
        ("domain", &item.domain),
    ] {
        if value.trim().is_empty() {
            return Err(ItemError::EmptyField(name));
        }
        if value.len() > MAX_HEADER_BYTES {
            return Err(ItemError::FieldTooLong(name));
        }
    }
    Ok(())
}

fn expect_kind(item: &PoolItemV1, expected: PoolItemKind) -> Result<(), ItemError> {
    if item.kind == expected {
        Ok(())
    } else {
        Err(ItemError::WrongKind {
            found: item.kind.as_str(),
            expected: expected.as_str(),
        })
    }
}

fn parse_reason<T: serde::de::DeserializeOwned>(
    item: &PoolItemV1,
    family: &'static str,
) -> Result<T, ItemError> {
    let code = item
        .expected_reason_code
        .as_deref()
        .ok_or(ItemError::MissingReasonCode)?;
    serde_json::from_value(Json::String(code.to_owned()))
        .map_err(|_| ItemError::InvalidReasonCode(family))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use serde_json::json;

    use super::{literal, selective_gate_passes, wilson_lower_bound};

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn wilson_is_zero_without_trials() {
        assert!(wilson_lower_bound(0, 0).abs() < f64::EPSILON);
        assert!(wilson_lower_bound(5, 0).abs() < f64::EPSILON);
    }

    #[test]
    fn wilson_matches_reference_values() {
        // Reference: (p + z²/2n − z·sqrt(p(1−p)/n + z²/4n²)) / (1 + z²/n).
        close(wilson_lower_bound(10, 10), 0.722_467_2);
        close(wilson_lower_bound(95, 100), 0.888_249_5);
        close(wilson_lower_bound(0, 10), 0.0);
        close(wilson_lower_bound(1, 2), 0.094_531_2);
    }

    #[test]
    fn wilson_grows_with_more_evidence_at_the_same_rate() {
        let small = wilson_lower_bound(99, 100);
        let large = wilson_lower_bound(990, 1000);
        assert!(large > small);
        assert!(large < 0.99);
    }

    #[test]
    fn wilson_clamps_successes_to_trials() {
        close(wilson_lower_bound(20, 10), wilson_lower_bound(10, 10));
    }

    #[test]
    fn the_selective_gate_needs_both_bound_and_coverage() {
        // 1000/1000 answered and equivalent: bound ≈ 0.996.
        assert!(selective_gate_passes(1000, 1000, 1000));
        // Coverage 0.79 fails even with a perfect bound.
        assert!(!selective_gate_passes(790, 790, 1000));
        // 95/100 has a bound near 0.888.
        assert!(!selective_gate_passes(95, 100, 100));
        assert!(!selective_gate_passes(0, 0, 0));
        assert!(!selective_gate_passes(10, 11, 10));
    }

    #[test]
    fn the_selective_gate_rejects_more_equivalent_than_answered() {
        assert!(!selective_gate_passes(101, 100, 100));
        assert!(!selective_gate_passes(1, 0, 100));
    }

    #[test]
    fn literals_escape_quotes_and_keep_types() {
        assert_eq!(literal(&json!(null)).ok().unwrap(), "NULL");
        assert_eq!(literal(&json!(true)).ok().unwrap(), "TRUE");
        assert_eq!(literal(&json!(-42)).ok().unwrap(), "-42");
        assert_eq!(
            literal(&json!(u64::MAX)).ok().unwrap(),
            "18446744073709551615"
        );
        assert_eq!(
            literal(&json!(0.25)).ok().unwrap(),
            "CAST('0.25' AS DOUBLE)"
        );
        assert_eq!(
            literal(&json!("o'brien'); DROP TABLE x; --")).ok().unwrap(),
            "'o''brien''); DROP TABLE x; --'"
        );
        assert_eq!(
            literal(&json!("back\\slash")).ok().unwrap(),
            "'back\\slash'"
        );
    }

    #[test]
    fn literals_reject_nul_arrays_and_objects() {
        assert!(literal(&json!("a\u{0}b")).is_err());
        assert!(literal(&json!([1])).is_err());
        assert!(literal(&json!({"a": 1})).is_err());
    }
}
