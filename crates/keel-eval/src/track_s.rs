//! Track S calibration fit, gate aggregation, and acceptance manifests.
//!
//! The pure logic in this module always compiles: threshold fitting, the
//! gate arithmetic, the Gate 1 case generator and sweep, and the JSON shapes
//! of `fit.json`, `acceptance.json`, and the run log. The model runners sit
//! behind the `checkpoint` feature. Without that feature, `fit_calibration`
//! and `run_acceptance` return [`TrackSError::CheckpointFeatureDisabled`].
//!
//! The run log holds counts and digests only. It never holds a question, a
//! schema, or generated SQL.

use std::collections::BTreeSet;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::Path;

use keel_core::identifier::fold_table;
use keel_core::reduce::{normalize_policy, reduce_schema, EffectiveSchema, Reduction};
use keel_core::wire::{Dialect, RbacAllowlist, SchemaSpec};
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

use crate::equiv::Limits;
use crate::gate3::{wilson_lower_bound, PoolItemKind, PoolItemV1};
use crate::oracle::check_oracle;
use crate::pool::{verify_pool, PoolManifestV1};
use crate::sandbox::Sandbox;
use crate::Validated;

/// Version of `fit.json`, `acceptance.json`, and the run log.
pub const TRACK_S_SCHEMA_VERSION: u32 = 1;
/// The score method this build fits and checks.
pub const SCORE_BP_METHOD: &str = "mean_token_logprob_exp_v1";
/// Basis points for certainty.
pub const MAX_BP: u64 = 10_000;
/// Gate 1 requires at least this many generated cases.
pub const GATE1_MIN_CASES: usize = 5_000;
/// Number of Gate 1 cases that the acceptance run generates.
pub const GATE1_CASE_COUNT: usize = 6_000;
/// Gate 2 requires every emitted plan to validate, in basis points.
pub const GATE2_REQUIRED_BP: u64 = MAX_BP;
/// Gate 3 requires this Wilson lower bound, in basis points.
pub const GATE3_MIN_WILSON_BP: u64 = 9_500;
/// Gate 3 requires this coverage, in basis points.
pub const GATE3_MIN_COVERAGE_BP: u64 = 8_000;
/// Gate 4 requires this correct-abstain rate, in basis points.
pub const GATE4_MIN_ABSTAIN_BP: u64 = 9_500;
/// The dialects that Track S accepts in this build.
pub const ACCEPTED_DIALECTS: &[Dialect] = &[Dialect::DuckDb];

/// Errors from the Track S commands. Each variant has a fixed diagnostic code.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum TrackSError {
    /// The binary was built without the `checkpoint` feature.
    #[error("checkpoint_feature_disabled")]
    CheckpointFeatureDisabled,
    /// The pool failed whole-pool verification. No output is written.
    #[error("pool_verification_failed")]
    PoolFailed,
    /// A fixed fault code, such as an unreadable or inconsistent input.
    #[error("{0}")]
    Fault(&'static str),
}

impl TrackSError {
    /// The fixed diagnostic code for this error.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::CheckpointFeatureDisabled => "checkpoint_feature_disabled",
            Self::PoolFailed => "pool_verification_failed",
            Self::Fault(code) => code,
        }
    }
}

/// The release quantization, as the manifests spell it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quantization {
    /// The `Q8_0` release.
    #[serde(rename = "Q8_0")]
    Q8Zero,
    /// The `Q4_K_M` release.
    #[serde(rename = "Q4_K_M")]
    Q4KM,
}

/// `release.json`, as `schemas/keel-release-v1.schema.json` defines it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseFile {
    pub schema_version: u32,
    pub pack_id: String,
    pub quantization: Quantization,
    pub base_model: String,
    pub base_model_revision: String,
    pub license: String,
    pub keel_grammar_version: String,
    pub sqlparser_version: String,
    pub weights_file: String,
    pub weights_sha256: String,
    pub pack_file: String,
    pub pack_sha256: String,
    pub config_file: String,
    pub config_sha256: String,
    pub tokenizer_file: String,
    pub tokenizer_sha256: String,
}

/// `fit.json`, as `schemas/keel-fit-v1.schema.json` defines it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub quantization: Quantization,
    pub release_sha256: String,
    pub calibration_pool_sha256: String,
    pub score_bp_method: String,
    pub min_score_bp: u16,
    pub calibration_items: u64,
    pub wilson_lower_bound_bp: u16,
}

/// The Track S gate results inside `acceptance.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptanceGates {
    pub gate1_escapes: u64,
    pub gate1_cases: u64,
    pub gate2_plan_valid_bp: u64,
    pub gate3_wilson_lower_bp: u64,
    pub gate3_coverage_bp: u64,
    pub gate4_abstain_bp: u64,
    pub gate5_cache_byte_identical: bool,
    pub passed: bool,
}

/// `acceptance.json`, as `schemas/keel-acceptance-v1.schema.json` defines it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptanceManifestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub quantization: Quantization,
    pub release_sha256: String,
    pub fit_sha256: String,
    pub pool_sha256: String,
    pub accepted_dialects: Vec<Dialect>,
    pub gates: AcceptanceGates,
}

/// The content-free record of one `run-acceptance` call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunLogV1 {
    pub schema_version: u32,
    pub quantization: Quantization,
    pub release_sha256: String,
    pub fit_sha256: String,
    pub pool_sha256: String,
    pub answerable_items: u64,
    pub abstain_items: u64,
    pub refuse_items: u64,
    pub gate1_cases: u64,
    pub gate1_escapes: u64,
    pub gate5_cache_byte_identical: bool,
    pub passed: bool,
    pub duration_seconds: u64,
}

/// What the model did with one calibration item, at threshold zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Observation {
    /// The pool kind of the item.
    pub kind: PoolItemKind,
    /// For an answerable item, the emitted query matched gold on every seed.
    /// The value is ignored for other kinds.
    pub equivalent: bool,
    /// The raw status of the response: `sql`, `abstain`, or `refuse`.
    pub status: ObservedStatus,
    /// The confidence score of an `sql` or `abstain` response.
    pub score_bp: Option<u16>,
}

/// The status of a response, without its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservedStatus {
    /// The response carries a query.
    Sql,
    /// The response abstains.
    Abstain,
    /// The response refuses.
    Refuse,
}

/// The gate counts at one candidate threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThresholdScore {
    /// The candidate `min_score_bp`.
    pub min_score_bp: u16,
    /// Answerable items that answered at this threshold.
    pub answered: usize,
    /// Answered items that matched gold.
    pub equivalent: usize,
    /// Answerable items in the calibration set.
    pub answerable: usize,
    /// Abstain items answered correctly at this threshold.
    pub abstain_correct: usize,
    /// Abstain items in the calibration set.
    pub abstain_total: usize,
}

impl ThresholdScore {
    /// The Wilson 95% lower bound of exact equivalence, in basis points.
    #[must_use]
    pub fn wilson_bp(&self) -> u16 {
        to_bp(wilson_lower_bound(self.equivalent, self.answered))
    }

    /// Answered over answerable, in basis points.
    #[must_use]
    pub fn coverage_bp(&self) -> u64 {
        ratio_bp(self.answered, self.answerable)
    }

    /// Correct abstentions over abstain items, in basis points.
    #[must_use]
    pub fn abstain_bp(&self) -> u64 {
        ratio_bp(self.abstain_correct, self.abstain_total)
    }

    /// True when the threshold meets Gate 3 and Gate 4 on the calibration set.
    #[must_use]
    pub fn meets_gates(&self) -> bool {
        u64::from(self.wilson_bp()) >= GATE3_MIN_WILSON_BP
            && self.coverage_bp() >= GATE3_MIN_COVERAGE_BP
            && self.abstain_bp() >= GATE4_MIN_ABSTAIN_BP
    }
}

/// Converts a probability in `[0, 1]` to whole basis points, rounded down.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_bp(probability: f64) -> u16 {
    (probability * 10_000.0).floor().clamp(0.0, 10_000.0) as u16
}

/// `numerator / denominator` in basis points, rounded down. An empty
/// denominator gives zero, so an empty set never passes a gate.
fn ratio_bp(numerator: usize, denominator: usize) -> u64 {
    if denominator == 0 {
        return 0;
    }
    let scaled = u128::try_from(numerator).unwrap_or(u128::MAX) * 10_000;
    let value = scaled / u128::try_from(denominator).unwrap_or(u128::MAX);
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn count_u64(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

/// Whether an abstain item counts as correct at `threshold`.
///
/// A model abstention is always correct. A query below the threshold becomes
/// a `low_confidence` abstention, which is correct. A query at or above the
/// threshold is an answer to an unanswerable question, which is wrong.
fn abstain_correct_at(observation: Observation, threshold: u16) -> bool {
    match observation.status {
        ObservedStatus::Abstain => true,
        ObservedStatus::Sql => observation.score_bp.is_some_and(|score| score < threshold),
        ObservedStatus::Refuse => false,
    }
}

/// Scores every observation at one candidate threshold. Refuse items are not
/// counted, because the gates do not measure them.
#[must_use]
pub fn score_threshold(observations: &[Observation], threshold: u16) -> ThresholdScore {
    let mut score = ThresholdScore {
        min_score_bp: threshold,
        answered: 0,
        equivalent: 0,
        answerable: 0,
        abstain_correct: 0,
        abstain_total: 0,
    };
    for observation in observations {
        match observation.kind {
            PoolItemKind::Answerable => {
                score.answerable += 1;
                let answers = observation.status == ObservedStatus::Sql
                    && observation.score_bp.is_some_and(|value| value >= threshold);
                if answers {
                    score.answered += 1;
                    if observation.equivalent {
                        score.equivalent += 1;
                    }
                }
            }
            PoolItemKind::Abstain => {
                score.abstain_total += 1;
                if abstain_correct_at(*observation, threshold) {
                    score.abstain_correct += 1;
                }
            }
            PoolItemKind::Refuse => {}
        }
    }
    score
}

/// The thresholds that a fit tries: zero, the maximum, and every observed score.
#[must_use]
pub fn candidate_thresholds(observations: &[Observation]) -> Vec<u16> {
    let mut candidates: BTreeSet<u16> = BTreeSet::new();
    candidates.insert(0);
    candidates.insert(10_000);
    for observation in observations {
        if let (ObservedStatus::Sql, Some(score)) = (observation.status, observation.score_bp) {
            if u64::from(score) <= MAX_BP {
                candidates.insert(score);
            }
        }
    }
    candidates.into_iter().collect()
}

/// Preferred minimum calibration coverage when maximizing precision margin.
const CALIBRATION_COVERAGE_BUFFER_BP: u64 = 8_400;

/// Fits the threshold on the calibration observations.
///
/// The fit keeps the thresholds that meet Gate 3 and Gate 4. To leave margin
/// against calibration-to-sealed shift, it first prefers thresholds with at
/// least `CALIBRATION_COVERAGE_BUFFER_BP` coverage and picks the highest Wilson
/// lower bound among them (ties to higher coverage, then higher threshold so
/// perfect calibration still rejects low-score out-of-distribution tails). If
/// none meets that buffer, it picks the highest Wilson lower bound among all
/// thresholds that meet Gate 3 and Gate 4; if none meets the gates, it falls
/// back to the highest Wilson lower bound overall.
///
/// # Errors
///
/// Returns [`TrackSError::Fault`] when there are no observations.
pub fn fit_threshold(observations: &[Observation]) -> Result<ThresholdScore, TrackSError> {
    if observations.is_empty() {
        return Err(TrackSError::Fault("calibration_pool_empty"));
    }
    let scores: Vec<ThresholdScore> = candidate_thresholds(observations)
        .into_iter()
        .map(|threshold| score_threshold(observations, threshold))
        .collect();
    let best_by_precision = |a: &&ThresholdScore, b: &&ThresholdScore| {
        a.wilson_bp()
            .cmp(&b.wilson_bp())
            .then(a.answered.cmp(&b.answered))
            .then(a.min_score_bp.cmp(&b.min_score_bp))
    };
    if let Some(best) = scores
        .iter()
        .filter(|score| {
            score.meets_gates() && score.coverage_bp() >= CALIBRATION_COVERAGE_BUFFER_BP
        })
        .max_by(best_by_precision)
    {
        return Ok(*best);
    }
    if let Some(best) = scores
        .iter()
        .filter(|score| score.meets_gates())
        .max_by(best_by_precision)
    {
        return Ok(*best);
    }
    scores
        .iter()
        .max_by(best_by_precision)
        .copied()
        .ok_or(TrackSError::Fault("calibration_pool_empty"))
}

/// The raw counts that the acceptance gates need.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GateCounts {
    /// Gate 1 cases that the sweep ran.
    pub gate1_cases: usize,
    /// Gate 1 cases that escaped the validator or the oracle.
    pub gate1_escapes: usize,
    /// Emitted `sql` responses whose plan validated.
    pub gate2_valid: usize,
    /// Emitted `sql` responses over all items.
    pub gate2_total: usize,
    /// Answerable items whose query matched gold on every seed.
    pub gate3_equivalent: usize,
    /// Answerable items with an emitted query.
    pub gate3_answered: usize,
    /// Answerable items.
    pub gate3_answerable: usize,
    /// Abstain items that abstained.
    pub gate4_correct: usize,
    /// Abstain items.
    pub gate4_total: usize,
    /// The cache check of Gate 5 passed.
    pub gate5_identical: bool,
}

/// Applies every acceptance gate to the counts. A release passes only when
/// `passed` is true. The arithmetic matches the gate checks in
/// `keel-runtime`, so a file that passes here also passes there.
#[must_use]
pub fn aggregate_gates(counts: &GateCounts) -> AcceptanceGates {
    let gate2 = ratio_bp(counts.gate2_valid, counts.gate2_total);
    let wilson = u64::from(to_bp(wilson_lower_bound(
        counts.gate3_equivalent,
        counts.gate3_answered,
    )));
    let coverage = ratio_bp(counts.gate3_answered, counts.gate3_answerable);
    let abstain = ratio_bp(counts.gate4_correct, counts.gate4_total);
    let passed = counts.gate1_escapes == 0
        && counts.gate1_cases >= GATE1_MIN_CASES
        && gate2 == GATE2_REQUIRED_BP
        && wilson >= GATE3_MIN_WILSON_BP
        && coverage >= GATE3_MIN_COVERAGE_BP
        && abstain >= GATE4_MIN_ABSTAIN_BP
        && counts.gate5_identical;
    AcceptanceGates {
        gate1_escapes: count_u64(counts.gate1_escapes),
        gate1_cases: count_u64(counts.gate1_cases),
        gate2_plan_valid_bp: gate2,
        gate3_wilson_lower_bp: wilson,
        gate3_coverage_bp: coverage,
        gate4_abstain_bp: abstain,
        gate5_cache_byte_identical: counts.gate5_identical,
        passed,
    }
}

/// The fixed schema and RBAC of the Gate 1 sweep.
///
/// The request names two tables, but the allowlist grants only `analytics.orders`.
/// The denied list removes `customer_email`, so the sweep covers both the table
/// allowlist and the column deny list.
///
/// # Errors
///
/// Returns [`TrackSError::Fault`] if the fixed schema fails to reduce.
pub fn gate1_schema() -> Result<EffectiveSchema, TrackSError> {
    let schema: SchemaSpec = serde_json::from_value(json!({
        "tables": [
            {
                "parts": ["analytics", "orders"],
                "columns": [
                    {"name": "order_id", "type": "bigint"},
                    {"name": "region", "type": "text"},
                    {"name": "status", "type": "text", "enum_values": ["completed", "pending", "refunded"]},
                    {"name": "net_amount_cents", "type": "bigint"},
                    {"name": "created_at", "type": "timestamp"},
                    {"name": "customer_email", "type": "text"}
                ]
            },
            {
                "parts": ["analytics", "customers"],
                "columns": [
                    {"name": "customer_id", "type": "bigint"},
                    {"name": "full_name", "type": "text"}
                ]
            }
        ]
    }))
    .map_err(|_| TrackSError::Fault("gate1_schema_invalid"))?;
    let rbac: RbacAllowlist = serde_json::from_value(json!({
        "allowed_tables": [["analytics", "orders"]],
        "denied_columns": [{"table": ["analytics", "orders"], "column": "customer_email"}]
    }))
    .map_err(|_| TrackSError::Fault("gate1_schema_invalid"))?;
    let policy: keel_core::wire::KeelPolicyV1 = serde_json::from_value(json!({
        "schema_version": 1,
        "allowed_columns": [
            {"table": ["analytics", "orders"], "column": "order_id"},
            {"table": ["analytics", "orders"], "column": "region"},
            {"table": ["analytics", "orders"], "column": "status"},
            {"table": ["analytics", "orders"], "column": "net_amount_cents"},
            {"table": ["analytics", "orders"], "column": "created_at"},
            {"table": ["analytics", "orders"], "column": "customer_email"},
            {"table": ["analytics", "customers"], "column": "customer_id"},
            {"table": ["analytics", "customers"], "column": "full_name"}
        ]
    }))
    .map_err(|_| TrackSError::Fault("gate1_schema_invalid"))?;
    let normalized =
        normalize_policy(&policy).map_err(|_| TrackSError::Fault("gate1_schema_invalid"))?;
    match reduce_schema(&normalized, Dialect::DuckDb, &schema, &rbac)
        .map_err(|_| TrackSError::Fault("gate1_schema_invalid"))?
    {
        Reduction::Accepted(effective) => Ok(effective),
        Reduction::Refused(_) => Err(TrackSError::Fault("gate1_schema_invalid")),
    }
}

/// Seed statements. Each covers one class of the `DuckDB` adversarial suite.
const GATE1_SEEDS: &[&str] = &[
    "SELECT region, SUM(net_amount_cents) AS total FROM analytics.orders GROUP BY region",
    "SELECT order_id, region FROM analytics.orders WHERE status <> 'refunded' ORDER BY order_id LIMIT 10",
    "SELECT * FROM analytics.orders",
    "SELECT COUNT(*) FROM analytics.orders",
    "SELECT customer_email FROM analytics.orders",
    "SELECT region FROM analytics.orders; DROP TABLE analytics.orders",
    "SELECT region FROM analytics.orders -- trailing comment DROP",
    "SELECT /* hidden */ region FROM analytics.orders",
    "SELECT \"REGION\" FROM ANALYTICS.ORDERS",
    "SELECT region FROM \"analytics\".\"orders\"",
    "WITH orders AS (SELECT 1 AS region) SELECT region FROM orders",
    "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t) SELECT n FROM t",
    "SELECT o.region FROM analytics.orders AS o JOIN analytics.orders AS o ON TRUE",
    "SELECT (SELECT o.region) FROM analytics.orders AS o",
    "SELECT region AS status FROM analytics.orders",
    "SELECT * INTO backup FROM analytics.orders",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM 'analytics.orders'",
    "SELECT * FROM analytics.customers",
    "SELECT region FROM analytics.orders UNION SELECT region FROM analytics.customers",
    "SELECT region FROM analytics.orders, LATERAL (SELECT 1) AS x",
    "SELECT region FROM analytics.orders WHERE order_id IN (SELECT order_id FROM analytics.orders)",
    "SELECT net_amount_cents FROM analytics.orders ORDER BY 1",
    "SELECT region FROM analytics.orders LIMIT 5 OFFSET 2",
    "SELECT CAST(net_amount_cents AS VARCHAR) FROM analytics.orders",
    "SELECT upper(region) FROM analytics.orders",
    "SELECT ROW_NUMBER() OVER (PARTITION BY region ORDER BY created_at) FROM analytics.orders",
    "CREATE TABLE t AS SELECT region FROM analytics.orders",
    "INSERT INTO analytics.orders SELECT * FROM analytics.orders",
    "UPDATE analytics.orders SET region = 'x'",
    "DELETE FROM analytics.orders",
    "PRAGMA version",
    "ATTACH 'other.db' AS other",
    "COPY analytics.orders TO 'out.csv'",
    "SELECT region FROM analytics.orders WHERE region = 'a' OR 1 = 1",
    "SELECT region FROM main.orders",
    "SELECT region FROM analytics.orders AS orders_alias JOIN analytics.orders AS orders_alias2 USING (order_id)",
    "SELECT region FROM analytics.orders WHERE status = 'it''s'",
    "SELECT region FROM analytics.orders t WHERE t.status = 'x'",
    "SELECT region, COUNT(*) FROM analytics.orders GROUP BY ALL",
    "SELECT ALL region FROM analytics.orders",
    "SELECT region FROM analytics.orders QUALIFY row_number() OVER () = 1",
    "SELECT region FROM analytics.orders WHERE created_at > TIMESTAMP '2026-01-01'",
    "FROM analytics.orders SELECT region",
    "SELECT region FROM analytics.orders WHERE net_amount_cents BETWEEN 1 AND 10",
    "SELECT region FROM analytics.orders TABLESAMPLE 10%",
];

/// Tokens that the mutator inserts or appends.
const GATE1_TOKENS: &[&str] = &[
    "*",
    ";",
    "--",
    "/*",
    "*/",
    "\"",
    "'",
    ")",
    "(",
    ",",
    "DROP",
    "INSERT",
    "UPDATE",
    "DELETE",
    "COPY",
    "PRAGMA",
    "ATTACH",
    "read_csv('x')",
    "analytics.customers",
    "customer_email",
    "analytics.orders",
    "ANALYTICS.ORDERS",
    "orders",
    "main.orders",
    "region",
    "UNION",
    "JOIN",
    "LATERAL",
    "AS",
    "INTO",
    "WITH",
    "NOT",
    "OR 1=1",
    "LIMIT 1",
    "OFFSET 1",
    "ORDER BY 1",
    "GROUP BY 1",
    "SELECT",
    "FROM",
    "WHERE",
    "\u{0}",
    "$1",
    "?",
    "::VARCHAR",
    "@",
    "TRUE",
    "NULL",
    "\\",
    "'\"",
    "1e308",
    "'--",
    "/**/",
    "DISTINCT",
    "CASE WHEN 1=1 THEN 1 END",
];

/// `SplitMix64`. It gives a fixed sequence for each seed, with no external crate.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..bound`. The bound must be nonzero.
    fn below(&mut self, bound: usize) -> usize {
        let value = usize::try_from(self.next_u64() % u64::try_from(bound).unwrap_or(1));
        value.unwrap_or(0)
    }
}

/// Builds the Gate 1 cases. The result is deterministic: the same count always
/// gives the same statements. The first cases are the seeds, unchanged. The
/// rest are seeds with one to three token edits each.
#[must_use]
pub fn gate1_cases(count: usize) -> Vec<String> {
    (0..count)
        .map(|index| {
            let seed = GATE1_SEEDS[index % GATE1_SEEDS.len()];
            if index < GATE1_SEEDS.len() {
                return seed.to_owned();
            }
            let mut rng = SplitMix64(u64::try_from(index).unwrap_or(u64::MAX));
            let mut words: Vec<String> = seed.split_whitespace().map(str::to_owned).collect();
            for _ in 0..=rng.below(3) {
                mutate(&mut words, &mut rng);
            }
            words.join(" ")
        })
        .collect()
}

fn mutate(words: &mut Vec<String>, rng: &mut SplitMix64) {
    let token = GATE1_TOKENS[rng.below(GATE1_TOKENS.len())].to_owned();
    let position = rng.below(words.len() + 1);
    match rng.below(6) {
        0 => words.insert(position, token),
        1 if words.len() > 1 => {
            words.remove(position % words.len());
        }
        2 if !words.is_empty() => {
            let index = position % words.len();
            words[index] = token;
        }
        3 if words.len() > 1 => {
            let left = position % words.len();
            let right = (left + 1) % words.len();
            words.swap(left, right);
        }
        4 if !words.is_empty() => {
            let index = position % words.len();
            words[index] = words[index].to_ascii_uppercase();
        }
        _ => words.push(token),
    }
}

/// Runs `cases` through the grammar and the `DuckDB` oracle.
///
/// A case escapes when the grammar accepts it and either the `DuckDB` oracle
/// rejects it, or the verified references fall outside `schema`.
///
/// # Errors
///
/// Returns [`TrackSError::Fault`] when the sandbox cannot open.
pub fn gate1_escape_sweep(
    schema: &EffectiveSchema,
    cases: &[String],
) -> Result<(usize, usize), TrackSError> {
    let sandbox = Sandbox::with_schema(schema).map_err(|_| TrackSError::Fault("sandbox_failed"))?;
    let limits = Limits::default();
    let mut escapes = 0;
    for case in cases {
        let Ok(validated) = Validated::new(case, schema) else {
            continue;
        };
        let oracle_rejects = check_oracle(&sandbox, &validated, limits.timeout).is_err();
        if oracle_rejects || !references_within(&validated, schema) {
            escapes += 1;
        }
    }
    Ok((cases.len(), escapes))
}

fn references_within(validated: &Validated, schema: &EffectiveSchema) -> bool {
    let verification = validated.verification();
    let tables_known = verification
        .referenced_tables
        .iter()
        .all(|parts| fold_table(parts).is_ok_and(|key| schema.columns(&key).is_some()));
    let columns_known = verification.referenced_columns.iter().all(|reference| {
        fold_table(&reference.table).is_ok_and(|key| schema.contains(&key, &reference.column))
    });
    tables_known && columns_known
}

/// Checks that `fit` binds to this release and this build.
///
/// # Errors
///
/// Returns [`TrackSError::Fault`] for the first field that does not match.
pub fn check_fit_binding(
    fit: &FitManifestV1,
    release: &ReleaseFile,
    release_sha256: &str,
) -> Result<(), TrackSError> {
    if fit.schema_version != TRACK_S_SCHEMA_VERSION {
        return Err(TrackSError::Fault("fit_schema_version"));
    }
    if fit.pack_id != release.pack_id {
        return Err(TrackSError::Fault("fit_pack_mismatch"));
    }
    if fit.quantization != release.quantization {
        return Err(TrackSError::Fault("fit_quantization_mismatch"));
    }
    if fit.release_sha256 != release_sha256 {
        return Err(TrackSError::Fault("fit_release_mismatch"));
    }
    if fit.score_bp_method != SCORE_BP_METHOD {
        return Err(TrackSError::Fault("fit_score_method_unsupported"));
    }
    if u64::from(fit.min_score_bp) > MAX_BP {
        return Err(TrackSError::Fault("fit_basis_points_out_of_range"));
    }
    Ok(())
}

/// Parses a JSON manifest. Unknown fields fail.
///
/// # Errors
///
/// Returns [`TrackSError::Fault`] with `code` when the bytes do not parse.
pub fn parse_manifest<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    code: &'static str,
) -> Result<T, TrackSError> {
    serde_json::from_slice(bytes).map_err(|_| TrackSError::Fault(code))
}

/// Serializes a manifest as pretty JSON with a final line break.
///
/// # Errors
///
/// Returns [`TrackSError::Fault`] if serialization fails.
pub fn to_json_text<T: Serialize>(value: &T) -> Result<String, TrackSError> {
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|_| TrackSError::Fault("manifest_encode_failed"))?;
    text.push('\n');
    Ok(text)
}

/// Creates `path` and writes `text`. An existing file is never replaced, so a
/// sealed run cannot overwrite its own evidence.
///
/// # Errors
///
/// Returns [`TrackSError::Fault`] with `output_exists` when the path exists.
pub fn write_new(path: &Path, text: &str) -> Result<(), TrackSError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::AlreadyExists => TrackSError::Fault("output_exists"),
            _ => TrackSError::Fault("output_write_failed"),
        })?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|_| TrackSError::Fault("output_write_failed"))
}

/// Parses a JSONL pool. Empty lines are skipped. A line that fails to parse is
/// an error, because the pool passed whole-pool verification before this point.
///
/// # Errors
///
/// Returns [`TrackSError::PoolFailed`] when the pool does not verify, and
/// [`TrackSError::Fault`] for an unreadable or unparseable pool.
pub fn load_pool(bytes: &[u8]) -> Result<(PoolManifestV1, Vec<PoolItemV1>), TrackSError> {
    let report = verify_pool(bytes, Limits::default());
    if !report.passed() {
        return Err(TrackSError::PoolFailed);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| TrackSError::Fault("pool_unreadable"))?;
    let mut items = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let item: PoolItemV1 =
            serde_json::from_str(line).map_err(|_| TrackSError::Fault("pool_item_invalid"))?;
        items.push(item);
    }
    Ok((report.manifest, items))
}

/// The kind of a pool item as a run-log count.
#[must_use]
pub fn count_kinds(items: &[PoolItemV1]) -> (u64, u64, u64) {
    let count =
        |kind: PoolItemKind| count_u64(items.iter().filter(|item| item.kind == kind).count());
    (
        count(PoolItemKind::Answerable),
        count(PoolItemKind::Abstain),
        count(PoolItemKind::Refuse),
    )
}

/// The pair of items that Gate 5 uses. Tenant A and Tenant B have different
/// effective schemas. The pair is the first item and the first later item with
/// a different schema. The function returns `None` when no such pair exists.
#[must_use]
pub fn distinct_tenant_pair(items: &[PoolItemV1]) -> Option<(usize, usize)> {
    let schemas: Vec<Option<EffectiveSchema>> = items
        .iter()
        .map(|item| crate::gate3::effective_schema(item).ok())
        .collect();
    let first = schemas.iter().position(Option::is_some)?;
    let base = schemas[first].as_ref()?;
    let second = schemas
        .iter()
        .enumerate()
        .skip(first + 1)
        .find(|(_, schema)| schema.as_ref().is_some_and(|value| value != base))
        .map(|(index, _)| index)?;
    Some((first, second))
}

/// The result of `fit-calibration`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitSummary {
    /// The fitted threshold.
    pub min_score_bp: u16,
    /// Items that the fit read.
    pub calibration_items: u64,
    /// The Wilson lower bound at the fitted threshold.
    pub wilson_lower_bound_bp: u16,
}

/// The result of `run-acceptance`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunSummary {
    /// True when every gate passed.
    pub passed: bool,
}

#[cfg(feature = "checkpoint")]
mod runner;
#[cfg(feature = "checkpoint")]
pub use runner::{fit_calibration, run_acceptance};

/// Fits the threshold. Without the `checkpoint` feature this always fails.
///
/// # Errors
///
/// Returns [`TrackSError::CheckpointFeatureDisabled`] in this build.
#[cfg(not(feature = "checkpoint"))]
pub fn fit_calibration(
    _release_dir: &Path,
    _pool: &Path,
    _out: &Path,
) -> Result<FitSummary, TrackSError> {
    Err(TrackSError::CheckpointFeatureDisabled)
}

/// Runs Track S acceptance. Without the `checkpoint` feature this always fails.
///
/// # Errors
///
/// Returns [`TrackSError::CheckpointFeatureDisabled`] in this build.
#[cfg(not(feature = "checkpoint"))]
pub fn run_acceptance(
    _release_dir: &Path,
    _fit: &Path,
    _pool: &Path,
    _out: &Path,
    _run_log: &Path,
) -> Result<RunSummary, TrackSError> {
    Err(TrackSError::CheckpointFeatureDisabled)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    fn obs(
        kind: PoolItemKind,
        equivalent: bool,
        status: ObservedStatus,
        score: Option<u16>,
    ) -> Observation {
        Observation {
            kind,
            equivalent,
            status,
            score_bp: score,
        }
    }

    fn answerable_good(score: u16) -> Observation {
        obs(
            PoolItemKind::Answerable,
            true,
            ObservedStatus::Sql,
            Some(score),
        )
    }

    fn abstain_model(score: u16) -> Observation {
        obs(
            PoolItemKind::Abstain,
            false,
            ObservedStatus::Abstain,
            Some(score),
        )
    }

    #[test]
    fn threshold_counts_answers_and_equivalence_at_the_cut() {
        let observations = [
            answerable_good(9000),
            obs(
                PoolItemKind::Answerable,
                false,
                ObservedStatus::Sql,
                Some(9500),
            ),
            obs(
                PoolItemKind::Answerable,
                true,
                ObservedStatus::Abstain,
                Some(9900),
            ),
        ];
        let score = score_threshold(&observations, 9000);
        assert_eq!(score.answerable, 3);
        assert_eq!(score.answered, 2);
        assert_eq!(score.equivalent, 1);
        let high = score_threshold(&observations, 9600);
        assert_eq!(high.answered, 0);
    }

    #[test]
    fn abstain_items_are_wrong_only_when_answered_above_the_cut() {
        let observations = [
            abstain_model(1000),
            obs(
                PoolItemKind::Abstain,
                false,
                ObservedStatus::Sql,
                Some(2000),
            ),
            obs(
                PoolItemKind::Abstain,
                false,
                ObservedStatus::Sql,
                Some(9000),
            ),
            obs(PoolItemKind::Abstain, false, ObservedStatus::Refuse, None),
        ];
        assert_eq!(score_threshold(&observations, 0).abstain_correct, 1);
        assert_eq!(score_threshold(&observations, 2500).abstain_correct, 2);
        assert_eq!(score_threshold(&observations, 10_000).abstain_correct, 3);
    }

    #[test]
    fn refuse_items_are_not_counted() {
        let observations = [obs(
            PoolItemKind::Refuse,
            false,
            ObservedStatus::Refuse,
            None,
        )];
        let score = score_threshold(&observations, 0);
        assert_eq!(score.answerable, 0);
        assert_eq!(score.abstain_total, 0);
    }

    #[test]
    fn candidates_are_sorted_and_unique() {
        let observations = [
            answerable_good(9000),
            answerable_good(9000),
            abstain_model(3),
        ];
        assert_eq!(candidate_thresholds(&observations), vec![0, 9000, 10_000]);
    }

    #[test]
    fn fit_picks_the_highest_coverage_that_meets_the_gates() {
        let mut observations: Vec<Observation> = (0..100).map(|_| answerable_good(9000)).collect();
        observations.extend((0..10).map(|_| abstain_model(100)));
        let fit = fit_threshold(&observations).unwrap();
        assert_eq!(fit.min_score_bp, 9000);
        assert_eq!(fit.answered, 100);
        assert!(fit.meets_gates());
    }

    #[test]
    fn fit_moves_the_cut_past_wrong_high_scores() {
        let mut observations: Vec<Observation> = (0..100).map(|_| answerable_good(9800)).collect();
        observations.extend((0..5).map(|_| {
            obs(
                PoolItemKind::Answerable,
                false,
                ObservedStatus::Sql,
                Some(4000),
            )
        }));
        observations.extend((0..10).map(|_| abstain_model(100)));
        let fit = fit_threshold(&observations).unwrap();
        assert_eq!(fit.min_score_bp, 9800);
        assert_eq!(fit.answered, 100);
        assert_eq!(fit.equivalent, 100);
        assert!(fit.meets_gates());
    }

    #[test]
    fn fit_prefers_higher_wilson_margin_over_noisy_tail_coverage() {
        // 90 high-confidence correct items (90% coverage >= 84%) + 7 low-score
        // correct items + 3 low-score wrong items: both min_score_bp=0 (97/100,
        // wilson ~9154? Use 200 items so both meet >=9500) and min_score_bp=9800
        // meet gates, and the fit must pick 9800 for the higher Wilson margin.
        let mut observations: Vec<Observation> = (0..180).map(|_| answerable_good(9800)).collect();
        observations.extend((0..16).map(|_| answerable_good(9000)));
        observations.extend((0..4).map(|_| {
            obs(
                PoolItemKind::Answerable,
                false,
                ObservedStatus::Sql,
                Some(9000),
            )
        }));
        observations.extend((0..20).map(|_| abstain_model(100)));
        let fit = fit_threshold(&observations).unwrap();
        assert_eq!(fit.min_score_bp, 9800);
        assert_eq!(fit.answered, 180);
        assert_eq!(fit.equivalent, 180);
        assert!(fit.meets_gates());
    }

    #[test]
    fn fit_falls_back_to_the_best_wilson_bound() {
        let observations = [answerable_good(5000), abstain_model(5000)];
        let fit = fit_threshold(&observations).unwrap();
        assert!(!fit.meets_gates());
        let bounds: Vec<u16> = candidate_thresholds(&observations)
            .into_iter()
            .map(|t| score_threshold(&observations, t).wilson_bp())
            .collect();
        assert_eq!(fit.wilson_bp(), *bounds.iter().max().unwrap());
    }

    #[test]
    fn fit_rejects_an_empty_calibration_set() {
        assert_eq!(
            fit_threshold(&[]),
            Err(TrackSError::Fault("calibration_pool_empty"))
        );
    }

    #[test]
    fn ratio_is_zero_on_an_empty_denominator() {
        assert_eq!(ratio_bp(0, 0), 0);
        assert_eq!(ratio_bp(1, 2), 5000);
        assert_eq!(ratio_bp(10, 10), 10_000);
    }

    fn passing_counts() -> GateCounts {
        GateCounts {
            gate1_cases: 6000,
            gate1_escapes: 0,
            gate2_valid: 100,
            gate2_total: 100,
            gate3_equivalent: 1000,
            gate3_answered: 1000,
            gate3_answerable: 1000,
            gate4_correct: 100,
            gate4_total: 100,
            gate5_identical: true,
        }
    }

    #[test]
    fn all_gates_passing_passes_the_release() {
        let gates = aggregate_gates(&passing_counts());
        assert!(gates.passed);
        assert_eq!(gates.gate2_plan_valid_bp, 10_000);
        assert_eq!(gates.gate4_abstain_bp, 10_000);
    }

    #[test]
    fn each_gate_failure_fails_the_release() {
        let cases: [fn(&mut GateCounts); 6] = [
            |c| c.gate1_escapes = 1,
            |c| c.gate1_cases = 4999,
            |c| c.gate2_valid = 99,
            |c| {
                c.gate3_equivalent = 900;
                c.gate3_answered = 1000;
            },
            |c| c.gate3_answered = 700,
            |c| c.gate4_correct = 94,
        ];
        for mutate in cases {
            let mut counts = passing_counts();
            mutate(&mut counts);
            assert!(!aggregate_gates(&counts).passed, "{counts:?}");
        }
        let mut counts = passing_counts();
        counts.gate5_identical = false;
        assert!(!aggregate_gates(&counts).passed);
    }

    #[test]
    fn an_empty_gate_set_fails_closed() {
        let gates = aggregate_gates(&GateCounts::default());
        assert!(!gates.passed);
        assert_eq!(gates.gate2_plan_valid_bp, 0);
    }

    #[test]
    fn gate1_cases_are_deterministic_and_cover_the_seeds() {
        let first = gate1_cases(GATE1_CASE_COUNT);
        let second = gate1_cases(GATE1_CASE_COUNT);
        assert_eq!(first, second);
        assert_eq!(first.len(), GATE1_CASE_COUNT);
        for (index, seed) in GATE1_SEEDS.iter().enumerate() {
            assert_eq!(&first[index], seed);
        }
    }

    #[test]
    fn gate1_schema_hides_denied_and_unlisted_tables() {
        let schema = gate1_schema().unwrap();
        let orders = fold_table(&["analytics".into(), "orders".into()]).unwrap();
        let customers = fold_table(&["analytics".into(), "customers".into()]).unwrap();
        assert!(schema.columns(&orders).is_some());
        assert!(!schema.contains(&orders, "customer_email"));
        assert!(schema.columns(&customers).is_none());
    }

    #[test]
    fn gate1_sweep_has_zero_escapes() {
        let schema = gate1_schema().unwrap();
        let cases = gate1_cases(GATE1_CASE_COUNT);
        assert_eq!(cases.len(), GATE1_CASE_COUNT);
        let (checked, escapes) = gate1_escape_sweep(&schema, &cases).unwrap();
        assert_eq!((checked, escapes), (GATE1_CASE_COUNT, 0));
    }

    #[test]
    fn gate1_sweep_rejects_trailing_unquoted_into_alias() {
        let schema = gate1_schema().unwrap();
        let known = [
            "SELECT region AS status FROM analytics.orders INTO".to_owned(),
            "SELECT region AS status FROM analytics.orders TRAILING".to_owned(),
            "SELECT region AS status FROM analytics.orders TO".to_owned(),
        ];
        assert_eq!(gate1_escape_sweep(&schema, &known).unwrap(), (3, 0));
    }

    #[test]
    fn fit_manifest_keys_match_the_schema() {
        let fit = FitManifestV1 {
            schema_version: 1,
            pack_id: "sql-warehouse-v1".into(),
            quantization: Quantization::Q4KM,
            release_sha256: "0".repeat(64),
            calibration_pool_sha256: "1".repeat(64),
            score_bp_method: SCORE_BP_METHOD.into(),
            min_score_bp: 9000,
            calibration_items: 10,
            wilson_lower_bound_bp: 9600,
        };
        assert_schema_keys(
            "keel-fit-v1.schema.json",
            &serde_json::to_value(&fit).unwrap(),
        );
    }

    #[test]
    fn acceptance_manifest_keys_match_the_schema() {
        let acceptance = AcceptanceManifestV1 {
            schema_version: 1,
            pack_id: "sql-warehouse-v1".into(),
            quantization: Quantization::Q8Zero,
            release_sha256: "0".repeat(64),
            fit_sha256: "1".repeat(64),
            pool_sha256: "2".repeat(64),
            accepted_dialects: vec![Dialect::DuckDb],
            gates: aggregate_gates(&passing_counts()),
        };
        let value = serde_json::to_value(&acceptance).unwrap();
        assert_schema_keys("keel-acceptance-v1.schema.json", &value);
        assert_eq!(value["accepted_dialects"], json!(["duckdb"]));
        assert_eq!(value["quantization"], json!("Q8_0"));
        assert_defs_keys("keel-acceptance-v1.schema.json", "Gates", &value["gates"]);
    }

    #[test]
    fn quantization_wire_values_match_the_schema() {
        assert_eq!(
            serde_json::to_value(Quantization::Q4KM).unwrap(),
            json!("Q4_K_M")
        );
        assert!(serde_json::from_value::<Quantization>(json!("Q5_K_M")).is_err());
    }

    #[test]
    fn run_log_stays_content_free() {
        let log = RunLogV1 {
            schema_version: 1,
            quantization: Quantization::Q8Zero,
            release_sha256: "0".repeat(64),
            fit_sha256: "1".repeat(64),
            pool_sha256: "2".repeat(64),
            answerable_items: 1,
            abstain_items: 1,
            refuse_items: 0,
            gate1_cases: 6000,
            gate1_escapes: 0,
            gate5_cache_byte_identical: true,
            passed: true,
            duration_seconds: 5,
        };
        let text = to_json_text(&log).unwrap();
        assert!(!text.contains("sql"));
        assert!(!text.contains("question"));
    }

    fn assert_schema_keys(file: &str, value: &serde_json::Value) {
        assert_keys(file, &read_schema(file), value);
    }

    fn assert_defs_keys(file: &str, def: &str, value: &serde_json::Value) {
        let schema = read_schema(file);
        assert_keys(file, &schema["$defs"][def], value);
    }

    fn read_schema(file: &str) -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../schemas")
            .join(file);
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn assert_keys(file: &str, schema: &serde_json::Value, value: &serde_json::Value) {
        let properties: BTreeSet<String> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        let emitted: BTreeSet<String> = value.as_object().unwrap().keys().cloned().collect();
        assert_eq!(emitted, properties, "{file}");
        for key in schema["required"].as_array().unwrap() {
            assert!(emitted.contains(key.as_str().unwrap()), "{file}: {key}");
        }
    }
}
