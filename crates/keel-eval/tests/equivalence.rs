#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::time::Duration;

use common::{schema, validated, DATASET};
use keel_eval::equiv::{check_equivalence, compare, Limits, Mismatch, Verdict};
use keel_eval::{Cell, EvalError, ResultSet, Validated};

fn check(gold: &str, candidate: &str) -> Verdict {
    check_with(gold, candidate, Limits::default())
}

fn check_with(gold: &str, candidate: &str, limits: Limits) -> Verdict {
    check_equivalence(
        &schema(),
        DATASET,
        &validated(gold),
        &validated(candidate),
        limits,
    )
    .expect("gold evaluates")
}

fn result(columns: &[&str], rows: Vec<Vec<Cell>>) -> ResultSet {
    ResultSet {
        columns: columns.iter().map(|c| (*c).to_owned()).collect(),
        rows,
    }
}

fn text(value: &str) -> Cell {
    Cell::Text(value.to_owned())
}

#[test]
fn identical_queries_are_equivalent() {
    let sql = "SELECT region, COUNT(*) FROM analytics.orders GROUP BY 1";
    assert_eq!(check(sql, sql), Verdict::Equivalent);
}

#[test]
fn unordered_rows_match_as_a_multiset() {
    assert_eq!(
        check(
            "SELECT region FROM analytics.orders",
            "SELECT region FROM analytics.orders ORDER BY 1 DESC",
        ),
        Verdict::Equivalent
    );
}

#[test]
fn different_row_content_is_not_equivalent() {
    assert_eq!(
        check(
            "SELECT region FROM analytics.orders WHERE status = 'completed'",
            "SELECT region FROM analytics.orders WHERE status = 'pending'",
        ),
        Verdict::NotEquivalent(Mismatch::RowCount)
    );
}

#[test]
fn same_count_different_values_is_not_equivalent() {
    assert_eq!(
        check(
            "SELECT order_id FROM analytics.orders",
            "SELECT order_id + 1 FROM analytics.orders",
        ),
        Verdict::NotEquivalent(Mismatch::Rows)
    );
}

#[test]
fn column_count_mismatch_is_not_equivalent() {
    assert_eq!(
        check(
            "SELECT region FROM analytics.orders",
            "SELECT region, status FROM analytics.orders",
        ),
        Verdict::NotEquivalent(Mismatch::ColumnCount)
    );
}

#[test]
fn columns_compare_by_position_not_by_name() {
    assert_eq!(
        check(
            "SELECT region AS a, status AS b FROM analytics.orders",
            "SELECT status AS b, region AS a FROM analytics.orders",
        ),
        Verdict::NotEquivalent(Mismatch::Rows)
    );
}

#[test]
fn ordered_gold_rejects_a_different_direction() {
    assert_eq!(
        check(
            "SELECT order_id FROM analytics.orders ORDER BY 1 ASC",
            "SELECT order_id FROM analytics.orders ORDER BY 1 DESC",
        ),
        Verdict::NotEquivalent(Mismatch::OrderKeys)
    );
}

#[test]
fn ordered_gold_accepts_a_reordered_tie_group() {
    // Both emea rows share region, so their relative order is free.
    assert_eq!(
        check(
            "SELECT region, order_id FROM analytics.orders ORDER BY region",
            "SELECT region, order_id FROM analytics.orders ORDER BY region, order_id DESC",
        ),
        Verdict::Equivalent
    );
}

#[test]
fn ordered_gold_rejects_a_tie_group_with_different_members() {
    assert_eq!(
        check(
            "SELECT region, order_id FROM analytics.orders ORDER BY region",
            "SELECT region, order_id FROM analytics.orders WHERE order_id <> 2 ORDER BY region",
        ),
        Verdict::NotEquivalent(Mismatch::RowCount)
    );
}

#[test]
fn ordinal_and_column_name_order_keys_are_equivalent() {
    assert_eq!(
        check(
            "SELECT region, order_id FROM analytics.orders ORDER BY 1, 2",
            "SELECT region, order_id FROM analytics.orders ORDER BY region, order_id",
        ),
        Verdict::Equivalent
    );
}

#[test]
fn null_equals_null_across_queries() {
    assert_eq!(
        check(
            "SELECT net_amount_cents FROM analytics.orders WHERE region = 'apac'",
            "SELECT net_amount_cents FROM analytics.orders WHERE region = 'apac' AND 1 = 1",
        ),
        Verdict::Equivalent
    );
}

#[test]
fn integer_and_double_of_the_same_value_are_equal() {
    assert_eq!(
        check(
            "SELECT SUM(net_amount_cents) FROM analytics.orders",
            "SELECT CAST(SUM(net_amount_cents) AS DOUBLE) FROM analytics.orders",
        ),
        Verdict::Equivalent
    );
}

#[test]
fn decimal_scale_is_normalized() {
    assert_eq!(
        check(
            "SELECT CAST(net_amount_cents AS DECIMAL(12, 2)) FROM analytics.orders ORDER BY 1",
            "SELECT CAST(net_amount_cents AS DECIMAL(12, 4)) FROM analytics.orders ORDER BY 1",
        ),
        Verdict::Equivalent
    );
}

#[test]
fn float_difference_below_tolerance_is_equivalent() {
    assert_eq!(
        check(
            "SELECT CAST(net_amount_cents AS DOUBLE) / 3.0 FROM analytics.orders WHERE region = 'emea'",
            "SELECT CAST(net_amount_cents AS DOUBLE) / 3.0 + 1e-12 FROM analytics.orders WHERE region = 'emea'",
        ),
        Verdict::Equivalent
    );
}

#[test]
fn float_difference_above_tolerance_is_not_equivalent() {
    assert_eq!(
        check(
            "SELECT CAST(net_amount_cents AS DOUBLE) FROM analytics.orders WHERE region = 'emea'",
            "SELECT CAST(net_amount_cents AS DOUBLE) + 0.5 FROM analytics.orders WHERE region = 'emea'",
        ),
        Verdict::NotEquivalent(Mismatch::Rows)
    );
}

#[test]
fn empty_gold_result_is_an_error_not_a_verdict() {
    let error = check_equivalence(
        &schema(),
        DATASET,
        &validated("SELECT region FROM analytics.orders WHERE 1 = 0"),
        &validated("SELECT region FROM analytics.orders"),
        Limits::default(),
    )
    .expect_err("gold with no rows proves nothing");
    assert!(matches!(error, EvalError::EmptyGold));
}

#[test]
fn limit_without_order_by_in_gold_is_an_error() {
    let error = check_equivalence(
        &schema(),
        DATASET,
        &validated("SELECT region FROM analytics.orders LIMIT 2"),
        &validated("SELECT region FROM analytics.orders LIMIT 2"),
        Limits::default(),
    )
    .expect_err("unordered LIMIT is not a fixed result");
    assert!(matches!(error, EvalError::LimitWithoutOrder));
}

#[test]
fn gold_order_key_outside_the_projection_is_an_error() {
    let error = check_equivalence(
        &schema(),
        DATASET,
        &validated("SELECT region FROM analytics.orders ORDER BY created_at"),
        &validated("SELECT region FROM analytics.orders ORDER BY created_at"),
        Limits::default(),
    )
    .expect_err("the harness cannot place a non-projected key");
    assert!(matches!(error, EvalError::UnsupportedOrderKey));
}

#[test]
fn gold_over_the_row_cap_is_an_error() {
    let error = check_equivalence(
        &schema(),
        DATASET,
        &validated("SELECT order_id FROM analytics.orders"),
        &validated("SELECT order_id FROM analytics.orders"),
        Limits {
            row_cap: 2,
            timeout: Duration::from_secs(5),
        },
    )
    .expect_err("gold must fit the cap");
    assert!(matches!(error, EvalError::RowCapExceeded(2)));
}

#[test]
fn candidate_over_the_row_cap_is_not_equivalent() {
    let verdict = check_equivalence(
        &schema(),
        DATASET,
        &validated("SELECT order_id FROM analytics.orders WHERE order_id < 3"),
        &validated("SELECT order_id FROM analytics.orders"),
        Limits {
            row_cap: 3,
            timeout: Duration::from_secs(5),
        },
    )
    .expect("gold fits the cap");
    assert!(matches!(
        verdict,
        Verdict::NotEquivalent(Mismatch::CandidateRejected(_))
    ));
}

#[test]
fn candidate_that_fails_the_planner_is_not_equivalent() {
    let verdict = check(
        "SELECT region FROM analytics.orders",
        "SELECT SUM(region) FROM analytics.orders",
    );
    assert!(matches!(
        verdict,
        Verdict::NotEquivalent(Mismatch::CandidateRejected(_))
    ));
}

#[test]
fn candidate_that_hits_the_timeout_is_not_equivalent() {
    let mut dataset = String::from(DATASET);
    dataset.push_str(
        "INSERT INTO analytics.orders (order_id, region, status, net_amount_cents, created_at) SELECT order_id + 10 * i, region, status, net_amount_cents, created_at FROM analytics.orders, range(0, 600) t(i);",
    );
    let verdict = check_equivalence(
        &schema(),
        &dataset,
        &validated("SELECT COUNT(*) FROM analytics.orders"),
        &validated(
            "SELECT COUNT(*) FROM analytics.orders a JOIN analytics.orders b ON TRUE JOIN analytics.orders c ON TRUE",
        ),
        Limits {
            row_cap: 10,
            timeout: Duration::from_millis(50),
        },
    )
    .expect("gold is fast");
    assert!(matches!(
        verdict,
        Verdict::NotEquivalent(Mismatch::CandidateRejected(_))
    ));
}

#[test]
fn oracle_accepts_every_seed_query_on_the_granted_schema() {
    let seeds = [
        "SELECT region, COUNT(*) FROM analytics.orders GROUP BY 1",
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders GROUP BY 1 ORDER BY 2 DESC LIMIT 5",
        "SELECT order_id, ROW_NUMBER() OVER (PARTITION BY region ORDER BY created_at) FROM analytics.orders",
        "WITH r AS (SELECT region FROM analytics.orders) SELECT region FROM r",
        "SELECT COALESCE(region, 'none'), LOWER(status) FROM analytics.orders",
        "SELECT DATE_TRUNC('month', created_at) FROM analytics.orders",
        "SELECT CASE WHEN status = 'completed' THEN 1 ELSE 0 END FROM analytics.orders",
        "SELECT o.region FROM analytics.orders o WHERE EXISTS (SELECT 1 FROM analytics.orders p WHERE p.order_id = o.order_id)",
    ];
    let sandbox = keel_eval::Sandbox::with_schema(&schema()).expect("sandbox");
    for seed in seeds {
        keel_eval::oracle::check_oracle(&sandbox, &validated(seed), Duration::from_secs(5))
            .unwrap_or_else(|error| panic!("oracle disagreed on {seed}: {error}"));
    }
}

#[test]
fn oracle_accepts_set_operations_and_ctes_with_verified_tables() {
    let sandbox = keel_eval::Sandbox::with_schema(&schema()).expect("sandbox");
    for seed in [
        "SELECT region FROM analytics.orders UNION SELECT status FROM analytics.orders",
        "WITH a AS (SELECT region FROM analytics.orders), b AS (SELECT region FROM a) SELECT region FROM b",
    ] {
        keel_eval::oracle::check_oracle(&sandbox, &validated(seed), Duration::from_secs(5))
            .unwrap_or_else(|error| panic!("oracle disagreed on {seed}: {error}"));
    }
}

#[test]
fn compare_treats_matching_null_rows_as_equal() {
    let rows = result(&["a"], vec![vec![Cell::Null], vec![text("x")]]);
    let shuffled = result(&["a"], vec![vec![text("x")], vec![Cell::Null]]);
    assert_eq!(
        compare(&rows, &shuffled, None).expect("well formed"),
        Verdict::Equivalent
    );
}

#[test]
fn compare_with_order_keys_checks_group_sequence() {
    let gold = result(
        &["k", "v"],
        vec![vec![Cell::Int(1), text("a")], vec![Cell::Int(2), text("b")]],
    );
    let swapped = result(
        &["k", "v"],
        vec![vec![Cell::Int(2), text("b")], vec![Cell::Int(1), text("a")]],
    );
    assert_eq!(
        compare(&gold, &swapped, Some(&[0])).expect("well formed"),
        Verdict::NotEquivalent(Mismatch::OrderKeys)
    );
}

// --- L3: the public comparison validates its input -------------------------

#[test]
fn compare_rejects_out_of_range_key_positions() {
    let gold = result(&["k"], vec![vec![Cell::Int(1)]]);
    assert!(matches!(
        compare(&gold, &gold, Some(&[3])),
        Err(EvalError::MalformedResult(_))
    ));
}

#[test]
fn compare_rejects_an_empty_gold_set() {
    let empty = result(&["k"], Vec::new());
    assert!(matches!(
        compare(&empty, &empty, None),
        Err(EvalError::EmptyGold)
    ));
}

#[test]
fn compare_rejects_ragged_rows_in_gold() {
    let gold = result(&["a", "b"], vec![vec![Cell::Int(1)]]);
    assert!(matches!(
        compare(&gold, &gold, None),
        Err(EvalError::MalformedResult(_))
    ));
}

#[test]
fn compare_rejects_ragged_rows_in_candidate() {
    let gold = result(&["a"], vec![vec![Cell::Int(1)]]);
    let ragged = result(&["a"], vec![vec![Cell::Int(1), Cell::Int(2)]]);
    assert!(matches!(
        compare(&gold, &ragged, None),
        Err(EvalError::MalformedResult(_))
    ));
}

// --- M5: ORDER BY ties use exact gold keys ---------------------------------

#[test]
fn near_equal_float_keys_do_not_merge_gold_tie_groups() {
    // 1.0 and 1.0 + 1e-12 are distinct sort keys. A tolerant tie would merge
    // them and accept a candidate that orders them the wrong way round.
    let gold = result(
        &["k", "v"],
        vec![
            vec![Cell::Float(1.0), text("a")],
            vec![Cell::Float(1.0 + 1e-12), text("b")],
        ],
    );
    let swapped = result(
        &["k", "v"],
        vec![
            vec![Cell::Float(1.0 + 1e-12), text("b")],
            vec![Cell::Float(1.0), text("a")],
        ],
    );
    assert_eq!(
        compare(&gold, &swapped, Some(&[0])).expect("well formed"),
        Verdict::NotEquivalent(Mismatch::OrderKeys)
    );
}

#[test]
fn rows_may_permute_inside_an_exact_tie_group() {
    let gold = result(
        &["k", "v"],
        vec![
            vec![Cell::Int(1), text("a")],
            vec![Cell::Int(1), text("b")],
            vec![Cell::Int(2), text("c")],
        ],
    );
    let permuted = result(
        &["k", "v"],
        vec![
            vec![Cell::Int(1), text("b")],
            vec![Cell::Int(1), text("a")],
            vec![Cell::Int(2), text("c")],
        ],
    );
    assert_eq!(
        compare(&gold, &permuted, Some(&[0])).expect("well formed"),
        Verdict::Equivalent
    );
}

#[test]
fn rows_from_the_wrong_tie_group_are_not_equivalent() {
    let gold = result(
        &["k", "v"],
        vec![vec![Cell::Int(1), text("a")], vec![Cell::Int(2), text("b")]],
    );
    let crossed = result(
        &["k", "v"],
        vec![vec![Cell::Int(1), text("b")], vec![Cell::Int(2), text("a")]],
    );
    assert_eq!(
        compare(&gold, &crossed, Some(&[0])).expect("well formed"),
        Verdict::NotEquivalent(Mismatch::Rows)
    );
}

#[test]
fn validated_is_still_reachable_from_the_public_api() {
    let query: Validated = validated("SELECT region FROM analytics.orders");
    assert!(query.sql().contains("region"));
}

#[test]
fn identical_near_equal_keys_stay_equivalent() {
    // Both sides list the same two distinct keys in order. Tolerant tie
    // groups would merge them and then reject the second key.
    let rows = result(
        &["k", "v"],
        vec![
            vec![Cell::Float(1.0), text("a")],
            vec![Cell::Float(1.0 + 1e-12), text("b")],
        ],
    );
    assert_eq!(
        compare(&rows, &rows.clone(), Some(&[0])).expect("well formed"),
        Verdict::Equivalent
    );
}
