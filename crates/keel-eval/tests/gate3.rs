#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod pool_support;

use std::time::Duration;

use keel_core::wire::{AbstainReasonCode, RefuseReasonCode};
use keel_eval::equiv::{Limits, Mismatch};
use keel_eval::gate3::{
    dataset_sql, effective_schema, evaluate_candidate_item, evaluate_candidate_item_within,
    seeded_sandbox, verify_abstain_item, verify_answerable_item, verify_answerable_item_within,
    verify_pool_item, verify_refuse_item, CandidateOutcome, FixtureError, ItemError, SeededDataset,
    MAX_VALUE_BYTES,
};
use keel_eval::{Cell, Validated};
use pool_support::{
    abstain_value, answerable_value, item, refuse_value, seed_one, seed_two,
    seed_without_completed, GOLD,
};
use serde_json::json;

fn limits() -> Limits {
    Limits::default()
}

fn dataset(value: serde_json::Value) -> SeededDataset {
    serde_json::from_value(value).expect("dataset parses")
}

fn run(sql: &str, seed: serde_json::Value) -> Vec<Vec<Cell>> {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let sandbox = seeded_sandbox(&schema, &dataset(seed)).expect("dataset loads");
    let query = Validated::new(sql, &schema).expect("grammar accepts");
    sandbox
        .run(&query, 100, Duration::from_secs(5))
        .expect("query runs")
        .rows
}

// ---- wire types ----

#[test]
fn pool_items_reject_unknown_fields() {
    let mut value = answerable_value();
    value["extra"] = json!(true);
    assert!(serde_json::from_value::<keel_eval::gate3::PoolItemV1>(value).is_err());

    let mut value = answerable_value();
    value["datasets"][0]["tables"][0]["extra"] = json!(1);
    assert!(serde_json::from_value::<keel_eval::gate3::PoolItemV1>(value).is_err());

    let mut value = answerable_value();
    value["datasets"][0]["extra"] = json!(1);
    assert!(serde_json::from_value::<keel_eval::gate3::PoolItemV1>(value).is_err());
}

#[test]
fn pool_items_reject_an_unknown_kind() {
    let mut value = answerable_value();
    value["kind"] = json!("maybe");
    assert!(serde_json::from_value::<keel_eval::gate3::PoolItemV1>(value).is_err());
}

// ---- fixture loading ----

#[test]
fn each_seed_loads_its_own_rows() {
    let count = "SELECT COUNT(order_id) FROM analytics.orders";
    assert_eq!(run(count, seed_one()), vec![vec![Cell::Int(5)]]);
    assert_eq!(
        run(count, seed_without_completed()),
        vec![vec![Cell::Int(1)]]
    );

    let sum = "SELECT SUM(net_amount_cents) FROM analytics.orders";
    assert_eq!(run(sum, seed_one()), vec![vec![Cell::Int(5000)]]);
    assert_eq!(run(sum, seed_two()), vec![vec![Cell::Int(2050)]]);
}

#[test]
fn fixture_columns_map_by_name_after_folding() {
    // Seed two lists columns in a different order and case.
    let rows = run(
        "SELECT region FROM analytics.orders WHERE order_id = 14",
        seed_two(),
    );
    assert_eq!(rows, vec![vec![Cell::Text("o'hare".to_owned())]]);
}

#[test]
fn an_omitted_effective_column_stays_null() {
    let rows = run(
        "SELECT COUNT(order_id) FROM analytics.orders WHERE created_at IS NULL",
        seed_two(),
    );
    assert_eq!(rows, vec![vec![Cell::Int(5)]]);
}

#[test]
fn a_denied_fixture_column_never_reaches_the_sandbox() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let sql = dataset_sql(&schema, &dataset(seed_one())).expect("fixture builds");
    assert!(!sql.contains("customer_email"), "{sql}");
    assert!(!sql.contains("example.test"), "{sql}");
    assert!(Validated::new("SELECT customer_email FROM analytics.orders", &schema).is_err());
}

#[test]
fn a_fixture_table_outside_the_schema_is_dropped() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let extra = json!({
        "seed": 1,
        "tables": [{
            "parts": ["analytics", "secrets"],
            "columns": ["token"],
            "rows": [["hunter2"]]
        }]
    });
    let sql = dataset_sql(&schema, &dataset(extra)).expect("fixture builds");
    assert!(sql.is_empty(), "{sql}");
}

#[test]
fn hostile_values_load_as_data() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let hostile = "x'); DROP TABLE analytics.orders; --";
    let seed = json!({
        "seed": 9,
        "tables": [{
            "parts": ["analytics", "orders"],
            "columns": ["order_id", "region"],
            "rows": [[1, hostile], [2, "back\\slash"]]
        }]
    });
    let sandbox = seeded_sandbox(&schema, &dataset(seed)).expect("dataset loads");
    let query = Validated::new(
        "SELECT region FROM analytics.orders ORDER BY order_id",
        &schema,
    )
    .expect("grammar accepts");
    let rows = sandbox
        .run(&query, 10, Duration::from_secs(5))
        .expect("table still exists")
        .rows;
    assert_eq!(
        rows,
        vec![
            vec![Cell::Text(hostile.to_owned())],
            vec![Cell::Text("back\\slash".to_owned())],
        ]
    );
}

#[test]
fn hostile_fixture_identifiers_are_rejected_or_dropped() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");

    // A non-schema column name is dropped, whatever it contains.
    let quoted = json!({
        "seed": 1,
        "tables": [{
            "parts": ["analytics", "orders"],
            "columns": ["order_id", "x\"); DROP TABLE analytics.orders; --"],
            "rows": [[1, "a"]]
        }]
    });
    let sql = dataset_sql(&schema, &dataset(quoted)).expect("fixture builds");
    assert!(!sql.contains("DROP"), "{sql}");

    // A control character fails identifier folding.
    let control = json!({
        "seed": 1,
        "tables": [{
            "parts": ["analytics", "orders"],
            "columns": ["order_id\n"],
            "rows": [[1]]
        }]
    });
    assert!(matches!(
        dataset_sql(&schema, &dataset(control)),
        Err(FixtureError::Identifier(_))
    ));

    // A single-part table name is not fully qualified.
    let short = json!({
        "seed": 1,
        "tables": [{ "parts": ["orders"], "columns": ["order_id"], "rows": [[1]] }]
    });
    assert!(matches!(
        dataset_sql(&schema, &dataset(short)),
        Err(FixtureError::Identifier(_))
    ));
}

#[test]
fn malformed_fixtures_are_rejected() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let table = |columns: serde_json::Value, rows: serde_json::Value| {
        dataset(json!({
            "seed": 1,
            "tables": [{ "parts": ["analytics", "orders"], "columns": columns, "rows": rows }]
        }))
    };

    assert_eq!(
        dataset_sql(&schema, &table(json!(["order_id", "region"]), json!([[1]]))),
        Err(FixtureError::RowWidth { table: 0, row: 0 })
    );
    assert_eq!(
        dataset_sql(
            &schema,
            &table(json!(["order_id", "ORDER_ID"]), json!([[1, 2]]))
        ),
        Err(FixtureError::DuplicateColumn { table: 0 })
    );
    assert_eq!(
        dataset_sql(&schema, &table(json!(["region"]), json!([[["nested"]]]))),
        Err(FixtureError::UnsupportedValue { table: 0, row: 0 })
    );
    assert_eq!(
        dataset_sql(&schema, &table(json!(["region"]), json!([["a\u{0}b"]]))),
        Err(FixtureError::NulInString { table: 0, row: 0 })
    );

    let twice = dataset(json!({
        "seed": 1,
        "tables": [
            { "parts": ["analytics", "orders"], "columns": ["order_id"], "rows": [[1]] },
            { "parts": ["ANALYTICS", "orders"], "columns": ["order_id"], "rows": [[2]] }
        ]
    }));
    assert_eq!(
        dataset_sql(&schema, &twice),
        Err(FixtureError::DuplicateTable { table: 1 })
    );
}

// ---- Gate 3: answerable items ----

#[test]
fn a_well_formed_answerable_item_passes_gate_3() {
    let report = verify_answerable_item(&item(answerable_value()), limits()).expect("passes");
    assert_eq!(report.seeds, vec![11, 22]);
    assert_eq!(report.gold_rows, vec![3, 3]);
    assert_eq!(report.killed_mutants, 3);
}

#[test]
fn fewer_than_two_datasets_is_rejected() {
    let mut value = answerable_value();
    value["datasets"] = json!([seed_one()]);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::TooFewDatasets(1))
    ));

    let mut value = answerable_value();
    value["datasets"] = json!([]);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::TooFewDatasets(0))
    ));
}

#[test]
fn repeated_seeds_are_rejected() {
    let mut value = answerable_value();
    let mut copy = seed_two();
    copy["seed"] = json!(11);
    value["datasets"] = json!([seed_one(), copy]);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::DuplicateSeed(11))
    ));
}

#[test]
fn two_seeds_with_identical_rows_are_rejected() {
    let mut value = answerable_value();
    let mut copy = seed_one();
    copy["seed"] = json!(99);
    value["datasets"] = json!([seed_one(), copy]);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::IdenticalDatasets(99))
    ));
}

#[test]
fn empty_gold_on_any_seed_is_rejected() {
    let mut value = answerable_value();
    value["datasets"] = json!([seed_one(), seed_without_completed()]);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::EmptyGold(33))
    ));
}

#[test]
fn missing_or_refused_gold_is_rejected() {
    let mut value = answerable_value();
    value["gold_sql"] = json!(null);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::MissingGold)
    ));

    let mut value = answerable_value();
    value["gold_sql"] = json!("SELECT * FROM analytics.orders");
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::GoldRefused(RefuseReasonCode::WildcardForbidden))
    ));
}

#[test]
fn gold_with_limit_and_no_order_is_rejected() {
    let mut value = answerable_value();
    value["gold_sql"] = json!("SELECT region FROM analytics.orders LIMIT 2");
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::Gold { seed: 11, .. })
    ));
}

#[test]
fn fewer_than_three_mutants_is_rejected() {
    let mut value = answerable_value();
    value["mutants"].as_array_mut().expect("array").pop();
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::TooFewMutants(2))
    ));
}

#[test]
fn repeated_mutants_are_rejected_after_canonicalization() {
    let mut value = answerable_value();
    // Same query as mutant 0, with different case and spacing.
    value["mutants"][2] = json!(
        "select region,   SUM(net_amount_cents) from analytics.orders where status = 'refunded' group by region"
    );
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::DuplicateMutant(2))
    ));
}

#[test]
fn a_mutant_equal_to_gold_text_is_a_duplicate() {
    let mut value = answerable_value();
    value["mutants"][1] = json!(GOLD);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::DuplicateMutant(1))
    ));
}

#[test]
fn an_equivalent_mutant_is_rejected() {
    let mut value = answerable_value();
    // A different query text with the same result on every seed.
    value["mutants"][1] = json!(
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders \
         WHERE status = 'completed' GROUP BY 1"
    );
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::EquivalentMutant(1))
    ));
}

#[test]
fn a_mutant_that_differs_on_one_seed_only_passes() {
    let mut value = answerable_value();
    // Seed 11 ids are 1..=5, so `order_id < 11` removes nothing there.
    // Seed 22 ids are 10..=14, so the filter changes the result there only.
    value["mutants"][1] = json!(
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders \
         WHERE status = 'completed' AND order_id < 11 GROUP BY region"
    );
    let report = verify_answerable_item(&item(value), limits()).expect("passes");
    assert_eq!(report.killed_mutants, 3);
}

#[test]
fn a_mutant_refused_by_the_grammar_is_rejected() {
    let mut value = answerable_value();
    value["mutants"][0] = json!("SELECT customer_email FROM analytics.orders");
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::MutantRefused { index: 0, .. })
    ));
}

#[test]
fn a_mutant_that_fails_to_run_is_rejected() {
    let mut value = answerable_value();
    value["mutants"][0] = json!("SELECT CAST(region AS BIGINT) FROM analytics.orders");
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::MutantRejected { index: 0, .. })
    ));
}

#[test]
fn an_answerable_item_must_reduce_to_a_schema() {
    let mut value = answerable_value();
    value["request"]["dialect"] = json!("postgres");
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::SchemaRefused(
            RefuseReasonCode::DialectUnsupported
        ))
    ));
}

#[test]
fn answerable_items_reject_bad_headers() {
    let mut value = answerable_value();
    value["schema_version"] = json!(2);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::SchemaVersion(2))
    ));

    let mut value = answerable_value();
    value["domain"] = json!("  ");
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::EmptyField("domain"))
    ));

    let mut value = answerable_value();
    value["expected_reason_code"] = json!("missing_column");
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::UnexpectedReasonCode)
    ));
}

// ---- candidate scoring ----

#[test]
fn an_equivalent_candidate_scores_as_equivalent() {
    let candidate = "SELECT region, SUM(net_amount_cents) AS revenue FROM analytics.orders \
                     WHERE status = 'completed' GROUP BY 1 ORDER BY 1";
    let outcome =
        evaluate_candidate_item(&item(answerable_value()), candidate, limits()).expect("scores");
    assert_eq!(outcome, CandidateOutcome::Equivalent);
    assert!(outcome.is_equivalent());
}

#[test]
fn a_candidate_wrong_on_one_seed_is_not_equivalent() {
    // Equal on seed 11, different on seed 22.
    let candidate = "SELECT region, SUM(net_amount_cents) FROM analytics.orders \
                     WHERE status = 'completed' AND order_id < 11 GROUP BY region";
    let outcome =
        evaluate_candidate_item(&item(answerable_value()), candidate, limits()).expect("scores");
    assert!(
        matches!(outcome, CandidateOutcome::NotEquivalent { seed: 22, .. }),
        "{outcome:?}"
    );
}

#[test]
fn a_candidate_wrong_on_the_first_seed_reports_that_seed() {
    let candidate = "SELECT region, COUNT(order_id) FROM analytics.orders GROUP BY region";
    let outcome =
        evaluate_candidate_item(&item(answerable_value()), candidate, limits()).expect("scores");
    assert_eq!(
        outcome,
        CandidateOutcome::NotEquivalent {
            seed: 11,
            mismatch: Mismatch::Rows
        }
    );
}

#[test]
fn a_refused_candidate_scores_as_refused() {
    let outcome = evaluate_candidate_item(
        &item(answerable_value()),
        "DELETE FROM analytics.orders",
        limits(),
    )
    .expect("scores");
    assert!(
        matches!(outcome, CandidateOutcome::Refused(_)),
        "{outcome:?}"
    );
}

#[test]
fn candidate_scoring_needs_a_valid_item() {
    let mut value = answerable_value();
    value["datasets"] = json!([seed_one()]);
    assert!(matches!(
        evaluate_candidate_item(&item(value), GOLD, limits()),
        Err(ItemError::TooFewDatasets(1))
    ));
}

// ---- abstain and refuse items ----

#[test]
fn a_valid_abstain_item_passes() {
    assert_eq!(
        verify_abstain_item(&item(abstain_value())).expect("passes"),
        AbstainReasonCode::MissingColumn
    );
}

#[test]
fn abstain_items_need_a_valid_reason_and_no_gold() {
    let mut value = abstain_value();
    value["expected_reason_code"] = json!("wildcard_forbidden");
    assert!(matches!(
        verify_abstain_item(&item(value)),
        Err(ItemError::InvalidReasonCode("abstain"))
    ));

    let mut value = abstain_value();
    value["expected_reason_code"] = json!(null);
    assert!(matches!(
        verify_abstain_item(&item(value)),
        Err(ItemError::MissingReasonCode)
    ));

    let mut value = abstain_value();
    value["gold_sql"] = json!(GOLD);
    assert!(matches!(
        verify_abstain_item(&item(value)),
        Err(ItemError::UnexpectedGold("abstain"))
    ));

    let mut value = abstain_value();
    value["request"]["dialect"] = json!("snowflake");
    assert!(matches!(
        verify_abstain_item(&item(value)),
        Err(ItemError::SchemaRefused(
            RefuseReasonCode::DialectUnsupported
        ))
    ));
}

#[test]
fn a_dialect_refusal_matches_its_expected_code() {
    let value = refuse_value("bigquery", None, "dialect_unsupported");
    assert_eq!(
        verify_refuse_item(&item(value)).expect("passes"),
        RefuseReasonCode::DialectUnsupported
    );
}

#[test]
fn a_grammar_refusal_matches_its_expected_code() {
    let cases = [
        ("SELECT * FROM analytics.orders", "wildcard_forbidden"),
        (
            "SELECT customer_email FROM analytics.orders",
            "unresolved_column",
        ),
        ("SELECT 1; SELECT 2", "multi_statement"),
        ("DROP TABLE analytics.orders", "non_query_statement"),
        ("SELECT secret FROM analytics.vault", "unauthorized_table"),
    ];
    for (sql, code) in cases {
        let value = refuse_value("duckdb", Some(sql), code);
        let outcome = verify_refuse_item(&item(value));
        assert!(outcome.is_ok(), "{sql}: {outcome:?}");
    }
}

#[test]
fn refuse_items_fail_on_a_wrong_or_missing_refusal() {
    let value = refuse_value(
        "duckdb",
        Some("SELECT * FROM analytics.orders"),
        "multi_statement",
    );
    assert!(matches!(
        verify_refuse_item(&item(value)),
        Err(ItemError::RefuseMismatch {
            expected: RefuseReasonCode::MultiStatement,
            found: RefuseReasonCode::WildcardForbidden
        })
    ));

    let value = refuse_value("duckdb", Some(GOLD), "wildcard_forbidden");
    assert!(matches!(
        verify_refuse_item(&item(value)),
        Err(ItemError::RefuseExpected(
            RefuseReasonCode::WildcardForbidden
        ))
    ));

    let value = refuse_value("duckdb", None, "wildcard_forbidden");
    assert!(matches!(
        verify_refuse_item(&item(value)),
        Err(ItemError::MissingCandidate)
    ));

    let value = refuse_value("duckdb", Some("SELECT 1"), "missing_column");
    assert!(matches!(
        verify_refuse_item(&item(value)),
        Err(ItemError::InvalidReasonCode("refuse"))
    ));

    let value = refuse_value("postgres", None, "parse_error");
    assert!(matches!(
        verify_refuse_item(&item(value)),
        Err(ItemError::RefuseMismatch {
            found: RefuseReasonCode::DialectUnsupported,
            ..
        })
    ));
}

#[test]
fn verify_pool_item_dispatches_on_kind() {
    assert!(verify_pool_item(&item(answerable_value()), limits()).is_ok());
    assert!(verify_pool_item(&item(abstain_value()), limits()).is_ok());
    assert!(verify_pool_item(
        &item(refuse_value(
            "duckdb",
            Some("SELECT * FROM analytics.orders"),
            "wildcard_forbidden"
        )),
        limits()
    )
    .is_ok());

    let mut value = abstain_value();
    value["kind"] = json!("refuse");
    assert!(verify_pool_item(&item(value), limits()).is_err());
}

// ---- review remediation: identity, scoring, budgets, and fixture shape ----

fn with_customers_table(value: &mut serde_json::Value) {
    let customers = json!(["analytics", "customers"]);
    value["request"]["schema"]["tables"]
        .as_array_mut()
        .expect("tables")
        .push(json!({
            "parts": customers,
            "columns": [{ "name": "customer_id", "type": "bigint" }]
        }));
    value["policy"]["allowed_columns"]
        .as_array_mut()
        .expect("grants")
        .push(json!({ "table": customers, "column": "customer_id" }));
    value["request"]["rbac_allowlist"]["allowed_tables"]
        .as_array_mut()
        .expect("allowed tables")
        .push(customers);
}

// H1: three different queries with the same wrong rows are one result pattern.
#[test]
fn mutants_with_identical_wrong_rows_count_once() {
    let mut value = answerable_value();
    value["mutants"] = json!([
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders WHERE status = 'refunded' GROUP BY region",
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders WHERE status = 'refunded' AND order_id > 0 GROUP BY region",
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders WHERE status <> 'completed' AND status <> 'pending' GROUP BY region",
    ]);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::TooFewDistinctMutants(1))
    ));
}

// H2: scoring verifies the whole item, so a zero-mutant item cannot score.
#[test]
fn candidate_scoring_verifies_the_whole_item_first() {
    let mut value = answerable_value();
    value["mutants"] = json!([]);
    assert!(matches!(
        evaluate_candidate_item(&item(value), GOLD, limits()),
        Err(ItemError::TooFewMutants(0))
    ));
}

// H2: scoring reports the empty gold result, not a candidate verdict.
#[test]
fn candidate_scoring_rejects_empty_gold() {
    let mut value = answerable_value();
    value["gold_sql"] = json!(
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders WHERE status = 'void' GROUP BY region"
    );
    assert!(matches!(
        evaluate_candidate_item(&item(value), GOLD, limits()),
        Err(ItemError::EmptyGold(11))
    ));
}

// H4: an exhausted budget stops verification before any dataset loads.
#[test]
fn an_exhausted_item_budget_stops_verification() {
    let result = verify_answerable_item_within(&item(answerable_value()), limits(), Duration::ZERO);
    assert!(
        matches!(result, Err(ItemError::BudgetExceeded)),
        "{result:?}"
    );
    let scored =
        evaluate_candidate_item_within(&item(answerable_value()), GOLD, limits(), Duration::ZERO);
    assert!(
        matches!(scored, Err(ItemError::BudgetExceeded)),
        "{scored:?}"
    );
}

// H4: the mutant cap is checked before any mutant reaches the grammar or DuckDB.
#[test]
fn too_many_mutants_fail_before_any_mutant_runs() {
    let mut value = answerable_value();
    let many: Vec<String> = (0..17)
        .map(|index| format!("DELETE FROM analytics.orders WHERE order_id = {index}"))
        .collect();
    value["mutants"] = json!(many);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::TooManyMutants(17))
    ));
}

// H4: the dataset cap is checked before any dataset loads.
#[test]
fn too_many_datasets_fail_before_any_dataset_loads() {
    let mut value = answerable_value();
    let datasets: Vec<serde_json::Value> = (0..9)
        .map(|index| {
            let mut copy = seed_one();
            copy["seed"] = json!(100 + index);
            copy
        })
        .collect();
    value["datasets"] = json!(datasets);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::TooManyDatasets(9))
    ));
}

// H3: fixtures larger than the per-dataset cell budget are refused.
#[test]
fn fixtures_over_the_cell_budget_are_refused() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let rows: Vec<serde_json::Value> = (0..10_000)
        .map(|index| json!([index, "emea", "completed", 1, "2026-07-01 00:00:00+00", "x"]))
        .collect();
    let seed = json!({
        "seed": 1,
        "tables": [{
            "parts": ["analytics", "orders"],
            "columns": fixture_columns_for_test(),
            "rows": rows
        }]
    });
    assert_eq!(
        dataset_sql(&schema, &dataset(seed)),
        Err(FixtureError::TooManyCells)
    );
}

fn fixture_columns_for_test() -> serde_json::Value {
    json!([
        "order_id",
        "region",
        "status",
        "net_amount_cents",
        "created_at",
        "customer_email"
    ])
}

// H3: a single fixture string over the value limit is refused.
#[test]
fn oversized_fixture_strings_are_refused() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let seed = json!({
        "seed": 1,
        "tables": [{
            "parts": ["analytics", "orders"],
            "columns": ["region"],
            "rows": [["x".repeat(MAX_VALUE_BYTES + 1)]]
        }]
    });
    assert_eq!(
        dataset_sql(&schema, &dataset(seed)),
        Err(FixtureError::ValueTooLarge { table: 0, row: 0 })
    );
}

// H3: an item with an over-long id is refused before its id is retained.
#[test]
fn over_long_item_headers_are_refused() {
    let mut value = abstain_value();
    value["id"] = json!("i".repeat(257));
    assert!(matches!(
        verify_abstain_item(&item(value)),
        Err(ItemError::FieldTooLong("id"))
    ));
}

// M1: two datasets with the same rows, declared in a different table order, are identical.
#[test]
fn reordered_table_declarations_with_equal_rows_are_identical() {
    let mut value = answerable_value();
    with_customers_table(&mut value);
    let customers = json!({
        "parts": ["analytics", "customers"],
        "columns": ["customer_id"],
        "rows": [[7], [8]]
    });
    let orders = seed_one()["tables"][0].clone();
    let mut first = seed_one();
    first["tables"] = json!([orders.clone(), customers.clone()]);
    let mut second = seed_one();
    second["seed"] = json!(22);
    second["tables"] = json!([customers, orders]);
    value["datasets"] = json!([first, second]);
    assert!(matches!(
        verify_answerable_item(&item(value), limits()),
        Err(ItemError::IdenticalDatasets(22))
    ));
}

// M2: a kept table with no retained fixture column keeps its rows as NULL.
#[test]
fn a_kept_table_with_no_retained_columns_keeps_its_rows() {
    let seed = json!({
        "seed": 44,
        "tables": [{
            "parts": ["analytics", "orders"],
            "columns": ["customer_email"],
            "rows": [["a@example.test"], ["b@example.test"]]
        }]
    });
    let rows = run("SELECT order_id FROM analytics.orders", seed);
    assert_eq!(rows, vec![vec![Cell::Null], vec![Cell::Null]]);
}

// M2: an excluded table still contributes no rows.
#[test]
fn an_excluded_table_contributes_no_rows() {
    let item = item(answerable_value());
    let schema = effective_schema(&item).expect("schema reduces");
    let seed = json!({
        "seed": 45,
        "tables": [{
            "parts": ["analytics", "secrets"],
            "columns": ["token"],
            "rows": [["hunter2"], ["hunter3"]]
        }]
    });
    let sql = dataset_sql(&schema, &dataset(seed)).expect("fixture builds");
    assert!(sql.is_empty(), "{sql}");
}

// M3: an abstain item that carries emitted SQL is refused.
#[test]
fn an_abstain_item_must_not_carry_candidate_sql() {
    let mut value = abstain_value();
    value["candidate_sql"] = json!(GOLD);
    assert!(matches!(
        verify_abstain_item(&item(value)),
        Err(ItemError::UnexpectedCandidate("abstain"))
    ));
}
