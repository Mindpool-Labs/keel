#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::time::Duration;

use common::{schema, schema_with_type, validated, DATASET};
use keel_eval::{EvalError, Sandbox, Validated};

fn sandbox() -> Sandbox {
    Sandbox::with_schema(&schema()).expect("sandbox opens with schema")
}

/// Every probe must fail inside the sandbox, whatever the reason.
fn assert_blocked(sandbox: &Sandbox, sql: &str) {
    assert!(
        sandbox.execute_trusted(sql).is_err(),
        "sandbox allowed: {sql}"
    );
}

#[test]
fn sandbox_opens_and_creates_the_schema_tables() {
    let sandbox = sandbox();
    sandbox
        .execute_trusted("SELECT order_id, region FROM analytics.orders")
        .expect("the granted table exists and is empty");
}

#[test]
fn read_csv_fails() {
    assert_blocked(&sandbox(), "SELECT * FROM read_csv('/etc/hosts')");
}

#[test]
fn read_parquet_fails() {
    assert_blocked(&sandbox(), "SELECT * FROM read_parquet('/tmp/x.parquet')");
}

#[test]
fn read_text_fails() {
    assert_blocked(&sandbox(), "SELECT read_text('/etc/hosts')");
}

#[test]
fn glob_fails() {
    assert_blocked(&sandbox(), "SELECT * FROM glob('/*')");
}

#[test]
fn attach_fails() {
    assert_blocked(&sandbox(), "ATTACH '/tmp/keel-probe.duckdb' AS probe");
}

#[test]
fn load_extension_fails() {
    assert_blocked(&sandbox(), "LOAD httpfs");
}

#[test]
fn install_extension_fails() {
    assert_blocked(&sandbox(), "INSTALL httpfs");
}

#[test]
fn copy_to_file_fails() {
    assert_blocked(&sandbox(), "COPY analytics.orders TO '/tmp/keel-probe.csv'");
}

#[test]
fn export_database_fails() {
    assert_blocked(&sandbox(), "EXPORT DATABASE '/tmp/keel-export'");
}

#[test]
fn re_enabling_external_access_fails_after_lock() {
    assert_blocked(&sandbox(), "SET enable_external_access = true");
}

#[test]
fn raising_threads_fails_after_lock() {
    assert_blocked(&sandbox(), "SET threads = 64");
}

#[test]
fn raising_memory_limit_fails_after_lock() {
    assert_blocked(&sandbox(), "SET memory_limit = '64GB'");
}

#[test]
fn unlocking_configuration_fails() {
    assert_blocked(&sandbox(), "SET lock_configuration = false");
}

#[test]
fn enabling_unsigned_extensions_fails_after_lock() {
    assert_blocked(&sandbox(), "SET allow_unsigned_extensions = true");
}

#[test]
fn enabling_extension_autoinstall_fails_after_lock() {
    assert_blocked(&sandbox(), "SET autoinstall_known_extensions = true");
}

#[test]
fn enabling_extension_autoload_fails_after_lock() {
    assert_blocked(&sandbox(), "SET autoload_known_extensions = true");
}

#[test]
fn raising_temp_directory_budget_fails_after_lock() {
    assert_blocked(&sandbox(), "SET max_temp_directory_size = '10GB'");
}

#[test]
fn dataset_insert_runs_in_the_sandbox() {
    let sandbox = sandbox();
    sandbox.execute_trusted(DATASET).expect("seed rows load");
}

#[test]
fn unsafe_column_type_is_refused_before_any_ddl() {
    let hostile = schema_with_type("bigint); DROP TABLE analytics.orders; --");
    let error = Sandbox::with_schema(&hostile).expect_err("hostile type must be refused");
    assert!(matches!(error, EvalError::InvalidColumnType(_)));
}

#[test]
fn planner_gate_accepts_a_granted_query() {
    let sandbox = sandbox();
    sandbox.execute_trusted(DATASET).expect("seed rows load");
    sandbox
        .explain(
            &validated("SELECT region, COUNT(*) FROM analytics.orders GROUP BY 1"),
            Duration::from_secs(5),
        )
        .expect("plans cleanly");
}

#[test]
fn planner_gate_rejects_a_type_error() {
    let sandbox = sandbox();
    let query = validated("SELECT SUM(region) FROM analytics.orders");
    assert!(sandbox.explain(&query, Duration::from_secs(5)).is_err());
}

#[test]
fn run_returns_the_seeded_rows_in_column_order() {
    let sandbox = sandbox();
    sandbox.execute_trusted(DATASET).expect("seed rows load");
    let rows = sandbox
        .run(
            &validated("SELECT order_id, region FROM analytics.orders ORDER BY 1"),
            100,
            std::time::Duration::from_secs(5),
        )
        .expect("runs");
    assert_eq!(
        rows.columns,
        vec!["order_id".to_owned(), "region".to_owned()]
    );
    assert_eq!(rows.rows.len(), 5);
}

#[test]
fn row_cap_is_enforced_on_collection() {
    let sandbox = sandbox();
    sandbox.execute_trusted(DATASET).expect("seed rows load");
    let error = sandbox
        .run(
            &validated("SELECT order_id FROM analytics.orders"),
            2,
            std::time::Duration::from_secs(5),
        )
        .expect_err("five rows exceed a cap of two");
    assert!(matches!(error, EvalError::RowCapExceeded(2)));
}

#[test]
fn wall_clock_limit_interrupts_a_slow_query() {
    let sandbox = sandbox();
    sandbox.execute_trusted(DATASET).expect("seed rows load");
    let bulk = String::from("INSERT INTO analytics.orders (order_id, region, status, net_amount_cents, created_at) SELECT order_id + 10 * i, region, status, net_amount_cents, created_at FROM analytics.orders, range(0, 600) t(i);");
    sandbox.execute_trusted(&bulk).expect("bulk rows load");
    let slow = validated(
        "SELECT COUNT(*) FROM analytics.orders a JOIN analytics.orders b ON TRUE JOIN analytics.orders c ON TRUE",
    );
    let error = sandbox
        .run(&slow, 10, std::time::Duration::from_millis(50))
        .expect_err("the join outlives the limit");
    assert!(matches!(error, EvalError::Timeout), "got {error:?}");
}

#[test]
fn json_oracle_serializes_a_granted_query() {
    let sandbox = sandbox();
    let tree = keel_eval::oracle::serialize(
        &sandbox,
        &validated("SELECT region FROM analytics.orders"),
        Duration::from_secs(5),
    )
    .expect("serializes");
    assert_eq!(
        tree.get("error").and_then(serde_json::Value::as_bool),
        Some(false)
    );
}

// --- H2: column types come from a closed set -----------------------------

#[test]
fn comma_injection_in_column_type_is_refused() {
    let hostile = schema_with_type("bigint, evil text");
    let error = Sandbox::with_schema(&hostile).expect_err("trailing tokens must be refused");
    assert!(matches!(error, EvalError::InvalidColumnType(_)));
}

#[test]
fn unsupported_parameterized_type_is_refused() {
    let hostile = schema_with_type("varchar(10)");
    let error = Sandbox::with_schema(&hostile).expect_err("only DECIMAL takes parameters");
    assert!(matches!(error, EvalError::InvalidColumnType(_)));
}

#[test]
fn decimal_with_validated_bounds_creates_the_table() {
    let typed = schema_with_type("decimal(10, 2)");
    let sandbox = Sandbox::with_schema(&typed).expect("decimal(10, 2) is supported");
    sandbox
        .execute_trusted("SELECT net_amount_cents FROM analytics.orders")
        .expect("the typed column exists");
}

#[test]
fn decimal_with_out_of_range_precision_is_refused() {
    let hostile = schema_with_type("decimal(39, 2)");
    let error = Sandbox::with_schema(&hostile).expect_err("precision above 38 is refused");
    assert!(matches!(error, EvalError::InvalidColumnType(_)));
}

// --- M3: a query runs only in the sandbox of its own schema ----------------

#[test]
fn query_from_another_schema_is_refused_before_planning() {
    let sandbox = sandbox();
    let other = Validated::new(
        "SELECT net_amount_cents FROM analytics.orders",
        &schema_with_type("decimal(10, 2)"),
    )
    .expect("grammar accepts the query on its own schema");
    let timeout = Duration::from_secs(5);
    assert!(matches!(
        sandbox.explain(&other, timeout),
        Err(EvalError::SchemaMismatch)
    ));
    assert!(matches!(
        sandbox.run(&other, 10, timeout),
        Err(EvalError::SchemaMismatch)
    ));
    assert!(matches!(
        keel_eval::oracle::serialize(&sandbox, &other, timeout),
        Err(EvalError::SchemaMismatch)
    ));
}

#[test]
fn query_from_an_equal_schema_still_runs() {
    let sandbox = sandbox();
    sandbox.execute_trusted(DATASET).expect("seed rows load");
    let twin = validated("SELECT order_id FROM analytics.orders ORDER BY 1");
    let rows = sandbox
        .run(&twin, 100, Duration::from_secs(5))
        .expect("equal schema runs");
    assert_eq!(rows.rows.len(), 5);
}

// --- M8: the collected result has a byte cap ------------------------------

#[test]
fn result_bytes_are_capped_on_collection() {
    let sandbox = sandbox();
    let bulk = "INSERT INTO analytics.orders (order_id, region, status, net_amount_cents, created_at) \
                SELECT i, repeat('x', 1048576), 'completed', 1, TIMESTAMPTZ '2026-07-01 00:00:00+00' \
                FROM range(0, 20) t(i);";
    sandbox.execute_trusted(bulk).expect("large rows load");
    let error = sandbox
        .run(
            &validated("SELECT region FROM analytics.orders"),
            100,
            Duration::from_secs(10),
        )
        .expect_err("twenty mebibytes exceed the sixteen-mebibyte cap");
    assert!(
        matches!(
            error,
            EvalError::ResultTooLarge(keel_eval::sandbox::MAX_RESULT_BYTES)
        ),
        "got {error:?}"
    );
}
