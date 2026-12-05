#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use keel_core::limits::{check_sql_bytes, MAX_COLUMNS_PER_TABLE, MAX_TABLES};
use keel_core::reduce::{EffectiveSchema, ACCEPTED_DIALECTS};
use keel_core::wire::{
    ColumnRef, ColumnSpec, Dialect, KeelPolicyV1, RbacAllowlist, RefuseReasonCode, SchemaSpec,
    TableSpec,
};
use keel_core::{normalize_policy, reduce_schema, Reduction};

fn s(v: &str) -> String {
    v.to_owned()
}

fn table_parts(schema: &str, name: &str) -> Vec<String> {
    vec![s(schema), s(name)]
}

fn grant(schema: &str, name: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: table_parts(schema, name),
        column: s(column),
    }
}

fn col(name: &str) -> ColumnSpec {
    ColumnSpec {
        name: s(name),
        column_type: s("text"),
        enum_values: None,
    }
}

fn orders_table(columns: &[&str]) -> TableSpec {
    TableSpec {
        parts: table_parts("analytics", "orders"),
        columns: columns.iter().map(|c| col(c)).collect(),
    }
}

fn schema_of(tables: Vec<TableSpec>) -> SchemaSpec {
    SchemaSpec { tables }
}

fn allow_orders() -> RbacAllowlist {
    RbacAllowlist {
        allowed_tables: vec![table_parts("analytics", "orders")],
        denied_columns: vec![],
    }
}

fn policy(grants: Vec<ColumnRef>) -> KeelPolicyV1 {
    KeelPolicyV1 {
        schema_version: 1,
        allowed_columns: grants,
    }
}

fn accepted(reduction: Reduction) -> EffectiveSchema {
    match reduction {
        Reduction::Accepted(schema) => schema,
        Reduction::Refused(code) => panic!("expected accepted, got refused {code:?}"),
    }
}

fn names(schema: &EffectiveSchema, table: &[&str]) -> Vec<String> {
    let key: Vec<String> = table.iter().map(|p| (*p).to_owned()).collect();
    schema
        .columns(&key)
        .unwrap_or(&[])
        .iter()
        .map(|c| c.name.clone())
        .collect()
}

fn run(
    policy: &KeelPolicyV1,
    dialect: Dialect,
    schema: &SchemaSpec,
    rbac: &RbacAllowlist,
) -> Result<Reduction, keel_core::CoreError> {
    let normalized = normalize_policy(policy)?;
    reduce_schema(&normalized, dialect, schema, rbac)
}

#[test]
fn accepted_dialects_is_duckdb_only() {
    assert_eq!(ACCEPTED_DIALECTS, &[Dialect::DuckDb]);
}

#[test]
fn intersection_keeps_only_pairs_present_in_all_inputs() {
    let pol = policy(vec![
        grant("analytics", "orders", "order_id"),
        grant("analytics", "orders", "region"),
    ]);
    let schema = schema_of(vec![orders_table(&["order_id", "status"])]);
    let rbac = allow_orders();
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &rbac).unwrap());
    assert_eq!(
        names(&effective, &["analytics", "orders"]),
        vec!["order_id"]
    );
}

#[test]
fn absent_policy_pair_denies_even_when_request_has_column() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![orders_table(&["order_id", "customer_email"])]);
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &allow_orders()).unwrap());
    assert!(!effective.contains(&table_parts("analytics", "orders"), "customer_email"));
}

#[test]
fn empty_policy_denies_everything() {
    let pol = policy(vec![]);
    let schema = schema_of(vec![orders_table(&["order_id"])]);
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &allow_orders()).unwrap());
    assert!(effective.is_empty());
}

#[test]
fn request_cannot_widen_policy_by_adding_a_column() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![orders_table(&["order_id", "net_amount_cents"])]);
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &allow_orders()).unwrap());
    assert_eq!(
        names(&effective, &["analytics", "orders"]),
        vec!["order_id"]
    );
}

#[test]
fn empty_rbac_allowlist_denies_every_table() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![orders_table(&["order_id"])]);
    let rbac = RbacAllowlist {
        allowed_tables: vec![],
        denied_columns: vec![],
    };
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &rbac).unwrap());
    assert!(effective.is_empty());
}

#[test]
fn table_missing_from_allowlist_is_dropped_even_when_policy_grants_it() {
    let pol = policy(vec![
        grant("analytics", "orders", "order_id"),
        grant("finance", "ledger", "amount"),
    ]);
    let schema = schema_of(vec![
        orders_table(&["order_id"]),
        TableSpec {
            parts: table_parts("finance", "ledger"),
            columns: vec![col("amount")],
        },
    ]);
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &allow_orders()).unwrap());
    assert!(effective
        .columns(&table_parts("finance", "ledger"))
        .is_none());
    assert_eq!(
        names(&effective, &["analytics", "orders"]),
        vec!["order_id"]
    );
}

#[test]
fn denied_column_is_removed_even_when_granted() {
    let pol = policy(vec![
        grant("analytics", "orders", "order_id"),
        grant("analytics", "orders", "customer_email"),
    ]);
    let schema = schema_of(vec![orders_table(&["order_id", "customer_email"])]);
    let rbac = RbacAllowlist {
        allowed_tables: vec![table_parts("analytics", "orders")],
        denied_columns: vec![grant("analytics", "orders", "customer_email")],
    };
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &rbac).unwrap());
    assert_eq!(
        names(&effective, &["analytics", "orders"]),
        vec!["order_id"]
    );
}

#[test]
fn policy_grant_matches_request_column_after_ascii_folding() {
    let pol = policy(vec![grant("Analytics", "ORDERS", "Region")]);
    let schema = schema_of(vec![orders_table(&["REGION"])]);
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &allow_orders()).unwrap());
    assert_eq!(names(&effective, &["analytics", "orders"]), vec!["region"]);
}

#[test]
fn rbac_table_match_is_case_insensitive() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![orders_table(&["order_id"])]);
    let rbac = RbacAllowlist {
        allowed_tables: vec![table_parts("ANALYTICS", "Orders")],
        denied_columns: vec![],
    };
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &rbac).unwrap());
    assert_eq!(
        names(&effective, &["analytics", "orders"]),
        vec!["order_id"]
    );
}

#[test]
fn denied_column_match_is_case_insensitive() {
    let pol = policy(vec![grant("analytics", "orders", "customer_email")]);
    let schema = schema_of(vec![orders_table(&["customer_email"])]);
    let rbac = RbacAllowlist {
        allowed_tables: vec![table_parts("analytics", "orders")],
        denied_columns: vec![grant("ANALYTICS", "Orders", "CUSTOMER_EMAIL")],
    };
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &rbac).unwrap());
    assert!(effective.is_empty());
}

#[test]
fn duplicate_policy_grant_after_folding_is_rejected() {
    let pol = policy(vec![
        grant("analytics", "orders", "order_id"),
        grant("Analytics", "ORDERS", "Order_Id"),
    ]);
    assert_eq!(
        normalize_policy(&pol).unwrap_err().reason,
        "duplicate_policy_grant_after_folding"
    );
}

#[test]
fn unsupported_policy_schema_version_is_rejected() {
    let pol = KeelPolicyV1 {
        schema_version: 2,
        allowed_columns: vec![],
    };
    assert_eq!(
        normalize_policy(&pol).unwrap_err().reason,
        "unsupported_policy_schema_version"
    );
}

#[test]
fn policy_single_part_table_is_rejected() {
    let pol = policy(vec![ColumnRef {
        table: vec![s("orders")],
        column: s("order_id"),
    }]);
    assert_eq!(
        normalize_policy(&pol).unwrap_err().reason,
        "table_not_fully_qualified"
    );
}

#[test]
fn duplicate_table_after_folding_is_rejected() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![
        orders_table(&["order_id"]),
        TableSpec {
            parts: table_parts("ANALYTICS", "Orders"),
            columns: vec![col("order_id")],
        },
    ]);
    assert_eq!(
        run(&pol, Dialect::DuckDb, &schema, &allow_orders())
            .unwrap_err()
            .reason,
        "duplicate_table_after_folding"
    );
}

#[test]
fn duplicate_column_after_folding_is_rejected() {
    let pol = policy(vec![grant("analytics", "orders", "region")]);
    let schema = schema_of(vec![orders_table(&["region", "REGION"])]);
    assert_eq!(
        run(&pol, Dialect::DuckDb, &schema, &allow_orders())
            .unwrap_err()
            .reason,
        "duplicate_column_after_folding"
    );
}

#[test]
fn single_part_request_table_is_rejected() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![TableSpec {
        parts: vec![s("orders")],
        columns: vec![col("order_id")],
    }]);
    assert_eq!(
        run(&pol, Dialect::DuckDb, &schema, &allow_orders())
            .unwrap_err()
            .reason,
        "table_not_fully_qualified"
    );
}

#[test]
fn single_part_rbac_table_is_rejected() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![orders_table(&["order_id"])]);
    let rbac = RbacAllowlist {
        allowed_tables: vec![vec![s("orders")]],
        denied_columns: vec![],
    };
    assert_eq!(
        run(&pol, Dialect::DuckDb, &schema, &rbac)
            .unwrap_err()
            .reason,
        "table_not_fully_qualified"
    );
}

#[test]
fn non_ascii_request_identifier_is_rejected() {
    let pol = policy(vec![grant("analytics", "orders", "région")]);
    let schema = schema_of(vec![orders_table(&["région"])]);
    assert_eq!(
        run(&pol, Dialect::DuckDb, &schema, &allow_orders())
            .unwrap_err()
            .reason,
        "non_ascii_identifier"
    );
}

#[test]
fn unsupported_dialect_is_refused_before_identifier_folding() {
    // The table is malformed, yet the dialect check runs first and refuses.
    let pol = policy(vec![]);
    let schema = schema_of(vec![TableSpec {
        parts: vec![s("orders")],
        columns: vec![col("order_id")],
    }]);
    for dialect in [
        Dialect::Postgres,
        Dialect::Snowflake,
        Dialect::Bigquery,
        Dialect::Databricks,
    ] {
        let outcome = run(&pol, dialect, &schema, &allow_orders()).unwrap();
        assert_eq!(
            outcome,
            Reduction::Refused(RefuseReasonCode::DialectUnsupported)
        );
    }
}

#[test]
fn table_count_at_limit_is_accepted_and_above_limit_is_rejected() {
    let pol = policy(vec![]);
    let tables_at_limit: Vec<TableSpec> = (0..MAX_TABLES)
        .map(|i| TableSpec {
            parts: table_parts("analytics", &format!("t{i}")),
            columns: vec![col("a")],
        })
        .collect();
    assert!(run(
        &pol,
        Dialect::DuckDb,
        &schema_of(tables_at_limit.clone()),
        &allow_orders()
    )
    .is_ok());

    let mut over = tables_at_limit;
    over.push(TableSpec {
        parts: table_parts("analytics", "extra"),
        columns: vec![col("a")],
    });
    assert_eq!(
        run(&pol, Dialect::DuckDb, &schema_of(over), &allow_orders())
            .unwrap_err()
            .reason,
        "too_many_tables"
    );
}

#[test]
fn column_count_at_limit_is_accepted_and_above_limit_is_rejected() {
    let pol = policy(vec![]);
    let at_limit: Vec<String> = (0..MAX_COLUMNS_PER_TABLE)
        .map(|i| format!("c{i}"))
        .collect();
    let refs: Vec<&str> = at_limit.iter().map(String::as_str).collect();
    assert!(run(
        &pol,
        Dialect::DuckDb,
        &schema_of(vec![orders_table(&refs)]),
        &allow_orders()
    )
    .is_ok());

    let mut over = refs.clone();
    over.push("overflow");
    assert_eq!(
        run(
            &pol,
            Dialect::DuckDb,
            &schema_of(vec![orders_table(&over)]),
            &allow_orders()
        )
        .unwrap_err()
        .reason,
        "too_many_columns"
    );
}

#[test]
fn effective_columns_are_sorted_and_carry_type_and_enum() {
    let pol = policy(vec![
        grant("analytics", "orders", "status"),
        grant("analytics", "orders", "order_id"),
    ]);
    let schema = schema_of(vec![TableSpec {
        parts: table_parts("analytics", "orders"),
        columns: vec![
            ColumnSpec {
                name: s("status"),
                column_type: s("text"),
                enum_values: Some(vec![s("completed"), s("refunded")]),
            },
            ColumnSpec {
                name: s("order_id"),
                column_type: s("bigint"),
                enum_values: None,
            },
        ],
    }]);
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &allow_orders()).unwrap());
    assert_eq!(
        names(&effective, &["analytics", "orders"]),
        vec!["order_id", "status"]
    );
    let cols = effective
        .columns(&table_parts("analytics", "orders"))
        .unwrap();
    assert_eq!(cols[0].column_type, "bigint");
    assert_eq!(
        cols[1].enum_values.as_deref(),
        Some(&[s("completed"), s("refunded")][..])
    );
}

#[test]
fn sql_length_bound_is_inclusive_at_16_kib() {
    assert!(check_sql_bytes(&"a".repeat(16 * 1024)).is_ok());
    assert_eq!(
        check_sql_bytes(&"a".repeat(16 * 1024 + 1))
            .unwrap_err()
            .reason,
        "sql_too_large"
    );
}

#[test]
fn effective_schema_contains_checks_exact_folded_name() {
    let pol = policy(vec![grant("analytics", "orders", "order_id")]);
    let schema = schema_of(vec![orders_table(&["order_id"])]);
    let effective = accepted(run(&pol, Dialect::DuckDb, &schema, &allow_orders()).unwrap());
    let key = table_parts("analytics", "orders");
    assert!(effective.contains(&key, "order_id"));
    assert!(!effective.contains(&key, "ORDER_ID"));
    assert!(!effective.contains(&key, "order"));
    assert_eq!(effective.tables().count(), 1);
}
