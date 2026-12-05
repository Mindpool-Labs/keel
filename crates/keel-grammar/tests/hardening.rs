#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::{accepted, refused, run, schema};
use keel_core::wire::{
    ColumnRef, Dialect, KeelPolicyV1, KeelSqlResponseV1, KeelValidateRequestV1, RbacAllowlist,
    RefuseReasonCode as R, SchemaSpec,
};
use keel_grammar::{validate_request, validate_sql, MAX_AST_NODES};

fn wide_sum(terms: usize) -> String {
    let mut sql = String::from("SELECT 1");
    for _ in 0..terms {
        sql.push_str(" + 1");
    }
    sql
}

fn nested_parens(depth: usize) -> String {
    format!("SELECT {}1{}", "(".repeat(depth), ")".repeat(depth))
}

/// A flat list of `items` scalar subqueries, then `GROUP BY` with `ordinals`
/// positional keys. Each item costs seven nodes and five tokens, so the node
/// budget trips before the token budget does.
fn subquery_items_then_ordinals(items: usize, ordinals: usize) -> String {
    let list = vec!["(SELECT 1)"; items].join(", ");
    let mut sql = format!("SELECT {list}");
    if ordinals > 0 {
        sql.push_str(" GROUP BY ");
        sql.push_str(&vec!["1"; ordinals].join(", "));
    }
    sql
}

// --- H1: qualifier shadowing and correlation ------------------------------

#[test]
fn h1_inner_unaliased_table_shadows_outer_alias_is_ambiguous() {
    assert_eq!(
        refused(
            "SELECT orders.customer_id FROM analytics.customers AS orders \
             WHERE EXISTS (SELECT 1 FROM analytics.orders WHERE orders.customer_id = 1)"
        ),
        R::AmbiguousColumn
    );
}

#[test]
fn h1_outer_alias_shadowed_by_inner_unaliased_table_in_select_list_is_ambiguous() {
    assert_eq!(
        refused(
            "SELECT (SELECT orders.customer_id FROM analytics.orders) \
             FROM analytics.customers AS orders"
        ),
        R::AmbiguousColumn
    );
}

#[test]
fn h1_short_name_of_unaliased_table_is_not_a_qualifier() {
    assert_eq!(
        refused("SELECT orders.region FROM analytics.orders"),
        R::UnresolvedColumn
    );
}

#[test]
fn h1_correlated_reference_to_unaliased_outer_table_is_unsupported() {
    assert_eq!(
        refused(
            "SELECT 1 FROM analytics.orders \
             WHERE EXISTS (SELECT 1 FROM analytics.customers c \
             WHERE c.customer_id = analytics.orders.customer_id)"
        ),
        R::UnsupportedConstruct
    );
}

#[test]
fn h1_correlated_reference_to_explicit_outer_alias_still_accepts() {
    accepted(
        "SELECT o.order_id FROM analytics.orders AS o \
         WHERE EXISTS (SELECT 1 FROM analytics.customers c WHERE c.customer_id = o.customer_id)",
    );
}

// --- H4: pre-parse token and nesting budget -------------------------------

#[test]
fn h4_left_nested_sum_of_1500_terms_is_refused_without_overflow() {
    assert_eq!(refused(&wide_sum(1500)), R::ResourceLimitExceeded);
}

#[test]
fn h4_paren_depth_33_is_refused_by_the_token_budget() {
    assert_eq!(refused(&nested_parens(33)), R::ResourceLimitExceeded);
}

// --- M1: ordinals count toward the node budget ----------------------------

#[test]
fn m1_group_by_ordinals_count_toward_the_node_budget() {
    // Without ordinals the query fits. Twenty ordinals push it over the cap.
    let base = subquery_items_then_ordinals(290, 0);
    assert!(run(&base).is_ok(), "base query must fit the budget");
    let sql = subquery_items_then_ordinals(290, 20);
    assert_eq!(refused(&sql), R::ResourceLimitExceeded);
}

#[test]
fn m1_budget_constant_is_still_the_node_cap() {
    assert_eq!(MAX_AST_NODES, 2048);
}

// --- M2: USING records base columns on both inputs ------------------------

#[test]
fn m2_using_join_records_both_inputs() {
    let a = accepted(
        "SELECT COUNT(*) FROM analytics.orders JOIN analytics.customers USING (customer_id)",
    );
    let names: Vec<(Vec<String>, String)> = a
        .verification
        .referenced_columns
        .iter()
        .map(|c| (c.table.clone(), c.column.clone()))
        .collect();
    assert_eq!(
        names,
        vec![
            (
                vec!["analytics".to_owned(), "customers".to_owned()],
                "customer_id".to_owned()
            ),
            (
                vec!["analytics".to_owned(), "orders".to_owned()],
                "customer_id".to_owned()
            ),
        ]
    );
}

#[test]
fn m2_chained_using_records_every_contributing_input() {
    let a = accepted(
        "SELECT COUNT(*) FROM analytics.orders o JOIN analytics.customers c USING (customer_id) \
         JOIN analytics.customers c2 USING (customer_id)",
    );
    let orders = a
        .verification
        .referenced_columns
        .iter()
        .filter(|c| c.table == ["analytics", "orders"] && c.column == "customer_id")
        .count();
    let customers = a
        .verification
        .referenced_columns
        .iter()
        .filter(|c| c.table == ["analytics", "customers"] && c.column == "customer_id")
        .count();
    assert_eq!(orders, 1);
    assert_eq!(customers, 1);
}

// --- L1: dialect is checked before policy and schema folding --------------

fn wire_policy(schema_version: u32) -> KeelPolicyV1 {
    KeelPolicyV1 {
        schema_version,
        allowed_columns: vec![ColumnRef {
            table: vec!["analytics".to_owned(), "orders".to_owned()],
            column: "region".to_owned(),
        }],
    }
}

fn wire_request(dialect: Dialect) -> KeelValidateRequestV1 {
    KeelValidateRequestV1 {
        schema_version: 1,
        dialect,
        sql: "SELECT region FROM analytics.orders".to_owned(),
        schema: SchemaSpec { tables: Vec::new() },
        rbac_allowlist: RbacAllowlist {
            allowed_tables: Vec::new(),
            denied_columns: Vec::new(),
        },
    }
}

#[test]
fn l1_unsupported_dialect_is_refused_even_with_an_invalid_policy() {
    let response = validate_request(&wire_policy(99), &wire_request(Dialect::Postgres))
        .expect("dialect refusal is a response, not an error");
    assert!(matches!(
        response,
        KeelSqlResponseV1::Refuse {
            reason_code: R::DialectUnsupported,
            ..
        }
    ));
}

#[test]
fn l1_unsupported_dialect_is_refused_before_schema_folding() {
    let mut request = wire_request(Dialect::Snowflake);
    request.schema_version = 1;
    let response = validate_request(&wire_policy(1), &request).expect("response");
    assert!(matches!(
        response,
        KeelSqlResponseV1::Refuse {
            reason_code: R::DialectUnsupported,
            ..
        }
    ));
}

#[test]
fn schema_is_still_available_to_the_common_fixture() {
    let _ = schema();
    assert_eq!(
        validate_sql(Dialect::Postgres, "SELECT 1", &schema()),
        Err(R::DialectUnsupported)
    );
}

#[test]
fn h4_token_budget_refuses_a_flat_list_the_walker_would_accept() {
    // Each list item is one node and two tokens. 1100 items fit the node
    // budget and exceed the token budget, so only the token check refuses.
    let items = vec!["1"; 1100].join(", ");
    let sql = format!("SELECT region FROM analytics.orders WHERE order_id IN ({items})");
    assert_eq!(refused(&sql), R::ResourceLimitExceeded);
}
