#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::{accepted, run};
use keel_core::wire::ColumnRef;

fn table(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|p| (*p).to_owned()).collect()
}

fn column(parts: &[&str], name: &str) -> ColumnRef {
    ColumnRef {
        table: table(parts),
        column: name.to_owned(),
    }
}

#[test]
fn simple_projection_with_where_is_accepted() {
    let a = accepted("SELECT region FROM analytics.orders WHERE status = 'completed'");
    assert!(a
        .canonical_sql
        .starts_with("SELECT region FROM analytics.orders WHERE"));
}

#[test]
fn canonical_sql_has_no_trailing_semicolon() {
    let a = accepted("SELECT region FROM analytics.orders;");
    assert!(!a.canonical_sql.ends_with(';'));
}

#[test]
fn single_statement_with_trailing_semicolon_is_accepted() {
    accepted("SELECT 1;");
}

#[test]
fn select_without_from_is_accepted() {
    accepted("SELECT 1 + 2 AS three");
}

#[test]
fn group_by_ordinal_within_range_is_accepted() {
    accepted("SELECT region, COUNT(*) FROM analytics.orders GROUP BY 1");
}

#[test]
fn order_by_ordinal_within_range_is_accepted() {
    accepted("SELECT region, status FROM analytics.orders ORDER BY 2 DESC, 1 ASC");
}

#[test]
fn order_by_column_in_scope_is_accepted() {
    accepted("SELECT region FROM analytics.orders ORDER BY created_at");
}

#[test]
fn count_star_is_accepted() {
    accepted("SELECT COUNT(*) AS n FROM analytics.orders");
}

#[test]
fn count_distinct_column_is_accepted() {
    accepted("SELECT COUNT(DISTINCT customer_id) FROM analytics.orders");
}

#[test]
fn sum_over_cast_and_arithmetic_is_accepted() {
    accepted(
        "SELECT SUM(CAST(net_amount_cents AS BIGINT)) / 100.0 AS revenue FROM analytics.orders",
    );
}

#[test]
fn case_expression_is_accepted() {
    accepted("SELECT CASE WHEN status = 'refunded' THEN 0 ELSE net_amount_cents END FROM analytics.orders");
}

#[test]
fn between_in_and_like_are_accepted() {
    accepted(
        "SELECT order_id FROM analytics.orders WHERE net_amount_cents BETWEEN 100 AND 900 \
         AND region IN ('emea', 'apac') AND region LIKE 'a%' AND region NOT ILIKE 'x%'",
    );
}

#[test]
fn is_null_and_is_not_null_are_accepted() {
    accepted("SELECT order_id FROM analytics.orders WHERE region IS NOT NULL AND status IS NULL");
}

#[test]
fn date_functions_and_interval_are_accepted() {
    accepted(
        "SELECT DATE_TRUNC('month', created_at) AS m, EXTRACT(YEAR FROM created_at) AS y \
         FROM analytics.orders WHERE created_at >= TIMESTAMP '2026-07-01' - INTERVAL 3 MONTH",
    );
}

#[test]
fn string_functions_are_accepted() {
    accepted("SELECT UPPER(TRIM(region)), LOWER(region), LENGTH(region), REPLACE(region, 'a', 'b') FROM analytics.orders");
}

#[test]
fn coalesce_and_nullif_are_accepted() {
    accepted("SELECT COALESCE(region, 'none'), NULLIF(status, 'x') FROM analytics.orders");
}

#[test]
fn numeric_functions_are_accepted() {
    accepted("SELECT ROUND(net_amount_cents / 100.0, 2), ABS(net_amount_cents), FLOOR(net_amount_cents / 3.0) FROM analytics.orders");
}

#[test]
fn window_functions_are_accepted() {
    accepted(
        "SELECT order_id, ROW_NUMBER() OVER (PARTITION BY region ORDER BY created_at) AS rn, \
         SUM(net_amount_cents) OVER (PARTITION BY region ORDER BY created_at ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running \
         FROM analytics.orders",
    );
}

#[test]
fn lag_and_lead_are_accepted() {
    accepted("SELECT LAG(net_amount_cents, 1) OVER (ORDER BY created_at), LEAD(net_amount_cents) OVER (ORDER BY created_at) FROM analytics.orders");
}

#[test]
fn join_on_is_accepted() {
    accepted(
        "SELECT o.region, c.segment FROM analytics.orders AS o \
         JOIN analytics.customers AS c ON o.customer_id = c.customer_id",
    );
}

#[test]
fn left_join_on_is_accepted() {
    accepted(
        "SELECT o.order_id, c.segment FROM analytics.orders o \
         LEFT JOIN analytics.customers c ON o.customer_id = c.customer_id",
    );
}

#[test]
fn join_using_on_both_sides_is_accepted() {
    accepted(
        "SELECT region, segment FROM analytics.orders JOIN analytics.customers USING (customer_id)",
    );
}

#[test]
fn chained_join_using_same_column_is_accepted() {
    accepted(
        "SELECT customer_id FROM analytics.orders o \
         JOIN analytics.customers c USING (customer_id) \
         JOIN analytics.customers c2 USING (customer_id)",
    );
}

#[test]
fn unqualified_name_resolves_when_only_one_source_has_it() {
    accepted("SELECT segment, region FROM analytics.orders o JOIN analytics.customers c ON o.customer_id = c.customer_id");
}

#[test]
fn case_insensitive_table_and_column_names_are_accepted() {
    accepted("SELECT REGION FROM ANALYTICS.ORDERS WHERE Status = 'completed'");
}

#[test]
fn quoted_identifiers_fold_to_the_same_names() {
    accepted(r#"SELECT "Region" FROM "Analytics"."ORDERS""#);
}

#[test]
fn cte_is_accepted_and_visible_to_the_body() {
    accepted(
        "WITH recent AS (SELECT order_id, region FROM analytics.orders WHERE created_at > TIMESTAMP '2026-01-01') \
         SELECT region, COUNT(*) FROM recent GROUP BY region",
    );
}

#[test]
fn chained_ctes_may_reference_earlier_ctes() {
    accepted(
        "WITH a AS (SELECT region FROM analytics.orders), b AS (SELECT region FROM a) SELECT region FROM b",
    );
}

#[test]
fn derived_table_with_alias_is_accepted() {
    accepted("SELECT t.region, t.n FROM (SELECT region, COUNT(*) AS n FROM analytics.orders GROUP BY region) AS t");
}

#[test]
fn derived_table_alias_reference_is_accepted() {
    accepted("SELECT x.n FROM (SELECT COUNT(*) AS n FROM analytics.orders) x WHERE x.n > 0");
}

#[test]
fn union_all_of_two_selects_is_accepted() {
    accepted(
        "SELECT region FROM analytics.orders UNION ALL SELECT segment FROM analytics.customers",
    );
}

#[test]
fn union_with_ordinal_order_by_is_accepted() {
    accepted(
        "SELECT region FROM analytics.orders UNION SELECT segment FROM analytics.customers ORDER BY 1",
    );
}

#[test]
fn intersect_and_except_are_accepted() {
    accepted("SELECT customer_id FROM analytics.orders INTERSECT SELECT customer_id FROM analytics.customers");
    accepted("SELECT customer_id FROM analytics.orders EXCEPT SELECT customer_id FROM analytics.customers");
}

#[test]
fn scalar_subquery_in_select_list_is_accepted() {
    accepted("SELECT order_id, (SELECT COUNT(*) FROM analytics.customers) AS total FROM analytics.orders");
}

#[test]
fn in_subquery_is_accepted() {
    accepted("SELECT order_id FROM analytics.orders WHERE customer_id IN (SELECT customer_id FROM analytics.customers)");
}

#[test]
fn exists_with_unique_outer_alias_is_accepted() {
    accepted(
        "SELECT o.order_id FROM analytics.orders o \
         WHERE EXISTS (SELECT 1 FROM analytics.customers c WHERE c.customer_id = o.customer_id)",
    );
}

#[test]
fn not_exists_is_accepted() {
    accepted(
        "SELECT o.order_id FROM analytics.orders o \
         WHERE NOT EXISTS (SELECT 1 FROM analytics.customers c WHERE c.customer_id = o.customer_id)",
    );
}

#[test]
fn distinct_and_limit_offset_are_accepted() {
    accepted("SELECT DISTINCT region FROM analytics.orders ORDER BY 1 LIMIT 10 OFFSET 5");
}

#[test]
fn having_clause_is_accepted() {
    accepted(
        "SELECT region, COUNT(*) AS n FROM analytics.orders GROUP BY region HAVING COUNT(*) > 3",
    );
}

#[test]
fn boolean_and_arithmetic_operators_are_accepted() {
    accepted(
        "SELECT order_id FROM analytics.orders WHERE (net_amount_cents + 5) * 2 <> 10 \
         OR NOT (status = 'pending' AND region != 'x') AND net_amount_cents / 2 <= 7 AND net_amount_cents % 2 = 0",
    );
}

#[test]
fn typed_string_literal_is_accepted() {
    accepted("SELECT order_id FROM analytics.orders WHERE created_at < DATE '2026-10-01'");
}

#[test]
fn boolean_and_null_literals_are_accepted() {
    accepted(
        "SELECT order_id FROM analytics.orders WHERE TRUE AND region IS NOT NULL OR NULL IS NULL",
    );
}

#[test]
fn canonical_output_is_a_fixed_point() {
    let first = accepted("select   region ,count( * ) from analytics.orders group by 1");
    let second = accepted(&first.canonical_sql);
    assert_eq!(first.canonical_sql, second.canonical_sql);
    assert_eq!(first.verification, second.verification);
}

#[test]
fn verification_lists_tables_and_columns_sorted() {
    let a = accepted(
        "SELECT o.status, c.segment, o.region FROM analytics.orders o JOIN analytics.customers c ON o.customer_id = c.customer_id",
    );
    assert_eq!(
        a.verification.referenced_tables,
        vec![
            table(&["analytics", "customers"]),
            table(&["analytics", "orders"])
        ]
    );
    assert_eq!(
        a.verification.referenced_columns,
        vec![
            column(&["analytics", "customers"], "customer_id"),
            column(&["analytics", "customers"], "segment"),
            column(&["analytics", "orders"], "customer_id"),
            column(&["analytics", "orders"], "region"),
            column(&["analytics", "orders"], "status"),
        ]
    );
    assert!(a.verification.ast_valid);
    assert!(a.verification.read_only_verified);
    assert!(a.verification.rbac_verified);
    assert!(a.verification.canonical_round_trip);
}

#[test]
fn count_star_records_the_table_but_no_column() {
    let a = accepted("SELECT COUNT(*) FROM analytics.orders");
    assert_eq!(
        a.verification.referenced_tables,
        vec![table(&["analytics", "orders"])]
    );
    assert!(a.verification.referenced_columns.is_empty());
}

#[test]
fn accepted_result_uses_duckdb_dialect_check() {
    assert!(run("SELECT 1").is_ok());
}
