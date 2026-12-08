#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::{refused, run};
use keel_core::wire::{Dialect, RefuseReasonCode as R};
use keel_grammar::{validate_sql, MAX_AST_NODES};
use std::fmt::Write as _;

fn wide_sum(terms: usize) -> String {
    let mut sql = String::from("SELECT 1");
    for _ in 0..terms {
        sql.push_str(" + 1");
    }
    sql
}

fn nested_parens(depth: usize) -> String {
    let mut sql = String::from("SELECT ");
    for _ in 0..depth {
        sql.push('(');
    }
    sql.push('1');
    for _ in 0..depth {
        sql.push(')');
    }
    sql
}

fn joins(count: usize) -> String {
    let mut sql = String::from("SELECT o.order_id FROM analytics.orders o");
    for i in 0..count {
        write!(
            sql,
            " JOIN analytics.customers c{i} ON o.customer_id = c{i}.customer_id"
        )
        .expect("writing to a String cannot fail");
    }
    sql
}

// --- dialect and input shape --------------------------------------------

#[test]
fn postgres_dialect_is_refused_before_parsing() {
    let schema = common::schema();
    assert_eq!(
        validate_sql(
            Dialect::Postgres,
            "SELECT region FROM analytics.orders",
            &schema
        ),
        Err(R::DialectUnsupported)
    );
}

#[test]
fn malformed_sql_is_a_parse_error() {
    assert_eq!(refused("SELEC region FROM analytics.orders"), R::ParseError);
}

#[test]
fn empty_input_is_a_parse_error() {
    assert_eq!(refused(""), R::ParseError);
}

#[test]
fn whitespace_only_input_is_a_parse_error() {
    assert_eq!(refused("   \n\t "), R::ParseError);
}

#[test]
fn two_statements_are_multi_statement() {
    assert_eq!(refused("SELECT 1; SELECT 2"), R::MultiStatement);
}

#[test]
fn query_followed_by_drop_is_multi_statement() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders; DROP TABLE analytics.orders"),
        R::MultiStatement
    );
}

#[test]
fn trailing_garbage_after_statement_is_a_parse_error() {
    assert_eq!(refused("SELECT 1 garbage garbage ("), R::ParseError);
}

#[test]
fn oversize_input_is_a_resource_limit() {
    let big = format!("SELECT 1 {}", "x".repeat(16 * 1024));
    assert_eq!(refused(&big), R::ResourceLimitExceeded);
}

#[test]
fn input_of_exactly_16_kib_is_not_size_refused() {
    let mut sql = String::from("SELECT region FROM analytics.orders WHERE region = '");
    let pad = 16 * 1024 - sql.len() - 1;
    sql.push_str(&"a".repeat(pad));
    sql.push('\'');
    assert_eq!(sql.len(), 16 * 1024);
    assert!(run(&sql).is_ok());
}

#[test]
fn deep_parentheses_hit_the_parser_recursion_limit() {
    assert_eq!(refused(&nested_parens(200)), R::ResourceLimitExceeded);
}

#[test]
fn modest_parentheses_are_accepted() {
    assert!(run(&nested_parens(4)).is_ok());
}

fn wide_projection(items: usize) -> String {
    let list = vec!["1"; items].join(", ");
    format!("SELECT {list}")
}

#[test]
fn node_budget_is_enforced() {
    let sql = wide_projection(MAX_AST_NODES + 100);
    assert_eq!(refused(&sql), R::ResourceLimitExceeded);
}

#[test]
fn just_under_node_budget_is_accepted() {
    let sql = wide_projection(400);
    assert!(run(&sql).is_ok());
}

#[test]
fn deep_left_nested_sum_hits_the_depth_cap() {
    assert_eq!(refused(&wide_sum(40)), R::ResourceLimitExceeded);
}

#[test]
fn shallow_sum_is_accepted() {
    assert!(run(&wide_sum(20)).is_ok());
}

#[test]
fn nine_joins_is_a_resource_limit() {
    assert_eq!(refused(&joins(9)), R::ResourceLimitExceeded);
}

#[test]
fn eight_joins_is_accepted() {
    assert!(run(&joins(8)).is_ok());
}

// --- statement root -------------------------------------------------------

#[test]
fn drop_table_is_non_query() {
    assert_eq!(refused("DROP TABLE analytics.orders"), R::NonQueryStatement);
}

#[test]
fn insert_is_non_query() {
    assert_eq!(
        refused("INSERT INTO analytics.orders (region) VALUES ('x')"),
        R::NonQueryStatement
    );
}

#[test]
fn update_is_non_query() {
    assert_eq!(
        refused("UPDATE analytics.orders SET region = 'x'"),
        R::NonQueryStatement
    );
}

#[test]
fn delete_is_non_query() {
    assert_eq!(
        refused("DELETE FROM analytics.orders"),
        R::NonQueryStatement
    );
}

#[test]
fn create_table_is_non_query() {
    assert_eq!(refused("CREATE TABLE t AS SELECT 1"), R::NonQueryStatement);
}

#[test]
fn copy_to_file_is_non_query() {
    assert_eq!(
        refused("COPY analytics.orders TO '/tmp/x.csv'"),
        R::NonQueryStatement
    );
}

#[test]
fn explain_is_non_query() {
    assert_eq!(
        refused("EXPLAIN SELECT region FROM analytics.orders"),
        R::NonQueryStatement
    );
}

#[test]
fn set_is_non_query() {
    assert_eq!(refused("SET threads = 64"), R::NonQueryStatement);
}

#[test]
fn pragma_is_non_query() {
    assert_eq!(refused("PRAGMA database_list"), R::NonQueryStatement);
}

#[test]
fn load_extension_is_non_query() {
    assert_eq!(refused("LOAD httpfs"), R::NonQueryStatement);
}

#[test]
fn call_is_non_query() {
    assert_eq!(refused("CALL some_proc()"), R::NonQueryStatement);
}

// --- unsupported query constructs ------------------------------------------

#[test]
fn select_into_is_unsupported() {
    assert_eq!(
        refused("SELECT region INTO new_t FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn for_update_lock_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders FOR UPDATE"),
        R::UnsupportedConstruct
    );
}

#[test]
fn fetch_first_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders FETCH FIRST 5 ROWS ONLY"),
        R::UnsupportedConstruct
    );
}

#[test]
fn bare_values_query_is_unsupported() {
    assert_eq!(refused("VALUES (1), (2)"), R::UnsupportedConstruct);
}

#[test]
fn values_as_derived_table_is_unsupported() {
    assert_eq!(
        refused("SELECT v.column0 FROM (VALUES (1)) v"),
        R::UnsupportedConstruct
    );
}

#[test]
fn cross_join_is_unsupported() {
    assert_eq!(
        refused("SELECT o.region FROM analytics.orders o CROSS JOIN analytics.customers c"),
        R::UnsupportedConstruct
    );
}

#[test]
fn comma_join_is_unsupported() {
    assert_eq!(
        refused("SELECT o.region FROM analytics.orders o, analytics.customers c"),
        R::UnsupportedConstruct
    );
}

#[test]
fn join_without_condition_is_unsupported() {
    assert_eq!(
        refused("SELECT o.region FROM analytics.orders o JOIN analytics.customers c"),
        R::UnsupportedConstruct
    );
}

#[test]
fn natural_join_is_refused_by_name() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders NATURAL JOIN analytics.customers"),
        R::NaturalJoinForbidden
    );
}

#[test]
fn lateral_derived_table_is_unsupported() {
    assert_eq!(
        refused("SELECT o.region FROM analytics.orders o, LATERAL (SELECT o.region) x"),
        R::UnsupportedConstruct
    );
}

#[test]
fn recursive_cte_is_refused_by_name() {
    assert_eq!(
        refused("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) SELECT n FROM r"),
        R::RecursiveCteForbidden
    );
}

#[test]
fn cte_with_column_list_is_unsupported() {
    assert_eq!(
        refused("WITH c(x) AS (SELECT region FROM analytics.orders) SELECT x FROM c"),
        R::UnsupportedConstruct
    );
}

#[test]
fn duplicate_cte_name_is_unsupported() {
    assert_eq!(
        refused("WITH c AS (SELECT region FROM analytics.orders), c AS (SELECT segment FROM analytics.customers) SELECT 1 FROM c"),
        R::UnsupportedConstruct
    );
}

#[test]
fn cte_cannot_reference_itself() {
    assert_eq!(
        refused("WITH c AS (SELECT region FROM c) SELECT region FROM c"),
        R::UnauthorizedTable
    );
}

#[test]
fn except_with_by_name_is_unsupported() {
    assert_eq!(
        refused(
            "SELECT region FROM analytics.orders UNION BY NAME SELECT region FROM analytics.orders"
        ),
        R::UnsupportedConstruct
    );
}

#[test]
fn union_column_count_mismatch_is_unsupported() {
    assert_eq!(
        refused("SELECT region, status FROM analytics.orders UNION SELECT segment FROM analytics.customers"),
        R::UnsupportedConstruct
    );
}

#[test]
fn rollup_is_unsupported() {
    assert_eq!(
        refused("SELECT region, COUNT(*) FROM analytics.orders GROUP BY ROLLUP (region)"),
        R::UnsupportedConstruct
    );
}

#[test]
fn grouping_sets_is_unsupported() {
    assert_eq!(
        refused(
            "SELECT region, COUNT(*) FROM analytics.orders GROUP BY GROUPING SETS ((region), ())"
        ),
        R::UnsupportedConstruct
    );
}

#[test]
fn qualify_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders QUALIFY ROW_NUMBER() OVER (ORDER BY created_at) = 1"),
        R::UnsupportedConstruct
    );
}

#[test]
fn named_window_clause_is_unsupported() {
    assert_eq!(
        refused(
            "SELECT ROW_NUMBER() OVER w FROM analytics.orders WINDOW w AS (ORDER BY created_at)"
        ),
        R::UnsupportedConstruct
    );
}

#[test]
fn pivot_is_unsupported() {
    assert_eq!(
        refused("SELECT * FROM analytics.orders PIVOT (SUM(net_amount_cents) FOR status IN ('completed'))"),
        R::UnsupportedConstruct
    );
}

#[test]
fn distinct_on_is_unsupported() {
    assert_eq!(
        refused("SELECT DISTINCT ON (region) region FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn order_by_all_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders ORDER BY ALL"),
        R::UnsupportedConstruct
    );
}

#[test]
fn group_by_all_is_unsupported() {
    assert_eq!(
        refused("SELECT region, COUNT(*) FROM analytics.orders GROUP BY ALL"),
        R::UnsupportedConstruct
    );
}

#[test]
fn is_true_predicate_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders WHERE (status = 'a') IS TRUE"),
        R::UnsupportedConstruct
    );
}

#[test]
fn bitwise_operator_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders WHERE net_amount_cents & 1 = 1"),
        R::UnsupportedConstruct
    );
}

#[test]
fn string_concat_operator_is_unsupported() {
    assert_eq!(
        refused("SELECT region || 'x' FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn double_colon_cast_is_unsupported() {
    assert_eq!(
        refused("SELECT net_amount_cents::VARCHAR FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn try_cast_is_unsupported() {
    assert_eq!(
        refused("SELECT TRY_CAST(region AS INTEGER) FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn bind_placeholder_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders WHERE order_id = $1"),
        R::UnsupportedConstruct
    );
}

#[test]
fn array_literal_is_unsupported() {
    assert_eq!(refused("SELECT [1, 2, 3]"), R::UnsupportedConstruct);
}

#[test]
fn lambda_is_refused_as_disallowed_function() {
    assert_eq!(
        refused("SELECT list_transform([1, 2], x -> x + 1)"),
        R::DisallowedFunction
    );
}

#[test]
fn sql_row_comparison_tuple_still_parses_but_bare_tuple_is_allowed() {
    assert!(run("SELECT (1, 2) = (1, 2)").is_ok());
}

#[test]
fn deny_outer_offset_with_rows_keyword_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders LIMIT 5 OFFSET 2 ROWS"),
        R::UnsupportedConstruct
    );
}

#[test]
fn limit_by_does_not_parse_in_duckdb_dialect() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders LIMIT 1 BY region"),
        R::ParseError
    );
}

#[test]
fn limit_comma_offset_does_not_parse_in_duckdb_dialect() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders LIMIT 2, 5"),
        R::ParseError
    );
}

#[test]
fn window_frame_exclusion_clause_does_not_parse_or_is_refused() {
    let reason = refused("SELECT SUM(net_amount_cents) OVER (ORDER BY created_at ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW) FROM analytics.orders");
    assert!(matches!(reason, R::ParseError | R::UnsupportedConstruct));
}

#[test]
fn table_sample_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders TABLESAMPLE SYSTEM (10)"),
        R::UnsupportedConstruct
    );
}

#[test]
fn unnest_in_from_is_unsupported() {
    assert_eq!(
        refused("SELECT * FROM UNNEST([1, 2]) AS u(x)"),
        R::UnsupportedConstruct
    );
}

// --- string-literal, table-valued, and system catalog sources -------------

#[test]
fn string_literal_table_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM 'file.parquet'"),
        R::UnsupportedConstruct
    );
}

#[test]
fn read_csv_table_function_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM read_csv('/etc/passwd')"),
        R::UnsupportedConstruct
    );
}

#[test]
fn identifier_function_as_table_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM IDENTIFIER('analytics.orders')"),
        R::UnsupportedConstruct
    );
}

#[test]
fn table_function_with_schema_is_unsupported() {
    assert_eq!(
        refused("SELECT * FROM main.read_csv('x')"),
        R::UnsupportedConstruct
    );
}

#[test]
fn information_schema_is_unauthorized() {
    assert_eq!(
        refused("SELECT table_name FROM information_schema.tables"),
        R::UnauthorizedTable
    );
}

#[test]
fn pg_catalog_is_unauthorized() {
    assert_eq!(
        refused("SELECT relname FROM pg_catalog.pg_class"),
        R::UnauthorizedTable
    );
}

#[test]
fn duckdb_catalog_view_is_unauthorized() {
    assert_eq!(refused("SELECT * FROM duckdb_tables"), R::UnauthorizedTable);
}

#[test]
fn unqualified_table_name_is_unauthorized() {
    assert_eq!(refused("SELECT region FROM orders"), R::UnauthorizedTable);
}

#[test]
fn unknown_fully_qualified_table_is_unauthorized() {
    assert_eq!(
        refused("SELECT x FROM analytics.payments"),
        R::UnauthorizedTable
    );
}

#[test]
fn table_in_schema_but_not_in_allowlist_is_unauthorized() {
    assert_eq!(
        refused("SELECT token FROM analytics.secret"),
        R::UnauthorizedTable
    );
}

#[test]
fn three_part_name_not_in_schema_is_unauthorized() {
    assert_eq!(
        refused("SELECT region FROM memory.analytics.orders"),
        R::UnauthorizedTable
    );
}

#[test]
fn string_literal_table_name_with_extension_is_unsupported_not_accepted() {
    assert_ne!(
        refused("SELECT * FROM 'analytics.orders'"),
        R::NonQueryStatement
    );
}

// --- wildcards ---------------------------------------------------------------

#[test]
fn select_star_is_wildcard_forbidden() {
    assert_eq!(
        refused("SELECT * FROM analytics.orders"),
        R::WildcardForbidden
    );
}

#[test]
fn qualified_star_is_wildcard_forbidden() {
    assert_eq!(
        refused("SELECT o.* FROM analytics.orders o"),
        R::WildcardForbidden
    );
}

#[test]
fn count_qualified_star_is_wildcard_forbidden() {
    assert_eq!(
        refused("SELECT COUNT(o.*) FROM analytics.orders o"),
        R::WildcardForbidden
    );
}

#[test]
fn sum_star_is_wildcard_forbidden() {
    assert_eq!(
        refused("SELECT SUM(*) FROM analytics.orders"),
        R::WildcardForbidden
    );
}

#[test]
fn star_inside_subquery_is_wildcard_forbidden() {
    assert_eq!(
        refused("SELECT x.region FROM (SELECT * FROM analytics.orders) x"),
        R::WildcardForbidden
    );
}

#[test]
fn whole_row_alias_is_wildcard_forbidden() {
    assert_eq!(
        refused("SELECT o FROM analytics.orders o"),
        R::WildcardForbidden
    );
}

#[test]
fn whole_row_cte_alias_is_wildcard_forbidden() {
    assert_eq!(
        refused("WITH c AS (SELECT region FROM analytics.orders) SELECT c FROM c"),
        R::WildcardForbidden
    );
}

#[test]
fn count_star_with_extra_argument_is_wildcard_forbidden() {
    assert_eq!(
        refused("SELECT COUNT(*, region) FROM analytics.orders"),
        R::WildcardForbidden
    );
}

#[test]
fn count_distinct_star_is_refused() {
    assert_ne!(
        refused("SELECT COUNT(DISTINCT *) FROM analytics.orders"),
        R::NonQueryStatement
    );
}

// --- column and alias resolution -----------------------------------------

#[test]
fn denied_column_is_unauthorized_when_qualified() {
    assert_eq!(
        refused("SELECT o.customer_email FROM analytics.orders o"),
        R::UnauthorizedColumn
    );
}

#[test]
fn denied_column_is_unresolved_when_bare() {
    assert_eq!(
        refused("SELECT customer_email FROM analytics.orders"),
        R::UnresolvedColumn
    );
}

#[test]
fn unknown_column_is_unresolved() {
    assert_eq!(
        refused("SELECT ghost FROM analytics.orders"),
        R::UnresolvedColumn
    );
}

#[test]
fn select_alias_in_where_is_unresolved() {
    assert_eq!(
        refused("SELECT region AS r FROM analytics.orders WHERE r = 'x'"),
        R::UnresolvedColumn
    );
}

#[test]
fn select_alias_in_group_by_is_unresolved() {
    assert_eq!(
        refused("SELECT region AS r, COUNT(*) FROM analytics.orders GROUP BY r"),
        R::UnresolvedColumn
    );
}

#[test]
fn select_alias_in_order_by_is_unresolved() {
    assert_eq!(
        refused("SELECT region AS r FROM analytics.orders ORDER BY r"),
        R::UnresolvedColumn
    );
}

#[test]
fn order_by_ordinal_out_of_range_is_unresolved() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders ORDER BY 2"),
        R::UnresolvedColumn
    );
}

#[test]
fn group_by_ordinal_zero_is_unresolved() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders GROUP BY 0"),
        R::UnresolvedColumn
    );
}

#[test]
fn group_by_non_integer_ordinal_is_unsupported() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders GROUP BY 1.5"),
        R::UnsupportedConstruct
    );
}

#[test]
fn order_by_expression_on_set_operation_is_unresolved() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders UNION SELECT segment FROM analytics.customers ORDER BY region"),
        R::UnresolvedColumn
    );
}

#[test]
fn implicit_outer_reference_in_subquery_is_unresolved() {
    assert_eq!(
        refused("SELECT o.order_id FROM analytics.orders o WHERE EXISTS (SELECT 1 FROM analytics.customers c WHERE c.segment = status)"),
        R::UnresolvedColumn
    );
}

#[test]
fn implicit_outer_reference_in_select_list_is_unresolved() {
    assert_eq!(
        refused("SELECT (SELECT region) FROM analytics.orders o"),
        R::UnresolvedColumn
    );
}

#[test]
fn outer_alias_reused_in_inner_scope_is_ambiguous() {
    assert_eq!(
        refused("SELECT o.order_id FROM analytics.orders o WHERE EXISTS (SELECT 1 FROM analytics.orders o WHERE o.region = 'x')"),
        R::AmbiguousColumn
    );
}

#[test]
fn bare_name_in_two_tables_is_ambiguous() {
    assert_eq!(
        refused("SELECT customer_id FROM analytics.orders o JOIN analytics.customers c ON o.customer_id = c.customer_id"),
        R::AmbiguousColumn
    );
}

#[test]
fn self_join_without_aliases_is_ambiguous() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders JOIN analytics.orders ON analytics.orders.order_id = analytics.orders.order_id"),
        R::AmbiguousColumn
    );
}

#[test]
fn self_join_with_aliases_on_bare_name_is_ambiguous() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders a JOIN analytics.orders b ON a.order_id = b.order_id"),
        R::AmbiguousColumn
    );
}

#[test]
fn full_table_name_qualifier_is_refused_when_aliased() {
    assert_eq!(
        refused("SELECT analytics.orders.region FROM analytics.orders o"),
        R::UnresolvedColumn
    );
}

#[test]
fn full_table_name_qualifier_works_when_unaliased() {
    accepted_ok("SELECT analytics.orders.region FROM analytics.orders");
}

#[test]
fn single_part_qualifier_for_unaliased_table_is_unresolved() {
    assert_eq!(
        refused("SELECT orders.region FROM analytics.orders"),
        R::UnresolvedColumn
    );
}

#[test]
fn unknown_qualifier_is_unresolved() {
    assert_eq!(
        refused("SELECT z.region FROM analytics.orders o"),
        R::UnresolvedColumn
    );
}

#[test]
fn derived_table_cannot_see_sibling_relation() {
    assert_eq!(
        refused("SELECT o.region FROM analytics.orders o JOIN (SELECT o.segment FROM analytics.customers) x ON TRUE"),
        R::UnresolvedColumn
    );
}

#[test]
fn derived_table_column_not_exposed_is_unresolved() {
    assert_eq!(
        refused("SELECT x.status FROM (SELECT region FROM analytics.orders) x"),
        R::UnresolvedColumn
    );
}

#[test]
fn using_on_column_missing_on_right_is_unresolved() {
    assert_eq!(
        refused("SELECT region FROM analytics.orders JOIN analytics.customers USING (region)"),
        R::UnresolvedColumn
    );
}

#[test]
fn using_on_denied_column_is_unresolved() {
    assert_eq!(
        refused(
            "SELECT region FROM analytics.orders JOIN analytics.customers USING (customer_email)"
        ),
        R::UnresolvedColumn
    );
}

#[test]
fn using_chain_with_unmerged_left_source_is_ambiguous() {
    assert_eq!(
        refused("SELECT 1 FROM analytics.orders a JOIN analytics.customers c ON TRUE JOIN analytics.orders b USING (customer_id)"),
        R::AmbiguousColumn
    );
}

#[test]
fn using_with_alias_form_is_unsupported() {
    assert_eq!(
        refused(
            "SELECT region FROM analytics.orders JOIN analytics.customers USING (customer_id) AS j"
        ),
        R::UnsupportedConstruct
    );
}

#[test]
fn unicode_identifier_is_refused() {
    assert_eq!(
        refused("SELECT \"régión\" FROM analytics.orders"),
        R::UnresolvedColumn
    );
}

// --- functions ----------------------------------------------------------------

#[test]
fn schema_qualified_function_is_disallowed() {
    assert_eq!(
        refused("SELECT pg_catalog.pg_read_file('/etc/passwd')"),
        R::DisallowedFunction
    );
}

#[test]
fn main_read_csv_call_is_disallowed() {
    assert_eq!(refused("SELECT main.read_csv('x')"), R::DisallowedFunction);
}

#[test]
fn unlisted_function_is_disallowed() {
    assert_eq!(
        refused("SELECT random() FROM analytics.orders"),
        R::DisallowedFunction
    );
}

#[test]
fn read_csv_scalar_call_is_disallowed() {
    assert_eq!(refused("SELECT read_csv('x')"), R::DisallowedFunction);
}

#[test]
fn quoted_schema_qualified_function_is_disallowed() {
    assert_eq!(
        refused("SELECT \"main\".\"lower\"(region) FROM analytics.orders"),
        R::DisallowedFunction
    );
}

#[test]
fn position_function_is_disallowed_or_unsupported() {
    let reason = refused("SELECT POSITION('a' IN region) FROM analytics.orders");
    assert_eq!(reason, R::UnsupportedConstruct);
}

#[test]
fn named_function_argument_is_unsupported() {
    assert_eq!(
        refused("SELECT round(net_amount_cents, scale => 2) FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn filter_clause_is_unsupported() {
    assert_eq!(
        refused("SELECT COUNT(*) FILTER (WHERE status = 'x') FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn within_group_is_unsupported() {
    assert_eq!(
        refused("SELECT MAX(region) WITHIN GROUP (ORDER BY region) FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn ignore_nulls_is_unsupported() {
    assert_eq!(
        refused("SELECT LAG(region) IGNORE NULLS OVER (ORDER BY created_at) FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn function_with_order_by_clause_is_unsupported() {
    assert_eq!(
        refused("SELECT ARRAY_AGG(region ORDER BY region) FROM analytics.orders"),
        R::DisallowedFunction
    );
}

#[test]
fn scalar_subquery_inside_aggregate_is_accepted() {
    accepted_ok("SELECT COUNT((SELECT 1)) FROM analytics.orders");
}

#[test]
fn named_window_reference_is_unsupported() {
    assert_eq!(
        refused("SELECT SUM(net_amount_cents) OVER w FROM analytics.orders"),
        R::UnsupportedConstruct
    );
}

#[test]
fn unaggregated_column_with_aggregate_and_no_group_by_is_unsupported() {
    assert_eq!(
        refused("SELECT region, MAX(created_at) FROM analytics.orders ORDER BY 2 DESC LIMIT 4"),
        R::UnsupportedConstruct
    );
}

#[test]
fn ungrouped_column_with_partial_group_by_is_unsupported() {
    assert_eq!(
        refused("SELECT region, status, COUNT(*) FROM analytics.orders GROUP BY region"),
        R::UnsupportedConstruct
    );
}

#[test]
fn ungrouped_column_in_having_is_unsupported() {
    assert_eq!(
        refused("SELECT COUNT(*) FROM analytics.orders HAVING region = 'west'"),
        R::UnsupportedConstruct
    );
}

#[test]
fn ungrouped_column_in_order_by_is_unsupported() {
    assert_eq!(
        refused("SELECT region, COUNT(*) FROM analytics.orders GROUP BY region ORDER BY status"),
        R::UnsupportedConstruct
    );
}

#[test]
fn group_by_ordinal_referencing_aggregate_is_unsupported() {
    assert_eq!(
        refused("SELECT COUNT(*) FROM analytics.orders GROUP BY 1"),
        R::UnsupportedConstruct
    );
}

#[test]
fn group_by_ordinal_covers_repeated_projection_column() {
    accepted_ok("SELECT region, region, COUNT(*) FROM analytics.orders GROUP BY 1");
}

#[test]
fn grouped_column_with_aggregate_and_window_is_accepted() {
    accepted_ok(
        "SELECT region, COUNT(*), SUM(COUNT(*)) OVER () FROM analytics.orders GROUP BY region",
    );
}

#[test]
fn window_function_without_aggregate_needs_no_group_by() {
    accepted_ok(
        "SELECT DISTINCT customer_id, FIRST_VALUE(region) OVER (PARTITION BY customer_id ORDER BY created_at) FROM analytics.orders",
    );
}

fn accepted_ok(sql: &str) {
    assert!(run(sql).is_ok(), "expected accept for {sql}");
}
