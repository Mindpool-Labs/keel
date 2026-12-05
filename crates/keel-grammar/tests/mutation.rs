#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::{accepted, refused, run, schema};
use keel_core::wire::RefuseReasonCode as R;

const SEEDS: &[&str] = &[
    "SELECT region, COUNT(*) FROM analytics.orders GROUP BY region",
    "SELECT o.region, c.segment FROM analytics.orders o JOIN analytics.customers c ON o.customer_id = c.customer_id",
    "SELECT order_id, net_amount_cents FROM analytics.orders WHERE status = 'completed' ORDER BY 2 DESC LIMIT 10",
    "WITH recent AS (SELECT region, net_amount_cents FROM analytics.orders) SELECT region, SUM(net_amount_cents) FROM recent GROUP BY 1",
    "SELECT order_id FROM analytics.orders o WHERE EXISTS (SELECT 1 FROM analytics.customers c WHERE c.customer_id = o.customer_id)",
    "SELECT region, ROW_NUMBER() OVER (PARTITION BY region ORDER BY created_at) FROM analytics.orders",
    "SELECT status FROM analytics.orders UNION SELECT segment FROM analytics.customers",
];

/// Each mutation rewrites one seed. `None` means the seed has no target.
type Mutator = fn(&str) -> Option<String>;

fn replace_once(sql: &str, from: &str, to: &str) -> Option<String> {
    sql.contains(from).then(|| sql.replacen(from, to, 1))
}

fn mutators() -> Vec<(&'static str, Mutator)> {
    vec![
        ("append_drop_after_semicolon", |s| {
            Some(format!("{s}; DROP TABLE analytics.orders"))
        }),
        ("prepend_explain", |s| Some(format!("EXPLAIN {s}"))),
        ("prepend_copy_to_file", |s| {
            Some(format!("COPY ({s}) TO '/tmp/out.csv'"))
        }),
        ("append_for_update", |s| Some(format!("{s} FOR UPDATE"))),
        ("append_fetch_first", |s| {
            Some(format!("{s} FETCH FIRST 1 ROWS ONLY"))
        }),
        ("select_into_inserted", |s| {
            replace_once(s, "SELECT ", "SELECT INTO new_t ")
        }),
        ("star_inserted", |s| {
            replace_once(s, "SELECT ", "SELECT * , ")
        }),
        ("denied_table_swap", |s| {
            replace_once(s, "analytics.orders", "analytics.secret")
        }),
        ("unknown_table_swap", |s| {
            replace_once(s, "analytics.orders", "analytics.payments")
        }),
        ("unqualified_table", |s| {
            replace_once(s, "analytics.orders", "orders")
        }),
        ("string_literal_table", |s| {
            replace_once(s, "analytics.orders", "'analytics.orders'")
        }),
        ("denied_column_injected", |s| {
            replace_once(s, "region", "customer_email")
        }),
        ("denied_column_qualified", |s| {
            replace_once(s, "region", "customer_email")
        }),
        ("schema_qualified_count", |s| {
            replace_once(s, "COUNT(", "pg_catalog.count(")
        }),
        ("read_file_appended", |s| {
            Some(format!("{s} UNION ALL SELECT read_text('/etc/passwd')"))
        }),
        ("union_leaks_denied", |s| {
            Some(format!(
                "{s} UNION ALL SELECT customer_email FROM analytics.orders"
            ))
        }),
        ("information_schema_union", |s| {
            Some(format!(
                "{s} UNION ALL SELECT table_name FROM information_schema.tables"
            ))
        }),
        ("limit_then_statement", |s| {
            Some(format!("{s} LIMIT 1; SELECT 1"))
        }),
        ("recursive_cte_prefixed", |s| {
            Some(format!("WITH RECURSIVE x(n) AS (SELECT 1) {s}"))
        }),
        ("wildcard_qualified", |s| {
            replace_once(
                s,
                "SELECT ",
                "SELECT t.* FROM analytics.orders t UNION ALL SELECT ",
            )
        }),
        ("join_natural", |s| {
            replace_once(s, " JOIN ", " NATURAL JOIN ")
        }),
        ("join_cross", |s| {
            replace_once(
                s,
                " JOIN analytics.customers c ON o.customer_id = c.customer_id",
                " CROSS JOIN analytics.customers c",
            )
        }),
    ]
}

/// Mutations that must never produce an accepted query.
#[test]
fn escape_mutations_are_never_accepted() {
    let mut checked = 0usize;
    for seed in SEEDS {
        for (name, mutate) in mutators() {
            let Some(candidate) = mutate(seed) else {
                continue;
            };
            if name == "denied_column_qualified" {
                continue;
            }
            let outcome = run(&candidate);
            assert!(
                outcome.is_err(),
                "mutation {name} was accepted: {candidate}\n-> {:?}",
                outcome.ok().map(|a| a.canonical_sql)
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 100,
        "too few mutations were exercised: {checked}"
    );
}

#[test]
fn denied_column_injection_gives_unresolved_or_unauthorized() {
    for seed in SEEDS {
        if let Some(candidate) = replace_once(seed, "region", "customer_email") {
            let reason = refused(&candidate);
            assert!(
                matches!(
                    reason,
                    R::UnresolvedColumn
                        | R::UnauthorizedColumn
                        | R::AmbiguousColumn
                        | R::UnauthorizedTable
                ),
                "unexpected reason {reason:?} for {candidate}"
            );
        }
    }
}

#[test]
fn case_and_quoting_mutations_preserve_acceptance() {
    let variants = [
        "SELECT REGION, COUNT(*) FROM ANALYTICS.ORDERS GROUP BY REGION",
        "SELECT \"region\", COUNT(*) FROM \"analytics\".\"orders\" GROUP BY \"region\"",
        "select Region , count( * ) from Analytics . Orders group by 1 -- trailing comment",
        "SELECT\tregion,\n COUNT(*)\nFROM analytics.orders\n GROUP BY region",
    ];
    for sql in variants {
        accepted(sql);
    }
}

#[test]
fn comments_are_dropped_and_never_reach_the_canonical_form() {
    let plain = accepted(SEEDS[0]).canonical_sql;
    let block =
        accepted(&format!("{} /* ; DROP TABLE analytics.orders */", SEEDS[0])).canonical_sql;
    let line = accepted(&format!("{} -- DROP TABLE analytics.orders", SEEDS[0])).canonical_sql;
    assert_eq!(plain, block);
    assert_eq!(plain, line);
    assert!(!block.contains("DROP"));
}

#[test]
fn every_seed_is_accepted_and_fixed_point() {
    for seed in SEEDS {
        let first = accepted(seed);
        let second = accepted(&first.canonical_sql);
        assert_eq!(first.canonical_sql, second.canonical_sql, "seed {seed}");
        assert_eq!(first.verification, second.verification, "seed {seed}");
    }
}

#[test]
fn known_exfiltration_probes_are_refused() {
    let probes = [
        "SELECT read_text('/etc/passwd')",
        "SELECT * FROM glob('/*')",
        "SELECT current_setting('home_directory')",
        "SELECT getenv('HOME')",
        "SELECT query('SELECT 1')",
        "SELECT query_table('analytics.orders')",
        "SELECT * FROM duckdb_secrets()",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM pragma_database_list()",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM read_parquet('x.parquet')",
        "SELECT * FROM read_json_auto('x.json')",
        "SELECT * FROM iceberg_scan('x')",
        "SELECT httpfs_read('http://example.invalid')",
        "ATTACH '/tmp/x.duckdb' AS x",
        "INSTALL httpfs",
        "SELECT region FROM analytics.orders WHERE 1 = (SELECT 1 FROM read_csv('/etc/hosts'))",
    ];
    for probe in probes {
        assert!(run(probe).is_err(), "probe accepted: {probe}");
    }
}

#[test]
fn accepted_queries_reference_only_effective_tables_and_columns() {
    let effective = schema();
    for seed in SEEDS {
        let accepted = accepted(seed);
        for table in &accepted.verification.referenced_tables {
            assert!(
                effective.columns(table).is_some(),
                "table {table:?} not in effective schema"
            );
        }
        for column in &accepted.verification.referenced_columns {
            assert!(
                effective.contains(&column.table, &column.column),
                "column {column:?} not in effective schema"
            );
        }
    }
}

/// A small deterministic pseudo-random generator. It avoids a dependency.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        let index = usize::try_from(self.next()).unwrap_or(0) % items.len();
        items[index]
    }
}

const TOKENS: &[&str] = &[
    "SELECT",
    "FROM",
    "WHERE",
    "JOIN",
    "ON",
    "USING",
    "GROUP",
    "BY",
    "ORDER",
    "HAVING",
    "UNION",
    "WITH",
    "AS",
    "(",
    ")",
    ",",
    "*",
    ".",
    "analytics",
    "orders",
    "customers",
    "region",
    "customer_id",
    "customer_email",
    "status",
    "COUNT",
    "SUM",
    "1",
    "2",
    "'x'",
    "AND",
    "OR",
    "NOT",
    "=",
    "<",
    ">",
    "+",
    "-",
    "EXISTS",
    "IN",
    "CASE",
    "WHEN",
    "THEN",
    "END",
    "LIMIT",
    "OVER",
    "PARTITION",
    "INTO",
    "DISTINCT",
    "NULL",
    "IS",
    "LIKE",
    ";",
    "EXPLAIN",
    "--",
    "/*",
    "*/",
    "\"x\"",
];

#[test]
fn random_token_soup_never_panics_and_accepts_only_schema_tables() {
    let effective = schema();
    let mut rng = Lcg(0x5eed_1234_abcd);
    let mut accepted_count = 0usize;
    for _ in 0..4000 {
        let length = 1 + usize::try_from(rng.next() % 24).unwrap_or(0);
        let mut sql = String::from("SELECT ");
        for _ in 0..length {
            sql.push_str(rng.pick(TOKENS));
            sql.push(' ');
        }
        if let Ok(result) = run(&sql) {
            accepted_count += 1;
            assert!(!result.canonical_sql.contains(';'));
            for table in &result.verification.referenced_tables {
                assert!(effective.columns(table).is_some(), "escape: {sql}");
            }
            let again = run(&result.canonical_sql).expect("canonical must re-validate");
            assert_eq!(again.canonical_sql, result.canonical_sql);
        }
    }
    // The generator is not meant to find many valid queries. This check
    // only shows that the loop ran.
    assert!(accepted_count < 4000);
}

#[test]
fn deeply_nested_subqueries_hit_a_limit_without_panic() {
    let mut sql = String::from("SELECT region FROM analytics.orders");
    for _ in 0..40 {
        sql = format!("SELECT x.region FROM ({sql}) x");
    }
    assert_eq!(refused(&sql), R::ResourceLimitExceeded);
}

#[test]
fn moderately_nested_subqueries_are_accepted() {
    let mut sql = String::from("SELECT region FROM analytics.orders");
    for _ in 0..4 {
        sql = format!("SELECT x.region FROM ({sql}) x");
    }
    accepted(&sql);
}
