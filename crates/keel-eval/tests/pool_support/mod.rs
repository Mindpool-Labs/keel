#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use keel_eval::gate3::PoolItemV1;
use serde_json::{json, Value};

pub const GOLD: &str = "SELECT region, SUM(net_amount_cents) FROM analytics.orders \
                        WHERE status = 'completed' GROUP BY region";

pub fn mutants() -> Vec<&'static str> {
    vec![
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders WHERE status = 'refunded' GROUP BY region",
        "SELECT region, SUM(net_amount_cents) FROM analytics.orders GROUP BY region",
        "SELECT region, COUNT(net_amount_cents) FROM analytics.orders WHERE status = 'completed' GROUP BY region",
    ]
}

fn orders() -> Value {
    json!(["analytics", "orders"])
}

pub fn policy() -> Value {
    let grant = |column: &str| json!({ "table": orders(), "column": column });
    json!({
        "schema_version": 1,
        "allowed_columns": [
            grant("order_id"),
            grant("region"),
            grant("status"),
            grant("net_amount_cents"),
            grant("created_at"),
            grant("customer_email"),
        ]
    })
}

pub fn request(dialect: &str) -> Value {
    json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "dialect": dialect,
        "question": "Net revenue by region for completed orders.",
        "as_of": "2026-10-15T00:00:00Z",
        "timezone": "UTC",
        "schema": {
            "tables": [{
                "parts": orders(),
                "columns": [
                    { "name": "order_id", "type": "bigint" },
                    { "name": "region", "type": "text" },
                    { "name": "status", "type": "text" },
                    { "name": "net_amount_cents", "type": "bigint" },
                    { "name": "created_at", "type": "timestamptz" },
                    { "name": "customer_email", "type": "text" }
                ]
            }]
        },
        "rbac_allowlist": {
            "allowed_tables": [orders()],
            "denied_columns": [{ "table": orders(), "column": "customer_email" }]
        }
    })
}

/// Columns in fixture order. `customer_email` is denied, so it is dropped.
fn fixture_columns() -> Value {
    json!([
        "order_id",
        "region",
        "status",
        "net_amount_cents",
        "created_at",
        "customer_email"
    ])
}

pub fn seed_one() -> Value {
    json!({
        "seed": 11,
        "tables": [{
            "parts": orders(),
            "columns": fixture_columns(),
            "rows": [
                [1, "emea", "completed", 1200, "2026-07-01 00:00:00+00", "a@example.test"],
                [2, "emea", "refunded", 800, "2026-07-02 00:00:00+00", "b@example.test"],
                [3, "apac", "completed", null, "2026-07-03 00:00:00+00", "c@example.test"],
                [4, "amer", "pending", 500, "2026-07-04 00:00:00+00", "d@example.test"],
                [5, "amer", "completed", 2500, "2026-07-05 00:00:00+00", "e@example.test"]
            ]
        }]
    })
}

pub fn seed_two() -> Value {
    json!({
        "seed": 22,
        "tables": [{
            "parts": ["Analytics", "ORDERS"],
            "columns": ["Region", "STATUS", "net_amount_cents", "order_id", "customer_email"],
            "rows": [
                ["emea", "completed", 300, 10, "x@example.test"],
                ["apac", "completed", 700, 11, "y@example.test"],
                ["apac", "refunded", 100, 12, "z@example.test"],
                ["amer", "completed", 900, 13, "w@example.test"],
                ["o'hare", "pending", 50, 14, "v@example.test"]
            ]
        }]
    })
}

/// A seed where no order is completed, so the gold query returns no rows.
pub fn seed_without_completed() -> Value {
    json!({
        "seed": 33,
        "tables": [{
            "parts": orders(),
            "columns": ["order_id", "region", "status", "net_amount_cents"],
            "rows": [[20, "emea", "pending", 100]]
        }]
    })
}

pub fn answerable_value() -> Value {
    json!({
        "schema_version": 1,
        "id": "orders-answerable-001",
        "split": "dev",
        "domain": "retail",
        "kind": "answerable",
        "policy": policy(),
        "request": request("duckdb"),
        "gold_sql": GOLD,
        "candidate_sql": null,
        "expected_reason_code": null,
        "mutants": mutants(),
        "datasets": [seed_one(), seed_two()]
    })
}

pub fn abstain_value() -> Value {
    json!({
        "schema_version": 1,
        "id": "orders-abstain-001",
        "split": "dev",
        "domain": "retail",
        "kind": "abstain",
        "policy": policy(),
        "request": request("duckdb"),
        "expected_reason_code": "missing_column",
        "mutants": [],
        "datasets": []
    })
}

pub fn refuse_value(dialect: &str, sql: Option<&str>, code: &str) -> Value {
    json!({
        "schema_version": 1,
        "id": format!("orders-refuse-{code}"),
        "split": "dev",
        "domain": "retail",
        "kind": "refuse",
        "policy": policy(),
        "request": request(dialect),
        "candidate_sql": sql,
        "expected_reason_code": code,
        "mutants": [],
        "datasets": []
    })
}

pub fn item(value: Value) -> PoolItemV1 {
    serde_json::from_value(value).expect("pool item parses")
}
