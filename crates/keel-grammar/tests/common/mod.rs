#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use keel_core::reduce::{normalize_policy, reduce_schema, EffectiveSchema, Reduction};
use keel_core::wire::{
    ColumnRef, ColumnSpec, Dialect, KeelPolicyV1, RbacAllowlist, RefuseReasonCode, SchemaSpec,
    TableSpec,
};
use keel_grammar::{validate_sql, Accepted};

fn parts(schema: &str, name: &str) -> Vec<String> {
    vec![schema.to_owned(), name.to_owned()]
}

fn grant(table: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: parts("analytics", table),
        column: column.to_owned(),
    }
}

fn col(name: &str, column_type: &str) -> ColumnSpec {
    ColumnSpec {
        name: name.to_owned(),
        column_type: column_type.to_owned(),
        enum_values: None,
    }
}

fn table(name: &str, columns: Vec<ColumnSpec>) -> TableSpec {
    TableSpec {
        parts: parts("analytics", name),
        columns,
    }
}

/// The reduced schema used by most tests.
///
/// `orders.customer_email` is granted by policy and present in the request,
/// but the request allowlist denies it. `secret` is in the request and the
/// policy but not in the table allowlist. `customers` has no `email` grant.
pub fn schema() -> EffectiveSchema {
    let policy = KeelPolicyV1 {
        schema_version: 1,
        allowed_columns: vec![
            grant("orders", "order_id"),
            grant("orders", "customer_id"),
            grant("orders", "region"),
            grant("orders", "status"),
            grant("orders", "net_amount_cents"),
            grant("orders", "created_at"),
            grant("orders", "customer_email"),
            grant("customers", "customer_id"),
            grant("customers", "segment"),
            grant("secret", "token"),
        ],
    };
    let request = SchemaSpec {
        tables: vec![
            table(
                "orders",
                vec![
                    col("order_id", "bigint"),
                    col("customer_id", "bigint"),
                    col("region", "text"),
                    col("status", "text"),
                    col("net_amount_cents", "bigint"),
                    col("created_at", "timestamptz"),
                    col("customer_email", "text"),
                ],
            ),
            table(
                "customers",
                vec![
                    col("customer_id", "bigint"),
                    col("segment", "text"),
                    col("email", "text"),
                ],
            ),
            table("secret", vec![col("token", "text")]),
        ],
    };
    let rbac = RbacAllowlist {
        allowed_tables: vec![
            parts("analytics", "orders"),
            parts("analytics", "customers"),
        ],
        denied_columns: vec![grant("orders", "customer_email")],
    };
    let normalized = normalize_policy(&policy).expect("policy folds");
    match reduce_schema(&normalized, Dialect::DuckDb, &request, &rbac).expect("schema reduces") {
        Reduction::Accepted(effective) => effective,
        Reduction::Refused(reason) => panic!("reduction refused: {reason:?}"),
    }
}

pub fn run(sql: &str) -> Result<Accepted, RefuseReasonCode> {
    validate_sql(Dialect::DuckDb, sql, &schema())
}

pub fn accepted(sql: &str) -> Accepted {
    match run(sql) {
        Ok(accepted) => accepted,
        Err(reason) => panic!("expected accept, got {reason:?} for: {sql}"),
    }
}

pub fn refused(sql: &str) -> RefuseReasonCode {
    match run(sql) {
        Ok(accepted) => panic!(
            "expected refusal, got accept {} for: {sql}",
            accepted.canonical_sql
        ),
        Err(reason) => reason,
    }
}
