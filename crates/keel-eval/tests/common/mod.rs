#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use keel_core::reduce::{normalize_policy, reduce_schema, EffectiveSchema, Reduction};
use keel_core::wire::{
    ColumnRef, ColumnSpec, Dialect, KeelPolicyV1, RbacAllowlist, SchemaSpec, TableSpec,
};
use keel_eval::Validated;

fn orders_parts() -> Vec<String> {
    vec!["analytics".to_owned(), "orders".to_owned()]
}

fn col(name: &str, column_type: &str) -> ColumnSpec {
    ColumnSpec {
        name: name.to_owned(),
        column_type: column_type.to_owned(),
        enum_values: None,
    }
}

/// `analytics.orders` with five granted columns.
pub fn schema() -> EffectiveSchema {
    schema_with_type("bigint")
}

/// Like [`schema`], but the `net_amount_cents` type is caller-chosen.
pub fn schema_with_type(amount_type: &str) -> EffectiveSchema {
    let grant = |column: &str| ColumnRef {
        table: orders_parts(),
        column: column.to_owned(),
    };
    let policy = KeelPolicyV1 {
        schema_version: 1,
        allowed_columns: [
            "order_id",
            "region",
            "status",
            "net_amount_cents",
            "created_at",
        ]
        .iter()
        .map(|c| grant(c))
        .collect(),
    };
    let request = SchemaSpec {
        tables: vec![TableSpec {
            parts: orders_parts(),
            columns: vec![
                col("order_id", "bigint"),
                col("region", "text"),
                col("status", "text"),
                col("net_amount_cents", amount_type),
                col("created_at", "timestamptz"),
            ],
        }],
    };
    let rbac = RbacAllowlist {
        allowed_tables: vec![orders_parts()],
        denied_columns: vec![],
    };
    match reduce_schema(
        &normalize_policy(&policy).expect("policy folds"),
        Dialect::DuckDb,
        &request,
        &rbac,
    )
    .expect("schema reduces")
    {
        Reduction::Accepted(effective) => effective,
        Reduction::Refused(reason) => panic!("reduction refused: {reason:?}"),
    }
}

/// Five seeded rows. Row 3 has a NULL amount. Two rows share `emea`.
pub const DATASET: &str = "
    INSERT INTO analytics.orders (order_id, region, status, net_amount_cents, created_at) VALUES
        (1, 'emea', 'completed', 1200, TIMESTAMPTZ '2026-07-01 00:00:00+00'),
        (2, 'emea', 'refunded',   800, TIMESTAMPTZ '2026-07-02 00:00:00+00'),
        (3, 'apac', 'completed',  NULL, TIMESTAMPTZ '2026-07-03 00:00:00+00'),
        (4, 'amer', 'pending',    500, TIMESTAMPTZ '2026-07-04 00:00:00+00'),
        (5, 'amer', 'completed', 2500, TIMESTAMPTZ '2026-07-05 00:00:00+00');
";

pub fn validated(sql: &str) -> Validated {
    match Validated::new(sql, &schema()) {
        Ok(query) => query,
        Err(error) => panic!("grammar refused {sql}: {error}"),
    }
}
