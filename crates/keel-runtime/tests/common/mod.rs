#![allow(dead_code)]

use std::path::PathBuf;

use keel_core::wire::{
    ColumnRef, ColumnSpec, Dialect, KeelPolicyV1, KeelSqlRequestV1, Provenance, RbacAllowlist,
    SchemaSpec, TableSpec,
};
use keel_runtime::{
    GenerateConfig, GenerationBounds, GeneratorBackend, ModelRawOutput, RenderedPrompt,
    RuntimeError,
};

pub const WEIGHTS: &str = "9f2c4e1a7b3d5f60818293a4b5c6d7e8f9011223344556677889aabbccddeeff";

/// The canonical pack directory. The loader rejects `..`, so the path resolves first.
pub fn pack_dir() -> PathBuf {
    let joined = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../packs/sql-warehouse-v1");
    joined.canonicalize().unwrap_or(joined)
}

pub fn pack_path() -> PathBuf {
    pack_dir().join("pack.json")
}

fn column(name: &str, column_type: &str) -> ColumnSpec {
    ColumnSpec {
        name: name.to_owned(),
        column_type: column_type.to_owned(),
        enum_values: None,
    }
}

pub fn policy() -> KeelPolicyV1 {
    let grant = |column: &str| ColumnRef {
        table: vec!["analytics".into(), "orders".into()],
        column: column.to_owned(),
    };
    KeelPolicyV1 {
        schema_version: 1,
        allowed_columns: [
            "order_id",
            "region",
            "status",
            "net_amount_cents",
            "created_at",
        ]
        .iter()
        .map(|name| grant(name))
        .collect(),
    }
}

pub fn request() -> KeelSqlRequestV1 {
    let mut status = column("status", "text");
    status.enum_values = Some(vec![
        "completed".into(),
        "pending".into(),
        "refunded".into(),
    ]);
    KeelSqlRequestV1 {
        schema_version: 1,
        pack_id: "sql-warehouse-v1".into(),
        dialect: Dialect::DuckDb,
        question: "Show monthly net revenue by region for Q3 2026 excluding refunded orders."
            .into(),
        as_of: "2026-10-15T00:00:00Z".into(),
        timezone: "UTC".into(),
        schema: SchemaSpec {
            tables: vec![TableSpec {
                parts: vec!["analytics".into(), "orders".into()],
                columns: vec![
                    column("order_id", "bigint"),
                    column("region", "text"),
                    status,
                    column("net_amount_cents", "bigint"),
                    column("created_at", "timestamptz"),
                    column("customer_email", "text"),
                ],
            }],
        },
        rbac_allowlist: RbacAllowlist {
            allowed_tables: vec![vec!["analytics".into(), "orders".into()]],
            denied_columns: vec![ColumnRef {
                table: vec!["analytics".into(), "orders".into()],
                column: "customer_email".into(),
            }],
        },
    }
}

pub fn provenance() -> Provenance {
    Provenance {
        pack_id: "sql-warehouse-v1".into(),
        weights_sha256: Some(WEIGHTS.into()),
        acceptance_sha256: None,
    }
}

pub fn config(min_score_bp: u16) -> GenerateConfig {
    GenerateConfig {
        min_score_bp,
        provenance: provenance(),
    }
}

/// Returns one fixed model output and records every call.
#[derive(Debug)]
pub struct FixedBackend {
    pub output: ModelRawOutput,
    pub calls: usize,
    pub last_bounds: Option<GenerationBounds>,
}

impl FixedBackend {
    pub fn new(output: ModelRawOutput) -> Self {
        Self {
            output,
            calls: 0,
            last_bounds: None,
        }
    }
}

impl GeneratorBackend for FixedBackend {
    fn generate_raw(
        &mut self,
        _rendered: &RenderedPrompt,
        bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.calls += 1;
        self.last_bounds = Some(bounds);
        Ok(self.output.clone())
    }
}

/// Fails every call. Proves that the pipeline propagates backend errors.
#[derive(Debug, Default)]
pub struct FailingBackend;

impl GeneratorBackend for FailingBackend {
    fn generate_raw(
        &mut self,
        _rendered: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        Err(RuntimeError::Backend("fixture_failure".into()))
    }
}

pub fn sql_output(sql: &str, token_logprobs: Vec<f64>) -> ModelRawOutput {
    ModelRawOutput {
        text: serde_json::json!({ "status": "sql", "sql": sql }).to_string(),
        token_ids: Vec::new(),
        token_logprobs,
        truncated: false,
    }
}
