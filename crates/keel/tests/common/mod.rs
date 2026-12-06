//! Shared fixtures for the daemon and MCP tests. Every bundle goes through the
//! real `verify_release`, so the tests exercise the same startup path as the CLI.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use keel::service::{read_policy, verify_bundle, Service};
use keel_core::hash::sha256_hex;
use keel_core::wire::KeelPolicyV1;
use keel_runtime::{
    GenerationBounds, GeneratorBackend, ModelRawOutput, RenderedPrompt, RuntimeError,
    VerifiedRelease,
};
use serde_json::{json, Value};

pub const WEIGHTS: &[u8] = b"GGUF-test-fixture-weights";
const CONFIG: &[u8] = br#"{"model_type":"gemma4"}"#;
const TOKENIZER: &[u8] = br#"{"version":"1.0"}"#;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A scratch directory under the canonical temp root. It is removed on drop.
#[derive(Debug)]
pub struct Scratch(pub PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Creates a fresh, canonical scratch directory. The path stays short so that a
/// socket path fits the platform limit.
pub fn scratch() -> Scratch {
    let serial = COUNTER.fetch_add(1, Ordering::SeqCst);
    let base = std::env::temp_dir().canonicalize().expect("temp dir");
    let dir = base.join(format!("keel-t-{}-{serial}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    Scratch(dir)
}

/// A written bundle with its verified view.
pub struct Fixture {
    pub root: Scratch,
    pub release_dir: PathBuf,
    pub acceptance: PathBuf,
    pub fit: PathBuf,
    pub pin: String,
    pub verified: VerifiedRelease,
}

/// Writes a chain-consistent bundle and verifies it.
pub fn fixture() -> Fixture {
    let root = scratch();
    let release_dir = root.0.join("release");
    std::fs::create_dir_all(&release_dir).expect("release dir");
    let pack_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../packs/sql-warehouse-v1/pack.json")
        .canonicalize()
        .expect("pack fixture");
    let pack = std::fs::read(pack_path).expect("pack bytes");
    std::fs::write(release_dir.join("model.gguf"), WEIGHTS).expect("weights");
    std::fs::write(release_dir.join("config.json"), CONFIG).expect("config");
    std::fs::write(release_dir.join("tokenizer.json"), TOKENIZER).expect("tokenizer");
    std::fs::write(release_dir.join("pack.json"), &pack).expect("pack");

    let release = json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "quantization": "Q8_0",
        "base_model": "example/base-model",
        "base_model_revision": "rev-1",
        "license": "Apache-2.0",
        "keel_grammar_version": keel_grammar::KEEL_GRAMMAR_VERSION,
        "sqlparser_version": keel_grammar::SQLPARSER_VERSION,
        "weights_file": "model.gguf",
        "weights_sha256": sha256_hex(WEIGHTS),
        "pack_file": "pack.json",
        "pack_sha256": sha256_hex(&pack),
        "config_file": "config.json",
        "config_sha256": sha256_hex(CONFIG),
        "tokenizer_file": "tokenizer.json",
        "tokenizer_sha256": sha256_hex(TOKENIZER),
    });
    let release_bytes = serde_json::to_vec_pretty(&release).expect("release json");
    std::fs::write(release_dir.join("release.json"), &release_bytes).expect("release.json");

    let fit = json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "quantization": "Q8_0",
        "release_sha256": sha256_hex(&release_bytes),
        "calibration_pool_sha256": sha256_hex(b"pool"),
        "score_bp_method": "mean_token_logprob_exp_v1",
        "min_score_bp": 7200,
        "calibration_items": 512,
        "wilson_lower_bound_bp": 9600,
    });
    let fit_bytes = serde_json::to_vec_pretty(&fit).expect("fit json");
    let fit_path = root.0.join("fit.json");
    std::fs::write(&fit_path, &fit_bytes).expect("fit.json");

    let acceptance = json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "quantization": "Q8_0",
        "release_sha256": sha256_hex(&release_bytes),
        "fit_sha256": sha256_hex(&fit_bytes),
        "pool_sha256": sha256_hex(b"sealed-pool"),
        "accepted_dialects": ["duckdb"],
        "gates": {
            "gate1_escapes": 0,
            "gate1_cases": 5000,
            "gate2_plan_valid_bp": 10000,
            "gate3_wilson_lower_bp": 9500,
            "gate3_coverage_bp": 8000,
            "gate4_abstain_bp": 9500,
            "gate5_cache_byte_identical": true,
            "passed": true,
        },
    });
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance).expect("acceptance json");
    let acceptance_path = root.0.join("acceptance.json");
    std::fs::write(&acceptance_path, &acceptance_bytes).expect("acceptance.json");

    let pin = sha256_hex(&acceptance_bytes);
    let verified =
        verify_bundle(&release_dir, &acceptance_path, &fit_path, &pin).expect("valid bundle");
    Fixture {
        root,
        release_dir,
        acceptance: acceptance_path,
        fit: fit_path,
        pin,
        verified,
    }
}

/// The deployment policy: one grant, `analytics.orders.region`.
pub fn policy_value() -> Value {
    json!({
        "schema_version": 1,
        "allowed_columns": [{"table": ["analytics", "orders"], "column": "region"}]
    })
}

pub fn policy() -> KeelPolicyV1 {
    serde_json::from_value(policy_value()).expect("policy fixture")
}

/// A `KeelSqlRequestV1` body. The question carries a sentinel that tests search for.
pub fn sql_request_value() -> Value {
    json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "dialect": "duckdb",
        "question": "SENTINEL_QUESTION_7f3a how many orders per region",
        "as_of": "2026-01-01",
        "timezone": "UTC",
        "schema": {"tables": [{
            "parts": ["analytics", "orders"],
            "columns": [{"name": "region", "type": "text"}]
        }]},
        "rbac_allowlist": {
            "allowed_tables": [["analytics", "orders"]],
            "denied_columns": []
        }
    })
}

/// A `KeelValidateRequestV1` body for the given SQL.
pub fn validate_request_value(sql: &str) -> Value {
    json!({
        "schema_version": 1,
        "dialect": "duckdb",
        "sql": sql,
        "schema": {"tables": [{
            "parts": ["analytics", "orders"],
            "columns": [{"name": "region", "type": "text"}]
        }]},
        "rbac_allowlist": {
            "allowed_tables": [["analytics", "orders"]],
            "denied_columns": []
        }
    })
}

/// The model output for one valid query.
pub const MODEL_SQL: &str = r#"{"status":"sql","sql":"SELECT region FROM analytics.orders"}"#;

/// A deterministic backend. It returns fixed text and counts its calls.
#[derive(Debug, Clone)]
pub struct MockBackend {
    pub text: String,
    pub logprobs: Vec<f64>,
    pub fail: bool,
    pub calls: Arc<AtomicUsize>,
}

impl MockBackend {
    /// A backend that answers with `text` at high confidence.
    pub fn answering(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            logprobs: vec![-0.01, -0.02],
            fail: false,
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl GeneratorBackend for MockBackend {
    fn generate_raw(
        &mut self,
        _rendered: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            return Err(RuntimeError::Backend("mock failure".to_owned()));
        }
        Ok(ModelRawOutput {
            text: self.text.clone(),
            token_ids: Vec::new(),
            token_logprobs: self.logprobs.clone(),
            truncated: false,
        })
    }
}

/// A service over `fixture`'s release and the standard policy.
pub fn service(fixture: &Fixture, backend: MockBackend) -> Service<MockBackend> {
    Service::new(backend, fixture.verified.clone(), policy())
}

/// Writes `value` as JSON under `path` and returns the path.
pub fn write_json(path: &Path, value: &Value) -> PathBuf {
    std::fs::write(path, serde_json::to_vec_pretty(value).expect("json")).expect("write json");
    path.to_path_buf()
}

/// The policy file read path, for the binary tests.
pub fn policy_file(root: &Path) -> PathBuf {
    write_json(&root.join("policy.json"), &policy_value())
}

/// Confirms the policy file parses through the daemon path.
pub fn assert_policy_loads(path: &Path) {
    read_policy(path).expect("policy loads");
}
