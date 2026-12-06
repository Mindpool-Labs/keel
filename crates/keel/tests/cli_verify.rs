#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use keel_core::hash::sha256_hex;
use serde_json::{json, Value};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

const WEIGHTS: &[u8] = b"GGUF-cli-fixture-weights";
const CONFIG: &[u8] = br#"{"model_type":"gemma4"}"#;
const TOKENIZER: &[u8] = br#"{"version":"1.0"}"#;

/// A scratch directory under the system temp root, removed when dropped.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(label: &str) -> Scratch {
    Scratch(scratch_path(label))
}

fn scratch_path(label: &str) -> PathBuf {
    let serial = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "keel-cli-verify-{}-{serial}-{label}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir.canonicalize().expect("canonical scratch dir")
}

/// The paths of one written bundle.
struct Bundle {
    _root: Scratch,
    release_dir: PathBuf,
    acceptance: PathBuf,
    fit: PathBuf,
    pin: String,
}

/// Writes a chain-consistent bundle with `acceptance.json` and `fit.json` outside
/// the release directory.
fn bundle(label: &str) -> Bundle {
    let root = scratch(label);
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

    Bundle {
        release_dir,
        acceptance: acceptance_path,
        fit: fit_path,
        pin: sha256_hex(&acceptance_bytes),
        _root: root,
    }
}

fn keel(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_keel"))
        .args(args)
        .output()
        .expect("run keel")
}

fn verify_args(bundle: &Bundle, pin: &str) -> Vec<String> {
    vec![
        "verify".into(),
        "--release-dir".into(),
        bundle.release_dir.display().to_string(),
        "--acceptance".into(),
        bundle.acceptance.display().to_string(),
        "--fit".into(),
        bundle.fit.display().to_string(),
        "--pinned-acceptance-sha256".into(),
        pin.into(),
    ]
}

fn run(args: &[String]) -> Output {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    keel(&refs)
}

fn stderr_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Asserts a fault with one fixed code. The stderr holds no path from the bundle.
fn assert_fault(output: &Output, code: &str, bundle: &Bundle) {
    assert_eq!(output.status.code(), Some(2), "exit code");
    let stderr = stderr_text(output);
    assert_eq!(stderr, format!("keel: error: {code}\n"));
    let root = bundle.release_dir.parent().expect("bundle root");
    assert!(!stderr.contains(&root.display().to_string()));
}

#[test]
fn verify_exits_zero_and_prints_a_summary_for_a_valid_bundle() {
    let bundle = bundle("valid");
    let output = run(&verify_args(&bundle, &bundle.pin));
    assert_eq!(output.status.code(), Some(0), "{}", stderr_text(&output));

    let summary: Value = serde_json::from_slice(&output.stdout).expect("json stdout");
    assert_eq!(summary["verified"], json!(true));
    assert_eq!(summary["pack_id"], json!("sql-warehouse-v1"));
    assert_eq!(summary["quantization"], json!("Q8_0"));
    assert_eq!(summary["acceptance_sha256"], json!(bundle.pin));
    assert_eq!(summary["weights_sha256"], json!(sha256_hex(WEIGHTS)));
    assert_eq!(summary["min_score_bp"], json!(7200));
    assert_eq!(
        summary["fit_sha256"],
        json!(sha256_hex(&std::fs::read(&bundle.fit).expect("fit bytes")))
    );
    assert!(summary["release_sha256"].is_string());
}

#[test]
fn verify_exits_two_on_a_tampered_weights_file_without_leaking_paths() {
    let bundle = bundle("tampered");
    let weights = bundle.release_dir.join("model.gguf");
    let mut bytes = std::fs::read(&weights).expect("weights");
    bytes[0] ^= 0x01;
    std::fs::write(&weights, bytes).expect("tamper");

    let output = run(&verify_args(&bundle, &bundle.pin));
    assert_fault(&output, "weights_digest_mismatch", &bundle);
    assert!(output.stdout.is_empty());
}

#[test]
fn verify_exits_two_on_a_bad_pin() {
    let bundle = bundle("bad-pin");
    let output = run(&verify_args(&bundle, &"0".repeat(64)));
    assert_fault(&output, "acceptance_pin_mismatch", &bundle);
}

#[test]
fn verify_exits_two_on_an_unlisted_file_in_the_release_dir() {
    let bundle = bundle("unlisted");
    std::fs::write(bundle.release_dir.join("stray.txt"), b"x").expect("stray");
    let output = run(&verify_args(&bundle, &bundle.pin));
    assert_fault(&output, "release_dir_unlisted_file", &bundle);
}

#[test]
fn sql_exits_two_on_a_bad_pin_before_any_model_load() {
    let bundle = bundle("sql-bad-pin");
    let policy = bundle
        .release_dir
        .parent()
        .expect("root")
        .join("policy.json");
    let input = bundle
        .release_dir
        .parent()
        .expect("root")
        .join("input.json");
    std::fs::write(&policy, b"{}").expect("policy");
    std::fs::write(&input, b"{}").expect("input");

    let mut args = verify_args(&bundle, &"0".repeat(64));
    args[0] = "sql".into();
    args.extend([
        "--policy".into(),
        policy.display().to_string(),
        "--input".into(),
        input.display().to_string(),
    ]);
    let output = run(&args);
    assert_fault(&output, "acceptance_pin_mismatch", &bundle);
}

#[cfg(not(feature = "checkpoint"))]
#[test]
fn sql_reports_the_disabled_checkpoint_feature_after_a_valid_verify() {
    let bundle = bundle("sql-no-feature");
    let root = bundle.release_dir.parent().expect("root").to_path_buf();
    let policy = write_json(
        &root.join("policy.json"),
        &json!({"schema_version": 1, "allowed_columns": []}),
    );
    let input = write_json(&root.join("input.json"), &sql_request());

    let mut args = verify_args(&bundle, &bundle.pin);
    args[0] = "sql".into();
    args.extend([
        "--policy".into(),
        policy.display().to_string(),
        "--input".into(),
        input.display().to_string(),
    ]);
    let output = run(&args);
    assert_fault(&output, "checkpoint_feature_disabled", &bundle);
}

fn write_json(path: &std::path::Path, value: &Value) -> PathBuf {
    std::fs::write(path, serde_json::to_vec_pretty(value).expect("json")).expect("write json");
    path.to_path_buf()
}

fn sql_request() -> Value {
    json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "dialect": "duckdb",
        "question": "How many orders are there?",
        "as_of": "2026-01-01",
        "timezone": "UTC",
        "schema": {"tables": []},
        "rbac_allowlist": {"allowed_tables": [], "denied_columns": []},
    })
}

#[test]
fn help_prints_to_stdout_and_exits_zero() {
    let output = keel(&["--help"]);
    assert_eq!(output.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&output.stdout).contains("Usage"));
    assert!(output.stderr.is_empty());
}

#[test]
fn malformed_arguments_print_one_fixed_fault_and_never_echo_them() {
    let output = keel(&["verify", "SECRET_SENTINEL_12345", "--bogus"]);
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(stderr_text(&output), "keel: error: invalid_arguments\n");
    assert!(output.stdout.is_empty());
}

/// Writes the policy and one request. `edit` changes the request before it is written.
fn sql_inputs(bundle: &Bundle, edit: impl FnOnce(&mut Value)) -> (PathBuf, PathBuf) {
    let root = bundle.release_dir.parent().expect("root").to_path_buf();
    let policy = write_json(
        &root.join("policy.json"),
        &json!({"schema_version": 1, "allowed_columns": []}),
    );
    let mut request = sql_request();
    edit(&mut request);
    let input = write_json(&root.join("input.json"), &request);
    (policy, input)
}

fn sql_args(bundle: &Bundle, policy: &Path, input: &Path) -> Vec<String> {
    let mut args = verify_args(bundle, &bundle.pin);
    args[0] = "sql".into();
    args.extend([
        "--policy".into(),
        policy.display().to_string(),
        "--input".into(),
        input.display().to_string(),
    ]);
    args
}

#[test]
fn sql_refuses_an_unsupported_dialect_before_any_model_load() {
    let bundle = bundle("sql-dialect");
    let (policy, input) = sql_inputs(&bundle, |request| request["dialect"] = json!("postgres"));
    let output = run(&sql_args(&bundle, &policy, &input));
    assert_eq!(output.status.code(), Some(1), "{}", stderr_text(&output));
    assert!(output.stderr.is_empty());
    let response: Value = serde_json::from_slice(&output.stdout).expect("json stdout");
    assert_eq!(response["status"], json!("refuse"));
    assert_eq!(response["reason_code"], json!("dialect_unsupported"));
}

#[test]
fn sql_faults_on_a_foreign_pack_id_before_any_model_load() {
    let bundle = bundle("sql-pack");
    let (policy, input) = sql_inputs(&bundle, |request| request["pack_id"] = json!("other-pack"));
    let output = run(&sql_args(&bundle, &policy, &input));
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(stderr_text(&output), "keel: error: runtime_error\n");
    assert!(output.stdout.is_empty());
}
