#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use keel_core::limits::MAX_REQUEST_BYTES;
use serde_json::json;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A scratch directory under the system temp root, removed when dropped.
struct Scratch(PathBuf);

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Creates a fresh scratch directory. `label` names the case.
fn scratch(label: &str) -> Scratch {
    let serial = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("keel-cli-{}-{serial}-{label}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    Scratch(dir)
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::write(path, bytes).expect("write fixture");
}

/// Runs `keel validate` and returns (exit code, stdout, stderr).
fn validate(policy: &Path, input: &Path) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_keel"))
        .arg("validate")
        .arg("--policy")
        .arg(policy)
        .arg("--input")
        .arg(input)
        .output()
        .expect("keel runs");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn policy_json() -> String {
    json!({
        "schema_version": 1,
        "allowed_columns": [{"table": ["analytics", "orders"], "column": "region"}]
    })
    .to_string()
}

fn request_json(sql: &str) -> String {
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
    .to_string()
}

/// Pads `text` with trailing spaces to exactly `len` bytes.
fn pad_to(text: &str, len: usize) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    assert!(bytes.len() <= len, "fixture is already longer than the cap");
    bytes.resize(len, b' ');
    bytes
}

#[test]
fn granted_query_exits_zero_with_sql() {
    let dir = scratch("sql");
    let policy = dir.join("policy.json");
    let input = dir.join("input.json");
    write(&policy, policy_json().as_bytes());
    write(
        &input,
        request_json("SELECT region FROM analytics.orders").as_bytes(),
    );
    let (code, stdout, stderr) = validate(&policy, &input);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("\"status\": \"sql\""), "stdout: {stdout}");
}

#[test]
fn refused_query_exits_one() {
    let dir = scratch("refuse");
    let policy = dir.join("policy.json");
    let input = dir.join("input.json");
    write(&policy, policy_json().as_bytes());
    write(
        &input,
        request_json("DROP TABLE analytics.orders").as_bytes(),
    );
    let (code, stdout, _stderr) = validate(&policy, &input);
    assert_eq!(code, 1);
    assert!(stdout.contains("\"status\": \"refuse\""));
}

// --- H3: reads stop at the byte cap --------------------------------------

#[test]
fn request_one_byte_over_the_cap_is_a_fault() {
    let dir = scratch("input-over");
    let policy = dir.join("policy.json");
    let input = dir.join("input.json");
    write(&policy, policy_json().as_bytes());
    write(&input, &vec![b' '; MAX_REQUEST_BYTES + 1]);
    let (code, stdout, stderr) = validate(&policy, &input);
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert_eq!(stderr.trim_end(), "keel: error: input_too_large");
}

#[test]
fn request_exactly_at_the_cap_is_read() {
    let dir = scratch("input-at");
    let policy = dir.join("policy.json");
    let input = dir.join("input.json");
    write(&policy, policy_json().as_bytes());
    let body = request_json("SELECT region FROM analytics.orders");
    write(&input, &pad_to(&body, MAX_REQUEST_BYTES));
    let (code, _stdout, stderr) = validate(&policy, &input);
    assert_eq!(code, 0, "stderr: {stderr}");
}

#[test]
fn policy_one_byte_over_one_mebibyte_is_a_fault() {
    let dir = scratch("policy-over");
    let policy = dir.join("policy.json");
    let input = dir.join("input.json");
    write(&policy, &vec![b' '; 1024 * 1024 + 1]);
    write(
        &input,
        request_json("SELECT region FROM analytics.orders").as_bytes(),
    );
    let (code, _stdout, stderr) = validate(&policy, &input);
    assert_eq!(code, 2);
    assert_eq!(stderr.trim_end(), "keel: error: policy_too_large");
}

// --- M9: fixed diagnostic codes ------------------------------------------

#[test]
fn invalid_json_prints_a_fixed_code_and_no_input_text() {
    let dir = scratch("VALUEMARKDIR");
    let policy = dir.join("policy.json");
    let input = dir.join("input.json");
    write(&policy, policy_json().as_bytes());
    write(&input, br#"{"sql": "VALUEMARK-SECRET", "bogus": }"#);
    let (code, stdout, stderr) = validate(&policy, &input);
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert_eq!(stderr.trim_end(), "keel: error: input_invalid_json");
    assert!(
        !stderr.contains("VALUEMARK"),
        "stderr leaked a value: {stderr}"
    );
    assert!(
        !stderr.contains("VALUEMARKDIR"),
        "stderr leaked a path: {stderr}"
    );
}

#[test]
fn unreadable_policy_prints_a_fixed_code_and_no_path() {
    let dir = scratch("PATHMARKDIR");
    let policy = dir.join("missing-PATHMARK.json");
    let input = dir.join("input.json");
    write(
        &input,
        request_json("SELECT region FROM analytics.orders").as_bytes(),
    );
    let (code, _stdout, stderr) = validate(&policy, &input);
    assert_eq!(code, 2);
    assert_eq!(stderr.trim_end(), "keel: error: policy_unreadable");
    assert!(
        !stderr.contains("PATHMARK"),
        "stderr leaked a path: {stderr}"
    );
}

#[test]
fn unsupported_policy_version_prints_the_fixed_reason() {
    let dir = scratch("policy-version");
    let policy = dir.join("policy.json");
    let input = dir.join("input.json");
    write(
        &policy,
        json!({"schema_version": 9, "allowed_columns": []})
            .to_string()
            .as_bytes(),
    );
    write(
        &input,
        request_json("SELECT region FROM analytics.orders").as_bytes(),
    );
    let (code, _stdout, stderr) = validate(&policy, &input);
    assert_eq!(code, 2);
    assert_eq!(
        stderr.trim_end(),
        "keel: error: invalid_request: unsupported_policy_schema_version"
    );
}
