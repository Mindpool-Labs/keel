#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod pool_support;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use keel_core::hash::sha256_hex;
use keel_eval::equiv::Limits;
use keel_eval::pool::{verify_pool, PoolError, PoolManifestV1, MANIFEST_VERSION};
use pool_support::{abstain_value, answerable_value, refuse_value};
use serde_json::{json, Value};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn jsonl(items: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for item in items {
        out.extend(serde_json::to_vec(item).expect("encode"));
        out.push(b'\n');
    }
    out
}

fn good_pool() -> Vec<u8> {
    let mut second = answerable_value();
    second["id"] = json!("orders-answerable-002");
    second["split"] = json!("test");
    second["domain"] = json!("logistics");
    jsonl(&[
        answerable_value(),
        second,
        abstain_value(),
        refuse_value(
            "duckdb",
            Some("SELECT * FROM analytics.orders"),
            "wildcard_forbidden",
        ),
        refuse_value("databricks", None, "dialect_unsupported"),
    ])
}

fn verify_pool_cmd(input: &PathBuf, manifest: &PathBuf) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_keel-eval"))
        .arg("verify-pool")
        .arg("--input")
        .arg(input)
        .arg("--manifest-out")
        .arg(manifest)
        .output()
        .expect("binary runs")
}

#[test]
fn verify_pool_writes_a_manifest_for_a_passing_pool() {
    let dir = scratch("verify-pool-pass");
    let input = dir.join("pool.jsonl");
    let manifest_path = dir.join("manifest.json");
    let bytes = good_pool();
    fs::write(&input, &bytes).expect("write pool");

    let output = verify_pool_cmd(&input, &manifest_path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    assert!(stderr.contains("verify-pool passed"), "{stderr}");

    let manifest: PoolManifestV1 =
        serde_json::from_slice(&fs::read(&manifest_path).expect("manifest exists"))
            .expect("manifest parses");
    assert_eq!(manifest.manifest_version, MANIFEST_VERSION);
    assert_eq!(manifest.pool_sha256, sha256_hex(&bytes));
    assert_eq!(manifest.items, 5);
    assert_eq!(manifest.answerable, 2);
    assert_eq!(manifest.abstain, 1);
    assert_eq!(manifest.refuse, 2);
    assert_eq!(manifest.failures, 0);
    assert_eq!(manifest.splits.get("dev"), Some(&4));
    assert_eq!(manifest.splits.get("test"), Some(&1));
    assert_eq!(manifest.domains.get("retail"), Some(&4));
    assert_eq!(manifest.domains.get("logistics"), Some(&1));
}

#[test]
fn verify_pool_fails_without_a_manifest_when_any_item_fails() {
    let dir = scratch("verify-pool-fail");
    let input = dir.join("pool.jsonl");
    let manifest_path = dir.join("manifest.json");

    let mut bad = answerable_value();
    bad["id"] = json!("orders-bad");
    bad["mutants"].as_array_mut().expect("array").truncate(2);
    let mut lines = good_pool();
    lines.extend(jsonl(&[bad]));
    lines.extend(b"{not json}\n");
    fs::write(&input, &lines).expect("write pool");

    let output = verify_pool_cmd(&input, &manifest_path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    assert!(stderr.contains("2 of 7 items failed"), "{stderr}");
    assert!(stderr.contains("line 6 id orders-bad"), "{stderr}");
    assert!(stderr.contains("at least 3 mutants"), "{stderr}");
    assert!(
        stderr.contains("line 7 id -: invalid pool item JSON"),
        "{stderr}"
    );
    assert!(!manifest_path.exists());
}

#[test]
fn verify_pool_reports_an_unreadable_input_as_a_fault() {
    let dir = scratch("verify-pool-missing");
    let output = verify_pool_cmd(&dir.join("absent.jsonl"), &dir.join("manifest.json"));
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("input_unreadable"));
    assert!(!dir.join("manifest.json").exists());
}

#[test]
fn an_empty_pool_fails() {
    let report = verify_pool(b"\n\n", Limits::default());
    assert!(!report.passed());
    assert_eq!(report.manifest.items, 0);
    assert_eq!(report.pool_error, Some(PoolError::NoItems));
    assert_eq!(report.failure_count, 0);
    assert!(report.failures.is_empty());
}

#[test]
fn an_empty_pool_is_reported_as_a_pool_fault() {
    let dir = scratch("verify-pool-empty");
    let input = dir.join("pool.jsonl");
    fs::write(&input, b"\n").expect("write pool");
    let output = verify_pool_cmd(&input, &dir.join("manifest.json"));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    assert!(
        stderr.contains("verify-pool FAILED: pool has no items"),
        "{stderr}"
    );
    assert!(!stderr.contains("line 0"), "{stderr}");
}

#[test]
fn a_manifest_path_that_names_the_input_is_refused() {
    let dir = scratch("verify-pool-alias");
    let input = dir.join("pool.jsonl");
    let bytes = good_pool();
    fs::write(&input, &bytes).expect("write pool");

    let output = verify_pool_cmd(&input, &input);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("manifest_out_is_input"), "{stderr}");
    assert_eq!(fs::read(&input).expect("pool still there"), bytes);
}

#[test]
fn a_passing_run_leaves_no_temporary_file() {
    let dir = scratch("verify-pool-temp");
    let input = dir.join("pool.jsonl");
    let manifest_path = dir.join("manifest.json");
    fs::write(&input, good_pool()).expect("write pool");

    let output = verify_pool_cmd(&input, &manifest_path);
    assert!(output.status.success());
    let mut names: Vec<String> = fs::read_dir(&dir)
        .expect("list dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    assert_eq!(names, vec!["manifest.json", "pool.jsonl"]);
}

#[test]
fn control_characters_in_a_diagnostic_are_escaped() {
    let dir = scratch("verify-pool-escape");
    let input = dir.join("pool.jsonl");
    let mut bad = abstain_value();
    bad["id"] = json!("bad\u{1b}\nid");
    bad["expected_reason_code"] = json!("nope");
    fs::write(&input, jsonl(&[bad])).expect("write pool");

    let output = verify_pool_cmd(&input, &dir.join("manifest.json"));
    assert_eq!(output.status.code(), Some(1));
    assert!(
        !output.stderr.contains(&0x1b),
        "raw escape byte reached stderr"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    let failure_lines: Vec<&str> = stderr
        .lines()
        .filter(|line| line.starts_with("keel-eval:   line"))
        .collect();
    assert_eq!(failure_lines.len(), 1, "{stderr}");
    assert!(
        failure_lines[0].starts_with("keel-eval:   line 1 id bad\\u{1b}\\u{a}id: "),
        "{stderr}"
    );
}

#[test]
fn duplicate_ids_fail() {
    let report = verify_pool(
        &jsonl(&[abstain_value(), abstain_value()]),
        Limits::default(),
    );
    assert!(!report.passed());
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.failures[0].line, 2);
    assert_eq!(report.failures[0].reason, "duplicate item id");
}

#[test]
fn the_pool_digest_covers_the_raw_bytes() {
    let plain = jsonl(&[abstain_value()]);
    let mut crlf = plain.clone();
    crlf.pop();
    crlf.extend(b"\r\n");
    let a = verify_pool(&plain, Limits::default());
    let b = verify_pool(&crlf, Limits::default());
    assert!(a.passed() && b.passed());
    assert_ne!(a.manifest.pool_sha256, b.manifest.pool_sha256);
    assert_eq!(a.manifest.pool_sha256, sha256_hex(&plain));
}
