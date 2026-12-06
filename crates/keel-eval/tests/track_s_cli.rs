//! CLI contract for the Track S subcommands.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_keel-eval"))
        .args(args)
        .output()
        .expect("keel-eval runs")
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(not(feature = "checkpoint"))]
#[test]
fn fit_calibration_without_checkpoint_exits_two() {
    let dir = scratch("fit_no_checkpoint");
    let out = run(&[
        "fit-calibration",
        "--release-dir",
        dir.to_str().unwrap(),
        "--pool",
        dir.join("calibration.jsonl").to_str().unwrap(),
        "--out",
        dir.join("fit.json").to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("keel-eval: error: checkpoint_feature_disabled"),
        "{stderr}"
    );
    assert!(!dir.join("fit.json").exists());
}

#[cfg(not(feature = "checkpoint"))]
#[test]
fn run_acceptance_without_checkpoint_exits_two_and_writes_nothing() {
    let dir = scratch("run_no_checkpoint");
    let out = run(&[
        "run-acceptance",
        "--release-dir",
        dir.to_str().unwrap(),
        "--fit",
        dir.join("fit.json").to_str().unwrap(),
        "--pool",
        dir.join("sealed.jsonl").to_str().unwrap(),
        "--out",
        dir.join("acceptance.json").to_str().unwrap(),
        "--run-log",
        dir.join("log.json").to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("keel-eval: error: checkpoint_feature_disabled"),
        "{stderr}"
    );
    assert!(!dir.join("acceptance.json").exists());
    assert!(!dir.join("log.json").exists());
}

#[cfg(feature = "checkpoint")]
#[test]
fn fit_calibration_with_a_missing_release_exits_two() {
    let dir = scratch("fit_missing_release");
    let out = run(&[
        "fit-calibration",
        "--release-dir",
        dir.to_str().unwrap(),
        "--pool",
        dir.join("calibration.jsonl").to_str().unwrap(),
        "--out",
        dir.join("fit.json").to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("keel-eval: error: artifact_unreadable"),
        "{stderr}"
    );
    assert!(!dir.join("fit.json").exists());
}

#[test]
fn run_acceptance_help_names_the_run_once_rule() {
    let out = run(&["run-acceptance", "--help"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Both output paths must not exist"), "{text}");
}
