use std::error::Error;
use std::fs;
use std::path::Path;
use std::process::Command;

use keel_eval::track_s_finance::{
    calibrate_finance_threshold, default_eval_finance_policy, parse_finance_pool_jsonl,
    verify_finance_pool_items, wilson_lower_bound_bp,
};

type TestResult = Result<(), Box<dyn Error>>;

#[test]
fn python_oracle_pool_matches_rust_keel_finance_100_percent() -> TestResult {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let script = repo_root.join("tools/build_finance_pool.py");
    let out_dir = std::env::temp_dir().join(format!("keel-fin-pool-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);

    let status = Command::new("python3")
        .arg(&script)
        .arg("--out-dir")
        .arg(&out_dir)
        .arg("--seed")
        .arg("20260401")
        .status()?;
    assert!(status.success(), "build_finance_pool.py failed");

    let policy = default_eval_finance_policy();
    for (name, min_ext, min_abs) in [
        ("train.jsonl", 960, 240),
        ("calibration.jsonl", 160, 48),
        ("sealed_test.jsonl", 320, 96),
    ] {
        let content = fs::read_to_string(out_dir.join(name))?;
        let items = parse_finance_pool_jsonl(&content)?;
        let report = verify_finance_pool_items(&items, &policy)?;
        assert!(
            report.extractable_items >= min_ext,
            "{name}: extractable {} < {min_ext}",
            report.extractable_items
        );
        assert!(
            report.abstain_items >= min_abs,
            "{name}: abstain {} < {min_abs}",
            report.abstain_items
        );
        assert_eq!(
            report.exact_oracle_matches, report.extractable_items,
            "{name}: Rust keel-finance must match Python oracle 100%"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);

    // Quick Wilson LB + threshold calibration sanity check.
    assert!(wilson_lower_bound_bp(325, 330) >= 9500);
    let obs: Vec<(u16, bool)> = (0..160)
        .map(|i| (9000 + u16::try_from(i % 900).unwrap_or(0), true))
        .collect();
    let cal = calibrate_finance_threshold(&obs, 160);
    assert!(cal.is_some());
    Ok(())
}
