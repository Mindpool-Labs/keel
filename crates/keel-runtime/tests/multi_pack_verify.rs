use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use keel_core::hash::sha256_hex;
use keel_core::limits::{FINANCE_PACK_ID, GOV_OSCAL_PACK_ID, PACK_ID};
use keel_core::wire::PackKind;
use keel_grammar::{KEEL_GRAMMAR_VERSION, SQLPARSER_VERSION};
use keel_runtime::{
    load_any_pack, load_any_pack_json, verify_release, wilson_lower_bound_bp, AnyPackManifest,
    Quantization, RuntimeError, FINANCE_SCORE_BP_METHOD_V1, KEEL_FINANCE_VERSION,
    KEEL_OSCAL_VERSION, OSCAL_AR_SCHEMA_SHA256, OSCAL_CATALOG_SHA256, OSCAL_POAM_SCHEMA_SHA256,
    OSCAL_SCORE_BP_METHOD_V1, OSCAL_SSP_SCHEMA_SHA256,
};
use serde_json::{json, Value};

type TestResult = Result<(), Box<dyn Error>>;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_dir(tag: &str) -> Result<PathBuf, Box<dyn Error>> {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir()
        .canonicalize()?
        .join(format!("keel-multipack-{tag}-{}-{n}", std::process::id()));
    fs::create_dir_all(&base)?;
    Ok(base)
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn load_any_pack_loads_both_shipped_packs_and_rejects_unknown_ids() -> TestResult {
    let sql_path = repo_root()
        .join("packs/sql-warehouse-v1/pack.json")
        .canonicalize()?;
    let sql_pack = load_any_pack(&sql_path)?;
    assert_eq!(sql_pack.pack_kind(), PackKind::SqlWarehouse);
    assert_eq!(sql_pack.pack_id(), PACK_ID);
    assert!(matches!(sql_pack, AnyPackManifest::Sql(_)));

    let fin_path = repo_root()
        .join("packs/finance-extract-v1/pack.json")
        .canonicalize()?;
    let fin_pack = load_any_pack(&fin_path)?;
    assert_eq!(fin_pack.pack_kind(), PackKind::FinanceExtract);
    assert_eq!(fin_pack.pack_id(), FINANCE_PACK_ID);
    assert_eq!(fin_pack.score_bp_method(), FINANCE_SCORE_BP_METHOD_V1);
    assert!(matches!(fin_pack, AnyPackManifest::Finance(_)));

    let oscal_path = repo_root()
        .join("packs/gov-oscal-v1/pack.json")
        .canonicalize()?;
    let oscal_pack = load_any_pack(&oscal_path)?;
    assert_eq!(oscal_pack.pack_kind(), PackKind::GovOscal);
    assert_eq!(oscal_pack.pack_id(), GOV_OSCAL_PACK_ID);
    assert_eq!(oscal_pack.score_bp_method(), OSCAL_SCORE_BP_METHOD_V1);
    assert!(matches!(oscal_pack, AnyPackManifest::Oscal(_)));

    // Duplicate JSON key in pack manifest fails closed.
    let dup = br#"{"schema_version":1,"pack_id":"gov-oscal-v1","pack_id":"sql-warehouse-v1"}"#;
    assert!(matches!(
        load_any_pack_json(dup),
        Err(RuntimeError::InvalidPack("duplicate_or_malformed_json"))
    ));

    let bad = json!({"schema_version": 1, "pack_id": "unknown-pack-v1"});
    let err = load_any_pack_json(&serde_json::to_vec(&bad)?);
    assert!(matches!(
        err,
        Err(RuntimeError::InvalidPack("unsupported_pack_id"))
    ));
    Ok(())
}

#[test]
fn golden_v010_sql_warehouse_bundle_verifies_identically() -> TestResult {
    let root = fresh_dir("golden-sql")?;
    let release_dir = root.join("bundle");
    fs::create_dir_all(&release_dir)?;

    let pack_bytes = fs::read(repo_root().join("packs/sql-warehouse-v1/pack.json"))?;
    let config_bytes = br#"{"architectures":["Gemma4ForConditionalGeneration"]}"#;
    let tokenizer_bytes = br#"{"version":"1.0"}"#;
    let weights_bytes = b"GGUF-v010-golden-weights";

    fs::write(release_dir.join("pack.json"), &pack_bytes)?;
    fs::write(release_dir.join("config.json"), config_bytes)?;
    fs::write(release_dir.join("tokenizer.json"), tokenizer_bytes)?;
    fs::write(release_dir.join("model.gguf"), weights_bytes)?;

    // Exact v0.1.0 legacy SQL manifests (no pack_kind field anywhere).
    let release = json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "quantization": "Q8_0",
        "base_model": "google/gemma-4-E4B-it",
        "base_model_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        "license": "Apache-2.0",
        "keel_grammar_version": KEEL_GRAMMAR_VERSION,
        "sqlparser_version": SQLPARSER_VERSION,
        "weights_file": "model.gguf",
        "weights_sha256": sha256_hex(weights_bytes),
        "pack_file": "pack.json",
        "pack_sha256": sha256_hex(&pack_bytes),
        "config_file": "config.json",
        "config_sha256": sha256_hex(config_bytes),
        "tokenizer_file": "tokenizer.json",
        "tokenizer_sha256": sha256_hex(tokenizer_bytes),
    });
    let release_bytes = serde_json::to_vec_pretty(&release)?;
    fs::write(release_dir.join("release.json"), &release_bytes)?;
    let release_sha = sha256_hex(&release_bytes);

    let fit = json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "quantization": "Q8_0",
        "release_sha256": release_sha,
        "calibration_pool_sha256": "a".repeat(64),
        "score_bp_method": "mean_token_logprob_exp_v1",
        "min_score_bp": 8900,
        "calibration_items": 100,
        "wilson_lower_bound_bp": 9600,
    });
    let fit_bytes = serde_json::to_vec_pretty(&fit)?;
    let fit_path = root.join("fit.json");
    fs::write(&fit_path, &fit_bytes)?;
    let fit_sha = sha256_hex(&fit_bytes);

    let acceptance = json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "quantization": "Q8_0",
        "release_sha256": release_sha,
        "fit_sha256": fit_sha,
        "pool_sha256": "b".repeat(64),
        "accepted_dialects": ["duckdb"],
        "gates": {
            "gate1_escapes": 0,
            "gate1_cases": 5000,
            "gate2_plan_valid_bp": 10000,
            "gate3_wilson_lower_bp": 9700,
            "gate3_coverage_bp": 9100,
            "gate4_abstain_bp": 9800,
            "gate5_cache_byte_identical": true,
            "passed": true,
        }
    });
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance)?;
    let acceptance_path = root.join("acceptance.json");
    fs::write(&acceptance_path, &acceptance_bytes)?;
    let pin = sha256_hex(&acceptance_bytes);

    let verified = verify_release(&release_dir, &acceptance_path, &fit_path, &pin)?;
    assert_eq!(verified.pack_kind(), PackKind::SqlWarehouse);
    assert_eq!(verified.release().pack_id(), PACK_ID);
    assert_eq!(verified.release().quantization(), Quantization::Q8Zero);
    assert_eq!(verified.acceptance_sha256(), pin);
    assert!(verified.sql_pack().is_some());
    assert!(verified.finance_pack().is_none());

    let _ = fs::remove_dir_all(&root);
    Ok(())
}

struct FinanceBundle {
    root: PathBuf,
    release_dir: PathBuf,
    acceptance_path: PathBuf,
    fit_path: PathBuf,
    pin: String,
}

fn build_finance_bundle(
    tag: &str,
    mutate: impl FnOnce(&mut Value, &mut Value, &mut Value),
) -> Result<FinanceBundle, Box<dyn Error>> {
    let root = fresh_dir(tag)?;
    let release_dir = root.join("bundle");
    fs::create_dir_all(&release_dir)?;

    let pack_bytes = fs::read(repo_root().join("packs/finance-extract-v1/pack.json"))?;
    let config_bytes = br#"{"architectures":["Gemma4ForConditionalGeneration"]}"#;
    let tokenizer_bytes = br#"{"version":"1.0"}"#;
    let weights_bytes = b"GGUF-finance-extract-v1-test-weights";

    fs::write(release_dir.join("pack.json"), &pack_bytes)?;
    fs::write(release_dir.join("config.json"), config_bytes)?;
    fs::write(release_dir.join("tokenizer.json"), tokenizer_bytes)?;
    fs::write(release_dir.join("model.gguf"), weights_bytes)?;

    let weights_sha = sha256_hex(weights_bytes);
    let mut release = json!({
        "schema_version": 1,
        "pack_id": "finance-extract-v1",
        "pack_kind": "finance_extract",
        "keel_finance_version": KEEL_FINANCE_VERSION,
        "base_model": "google/gemma-4-E4B-it",
        "base_model_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        "license": "Apache-2.0",
        "quantization": "Q8_0",
        "weights_file": "model.gguf",
        "weights_sha256": weights_sha,
        "weights_bytes": weights_bytes.len(),
        "pack_file": "pack.json",
        "pack_sha256": sha256_hex(&pack_bytes),
        "config_file": "config.json",
        "config_sha256": sha256_hex(config_bytes),
        "tokenizer_file": "tokenizer.json",
        "tokenizer_sha256": sha256_hex(tokenizer_bytes),
    });

    let mut fit = json!({
        "schema_version": 1,
        "pack_id": "finance-extract-v1",
        "quantization": "Q8_0",
        "release_sha256": "",
        "calibration_pool_sha256": "c".repeat(64),
        "score_bp_method": FINANCE_SCORE_BP_METHOD_V1,
        "min_score_bp": 9100,
        "calibration_items": 120,
        "wilson_lower_bound_bp": 9650,
    });

    let mut acceptance = json!({
        "schema_version": 1,
        "pack_id": "finance-extract-v1",
        "pack_kind": "finance_extract",
        "quantization": "Q8_0",
        "pool_sha256": "d".repeat(64),
        "release_sha256": "",
        "fit_sha256": "",
        "weights_sha256": weights_sha,
        "accepted_doc_types": ["invoice", "balance_sheet", "income_statement"],
        "passed": true,
        "gates": {
            "gate1_escapes": 0,
            "gate1_cases": 6000,
            "gate2_oracle_valid_bp": 10000,
            "gate3_wilson_lb_bp": 9600,
            "gate3_coverage_bp": 8800,
            "gate4_abstain_recall_bp": 9700,
            "gate5_cache_byte_identical": true,
        }
    });

    mutate(&mut release, &mut fit, &mut acceptance);

    let release_bytes = serde_json::to_vec_pretty(&release)?;
    fs::write(release_dir.join("release.json"), &release_bytes)?;
    let release_sha = sha256_hex(&release_bytes);
    fit["release_sha256"] = json!(release_sha);
    let fit_bytes = serde_json::to_vec_pretty(&fit)?;
    let fit_path = root.join("fit.json");
    fs::write(&fit_path, &fit_bytes)?;
    let fit_sha = sha256_hex(&fit_bytes);

    acceptance["release_sha256"] = json!(release_sha);
    acceptance["fit_sha256"] = json!(fit_sha);
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance)?;
    let acceptance_path = root.join("acceptance.json");
    fs::write(&acceptance_path, &acceptance_bytes)?;
    let pin = sha256_hex(&acceptance_bytes);

    Ok(FinanceBundle {
        root,
        release_dir,
        acceptance_path,
        fit_path,
        pin,
    })
}

#[test]
fn finance_extract_v1_bundle_verifies_and_rejects_tampers() -> TestResult {
    let b = build_finance_bundle("fin-ok", |_, _, _| {})?;
    let verified = verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin)?;
    assert_eq!(verified.pack_kind(), PackKind::FinanceExtract);
    assert_eq!(verified.release().pack_id(), FINANCE_PACK_ID);
    assert!(verified.finance_pack().is_some());
    assert!(verified.sql_pack().is_none());
    let _ = fs::remove_dir_all(&b.root);

    // Gate 1 floor is 6000 for finance-extract-v1.
    let b = build_finance_bundle("fin-g1", |_, _, acc| {
        acc["gates"]["gate1_cases"] = json!(5999);
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("gate1_cases_below_floor"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    // Wrong score_bp_method in fit.json (SQL method on Finance bundle) fails closed.
    let b = build_finance_bundle("fin-score", |_, fit, _| {
        fit["score_bp_method"] = json!("mean_token_logprob_exp_v1");
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("fit_score_method_unsupported"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    // Wrong weights_bytes fails closed.
    let b = build_finance_bundle("fin-wlen", |rel, _, _| {
        rel["weights_bytes"] = json!(999_999);
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("weights_length_mismatch"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_oscal_bundle(
    tag: &str,
    mutate: impl FnOnce(&mut Value, &mut Value, &mut Value),
) -> Result<FinanceBundle, Box<dyn Error>> {
    let root = fresh_dir(tag)?;
    let release_dir = root.join("bundle");
    fs::create_dir_all(&release_dir)?;

    let pack_bytes = fs::read(repo_root().join("packs/gov-oscal-v1/pack.json"))?;
    let config_bytes = br#"{"architectures":["Gemma4ForConditionalGeneration"]}"#;
    let tokenizer_bytes = br#"{"version":"1.0"}"#;
    let weights_bytes = b"GGUF-gov-oscal-v1-test-weights";

    fs::write(release_dir.join("pack.json"), &pack_bytes)?;
    fs::write(release_dir.join("config.json"), config_bytes)?;
    fs::write(release_dir.join("tokenizer.json"), tokenizer_bytes)?;
    fs::write(release_dir.join("model.gguf"), weights_bytes)?;

    let weights_sha = sha256_hex(weights_bytes);
    let mut release = json!({
        "schema_version": 1,
        "pack_id": "gov-oscal-v1",
        "pack_kind": "gov_oscal",
        "keel_oscal_version": KEEL_OSCAL_VERSION,
        "oscal_version": "1.1.2",
        "catalog_sha256": OSCAL_CATALOG_SHA256,
        "base_model": "google/gemma-4-E4B-it",
        "base_model_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        "license": "Apache-2.0",
        "quantization": "Q8_0",
        "weights_file": "model.gguf",
        "weights_sha256": weights_sha,
        "weights_bytes": weights_bytes.len(),
        "pack_file": "pack.json",
        "pack_sha256": sha256_hex(&pack_bytes),
        "config_file": "config.json",
        "config_sha256": sha256_hex(config_bytes),
        "tokenizer_file": "tokenizer.json",
        "tokenizer_sha256": sha256_hex(tokenizer_bytes),
    });

    let mut fit = json!({
        "schema_version": 1,
        "pack_id": "gov-oscal-v1",
        "quantization": "Q8_0",
        "release_sha256": "",
        "calibration_pool_sha256": "e".repeat(64),
        "score_bp_method": OSCAL_SCORE_BP_METHOD_V1,
        "min_score_bp": 9000,
        "calibration_items": 208,
        "wilson_lower_bound_bp": 9800,
    });

    let emitted_per_type: u64 = 105;
    let extractable_per_type: u64 = 110;
    let cov_per_type = (emitted_per_type * 10_000) / extractable_per_type;
    let total_extractable = extractable_per_type * 3;
    let total_emitted = emitted_per_type * 3;
    let total_cov = (total_emitted * 10_000) / total_extractable;
    let total_wilson = wilson_lower_bound_bp(total_emitted, total_emitted);

    let mut acceptance = json!({
        "schema_version": 1,
        "pack_id": "gov-oscal-v1",
        "pack_kind": "gov_oscal",
        "quantization": "Q8_0",
        "pool_sha256": "f".repeat(64),
        "release_sha256": "",
        "fit_sha256": "",
        "weights_sha256": weights_sha,
        "oracle_version": "oscal-oracle-v1",
        "oscal_schema_sha256s": {
            "ssp": OSCAL_SSP_SCHEMA_SHA256,
            "poam": OSCAL_POAM_SCHEMA_SHA256,
            "assessment_results": OSCAL_AR_SCHEMA_SHA256,
        },
        "accepted_doc_types": [
            "ssp_control_implementation",
            "poam_item",
            "assessment_finding"
        ],
        "passed": true,
        "gates": {
            "gate1_escapes": 0,
            "gate1_cases": 6000,
            "gate2_checked": total_emitted,
            "gate2_valid": total_emitted,
            "gate2_oracle_valid_bp": 10000,
            "gate3_per_doc_type": [
                {
                    "doc_type": "ssp_control_implementation",
                    "extractable": extractable_per_type,
                    "emitted": emitted_per_type,
                    "exact": emitted_per_type,
                    "coverage_bp": cov_per_type,
                },
                {
                    "doc_type": "poam_item",
                    "extractable": extractable_per_type,
                    "emitted": emitted_per_type,
                    "exact": emitted_per_type,
                    "coverage_bp": cov_per_type,
                },
                {
                    "doc_type": "assessment_finding",
                    "extractable": extractable_per_type,
                    "emitted": emitted_per_type,
                    "exact": emitted_per_type,
                    "coverage_bp": cov_per_type,
                }
            ],
            "gate3_extractable_total": total_extractable,
            "gate3_emitted": total_emitted,
            "gate3_exact": total_emitted,
            "gate3_coverage_bp": total_cov,
            "gate3_wilson_lb_bp": total_wilson,
            "gate4_negative_total": 102,
            "gate4_evaluated": 102,
            "gate4_unsafe_emissions": 0,
            "gate4_abstain_recall_bp": 10000,
            "gate5_cache_byte_identical": true,
            "gate5_cui_canary_clean": true,
        }
    });

    mutate(&mut release, &mut fit, &mut acceptance);

    let release_bytes = serde_json::to_vec_pretty(&release)?;
    fs::write(release_dir.join("release.json"), &release_bytes)?;
    let release_sha = sha256_hex(&release_bytes);
    fit["release_sha256"] = json!(release_sha);
    let fit_bytes = serde_json::to_vec_pretty(&fit)?;
    let fit_path = root.join("fit.json");
    fs::write(&fit_path, &fit_bytes)?;
    let fit_sha = sha256_hex(&fit_bytes);

    acceptance["release_sha256"] = json!(release_sha);
    acceptance["fit_sha256"] = json!(fit_sha);
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance)?;
    let acceptance_path = root.join("acceptance.json");
    fs::write(&acceptance_path, &acceptance_bytes)?;
    let pin = sha256_hex(&acceptance_bytes);

    Ok(FinanceBundle {
        root,
        release_dir,
        acceptance_path,
        fit_path,
        pin,
    })
}

#[test]
fn gov_oscal_v1_bundle_verifies_and_rejects_tampers() -> TestResult {
    let b = build_oscal_bundle("oscal-ok", |_, _, _| {})?;
    let verified = verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin)?;
    assert_eq!(verified.pack_kind(), PackKind::GovOscal);
    assert_eq!(verified.release().pack_id(), GOV_OSCAL_PACK_ID);
    assert!(verified.oscal_pack().is_some());
    assert!(verified.finance_pack().is_none());
    assert!(verified.sql_pack().is_none());
    let _ = fs::remove_dir_all(&b.root);

    // Non-exact emission (exact != emitted) fails closed even if Wilson LB would still pass.
    let b = build_oscal_bundle("oscal-nonexact", |_, _, acc| {
        acc["gates"]["gate3_per_doc_type"][0]["exact"] = json!(104);
        acc["gates"]["gate3_exact"] = json!(314);
        acc["gates"]["gate3_wilson_lb_bp"] = json!(wilson_lower_bound_bp(314, 315));
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("gate3_exact_mismatch"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    // Tampered Wilson LB fails closed.
    let b = build_oscal_bundle("oscal-wilson", |_, _, acc| {
        acc["gates"]["gate3_wilson_lb_bp"] = json!(9999);
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("gate3_wilson_mismatch"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    // Tampered catalog_sha256 in release.json fails closed.
    let b = build_oscal_bundle("oscal-cat", |rel, _, _| {
        rel["catalog_sha256"] = json!("0".repeat(64));
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("oscal_catalog_sha256_mismatch"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    // Gate 5 CUI canary failure fails closed.
    let b = build_oscal_bundle("oscal-cui", |_, _, acc| {
        acc["gates"]["gate5_cui_canary_clean"] = json!(false);
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("gate5_cui_canary_failed"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    // Gate 4 unsafe emission fails closed.
    let b = build_oscal_bundle("oscal-g4", |_, _, acc| {
        acc["gates"]["gate4_unsafe_emissions"] = json!(1);
    })?;
    assert!(matches!(
        verify_release(&b.release_dir, &b.acceptance_path, &b.fit_path, &b.pin),
        Err(RuntimeError::Verify("gate4_abstain_not_total"))
    ));
    let _ = fs::remove_dir_all(&b.root);

    Ok(())
}
