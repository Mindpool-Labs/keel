mod common;

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use keel_core::hash::sha256_hex;
use keel_runtime::{verify_release, Quantization, RuntimeError, VerifiedRelease};
use serde_json::{json, Value};

type TestResult = Result<(), Box<dyn Error>>;

const WEIGHTS: &[u8] = b"GGUF-fixture-weights";
const CONFIG: &[u8] = br#"{"model_type":"gemma4"}"#;
const TOKENIZER: &[u8] = br#"{"version":"1.0"}"#;
/// The calibration split. `fit.json` pins its digest.
const POOL: &[u8] = b"calibration-pool";
/// The sealed held-out test split. `acceptance.json` pins its digest. It must differ from `POOL`.
const SEALED_POOL: &[u8] = b"sealed-test-pool";
const PACK_ID: &str = "sql-warehouse-v1";
/// Placeholders that the fixture replaces with the real digest of the bytes it writes.
/// A test that sets a field to its own value keeps that value.
const PLACEHOLDER_RELEASE: &str = "@release";
const PLACEHOLDER_FIT: &str = "@fit";

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// One release bundle on disk. The directory is removed when the value drops.
struct Bundle {
    root: PathBuf,
    release_dir: PathBuf,
    acceptance: PathBuf,
    fit: PathBuf,
    pin: String,
}

impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl Bundle {
    fn verify(&self) -> Result<VerifiedRelease, RuntimeError> {
        verify_release(&self.release_dir, &self.acceptance, &self.fit, &self.pin)
    }

    /// The fixed code of the first failed rule. `"verified"` when nothing failed.
    fn code(&self) -> &'static str {
        match self.verify() {
            Ok(_) => "verified",
            Err(error) => error.code(),
        }
    }
}

fn scratch(tag: &str) -> Result<PathBuf, Box<dyn Error>> {
    let serial = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("keel-verify-{}-{serial}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    Ok(dir.canonicalize()?)
}

fn sha(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

fn substitute(doc: &mut Value, key: &str, placeholder: &str, actual: &str) {
    if doc[key] == placeholder {
        doc[key] = json!(actual);
    }
}

/// Writes a chain-consistent bundle. `edit` changes the three documents before
/// their digests are computed. A test that edits one field therefore fails on
/// that one rule and on no digest.
fn build_with<F>(
    tag: &str,
    weights: &[u8],
    pack: &[u8],
    colocate: bool,
    edit: F,
) -> Result<Bundle, Box<dyn Error>>
where
    F: FnOnce(&mut Value, &mut Value, &mut Value),
{
    let root = scratch(tag)?;
    let release_dir = root.join("release");
    fs::create_dir_all(&release_dir)?;
    fs::write(release_dir.join("model.gguf"), weights)?;
    fs::write(release_dir.join("config.json"), CONFIG)?;
    fs::write(release_dir.join("tokenizer.json"), TOKENIZER)?;
    fs::write(release_dir.join("pack.json"), pack)?;

    let mut release = json!({
        "schema_version": 1,
        "pack_id": PACK_ID,
        "quantization": "Q8_0",
        "base_model": "example/base-model",
        "base_model_revision": "rev-1",
        "license": "Apache-2.0",
        "keel_grammar_version": keel_grammar::KEEL_GRAMMAR_VERSION,
        "sqlparser_version": keel_grammar::SQLPARSER_VERSION,
        "weights_file": "model.gguf",
        "weights_sha256": sha(weights),
        "pack_file": "pack.json",
        "pack_sha256": sha(pack),
        "config_file": "config.json",
        "config_sha256": sha(CONFIG),
        "tokenizer_file": "tokenizer.json",
        "tokenizer_sha256": sha(TOKENIZER),
    });
    let mut fit = json!({
        "schema_version": 1,
        "pack_id": PACK_ID,
        "quantization": "Q8_0",
        "release_sha256": PLACEHOLDER_RELEASE,
        "calibration_pool_sha256": sha(POOL),
        "score_bp_method": "mean_token_logprob_exp_v1",
        "min_score_bp": 7200,
        "calibration_items": 512,
        "wilson_lower_bound_bp": 9600,
    });
    let mut acceptance = json!({
        "schema_version": 1,
        "pack_id": PACK_ID,
        "quantization": "Q8_0",
        "release_sha256": PLACEHOLDER_RELEASE,
        "fit_sha256": PLACEHOLDER_FIT,
        "pool_sha256": sha(SEALED_POOL),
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
    edit(&mut release, &mut fit, &mut acceptance);

    let release_bytes = serde_json::to_vec_pretty(&release)?;
    let release_sha = sha(&release_bytes);
    fs::write(release_dir.join("release.json"), &release_bytes)?;
    substitute(
        &mut fit,
        "release_sha256",
        PLACEHOLDER_RELEASE,
        &release_sha,
    );
    substitute(
        &mut acceptance,
        "release_sha256",
        PLACEHOLDER_RELEASE,
        &release_sha,
    );
    let fit_bytes = serde_json::to_vec_pretty(&fit)?;
    substitute(
        &mut acceptance,
        "fit_sha256",
        PLACEHOLDER_FIT,
        &sha(&fit_bytes),
    );
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance)?;
    let pin = sha(&acceptance_bytes);

    let (acceptance_path, fit_path) = if colocate {
        (
            release_dir.join("acceptance.json"),
            release_dir.join("fit.json"),
        )
    } else {
        (root.join("acceptance.json"), root.join("fit.json"))
    };
    fs::write(&acceptance_path, &acceptance_bytes)?;
    fs::write(&fit_path, &fit_bytes)?;
    Ok(Bundle {
        root,
        release_dir,
        acceptance: acceptance_path,
        fit: fit_path,
        pin,
    })
}

fn build<F>(tag: &str, colocate: bool, edit: F) -> Result<Bundle, Box<dyn Error>>
where
    F: FnOnce(&mut Value, &mut Value, &mut Value),
{
    let pack = fs::read(common::pack_path())?;
    build_with(tag, WEIGHTS, &pack, colocate, edit)
}

fn flip_byte(path: &Path, last: bool) -> TestResult {
    let mut bytes = fs::read(path)?;
    let at = if last { bytes.len() - 1 } else { 0 };
    bytes[at] ^= 0x01;
    fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn valid_bundle_passes_with_external_manifests() -> TestResult {
    let bundle = build("valid-external", false, |_, _, _| {})?;
    let verified = bundle.verify()?;

    assert_eq!(verified.acceptance_sha256(), bundle.pin);
    assert_eq!(verified.release().quantization(), Quantization::Q8Zero);
    assert_eq!(verified.pack().pack_id(), PACK_ID);
    assert_eq!(verified.weights_sha256(), sha(WEIGHTS));
    assert_eq!(verified.fit_sha256(), sha(&fs::read(&bundle.fit)?));
    assert_eq!(
        verified.release_sha256(),
        sha(&fs::read(bundle.release_dir.join("release.json"))?)
    );
    Ok(())
}

#[test]
fn valid_bundle_passes_with_co_located_manifests() -> TestResult {
    let bundle = build("valid-colocated", true, |_, _, _| {})?;
    assert_eq!(bundle.code(), "verified");
    Ok(())
}

#[test]
fn generate_config_carries_the_fit_threshold_and_pins() -> TestResult {
    let bundle = build("generate-config", false, |_, _, _| {})?;
    let verified = bundle.verify()?;
    let config = verified.to_generate_config();

    assert_eq!(config.min_score_bp, 7200);
    assert_eq!(config.provenance.pack_id, PACK_ID);
    assert_eq!(
        config.provenance.weights_sha256.as_deref(),
        Some(sha(WEIGHTS).as_str())
    );
    assert_eq!(
        config.provenance.acceptance_sha256.as_deref(),
        Some(bundle.pin.as_str())
    );
    Ok(())
}

#[test]
fn a_single_byte_change_in_any_artifact_fails_closed() -> TestResult {
    type PathOf = fn(&Bundle) -> PathBuf;
    let files: [(&str, PathOf); 7] = [
        ("acceptance", |b| b.acceptance.clone()),
        ("fit", |b| b.fit.clone()),
        ("release", |b| b.release_dir.join("release.json")),
        ("pack", |b| b.release_dir.join("pack.json")),
        ("config", |b| b.release_dir.join("config.json")),
        ("tokenizer", |b| b.release_dir.join("tokenizer.json")),
        ("weights", |b| b.release_dir.join("model.gguf")),
    ];
    for (name, path_of) in files {
        for last in [false, true] {
            let bundle = build(&format!("tamper-{name}-{last}"), false, |_, _, _| {})?;
            flip_byte(&path_of(&bundle), last)?;
            assert_ne!(bundle.code(), "verified", "{name} tamper was accepted");
        }
    }
    Ok(())
}

#[test]
fn a_co_located_acceptance_or_fit_tamper_fails_closed() -> TestResult {
    let bundle = build("tamper-colocated", true, |_, _, _| {})?;
    flip_byte(&bundle.acceptance, true)?;
    assert_ne!(bundle.code(), "verified");

    let bundle = build("tamper-colocated-fit", true, |_, _, _| {})?;
    flip_byte(&bundle.fit, true)?;
    assert_ne!(bundle.code(), "verified");
    Ok(())
}

#[test]
fn a_wrong_pin_fails_closed() -> TestResult {
    let bundle = build("wrong-pin", false, |_, _, _| {})?;
    let other = "0".repeat(64);
    let result = verify_release(&bundle.release_dir, &bundle.acceptance, &bundle.fit, &other);
    assert!(matches!(
        result,
        Err(RuntimeError::Verify("acceptance_pin_mismatch"))
    ));
    Ok(())
}

#[test]
fn a_malformed_pin_fails_before_any_read() -> TestResult {
    let bundle = build("bad-pin", false, |_, _, _| {})?;
    let upper = bundle.pin.to_uppercase();
    for pin in ["", "ABCDEF", upper.as_str()] {
        let result = verify_release(&bundle.release_dir, &bundle.acceptance, &bundle.fit, pin);
        assert!(matches!(
            result,
            Err(RuntimeError::Verify("pinned_sha256_invalid"))
        ));
    }
    Ok(())
}

#[test]
fn a_grammar_or_parser_version_mismatch_fails_closed() -> TestResult {
    let bundle = build("grammar", false, |rel, _, _| {
        rel["keel_grammar_version"] = json!("0.0.0");
    })?;
    assert_eq!(bundle.code(), "keel_grammar_version_mismatch");

    let bundle = build("sqlparser", false, |rel, _, _| {
        rel["sqlparser_version"] = json!("0.0.1");
    })?;
    assert_eq!(bundle.code(), "sqlparser_version_mismatch");
    Ok(())
}

#[test]
fn a_pack_or_quantization_or_license_mismatch_fails_closed() -> TestResult {
    let bundle = build("release-pack", false, |rel, _, _| {
        rel["pack_id"] = json!("other-pack");
    })?;
    assert_eq!(bundle.code(), "release_pack_mismatch");

    let bundle = build("release-quant", false, |rel, _, _| {
        rel["quantization"] = json!("Q4_K_M");
    })?;
    assert_eq!(bundle.code(), "release_quantization_mismatch");

    let bundle = build("release-license", false, |rel, _, _| {
        rel["license"] = json!("MIT");
    })?;
    assert_eq!(bundle.code(), "release_license_mismatch");
    Ok(())
}

#[test]
fn a_fit_mismatch_fails_closed() -> TestResult {
    let bundle = build("fit-pack", false, |_, fit, _| {
        fit["pack_id"] = json!("other-pack");
    })?;
    assert_eq!(bundle.code(), "fit_pack_mismatch");

    let bundle = build("fit-quant", false, |_, fit, _| {
        fit["quantization"] = json!("Q4_K_M");
    })?;
    assert_eq!(bundle.code(), "fit_quantization_mismatch");

    let bundle = build("fit-min", false, |_, fit, _| {
        fit["min_score_bp"] = json!(10001);
    })?;
    assert_eq!(bundle.code(), "fit_basis_points_out_of_range");

    let bundle = build("fit-items", false, |_, fit, _| {
        fit["calibration_items"] = json!(0);
    })?;
    assert_eq!(bundle.code(), "fit_calibration_items_empty");

    let bundle = build("fit-method", false, |_, fit, _| {
        fit["score_bp_method"] = json!("other_method");
    })?;
    assert_eq!(bundle.code(), "fit_score_method_unsupported");
    Ok(())
}

#[test]
fn a_digest_chain_break_fails_closed() -> TestResult {
    let bundle = build("chain-fit", false, |_, _, acc| {
        acc["fit_sha256"] = json!("e".repeat(64));
    })?;
    assert_eq!(bundle.code(), "fit_digest_mismatch");

    let bundle = build("chain-release", false, |_, _, acc| {
        acc["release_sha256"] = json!("f".repeat(64));
    })?;
    assert_eq!(bundle.code(), "fit_release_mismatch");
    Ok(())
}

#[test]
fn an_accepted_dialect_mismatch_fails_closed() -> TestResult {
    let bundle = build("dialect-unsupported", false, |_, _, acc| {
        acc["accepted_dialects"] = json!(["postgres"]);
    })?;
    assert_eq!(bundle.code(), "acceptance_dialect_unsupported");

    let bundle = build("dialect-dup", false, |_, _, acc| {
        acc["accepted_dialects"] = json!(["duckdb", "duckdb"]);
    })?;
    assert_eq!(bundle.code(), "acceptance_dialect_duplicate");

    let bundle = build("dialect-empty", false, |_, _, acc| {
        acc["accepted_dialects"] = json!([]);
    })?;
    assert_eq!(bundle.code(), "acceptance_dialects_empty");
    Ok(())
}

#[test]
fn a_failed_track_s_gate_fails_closed() -> TestResult {
    let cases: [(&str, Value, &str); 8] = [
        ("gate1_escapes", json!(1), "gate1_escapes_nonzero"),
        ("gate1_cases", json!(4999), "gate1_cases_below_floor"),
        (
            "gate2_plan_valid_bp",
            json!(9999),
            "gate2_plan_valid_not_total",
        ),
        (
            "gate3_wilson_lower_bp",
            json!(9499),
            "gate3_wilson_below_floor",
        ),
        (
            "gate3_coverage_bp",
            json!(7999),
            "gate3_coverage_below_floor",
        ),
        ("gate4_abstain_bp", json!(9499), "gate4_abstain_below_floor"),
        (
            "gate5_cache_byte_identical",
            json!(false),
            "gate5_cache_not_identical",
        ),
        ("passed", json!(false), "gates_not_passed"),
    ];
    for (field, value, code) in cases {
        let bundle = build(field, false, |_, _, acc| {
            acc["gates"][field] = value.clone();
        })?;
        assert_eq!(bundle.code(), code, "gate field {field}");
    }
    Ok(())
}

#[test]
fn unknown_fields_fail_closed_in_every_manifest() -> TestResult {
    let bundle = build("extra-release", false, |rel, _, _| {
        rel["extra"] = json!(1);
    })?;
    assert_eq!(bundle.code(), "release_json_invalid");

    let bundle = build("extra-fit", false, |_, fit, _| {
        fit["extra"] = json!(1);
    })?;
    assert_eq!(bundle.code(), "fit_json_invalid");

    let bundle = build("extra-acceptance", false, |_, _, acc| {
        acc["extra"] = json!(1);
    })?;
    assert_eq!(bundle.code(), "acceptance_json_invalid");

    let bundle = build("extra-gates", false, |_, _, acc| {
        acc["gates"]["extra"] = json!(1);
    })?;
    assert_eq!(bundle.code(), "acceptance_json_invalid");
    Ok(())
}

#[test]
fn an_unlisted_file_in_the_release_dir_fails_closed() -> TestResult {
    let bundle = build("unlisted", false, |_, _, _| {})?;
    fs::write(bundle.release_dir.join("stray.txt"), b"x")?;
    assert_eq!(bundle.code(), "release_dir_unlisted_file");
    Ok(())
}

#[test]
fn a_subdirectory_in_the_release_dir_fails_closed() -> TestResult {
    let bundle = build("subdir", false, |_, _, _| {})?;
    fs::create_dir(bundle.release_dir.join("sub"))?;
    assert_eq!(bundle.code(), "release_dir_unexpected_entry");
    Ok(())
}

#[test]
fn a_co_located_manifest_still_leaves_no_room_for_an_extra_file() -> TestResult {
    let bundle = build("colocated-extra", true, |_, _, _| {})?;
    fs::write(bundle.release_dir.join("extra.json"), b"{}")?;
    assert_eq!(bundle.code(), "release_dir_unlisted_file");
    Ok(())
}

#[test]
fn a_path_traversal_or_separator_in_an_artifact_name_fails_closed() -> TestResult {
    let bundle = build("traversal", false, |rel, _, _| {
        rel["weights_file"] = json!("../model.gguf");
    })?;
    assert_eq!(bundle.code(), "release_filename_unsafe");

    let bundle = build("separator", false, |rel, _, _| {
        rel["weights_file"] = json!("sub/model.gguf");
    })?;
    assert_eq!(bundle.code(), "release_filename_unsafe");

    let bundle = build("dot", false, |rel, _, _| {
        rel["pack_file"] = json!(".");
    })?;
    assert_eq!(bundle.code(), "release_filename_unsafe");
    Ok(())
}

#[test]
fn a_reserved_or_duplicate_artifact_name_fails_closed() -> TestResult {
    let bundle = build("reserved", false, |rel, _, _| {
        rel["weights_file"] = json!("release.json");
    })?;
    assert_eq!(bundle.code(), "release_filename_reserved");

    let bundle = build("duplicate", false, |rel, _, _| {
        rel["pack_file"] = json!("model.gguf");
    })?;
    assert_eq!(bundle.code(), "release_filename_duplicate");
    Ok(())
}

#[test]
fn an_empty_weights_file_fails_closed() -> TestResult {
    let pack = fs::read(common::pack_path())?;
    let bundle = build_with("empty-weights", b"", &pack, false, |_, _, _| {})?;
    assert_eq!(bundle.code(), "weights_empty");
    Ok(())
}

#[test]
fn a_parent_reference_in_the_release_dir_fails_closed() -> TestResult {
    let bundle = build("dotdot-dir", false, |_, _, _| {})?;
    let dotted = bundle.root.join("release").join("..").join("release");
    let result = verify_release(&dotted, &bundle.acceptance, &bundle.fit, &bundle.pin);
    assert!(matches!(
        result,
        Err(RuntimeError::Verify("release_dir_unsafe"))
    ));
    Ok(())
}

#[test]
fn a_parent_reference_in_the_acceptance_path_fails_closed() -> TestResult {
    let bundle = build("dotdot-acc", false, |_, _, _| {})?;
    let dotted = bundle
        .root
        .join("release")
        .join("..")
        .join("acceptance.json");
    let result = verify_release(&bundle.release_dir, &dotted, &bundle.fit, &bundle.pin);
    assert!(matches!(
        result,
        Err(RuntimeError::Verify("acceptance_unreadable"))
    ));
    Ok(())
}

#[cfg(unix)]
mod symlinks {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn a_symlinked_file_in_the_release_dir_fails_closed() -> TestResult {
        let bundle = build("link-entry", false, |_, _, _| {})?;
        symlink(
            bundle.release_dir.join("pack.json"),
            bundle.release_dir.join("alias.json"),
        )?;
        assert_eq!(bundle.code(), "release_dir_unexpected_entry");
        Ok(())
    }

    #[test]
    fn a_symlinked_artifact_fails_closed() -> TestResult {
        let bundle = build("link-weights", false, |_, _, _| {})?;
        let real = bundle.root.join("real.gguf");
        fs::rename(bundle.release_dir.join("model.gguf"), &real)?;
        symlink(&real, bundle.release_dir.join("model.gguf"))?;
        assert_eq!(bundle.code(), "release_dir_unexpected_entry");
        Ok(())
    }

    #[test]
    fn a_symlinked_acceptance_path_fails_closed() -> TestResult {
        let bundle = build("link-acc", false, |_, _, _| {})?;
        let link = bundle.root.join("acceptance-link.json");
        symlink(&bundle.acceptance, &link)?;
        let result = verify_release(&bundle.release_dir, &link, &bundle.fit, &bundle.pin);
        assert!(matches!(
            result,
            Err(RuntimeError::Verify("acceptance_unreadable"))
        ));
        Ok(())
    }

    #[test]
    fn a_symlinked_parent_of_the_release_dir_fails_closed() -> TestResult {
        let bundle = build("link-parent", false, |_, _, _| {})?;
        let alias = bundle.root.join("alias");
        symlink(&bundle.release_dir, &alias)?;
        let result = verify_release(&alias, &bundle.acceptance, &bundle.fit, &bundle.pin);
        assert!(matches!(
            result,
            Err(RuntimeError::Verify("release_dir_unsafe"))
        ));
        Ok(())
    }
}

#[test]
fn errors_never_name_a_path() -> TestResult {
    let bundle = build("no-path-leak", false, |rel, _, _| {
        rel["weights_file"] = json!("../secret-name.gguf");
    })?;
    let error = bundle.verify().err().ok_or("expected a failure")?;
    let text = error.to_string();
    let root = bundle.root.to_string_lossy();
    assert!(!text.contains(root.as_ref()));
    assert!(!text.contains("secret-name"));
    Ok(())
}

#[test]
fn a_calibration_pool_equal_to_the_sealed_pool_fails_closed() -> TestResult {
    let bundle = build("pool-equal", false, |_, fit, acc| {
        fit["calibration_pool_sha256"] = acc["pool_sha256"].clone();
    })?;
    assert_eq!(bundle.code(), "pool_split_not_disjoint");
    Ok(())
}

#[test]
fn a_pack_that_fails_the_loader_fails_closed() -> TestResult {
    let bundle = build_with("pack-invalid", WEIGHTS, b"{}", false, |_, _, _| {})?;
    assert_eq!(bundle.code(), "pack_invalid");
    Ok(())
}

#[test]
fn a_pack_id_that_differs_from_the_loaded_pack_fails_closed() -> TestResult {
    let bundle = build("pack-binding", false, |rel, fit, acc| {
        rel["pack_id"] = json!("other-pack");
        fit["pack_id"] = json!("other-pack");
        acc["pack_id"] = json!("other-pack");
    })?;
    assert_eq!(bundle.code(), "unsupported_pack_id");
    Ok(())
}

#[test]
fn gate_basis_points_accept_the_ceiling_and_reject_one_above() -> TestResult {
    let fields = [
        ("gate3_wilson_lower_bp", "gate3_wilson_out_of_range"),
        ("gate3_coverage_bp", "gate3_coverage_out_of_range"),
        ("gate4_abstain_bp", "gate4_abstain_out_of_range"),
    ];
    for (field, code) in fields {
        let bundle = build(&format!("{field}-max"), false, |_, _, acc| {
            acc["gates"][field] = json!(10000);
        })?;
        assert_eq!(bundle.code(), "verified", "{field} at 10000");

        let bundle = build(&format!("{field}-over"), false, |_, _, acc| {
            acc["gates"][field] = json!(10001);
        })?;
        assert_eq!(bundle.code(), code, "{field} at 10001");
    }
    Ok(())
}

#[test]
fn a_quantization_written_as_an_object_fails_closed() -> TestResult {
    let bundle = build("quant-object-rel", false, |rel, _, _| {
        rel["quantization"] = json!({"Q8_0": null});
    })?;
    assert_eq!(bundle.code(), "release_json_invalid");

    let bundle = build("quant-object-fit", false, |_, fit, _| {
        fit["quantization"] = json!({"Q8_0": null});
    })?;
    assert_eq!(bundle.code(), "fit_json_invalid");

    let bundle = build("quant-object-acc", false, |_, _, acc| {
        acc["quantization"] = json!({"Q8_0": null});
    })?;
    assert_eq!(bundle.code(), "acceptance_json_invalid");
    Ok(())
}

#[test]
fn an_external_manifest_name_inside_the_release_dir_is_unlisted() -> TestResult {
    for name in ["fit.json", "acceptance.json"] {
        let bundle = build(&format!("stray-{name}"), false, |_, _, _| {})?;
        fs::write(bundle.release_dir.join(name), b"{}")?;
        assert_eq!(bundle.code(), "release_dir_unlisted_file", "{name}");
    }
    Ok(())
}

#[cfg(feature = "checkpoint")]
mod load_after_verify {
    use super::*;
    use keel_runtime::gemma4::Gemma4Backend;
    use keel_runtime::PublicPrefixCacheLimits;

    /// The checkpoint message of the failed load. A load that succeeds is an error.
    fn load_error(bundle: &Bundle, verified: &VerifiedRelease) -> Result<String, Box<dyn Error>> {
        match Gemma4Backend::load_verified(
            &bundle.release_dir,
            verified,
            PublicPrefixCacheLimits::default(),
        ) {
            Ok(_) => Err("load accepted a file that changed after verification".into()),
            Err(error) => Ok(error.to_string()),
        }
    }

    #[test]
    fn a_changed_config_after_verify_fails_closed() -> TestResult {
        let bundle = build("load-config", false, |_, _, _| {})?;
        let verified = bundle.verify()?;
        flip_byte(&bundle.release_dir.join("config.json"), false)?;
        let message = load_error(&bundle, &verified)?;
        assert!(message.contains("config.json does not match"), "{message}");
        Ok(())
    }

    #[test]
    fn a_changed_tokenizer_after_verify_fails_closed() -> TestResult {
        let bundle = build("load-tokenizer", false, |_, _, _| {})?;
        let verified = bundle.verify()?;
        flip_byte(&bundle.release_dir.join("tokenizer.json"), true)?;
        let message = load_error(&bundle, &verified)?;
        assert!(
            message.contains("tokenizer.json does not match"),
            "{message}"
        );
        Ok(())
    }

    #[test]
    fn a_changed_weights_byte_after_verify_fails_the_streaming_check() -> TestResult {
        let bundle = build("load-weights", false, |_, _, _| {})?;
        let verified = bundle.verify()?;
        flip_byte(&bundle.release_dir.join("model.gguf"), false)?;
        let message = load_error(&bundle, &verified)?;
        assert!(message.contains("model.gguf does not match"), "{message}");
        Ok(())
    }

    #[test]
    fn a_grown_weights_file_after_verify_fails_the_streaming_check() -> TestResult {
        let bundle = build("load-grown", false, |_, _, _| {})?;
        let verified = bundle.verify()?;
        let mut grown = WEIGHTS.to_vec();
        grown.push(b'!');
        fs::write(bundle.release_dir.join("model.gguf"), grown)?;
        let message = load_error(&bundle, &verified)?;
        assert!(message.contains("model.gguf"), "{message}");
        Ok(())
    }
}
