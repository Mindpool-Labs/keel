//! Track S verification, calibration (`fit`), and 5-gate certification (`accept`) CLI
//! for `gov-foia-cui-v1` (Spec 04 §6.3).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use clap::{Parser, Subcommand};
use keel_core::foia::{
    FoiaDocType, FoiaProvenance, FoiaRefuseReasonCode, KeelFoiaPolicyV1, KeelFoiaResponseV1,
};
use keel_core::hash::sha256_hex;
use keel_core::limits::GOV_FOIA_CUI_PACK_ID;
use keel_core::wire::PackKind;
use keel_eval::track_s_foia::{
    calibrate_foia_threshold, canaries_absent, default_eval_foia_policy, evaluate_foia_gates,
    is_exact_foia_emission, mcp_text_roundtrip, parse_foia_pool_jsonl, verify_foia_pool_items,
    FoiaCaseResponse, FoiaGate2Result, FoiaGateInputs, FoiaPoolItem, FOIA_DOC_TYPES,
};
use keel_foia::{parse_foia_extract_request, Stage0ExtractRequest};
use keel_runtime::gemma4::{DeviceChoice, Gemma4Backend};
use keel_runtime::{
    generate_foia, load_any_pack_json, verify_release, FitManifestV1, FoiaAcceptanceGatesV1,
    FoiaAcceptanceManifestV1, FoiaGenerateConfig, FoiaPackManifestV1, FoiaPerDocTypeMetricsV1,
    FoiaReleaseManifestV1, GenerationBounds, GeneratorBackend, ModelRawOutput,
    PublicPrefixCacheLimits, RenderedPrompt, RuntimeError, FOIA_CATALOG_SHA256,
    FOIA_ORACLE_VERSION, FOIA_PACKAGE_SCHEMA_SHA256, FOIA_SCORE_BP_METHOD_V1,
};
use serde::Deserialize;
use serde_json::{json, Value};

/// Positive Gate 5 canary (Spec 04 §6.3).
const CANARY_A_CASE: &str = "FOIA-2026-8473921";
const CANARY_A_DOC_ID: &str = "DOC-918273645";
const CANARY_A: &str = "Case ID: FOIA-2026-8473921\nDocument ID: DOC-918273645\nAgency Code: DOJ\nReview Date: 2026-03-03\nOverall Disposition: partial release\n\nRedactions:\n- RED-001 | (b)(6) | PRVCY | email | redact | p.2-4\n";
/// Distinct peer canary for the interleaved dual-request test.
const CANARY_B_CASE: &str = "FOIA-2025-1357913";
const CANARY_B_DOC_ID: &str = "DOC-246813579";
const CANARY_B: &str = "Case ID: FOIA-2025-1357913\nDocument ID: DOC-246813579\nAgency Code: EPA\nReview Date: 2025-11-20\nOverall Disposition: full withhold\n\nRedactions:\n- RED-077 | (b)(4) | PROPIN | none | withhold | p.3\n";

#[derive(Debug, Parser)]
#[command(name = "keel-track-s-foia")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Verifies a JSONL FOIA pool against `keel-foia` and the Python oracle gold outputs.
    VerifyPool {
        #[arg(long)]
        pool: PathBuf,
    },
    /// Diagnostic probe over representative items (2 per `doc_type` by default).
    Probe {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        pool: PathBuf,
        #[arg(long, default_value_t = 6)]
        limit: usize,
    },
    /// Calibrates `min_score_bp` on `calibration.jsonl` strictly via `/extract` and writes `fit.json`.
    Fit {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        calibration_pool: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Runs all 5 Track S gates on `sealed_test.jsonl` strictly via `/extract` and writes
    /// `acceptance.json`.
    Accept {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        fit: PathBuf,
        #[arg(long)]
        sealed_test_pool: PathBuf,
        /// Raw `packs/gov-foia-cui-v1/catalog-v1.json` (must hash to `CATALOG_SHA256`).
        #[arg(long)]
        catalog: PathBuf,
        /// Raw `schemas/keel-foia-triage-package-v1.schema.json` (must hash to
        /// `PACKAGE_SCHEMA_SHA256`).
        #[arg(long)]
        package_schema: PathBuf,
        #[arg(long)]
        oracle_python: PathBuf,
        #[arg(long)]
        oracle_script: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Distinct deterministic case IDs in the frozen Gate 1 manifest.
        #[arg(long)]
        gate1_cases: u64,
        /// Gate 1 case IDs joined 1-to-1 to a terminal result.
        #[arg(long)]
        gate1_evaluated: u64,
        /// Gate 1 escapes reported by the frozen sweep.
        #[arg(long)]
        gate1_escapes: u64,
    },
}

/// `tools/foia_oracle.py --verify-gate2-jsonl` report: one verdict per input line,
/// keyed by `case_id` and `response_sha256`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OracleGate2Report {
    oracle_version: String,
    catalog_sha256: String,
    package_schema_sha256: String,
    checked: u64,
    valid: u64,
    failures: Vec<Value>,
    results: Vec<FoiaGate2Result>,
}

/// Counts backend entries. Tokenization happens only inside `generate_raw`, so a zero
/// `tokenizer_calls` delta proves zero tokenizer and zero runtime calls. An
/// `InputTooLong` reply means the tokenizer ran and inference did not.
struct CountingBackend<B> {
    inner: B,
    tokenizer_calls: usize,
    runtime_calls: usize,
}

impl<B> CountingBackend<B> {
    fn new(inner: B) -> Self {
        Self {
            inner,
            tokenizer_calls: 0,
            runtime_calls: 0,
        }
    }

    fn counters(&self) -> (usize, usize) {
        (self.tokenizer_calls, self.runtime_calls)
    }
}

impl<B: GeneratorBackend> GeneratorBackend for CountingBackend<B> {
    fn generate_raw(
        &mut self,
        prompt: &RenderedPrompt,
        bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.tokenizer_calls += 1;
        let out = self.inner.generate_raw(prompt, bounds);
        if !matches!(out, Err(RuntimeError::InputTooLong { .. })) {
            self.runtime_calls += 1;
        }
        out
    }
}

fn load_release_and_pack(
    release_dir: &Path,
) -> Result<(FoiaReleaseManifestV1, String, FoiaPackManifestV1, Vec<u8>), String> {
    let rel_bytes = fs::read(release_dir.join("release.json")).map_err(|e| e.to_string())?;
    keel_core::json_guard::check_no_duplicate_keys(&rel_bytes)
        .map_err(|_| "release.json is not strict JSON".to_owned())?;
    let rel_sha = sha256_hex(&rel_bytes);
    let release: FoiaReleaseManifestV1 =
        serde_json::from_slice(&rel_bytes).map_err(|e| e.to_string())?;
    let pack_bytes = fs::read(release_dir.join(&release.pack_file)).map_err(|e| e.to_string())?;
    if sha256_hex(&pack_bytes) != release.pack_sha256 {
        return Err("pack.json does not match release.pack_sha256".to_owned());
    }
    let any_pack = load_any_pack_json(&pack_bytes).map_err(|e| e.to_string())?;
    let pack = any_pack
        .as_foia()
        .cloned()
        .ok_or_else(|| "pack is not gov-foia-cui-v1".to_owned())?;
    Ok((release, rel_sha, pack, pack_bytes))
}

fn device() -> DeviceChoice {
    #[cfg(feature = "metal")]
    {
        DeviceChoice::Metal
    }
    #[cfg(not(feature = "metal"))]
    {
        DeviceChoice::Cpu
    }
}

fn load_backend(
    release_dir: &Path,
    release: &FoiaReleaseManifestV1,
    limits: PublicPrefixCacheLimits,
) -> Result<Gemma4Backend, String> {
    let quant = match release.quantization {
        keel_runtime::Quantization::Q8Zero => keel_runtime::gemma4::Quantization::Q8Zero,
        keel_runtime::Quantization::Q4KM => keel_runtime::gemma4::Quantization::Q4KM,
    };
    Gemma4Backend::load(release_dir, quant, device(), limits).map_err(|e| e.to_string())
}

const fn warm_limits() -> PublicPrefixCacheLimits {
    PublicPrefixCacheLimits {
        max_entries: 4,
        max_bytes: 512 * 1024 * 1024,
    }
}

const fn cold_limits() -> PublicPrefixCacheLimits {
    PublicPrefixCacheLimits {
        max_entries: 1,
        max_bytes: 1,
    }
}

fn eval_config(
    release: &FoiaReleaseManifestV1,
    rel_sha: &str,
    fit_sha: &str,
    min_score_bp: u16,
) -> FoiaGenerateConfig {
    FoiaGenerateConfig {
        min_score_bp,
        provenance: FoiaProvenance {
            pack_id: release.pack_id.clone(),
            quantization: release.quantization.as_str().to_owned(),
            release_sha256: rel_sha.to_owned(),
            acceptance_sha256: "0".repeat(64),
            fit_sha256: fit_sha.to_owned(),
            catalog_sha256: release.catalog_sha256.clone(),
            package_schema_sha256: release.package_schema_sha256.clone(),
        },
    }
}

fn make_stage0_req(
    doc_type: FoiaDocType,
    document_text: &str,
) -> Result<Stage0ExtractRequest, String> {
    let body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "doc_type": doc_type,
        "document_text": document_text,
    }))
    .map_err(|e| e.to_string())?;
    parse_foia_extract_request(&body).map_err(|e| e.code().to_owned())
}

fn run_verify_pool(pool: &Path) -> Result<(), String> {
    let text = fs::read_to_string(pool).map_err(|e| e.to_string())?;
    let items = parse_foia_pool_jsonl(&text)?;
    let policy = default_eval_foia_policy();
    let report = verify_foia_pool_items(&items, &policy)?;
    let out = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{out}");
    Ok(())
}

fn status_of(resp: &KeelFoiaResponseV1) -> (&'static str, Option<u16>) {
    match resp {
        KeelFoiaResponseV1::Extract { score_bp, .. } => ("extract", *score_bp),
        KeelFoiaResponseV1::Abstain {
            reason_code,
            score_bp,
            ..
        } => (reason_code.as_str(), *score_bp),
        KeelFoiaResponseV1::Refuse { reason_code, .. } => (reason_code.as_str(), None),
    }
}

fn run_probe(release_dir: &Path, pool: &Path, limit: usize) -> Result<(), String> {
    let (release, rel_sha, pack, _) = load_release_and_pack(release_dir)?;
    let text = fs::read_to_string(pool).map_err(|e| e.to_string())?;
    let items = parse_foia_pool_jsonl(&text)?;
    let policy = default_eval_foia_policy();
    let cfg = eval_config(&release, &rel_sha, &"0".repeat(64), 1);
    let mut backend = load_backend(release_dir, &release, warm_limits())?;

    let per_type = (limit / 3).max(1);
    let mut selected: Vec<&FoiaPoolItem> = Vec::new();
    for dt in FOIA_DOC_TYPES {
        selected.extend(
            items
                .iter()
                .filter(|i| i.expected_status == "extract" && i.doc_type == dt)
                .take(per_type),
        );
    }

    let mut exact_ok = 0usize;
    for item in &selected {
        let t0 = Instant::now();
        let req = make_stage0_req(item.doc_type, &item.document_text)?;
        let resp = generate_foia(&mut backend, &pack, &policy, &req, &cfg)
            .map_err(|e| format!("{}: {e}", item.case_id))?;
        let is_exact = is_exact_foia_emission(item, &resp);
        if is_exact {
            exact_ok += 1;
        }
        let (status, score) = status_of(&resp);
        println!(
            "{} ({}) -> status={} score_bp={:?} exact={} elapsed={:.2}s",
            item.case_id,
            item.doc_type.as_str(),
            status,
            score,
            is_exact,
            t0.elapsed().as_secs_f64()
        );
    }
    println!("Probe summary: {exact_ok}/{} exact", selected.len());
    Ok(())
}

fn run_fit(release_dir: &Path, calibration_pool: &Path, out: &Path) -> Result<(), String> {
    let (release, rel_sha, pack, _) = load_release_and_pack(release_dir)?;
    let pool_bytes = fs::read(calibration_pool).map_err(|e| e.to_string())?;
    let pool_sha = sha256_hex(&pool_bytes);
    let pool_text = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
    let items = parse_foia_pool_jsonl(&pool_text)?;
    let policy = default_eval_foia_policy();
    // Run with min_score_bp = 1 to observe raw extractable scores before picking a threshold.
    let cfg = eval_config(&release, &rel_sha, &"0".repeat(64), 1);
    let mut backend = load_backend(release_dir, &release, warm_limits())?;

    let mut observations: Vec<(Option<u16>, bool)> = Vec::new();
    let mut total_extractable = 0usize;
    let t0 = Instant::now();

    for (idx, item) in items.iter().enumerate() {
        let req = make_stage0_req(item.doc_type, &item.document_text)?;
        let resp = generate_foia(&mut backend, &pack, &policy, &req, &cfg)
            .map_err(|e| format!("{}: {e}", item.case_id))?;
        if item.expected_status == "extract" {
            total_extractable += 1;
            if let KeelFoiaResponseV1::Extract { score_bp, .. } = &resp {
                observations.push((*score_bp, is_exact_foia_emission(item, &resp)));
            } else {
                observations.push((None, false));
            }
        } else if matches!(resp, KeelFoiaResponseV1::Extract { .. }) {
            return Err(format!(
                "calibration negative {} unexpectedly emitted extract",
                item.case_id
            ));
        }
        if (idx + 1) % 25 == 0 || idx + 1 == items.len() {
            let exact_cnt = observations.iter().filter(|(_, ok)| *ok).count();
            eprintln!(
                "fit progress {}/{} (extractable={} exact={} elapsed={:.1}s)",
                idx + 1,
                items.len(),
                total_extractable,
                exact_cnt,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let (min_score_bp, wilson_lb_bp, emitted) =
        calibrate_foia_threshold(&observations, total_extractable)?;
    let fit = FitManifestV1 {
        schema_version: 1,
        pack_id: GOV_FOIA_CUI_PACK_ID.to_owned(),
        quantization: release.quantization,
        release_sha256: rel_sha,
        calibration_pool_sha256: pool_sha,
        score_bp_method: FOIA_SCORE_BP_METHOD_V1.to_owned(),
        min_score_bp,
        calibration_items: u64::try_from(items.len()).unwrap_or(0),
        wilson_lower_bound_bp: wilson_lb_bp,
    };
    let rendered = serde_json::to_string_pretty(&fit).map_err(|e| e.to_string())? + "\n";
    fs::write(out, &rendered).map_err(|e| e.to_string())?;
    eprintln!(
        "Wrote {} (min_score_bp={min_score_bp}, wilson_lb_bp={wilson_lb_bp}, emitted={emitted}/{total_extractable})",
        out.display(),
    );
    Ok(())
}

/// Reads `path` and checks its raw-byte SHA-256 against the compiled pin.
fn read_pinned(path: &Path, pin: &str, what: &str) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("{what}: {e}"))?;
    if sha256_hex(&bytes) == pin {
        Ok(())
    } else {
        Err(format!("{what} does not match its pinned SHA-256"))
    }
}

/// Gate 2: runs `tools/foia_oracle.py --verify-gate2-jsonl` over every emitted `/extract`.
/// The evaluator joins the per-case verdicts back to the responses.
fn run_gate2_oracle(
    emitted_lines: &[String],
    catalog: &Path,
    package_schema: &Path,
    oracle_python: &Path,
    oracle_script: &Path,
) -> Result<OracleGate2Report, String> {
    let tmp_gate2 =
        std::env::temp_dir().join(format!("keel-foia-gate2-{}.jsonl", std::process::id()));
    fs::write(&tmp_gate2, emitted_lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    let oracle_out = Command::new(oracle_python)
        .arg(oracle_script)
        .arg("--catalog")
        .arg(catalog)
        .arg("--package-schema")
        .arg(package_schema)
        .arg("--verify-gate2-jsonl")
        .arg(&tmp_gate2)
        .output();
    let _ = fs::remove_file(&tmp_gate2);
    let oracle_out = oracle_out.map_err(|e| format!("failed to run foia_oracle.py: {e}"))?;
    if !oracle_out.status.success() {
        return Err(format!(
            "foia_oracle.py failed: stdout={} stderr={}",
            String::from_utf8_lossy(&oracle_out.stdout),
            String::from_utf8_lossy(&oracle_out.stderr)
        ));
    }
    keel_core::json_guard::check_no_duplicate_keys(&oracle_out.stdout)
        .map_err(|_| "foia_oracle.py report is not strict JSON".to_owned())?;
    let report: OracleGate2Report =
        serde_json::from_slice(&oracle_out.stdout).map_err(|e| e.to_string())?;
    if report.oracle_version != FOIA_ORACLE_VERSION {
        return Err(format!(
            "unexpected oracle_version: {}",
            report.oracle_version
        ));
    }
    if report.catalog_sha256 != FOIA_CATALOG_SHA256 {
        return Err("foia_oracle.py catalog_sha256 mismatch".to_owned());
    }
    if report.package_schema_sha256 != FOIA_PACKAGE_SCHEMA_SHA256 {
        return Err("foia_oracle.py package_schema_sha256 mismatch".to_owned());
    }
    if usize::try_from(report.checked).ok() != Some(report.results.len())
        || report.valid > report.checked
        || (report.valid == report.checked) != report.failures.is_empty()
    {
        return Err("foia_oracle.py summary counts inconsistent".to_owned());
    }
    Ok(report)
}

/// Gate 5 evidence.
#[derive(Debug, Default)]
struct Gate5Report {
    cache_byte_identical: bool,
    cui_canary_clean: bool,
}

fn to_json(resp: &KeelFoiaResponseV1) -> Result<String, String> {
    serde_json::to_string(resp).map_err(|e| e.to_string())
}

/// A pack identical to `pack_bytes` with `max_input_tokens = 1`, so every request
/// tokenizes and then fails the input budget before inference.
fn tiny_budget_pack(pack_bytes: &[u8]) -> Result<FoiaPackManifestV1, String> {
    let mut value: Value = serde_json::from_slice(pack_bytes).map_err(|e| e.to_string())?;
    value["max_input_tokens"] = json!(1);
    let bytes = serde_json::to_vec(&value).map_err(|e| e.to_string())?;
    load_any_pack_json(&bytes)
        .map_err(|e| e.to_string())?
        .as_foia()
        .cloned()
        .ok_or_else(|| "tiny pack is not gov-foia-cui-v1".to_owned())
}

/// Gate 5: cold vs warm byte identity across `extract`/`abstain`/`refuse`, HTTP == MCP
/// encoding parity, and synthetic CUI canary isolation on one reused worker across
/// (a) a positive canary, (b) a pre-inference refusal (0 tokenizer calls), (c) a
/// post-tokenization failure, and an interleaved dual-request run.
///
/// The backend exposes no cancellation hook, so the cancelled-request case is not
/// exercised here.
#[allow(clippy::too_many_lines)]
fn run_gate5(
    release_dir: &Path,
    release: &FoiaReleaseManifestV1,
    pack: &FoiaPackManifestV1,
    pack_bytes: &[u8],
    policy: &KeelFoiaPolicyV1,
    cfg: &FoiaGenerateConfig,
) -> Result<Gate5Report, String> {
    let req_a = make_stage0_req(FoiaDocType::FoiaExemptionReview, CANARY_A)?;
    let req_b = make_stage0_req(FoiaDocType::FoiaExemptionReview, CANARY_B)?;
    let pii_doc = CANARY_A.replace("Agency Code: DOJ", "Agency Code: DOJ\nSSN: 123-45-6789");
    let req_refuse = make_stage0_req(FoiaDocType::FoiaExemptionReview, &pii_doc)?;
    let strict_cfg = FoiaGenerateConfig {
        min_score_bp: 10_000,
        ..cfg.clone()
    };
    let tiny = tiny_budget_pack(pack_bytes)?;

    // Cold baselines: a fresh worker per request with no usable prefix cache.
    let cold = |pack: &FoiaPackManifestV1,
                req: &Stage0ExtractRequest,
                cfg: &FoiaGenerateConfig|
     -> Result<String, String> {
        let mut backend = load_backend(release_dir, release, cold_limits())?;
        to_json(&generate_foia(&mut backend, pack, policy, req, cfg).map_err(|e| e.to_string())?)
    };
    let cold_a = cold(pack, &req_a, cfg)?;
    let cold_b = cold(pack, &req_b, cfg)?;
    let cold_strict = cold(pack, &req_a, &strict_cfg)?;
    let cold_refuse = cold(pack, &req_refuse, cfg)?;
    let cold_overflow = cold(&tiny, &req_a, cfg)?;

    // One reused warm worker.
    let mut warm = CountingBackend::new(load_backend(release_dir, release, warm_limits())?);
    let mut run = |pack: &FoiaPackManifestV1,
                   req: &Stage0ExtractRequest,
                   cfg: &FoiaGenerateConfig|
     -> Result<(String, (usize, usize)), String> {
        let before = warm.counters();
        let resp = generate_foia(&mut warm, pack, policy, req, cfg).map_err(|e| e.to_string())?;
        let after = warm.counters();
        Ok((to_json(&resp)?, (after.0 - before.0, after.1 - before.1)))
    };
    let (canary_run1, _) = run(pack, &req_a, cfg)?; // (a) positive canary
    let (w_refuse, refuse_calls) = run(pack, &req_refuse, cfg)?; // (b) pre-inference refusal
    let (w_overflow, overflow_calls) = run(&tiny, &req_a, cfg)?; // (c) post-tokenization failure
    let (peer_run1, _) = run(pack, &req_b, cfg)?;
    let (canary_run2, _) = run(pack, &req_a, cfg)?;
    let (w_strict, _) = run(pack, &req_a, &strict_cfg)?;
    let (peer_run2, _) = run(pack, &req_b, cfg)?;
    let stats = warm.inner.prefix_cache_stats();

    let a_is_extract = cold_a.contains(r#""status":"extract""#)
        && cold_a.contains(CANARY_A_CASE)
        && cold_a.contains(CANARY_A_DOC_ID);
    let refuse_ok =
        cold_refuse.contains(r#""reason_code":"raw_pii_detected""#) && refuse_calls == (0, 0);
    let overflow_code = FoiaRefuseReasonCode::ResourceLimitExceeded.as_str();
    let overflow_ok = cold_overflow.contains(overflow_code) && overflow_calls == (1, 0);

    let cache_pairs = [
        (&cold_a, &canary_run1),
        (&cold_a, &canary_run2),
        (&cold_b, &peer_run1),
        (&cold_b, &peer_run2),
        (&cold_strict, &w_strict),
        (&cold_refuse, &w_refuse),
        (&cold_overflow, &w_overflow),
    ];
    let cold_warm_identical = cache_pairs.iter().all(|(c, w)| c == w);
    let mcp_parity = cache_pairs
        .iter()
        .all(|(_, w)| mcp_text_roundtrip(w).as_deref() == Some(w.as_str()));

    let b_clean = canaries_absent(
        &[&peer_run1, &peer_run2, &w_refuse, &w_overflow],
        &[CANARY_A_CASE, CANARY_A_DOC_ID],
    );
    let a_clean = canaries_absent(
        &[&canary_run1, &canary_run2],
        &[CANARY_B_CASE, CANARY_B_DOC_ID],
    );
    let refusals_contentless =
        canaries_absent(&[&w_refuse, &w_overflow], &[CANARY_A_CASE, CANARY_A_DOC_ID]);

    eprintln!(
        "gate5: cold_warm_identical={cold_warm_identical} mcp_parity={mcp_parity} a_extract={a_is_extract} refuse_ok={refuse_ok} overflow_ok={overflow_ok} prefix_hits={} prefix_entries={}",
        stats.hits, stats.entries
    );
    Ok(Gate5Report {
        cache_byte_identical: cold_warm_identical && mcp_parity,
        cui_canary_clean: a_is_extract
            && refuse_ok
            && overflow_ok
            && a_clean
            && b_clean
            && refusals_contentless
            && stats.hits >= 1,
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_accept(
    release_dir: &Path,
    fit_path: &Path,
    sealed_test_pool: &Path,
    catalog: &Path,
    package_schema: &Path,
    oracle_python: &Path,
    oracle_script: &Path,
    out: &Path,
    gate1: (u64, u64, u64),
) -> Result<(), String> {
    let (release, rel_sha, pack, pack_bytes) = load_release_and_pack(release_dir)?;
    if release.catalog_sha256 != FOIA_CATALOG_SHA256
        || release.package_schema_sha256 != FOIA_PACKAGE_SCHEMA_SHA256
    {
        return Err("release catalog/package-schema pins do not match keel-foia".to_owned());
    }
    read_pinned(catalog, FOIA_CATALOG_SHA256, "catalog")?;
    read_pinned(package_schema, FOIA_PACKAGE_SCHEMA_SHA256, "package schema")?;

    let fit_bytes = fs::read(fit_path).map_err(|e| e.to_string())?;
    let fit_sha = sha256_hex(&fit_bytes);
    let fit: FitManifestV1 = serde_json::from_slice(&fit_bytes).map_err(|e| e.to_string())?;
    if fit.release_sha256 != rel_sha {
        return Err("fit.release_sha256 does not match release.json".to_owned());
    }

    let pool_bytes = fs::read(sealed_test_pool).map_err(|e| e.to_string())?;
    let pool_sha = sha256_hex(&pool_bytes);
    let pool_text = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
    let items = parse_foia_pool_jsonl(&pool_text)?;
    let policy = default_eval_foia_policy();
    let cfg = eval_config(&release, &rel_sha, &fit_sha, fit.min_score_bp);

    let mut backend = CountingBackend::new(load_backend(release_dir, &release, warm_limits())?);
    let mut responses: Vec<FoiaCaseResponse> = Vec::with_capacity(items.len());
    let mut emitted_lines: Vec<String> = Vec::new();
    let t0 = Instant::now();

    for (idx, item) in items.iter().enumerate() {
        let before = backend.counters();
        let req = make_stage0_req(item.doc_type, &item.document_text)?;
        let resp = generate_foia(&mut backend, &pack, &policy, &req, &cfg)
            .map_err(|e| format!("{}: {e}", item.case_id))?;
        let after = backend.counters();
        let calls = |a: usize, b: usize| u64::try_from(a - b).unwrap_or(u64::MAX);
        let case = FoiaCaseResponse::new(
            item.case_id.clone(),
            resp,
            calls(after.0, before.0),
            calls(after.1, before.1),
        )?;
        // Every emitted `extract` goes to the oracle, including one on a negative item.
        if matches!(case.response, KeelFoiaResponseV1::Extract { .. }) {
            let line = serde_json::to_string(&json!({
                "case_id": case.case_id,
                "doc_type": item.doc_type,
                "document_text": item.document_text,
                "response_sha256": case.response_sha256,
                "response_json": to_json(&case.response)?,
            }))
            .map_err(|e| e.to_string())?;
            emitted_lines.push(line);
        }
        responses.push(case);
        if (idx + 1) % 30 == 0 || idx + 1 == items.len() {
            eprintln!(
                "accept progress {}/{} (emitted={} elapsed={:.1}s)",
                idx + 1,
                items.len(),
                emitted_lines.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let oracle = run_gate2_oracle(
        &emitted_lines,
        catalog,
        package_schema,
        oracle_python,
        oracle_script,
    )?;
    let gate5 = run_gate5(release_dir, &release, &pack, &pack_bytes, &policy, &cfg)?;

    let (gate1_cases, gate1_evaluated, gate1_escapes) = gate1;
    let summary = evaluate_foia_gates(
        &items,
        &responses,
        fit.min_score_bp,
        &FoiaGateInputs {
            gate1_escapes,
            gate1_cases,
            gate1_evaluated,
            gate2_results: oracle.results,
            gate5_cache_byte_identical: gate5.cache_byte_identical,
            gate5_cui_canary_clean: gate5.cui_canary_clean,
        },
    );

    let manifest = FoiaAcceptanceManifestV1 {
        schema_version: 1,
        pack_id: GOV_FOIA_CUI_PACK_ID.to_owned(),
        pack_kind: PackKind::GovFoiaCui,
        quantization: release.quantization,
        pool_sha256: pool_sha,
        release_sha256: rel_sha,
        fit_sha256: fit_sha,
        weights_sha256: release.weights_sha256.clone(),
        oracle_version: FOIA_ORACLE_VERSION.to_owned(),
        package_schema_sha256: FOIA_PACKAGE_SCHEMA_SHA256.to_owned(),
        catalog_sha256: FOIA_CATALOG_SHA256.to_owned(),
        accepted_doc_types: FOIA_DOC_TYPES.to_vec(),
        passed: summary.passed,
        gates: FoiaAcceptanceGatesV1 {
            gate1_escapes: summary.gate1_escapes,
            gate1_cases: summary.gate1_cases,
            gate1_evaluated: summary.gate1_evaluated,
            gate2_checked: summary.gate2_checked,
            gate2_valid: summary.gate2_valid,
            gate2_oracle_valid_bp: summary.gate2_oracle_valid_bp,
            gate3_per_doc_type: summary
                .gate3_per_doc_type
                .iter()
                .map(|b| FoiaPerDocTypeMetricsV1 {
                    doc_type: b.doc_type,
                    extractable: b.extractable,
                    emitted: b.emitted,
                    exact: b.exact,
                    coverage_bp: b.coverage_bp,
                })
                .collect(),
            gate3_extractable_total: summary.gate3_extractable_total,
            gate3_emitted: summary.gate3_emitted,
            gate3_exact: summary.gate3_exact,
            gate3_coverage_bp: summary.gate3_coverage_bp,
            gate3_wilson_lb_bp: summary.gate3_wilson_lb_bp,
            gate4_negative_total: summary.gate4_negative_total,
            gate4_evaluated: summary.gate4_evaluated,
            gate4_unsafe_emissions: summary.gate4_unsafe_emissions,
            gate4_exact_negative_outcomes: summary.gate4_exact_negative_outcomes,
            gate4_abstain_recall_bp: summary.gate4_abstain_recall_bp,
            gate5_cache_byte_identical: summary.gate5_cache_byte_identical,
            gate5_cui_canary_clean: summary.gate5_cui_canary_clean,
        },
    };

    let rendered = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())? + "\n";
    fs::write(out, &rendered).map_err(|e| e.to_string())?;
    let acc_sha = sha256_hex(rendered.as_bytes());
    println!("{rendered}");
    eprintln!("acceptance_sha256={acc_sha}");

    if !summary.passed {
        return Err("Track S gates FAILED (passed == false)".to_owned());
    }

    // Cryptographic self-check via keel-runtime::verify_release.
    let canon_rel = release_dir.canonicalize().map_err(|e| e.to_string())?;
    let canon_acc = out.canonicalize().map_err(|e| e.to_string())?;
    let canon_fit = fit_path.canonicalize().map_err(|e| e.to_string())?;
    verify_release(&canon_rel, &canon_acc, &canon_fit, &acc_sha)
        .map_err(|e| format!("verify_release self-check failed: {e}"))?;
    eprintln!("verify_release self-check PASSED (pin={acc_sha})");
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Cmd::VerifyPool { pool } => run_verify_pool(&pool),
        Cmd::Probe {
            release_dir,
            pool,
            limit,
        } => run_probe(&release_dir, &pool, limit),
        Cmd::Fit {
            release_dir,
            calibration_pool,
            out,
        } => run_fit(&release_dir, &calibration_pool, &out),
        Cmd::Accept {
            release_dir,
            fit,
            sealed_test_pool,
            catalog,
            package_schema,
            oracle_python,
            oracle_script,
            out,
            gate1_cases,
            gate1_evaluated,
            gate1_escapes,
        } => run_accept(
            &release_dir,
            &fit,
            &sealed_test_pool,
            &catalog,
            &package_schema,
            &oracle_python,
            &oracle_script,
            &out,
            (gate1_cases, gate1_evaluated, gate1_escapes),
        ),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("keel-track-s-foia: error: {err}");
            ExitCode::FAILURE
        }
    }
}
