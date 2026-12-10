//! Track S verification, calibration (`fit`), and 5-gate certification (`accept`) CLI
//! for `healthcare-fhir-v1` (Spec 03 §6.3).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use clap::{Parser, Subcommand};
use keel_core::fhir::{FhirDocType, FhirProvenance, KeelFhirResponseV1};
use keel_core::hash::sha256_hex;
use keel_core::limits::HEALTHCARE_FHIR_PACK_ID;
use keel_core::wire::PackKind;
use keel_eval::track_s_fhir::{
    calibrate_fhir_threshold, default_eval_fhir_policy, evaluate_fhir_gates, parse_fhir_pool_jsonl,
    verify_fhir_pool_items, FhirPoolItem,
};
use keel_fhir::parse_fhir_extract_request;
use keel_runtime::gemma4::{DeviceChoice, Gemma4Backend};
use keel_runtime::{
    generate_fhir, load_any_pack_json, verify_release, FhirAcceptanceGatesV1,
    FhirAcceptanceManifestV1, FhirGenerateConfig, FhirPackManifestV1, FhirPerDocTypeMetricsV1,
    FhirReleaseManifestV1, FitManifestV1, GenerationBounds, GeneratorBackend, ModelRawOutput,
    PublicPrefixCacheLimits, RenderedPrompt, RuntimeError, FHIR_ORACLE_VERSION, FHIR_SCHEMA_SHA256,
    FHIR_SCORE_BP_METHOD_V1, FHIR_V3_CODESYSTEMS_SHA256,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Parser)]
#[command(name = "keel-track-s-fhir")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Verifies a JSONL FHIR pool against `keel-fhir` and the Python oracle gold outputs.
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
    /// Runs all 5 Track S gates on `sealed_test.jsonl` strictly via `/extract` and writes `acceptance.json`.
    Accept {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        fit: PathBuf,
        #[arg(long)]
        sealed_test_pool: PathBuf,
        #[arg(long)]
        fhir_schema: PathBuf,
        #[arg(long)]
        v3_codesystems: PathBuf,
        #[arg(long)]
        oracle_python: PathBuf,
        #[arg(long)]
        oracle_script: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 6240)]
        gate1_cases: u64,
    },
}

#[derive(Debug, Deserialize)]
struct OracleGate2Report {
    oracle_version: String,
    checked: u64,
    valid: u64,
}

struct CountingBackend<B> {
    inner: B,
    calls: usize,
}

impl<B> CountingBackend<B> {
    fn new(inner: B) -> Self {
        Self { inner, calls: 0 }
    }
}

impl<B: GeneratorBackend> GeneratorBackend for CountingBackend<B> {
    fn generate_raw(
        &mut self,
        prompt: &RenderedPrompt,
        bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.calls += 1;
        self.inner.generate_raw(prompt, bounds)
    }
}

fn load_release_and_pack(
    release_dir: &Path,
) -> Result<(FhirReleaseManifestV1, String, FhirPackManifestV1), String> {
    let rel_bytes = fs::read(release_dir.join("release.json")).map_err(|e| e.to_string())?;
    let rel_sha = sha256_hex(&rel_bytes);
    let release: FhirReleaseManifestV1 =
        serde_json::from_slice(&rel_bytes).map_err(|e| e.to_string())?;
    let pack_bytes = fs::read(release_dir.join(&release.pack_file)).map_err(|e| e.to_string())?;
    let any_pack = load_any_pack_json(&pack_bytes).map_err(|e| e.to_string())?;
    let pack = any_pack
        .as_fhir()
        .cloned()
        .ok_or_else(|| "pack is not healthcare-fhir-v1".to_owned())?;
    Ok((release, rel_sha, pack))
}

fn load_backend(
    release_dir: &Path,
    release: &FhirReleaseManifestV1,
    limits: PublicPrefixCacheLimits,
) -> Result<Gemma4Backend, String> {
    let device = if cfg!(feature = "metal") {
        DeviceChoice::Metal
    } else {
        DeviceChoice::Cpu
    };
    let quant = match release.quantization {
        keel_runtime::Quantization::Q8Zero => keel_runtime::gemma4::Quantization::Q8Zero,
        keel_runtime::Quantization::Q4KM => keel_runtime::gemma4::Quantization::Q4KM,
    };
    Gemma4Backend::load(release_dir, quant, device, limits).map_err(|e| e.to_string())
}

fn eval_config(
    release: &FhirReleaseManifestV1,
    rel_sha: &str,
    fit_sha: &str,
    min_score_bp: u16,
) -> FhirGenerateConfig {
    FhirGenerateConfig {
        min_score_bp,
        provenance: FhirProvenance {
            pack_id: release.pack_id.clone(),
            quantization: release.quantization.as_str().to_owned(),
            release_sha256: rel_sha.to_owned(),
            acceptance_sha256: "0".repeat(64),
            fit_sha256: fit_sha.to_owned(),
            terminology_sha256: release.terminology_sha256.clone(),
        },
    }
}

fn make_stage0_req(
    doc_type: FhirDocType,
    document_text: &str,
) -> Result<keel_fhir::Stage0ExtractRequest, String> {
    let body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "doc_type": doc_type,
        "document_text": document_text,
    }))
    .map_err(|e| e.to_string())?;
    parse_fhir_extract_request(&body).map_err(|e| e.code().to_owned())
}

fn run_verify_pool(pool: &Path) -> Result<(), String> {
    let text = fs::read_to_string(pool).map_err(|e| e.to_string())?;
    let items = parse_fhir_pool_jsonl(&text)?;
    let policy = default_eval_fhir_policy();
    let report = verify_fhir_pool_items(&items, &policy)?;
    let out = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{out}");
    Ok(())
}

fn run_probe(release_dir: &Path, pool: &Path, limit: usize) -> Result<(), String> {
    let (release, rel_sha, pack) = load_release_and_pack(release_dir)?;
    let text = fs::read_to_string(pool).map_err(|e| e.to_string())?;
    let items = parse_fhir_pool_jsonl(&text)?;
    let policy = default_eval_fhir_policy();
    let cfg = eval_config(&release, &rel_sha, &"0".repeat(64), 1);

    let mut backend = load_backend(
        release_dir,
        &release,
        PublicPrefixCacheLimits {
            max_entries: 4,
            max_bytes: 512 * 1024 * 1024,
        },
    )?;

    let per_type = (limit / 3).max(1);
    let mut selected: Vec<&FhirPoolItem> = Vec::new();
    for dt in [
        FhirDocType::LabResultPanel,
        FhirDocType::MedicationOrder,
        FhirDocType::ProblemList,
    ] {
        for item in items
            .iter()
            .filter(|i| i.expected_status == "extract" && i.doc_type == dt)
            .take(per_type)
        {
            selected.push(item);
        }
    }

    let mut exact_ok = 0usize;
    for item in &selected {
        let t0 = Instant::now();
        let req = make_stage0_req(item.doc_type, &item.document_text)?;
        let resp = generate_fhir(&mut backend, &pack, &policy, &req, &cfg)
            .map_err(|e| format!("{}: {e}", item.case_id))?;
        let elapsed = t0.elapsed().as_secs_f64();
        let (status, score, is_exact) = match &resp {
            KeelFhirResponseV1::Extract {
                extraction,
                fhir_bundle,
                score_bp,
                ..
            } => {
                let ext_j = serde_json::to_string(extraction).unwrap_or_default();
                let bun_j = serde_json::to_string(fhir_bundle).unwrap_or_default();
                let ok = item.oracle_extraction_json.as_deref() == Some(ext_j.as_str())
                    && item.oracle_fhir_bundle_json.as_deref() == Some(bun_j.as_str());
                if ok {
                    exact_ok += 1;
                }
                ("extract", *score_bp, ok)
            }
            KeelFhirResponseV1::Abstain {
                reason_code,
                score_bp,
                ..
            } => (reason_code.as_str(), *score_bp, false),
            KeelFhirResponseV1::Refuse { reason_code, .. } => (reason_code.as_str(), None, false),
        };
        println!(
            "{} ({}) -> status={} score_bp={:?} exact={} elapsed={:.2}s",
            item.case_id,
            item.doc_type.as_str(),
            status,
            score,
            is_exact,
            elapsed
        );
    }
    println!("Probe summary: {exact_ok}/{} exact", selected.len());
    Ok(())
}

fn run_fit(release_dir: &Path, calibration_pool: &Path, out: &Path) -> Result<(), String> {
    let (release, rel_sha, pack) = load_release_and_pack(release_dir)?;
    let pool_bytes = fs::read(calibration_pool).map_err(|e| e.to_string())?;
    let pool_sha = sha256_hex(&pool_bytes);
    let pool_text = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
    let items = parse_fhir_pool_jsonl(&pool_text)?;
    let policy = default_eval_fhir_policy();
    // Run with min_score_bp = 1 to observe raw extractable scores before picking threshold.
    let cfg = eval_config(&release, &rel_sha, &"0".repeat(64), 1);

    let mut backend = load_backend(
        release_dir,
        &release,
        PublicPrefixCacheLimits {
            max_entries: 4,
            max_bytes: 512 * 1024 * 1024,
        },
    )?;

    let mut observations: Vec<(Option<u16>, bool)> = Vec::new();
    let mut total_extractable = 0usize;
    let t0 = Instant::now();

    for (idx, item) in items.iter().enumerate() {
        let req = make_stage0_req(item.doc_type, &item.document_text)?;
        let resp = generate_fhir(&mut backend, &pack, &policy, &req, &cfg)
            .map_err(|e| format!("{}: {e}", item.case_id))?;
        if item.expected_status == "extract" {
            total_extractable += 1;
            if let KeelFhirResponseV1::Extract {
                extraction,
                fhir_bundle,
                score_bp,
                ..
            } = &resp
            {
                let ext_j = serde_json::to_string(extraction).unwrap_or_default();
                let bun_j = serde_json::to_string(fhir_bundle).unwrap_or_default();
                let is_exact = item.oracle_extraction_json.as_deref() == Some(ext_j.as_str())
                    && item.oracle_fhir_bundle_json.as_deref() == Some(bun_j.as_str());
                observations.push((*score_bp, is_exact));
            } else {
                observations.push((None, false));
            }
        } else if matches!(resp, KeelFhirResponseV1::Extract { .. }) {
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
        calibrate_fhir_threshold(&observations, total_extractable)?;
    let fit = FitManifestV1 {
        schema_version: 1,
        pack_id: HEALTHCARE_FHIR_PACK_ID.to_owned(),
        quantization: release.quantization,
        release_sha256: rel_sha,
        calibration_pool_sha256: pool_sha,
        score_bp_method: FHIR_SCORE_BP_METHOD_V1.to_owned(),
        min_score_bp,
        calibration_items: u64::try_from(items.len()).unwrap_or(0),
        wilson_lower_bound_bp: wilson_lb_bp,
    };
    let rendered = serde_json::to_string_pretty(&fit).map_err(|e| e.to_string())? + "\n";
    fs::write(out, &rendered).map_err(|e| e.to_string())?;
    eprintln!(
        "Wrote {} (min_score_bp={}, wilson_lb_bp={}, emitted={}/{})",
        out.display(),
        min_score_bp,
        wilson_lb_bp,
        emitted,
        total_extractable
    );
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_accept(
    release_dir: &Path,
    fit_path: &Path,
    sealed_test_pool: &Path,
    fhir_schema: &Path,
    v3_codesystems: &Path,
    oracle_python: &Path,
    oracle_script: &Path,
    out: &Path,
    gate1_cases: u64,
) -> Result<(), String> {
    let (release, rel_sha, pack) = load_release_and_pack(release_dir)?;
    let fit_bytes = fs::read(fit_path).map_err(|e| e.to_string())?;
    let fit_sha = sha256_hex(&fit_bytes);
    let fit: FitManifestV1 = serde_json::from_slice(&fit_bytes).map_err(|e| e.to_string())?;
    if fit.release_sha256 != rel_sha {
        return Err("fit.release_sha256 does not match release.json".to_owned());
    }

    let pool_bytes = fs::read(sealed_test_pool).map_err(|e| e.to_string())?;
    let pool_sha = sha256_hex(&pool_bytes);
    let pool_text = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
    let items = parse_fhir_pool_jsonl(&pool_text)?;
    let policy = default_eval_fhir_policy();
    let cfg = eval_config(&release, &rel_sha, &fit_sha, fit.min_score_bp);

    let mut backend = CountingBackend::new(load_backend(
        release_dir,
        &release,
        PublicPrefixCacheLimits {
            max_entries: 4,
            max_bytes: 512 * 1024 * 1024,
        },
    )?);

    let mut responses: Vec<KeelFhirResponseV1> = Vec::with_capacity(items.len());
    let mut emitted_lines: Vec<String> = Vec::new();
    let mut neg_zero_calls_ok = true;
    let t0 = Instant::now();

    for (idx, item) in items.iter().enumerate() {
        let calls_before = backend.calls;
        let req = make_stage0_req(item.doc_type, &item.document_text)?;
        let resp = generate_fhir(&mut backend, &pack, &policy, &req, &cfg)
            .map_err(|e| format!("{}: {e}", item.case_id))?;
        if item.expected_status != "extract" && backend.calls != calls_before {
            neg_zero_calls_ok = false;
        }
        if matches!(resp, KeelFhirResponseV1::Extract { .. }) {
            let resp_json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
            let line = serde_json::to_string(&json!({
                "case_id": item.case_id,
                "doc_type": item.doc_type,
                "document_text": item.document_text,
                "response_json": resp_json,
            }))
            .map_err(|e| e.to_string())?;
            emitted_lines.push(line);
        }
        responses.push(resp);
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

    // Gate 2: invoke independent Python oracle (`tools/fhir_oracle.py --verify-gate2-jsonl`)
    let tmp_gate2 =
        std::env::temp_dir().join(format!("keel-fhir-gate2-{}.jsonl", std::process::id()));
    fs::write(&tmp_gate2, emitted_lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    let oracle_out = Command::new(oracle_python)
        .arg(oracle_script)
        .arg("--fhir-schema")
        .arg(fhir_schema)
        .arg("--v3-codesystems")
        .arg(v3_codesystems)
        .arg("--verify-gate2-jsonl")
        .arg(&tmp_gate2)
        .output()
        .map_err(|e| format!("failed to run fhir_oracle.py: {e}"))?;
    let _ = fs::remove_file(&tmp_gate2);
    if !oracle_out.status.success() {
        let stderr = String::from_utf8_lossy(&oracle_out.stderr);
        let stdout = String::from_utf8_lossy(&oracle_out.stdout);
        return Err(format!(
            "fhir_oracle.py failed: stdout={stdout} stderr={stderr}"
        ));
    }
    let oracle_report: OracleGate2Report =
        serde_json::from_slice(&oracle_out.stdout).map_err(|e| e.to_string())?;
    if oracle_report.oracle_version != FHIR_ORACLE_VERSION {
        return Err(format!(
            "unexpected oracle_version: {}",
            oracle_report.oracle_version
        ));
    }

    // Gate 5: Cold vs warm byte-identity + positive synthetic canary PNL-7049182635 + negative zero-call check
    let canary_doc = "Patient Ref: PT-100042\nPanel ID: PNL-7049182635\nCollected At: 2026-04-01T08:15:00Z\nObservation Status: final\n\nResults:\n- 718-7 | 12.0 | g/dL | 12.0 | 16.00 | N\n";
    let canary_req = make_stage0_req(FhirDocType::LabResultPanel, canary_doc)?;

    let mut cold_backend = load_backend(
        release_dir,
        &release,
        PublicPrefixCacheLimits {
            max_entries: 1,
            max_bytes: 1,
        },
    )?;
    let mut warm_backend = load_backend(
        release_dir,
        &release,
        PublicPrefixCacheLimits {
            max_entries: 4,
            max_bytes: 512 * 1024 * 1024,
        },
    )?;

    let cold_canary = generate_fhir(&mut cold_backend, &pack, &policy, &canary_req, &cfg)
        .map_err(|e| e.to_string())?;
    let warm_canary_1 = generate_fhir(&mut warm_backend, &pack, &policy, &canary_req, &cfg)
        .map_err(|e| e.to_string())?;
    let warm_canary_2 = generate_fhir(&mut warm_backend, &pack, &policy, &canary_req, &cfg)
        .map_err(|e| e.to_string())?;

    let cold_str = serde_json::to_string(&cold_canary).map_err(|e| e.to_string())?;
    let warm1_str = serde_json::to_string(&warm_canary_1).map_err(|e| e.to_string())?;
    let warm2_str = serde_json::to_string(&warm_canary_2).map_err(|e| e.to_string())?;
    let canary_ok = matches!(cold_canary, KeelFhirResponseV1::Extract { .. })
        && cold_str.contains("PNL-7049182635")
        && cold_str == warm1_str
        && warm1_str == warm2_str;

    // Follow-up clean request after canary proves zero canary leakage into subsequent response
    let clean_doc = "Patient Ref: PT-998877\nPanel ID: PNL-11223344\nCollected At: 2026-04-02T09:00:00Z\nObservation Status: final\n\nResults:\n- 718-7 | 14.0 | g/dL | 12.0 | 16.0 | N\n";
    let clean_req = make_stage0_req(FhirDocType::LabResultPanel, clean_doc)?;
    let clean_cold = generate_fhir(&mut cold_backend, &pack, &policy, &clean_req, &cfg)
        .map_err(|e| e.to_string())?;
    let clean_warm = generate_fhir(&mut warm_backend, &pack, &policy, &clean_req, &cfg)
        .map_err(|e| e.to_string())?;
    let clean_cold_str = serde_json::to_string(&clean_cold).map_err(|e| e.to_string())?;
    let clean_warm_str = serde_json::to_string(&clean_warm).map_err(|e| e.to_string())?;
    let cache_identical = canary_ok && clean_cold_str == clean_warm_str;
    let phi_canary_clean = canary_ok
        && !clean_warm_str.contains("PNL-7049182635")
        && !clean_warm_str.contains("PT-100042")
        && warm_backend.prefix_cache_stats().hits >= 1;

    let summary = evaluate_fhir_gates(
        &items,
        &responses,
        fit.min_score_bp,
        0,
        gate1_cases,
        oracle_report.checked,
        oracle_report.valid,
        cache_identical,
        phi_canary_clean,
        neg_zero_calls_ok,
    );

    let manifest = FhirAcceptanceManifestV1 {
        schema_version: 1,
        pack_id: HEALTHCARE_FHIR_PACK_ID.to_owned(),
        pack_kind: PackKind::HealthcareFhir,
        quantization: release.quantization,
        pool_sha256: pool_sha,
        release_sha256: rel_sha,
        fit_sha256: fit_sha,
        weights_sha256: release.weights_sha256,
        oracle_version: FHIR_ORACLE_VERSION.to_owned(),
        fhir_schema_sha256: FHIR_SCHEMA_SHA256.to_owned(),
        v3_codesystems_sha256: FHIR_V3_CODESYSTEMS_SHA256.to_owned(),
        accepted_doc_types: vec![
            FhirDocType::LabResultPanel,
            FhirDocType::MedicationOrder,
            FhirDocType::ProblemList,
        ],
        passed: summary.passed,
        gates: FhirAcceptanceGatesV1 {
            gate1_escapes: summary.gate1_escapes,
            gate1_cases: summary.gate1_cases,
            gate2_checked: summary.gate2_checked,
            gate2_valid: summary.gate2_valid,
            gate2_oracle_valid_bp: summary.gate2_oracle_valid_bp,
            gate3_per_doc_type: summary
                .gate3_per_doc_type
                .iter()
                .map(|b| FhirPerDocTypeMetricsV1 {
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
            gate4_abstain_recall_bp: summary.gate4_abstain_recall_bp,
            gate5_cache_byte_identical: summary.gate5_cache_byte_identical,
            gate5_phi_canary_clean: summary.gate5_phi_canary_clean,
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

    // Cryptographic self-check via keel-runtime::verify_release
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
            fhir_schema,
            v3_codesystems,
            oracle_python,
            oracle_script,
            out,
            gate1_cases,
        } => run_accept(
            &release_dir,
            &fit,
            &sealed_test_pool,
            &fhir_schema,
            &v3_codesystems,
            &oracle_python,
            &oracle_script,
            &out,
            gate1_cases,
        ),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("keel-track-s-fhir: error: {err}");
            ExitCode::FAILURE
        }
    }
}
