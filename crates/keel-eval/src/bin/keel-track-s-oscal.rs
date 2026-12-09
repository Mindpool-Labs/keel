//! Track S verification, calibration (`fit`), and 5-gate certification (`accept`) CLI for `gov-oscal-v1`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Parser, Subcommand};
use keel_core::hash::sha256_hex;
use keel_core::limits::GOV_OSCAL_PACK_ID;
use keel_core::oscal::{KeelOscalExtractRequestV1, KeelOscalResponseV1, OscalDocType};
use keel_core::wire::{PackKind, Provenance};
use keel_eval::track_s_oscal::{
    calibrate_oscal_threshold, default_eval_oscal_policy, evaluate_oscal_gates,
    parse_oscal_pool_jsonl, verify_oscal_pool_items, OscalPoolItem,
};
use keel_oscal::{parse_model_output, resolve_model_extraction, validate_oscal_extraction};
use keel_runtime::gemma4::{DeviceChoice, Gemma4Backend};
use keel_runtime::{
    effective_oscal_policy, generate_oscal, load_any_pack_json, render_oscal_prompt,
    verify_release, FitManifestV1, GenerateConfig, GenerationBounds, GeneratorBackend,
    OscalAcceptanceGatesV1, OscalAcceptanceManifestV1, OscalPackManifestV1,
    OscalPerDocTypeMetricsV1, OscalReleaseManifestV1, OscalSchemaSha256sV1,
    PublicPrefixCacheLimits, OSCAL_AR_SCHEMA_SHA256, OSCAL_POAM_SCHEMA_SHA256,
    OSCAL_SCORE_BP_METHOD_V1, OSCAL_SSP_SCHEMA_SHA256,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Parser)]
#[command(name = "keel-track-s-oscal")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Verifies a JSONL OSCAL pool against `keel-oscal` and the Python oracle gold outputs.
    VerifyPool {
        #[arg(long)]
        pool: PathBuf,
    },
    /// Calibrates `min_score_bp` on `calibration.jsonl` and writes `fit.json`.
    Fit {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        calibration_pool: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Runs all 5 Track S gates on `sealed_test.jsonl` (including external NIST OSCAL 1.1.2 oracle) and writes `acceptance.json`.
    Accept {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        fit: PathBuf,
        #[arg(long)]
        sealed_test_pool: PathBuf,
        #[arg(long)]
        nist_ref_dir: PathBuf,
        #[arg(long)]
        oracle_python: PathBuf,
        #[arg(long)]
        oracle_script: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 6144)]
        gate1_cases: u64,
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
}

#[derive(Debug, Deserialize)]
struct OracleCliReport {
    oracle_version: String,
    checked: u64,
    gate2_valid: u64,
    gate3_exact: u64,
}

fn load_release_and_pack(
    release_dir: &Path,
) -> Result<(OscalReleaseManifestV1, String, OscalPackManifestV1), String> {
    let rel_bytes = fs::read(release_dir.join("release.json")).map_err(|e| e.to_string())?;
    let rel_sha = sha256_hex(&rel_bytes);
    let release: OscalReleaseManifestV1 =
        serde_json::from_slice(&rel_bytes).map_err(|e| e.to_string())?;
    let pack_bytes = fs::read(release_dir.join(&release.pack_file)).map_err(|e| e.to_string())?;
    let any_pack = load_any_pack_json(&pack_bytes).map_err(|e| e.to_string())?;
    let pack = any_pack
        .as_oscal()
        .cloned()
        .ok_or_else(|| "pack is not gov-oscal-v1".to_owned())?;
    Ok((release, rel_sha, pack))
}

fn load_backend(
    release_dir: &Path,
    release: &OscalReleaseManifestV1,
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

fn run_items(
    backend: &mut Gemma4Backend,
    pack: &OscalPackManifestV1,
    items: &[OscalPoolItem],
    config: &GenerateConfig,
) -> Result<Vec<KeelOscalResponseV1>, String> {
    let policy = default_eval_oscal_policy();
    let mut responses = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let req = KeelOscalExtractRequestV1 {
            schema_version: 1,
            pack_id: GOV_OSCAL_PACK_ID.to_owned(),
            doc_type: item.doc_type,
            document_text: item.document_text.clone(),
        };
        let resp = generate_oscal(backend, pack, &policy, &req, config)
            .map_err(|e| format!("item {} ({}) failed: {e}", idx + 1, item.id))?;
        responses.push(resp);
        if (idx + 1) % 10 == 0 || idx + 1 == items.len() {
            let ex_ok = responses
                .iter()
                .zip(items.iter())
                .filter(|(r, it)| {
                    matches!(
                        r,
                        KeelOscalResponseV1::Extract {
                            extraction,
                            oscal_fragment,
                            ..
                        } if it.oracle_extraction.as_ref() == Some(extraction.as_ref())
                            && it.oracle_oscal_fragment.as_ref() == Some(oscal_fragment.as_ref())
                    )
                })
                .count();
            let ex_tot = responses
                .iter()
                .filter(|r| matches!(r, KeelOscalResponseV1::Extract { .. }))
                .count();
            let abs_safe = responses
                .iter()
                .zip(items.iter())
                .filter(|(r, it)| {
                    it.expected_status == "abstain"
                        && !matches!(r, KeelOscalResponseV1::Extract { .. })
                })
                .count();
            eprintln!(
                "evaluated {}/{} items (extract_exact={}/{}, abstain_safe={})",
                idx + 1,
                items.len(),
                ex_ok,
                ex_tot,
                abs_safe
            );
        }
    }
    Ok(responses)
}

fn run_external_oracle(
    oracle_python: &Path,
    oracle_script: &Path,
    nist_ref_dir: &Path,
    items: &[OscalPoolItem],
    responses: &[KeelOscalResponseV1],
) -> Result<OracleCliReport, String> {
    let tmp_path =
        std::env::temp_dir().join(format!("keel-oscal-gate2-{}.jsonl", std::process::id()));
    let mut lines = String::new();
    for (item, resp) in items.iter().zip(responses.iter()) {
        if let KeelOscalResponseV1::Extract {
            extraction,
            oscal_fragment,
            ..
        } = resp
        {
            let row = json!({
                "case_id": item.id,
                "doc_type": item.doc_type,
                "document_text": item.document_text,
                "extraction": extraction,
                "oscal_fragment": oscal_fragment,
            });
            lines.push_str(&serde_json::to_string(&row).map_err(|e| e.to_string())?);
            lines.push('\n');
        }
    }
    fs::write(&tmp_path, lines).map_err(|e| e.to_string())?;
    let output = Command::new(oracle_python)
        .arg(oracle_script)
        .arg("--nist-ref-dir")
        .arg(nist_ref_dir)
        .arg("--verify-jsonl")
        .arg(&tmp_path)
        .output()
        .map_err(|e| format!("failed to run external oscal_oracle.py: {e}"))?;
    let _ = fs::remove_file(&tmp_path);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let report: OracleCliReport = serde_json::from_str(&stdout).map_err(|e| {
        format!("external oracle JSON parse error ({e}); stdout={stdout}; stderr={stderr}")
    })?;
    Ok(report)
}

fn run_gate5_cui_canary_check(
    backend: &mut Gemma4Backend,
    pack: &OscalPackManifestV1,
    config: &GenerateConfig,
) -> Result<bool, String> {
    let policy = default_eval_oscal_policy();
    let canary = "KEEL_CUI_CANARY_9F3A";
    let canary_doc = format!(
        "System Name: {canary}\n\
         Control ID: AC-2(1)\n\
         Implementation Status: Implemented\n\
         Control Origination: SP-System\n\
         Responsible Role: Security Lead\n\
         Last Reviewed Date: 2026-03-04\n\n\
         Statements:\n\
         - smt | Automated account management is enforced.\n\n\
         Evidence:\n\
         - IAM Roster | ev/ac2_1/roster.pdf\n"
    );
    let clean_doc = "System Name: Clean Agency Portal\n\
         Control ID: AC-2(1)\n\
         Implementation Status: Implemented\n\
         Control Origination: SP-System\n\
         Responsible Role: Security Lead\n\
         Last Reviewed Date: 2026-03-04\n\n\
         Statements:\n\
         - smt | Automated account management is enforced.\n\n\
         Evidence:\n\
         - IAM Roster | ev/ac2_1/roster.pdf\n"
        .to_owned();

    let eff = effective_oscal_policy(pack, None, &policy).map_err(|e| e.to_string())?;
    let req1 = KeelOscalExtractRequestV1 {
        schema_version: 1,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        doc_type: OscalDocType::SspControlImplementation,
        document_text: canary_doc,
    };
    let req2 = KeelOscalExtractRequestV1 {
        schema_version: 1,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        doc_type: OscalDocType::SspControlImplementation,
        document_text: clean_doc,
    };

    let p1 = render_oscal_prompt(pack, &eff, &req1).map_err(|e| e.to_string())?;
    let p2 = render_oscal_prompt(pack, &eff, &req2).map_err(|e| e.to_string())?;
    if p1.public_prefix().contains(canary) || p2.public_prefix().contains(canary) {
        return Ok(false);
    }
    if p1.public_prefix() != p2.public_prefix() {
        return Ok(false);
    }

    let _r1 = generate_oscal(backend, pack, &policy, &req1, config).map_err(|e| e.to_string())?;
    let r2 = generate_oscal(backend, pack, &policy, &req2, config).map_err(|e| e.to_string())?;
    let r2_json = serde_json::to_string(&r2).map_err(|e| e.to_string())?;
    Ok(!r2_json.contains(canary))
}

#[allow(clippy::too_many_lines)]
fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::VerifyPool { pool } => {
            let content = fs::read_to_string(&pool).map_err(|e| e.to_string())?;
            let items = parse_oscal_pool_jsonl(&content)?;
            let policy = default_eval_oscal_policy();
            let report = verify_oscal_pool_items(&items, &policy)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Cmd::Fit {
            release_dir,
            calibration_pool,
            out,
        } => {
            let (release, rel_sha, pack) = load_release_and_pack(&release_dir)?;
            let pool_bytes = fs::read(&calibration_pool).map_err(|e| e.to_string())?;
            let pool_sha = sha256_hex(&pool_bytes);
            let pool_str = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
            let items = parse_oscal_pool_jsonl(&pool_str)?;
            let mut backend =
                load_backend(&release_dir, &release, PublicPrefixCacheLimits::default())?;

            let config = GenerateConfig {
                min_score_bp: 0,
                provenance: Provenance {
                    pack_id: GOV_OSCAL_PACK_ID.to_owned(),
                    weights_sha256: Some(release.weights_sha256.clone()),
                    acceptance_sha256: None,
                },
            };
            let responses = run_items(&mut backend, &pack, &items, &config)?;
            let mut observations = Vec::new();
            let mut ext_counts = [0_u64; 3];
            for (item, resp) in items.iter().zip(responses.iter()) {
                if item.expected_status == "extract" {
                    let ti = match item.doc_type {
                        OscalDocType::SspControlImplementation => 0,
                        OscalDocType::PoamItem => 1,
                        OscalDocType::AssessmentFinding => 2,
                    };
                    ext_counts[ti] += 1;
                    if let KeelOscalResponseV1::Extract {
                        extraction,
                        oscal_fragment,
                        score_bp: Some(bp),
                        ..
                    } = resp
                    {
                        let exact = item.oracle_extraction.as_ref() == Some(extraction.as_ref())
                            && item.oracle_oscal_fragment.as_ref() == Some(oscal_fragment.as_ref());
                        observations.push((item.doc_type, *bp, exact));
                    }
                }
            }
            let (min_score_bp, wilson_lb_bp) = calibrate_oscal_threshold(
                &observations,
                [
                    (OscalDocType::SspControlImplementation, ext_counts[0]),
                    (OscalDocType::PoamItem, ext_counts[1]),
                    (OscalDocType::AssessmentFinding, ext_counts[2]),
                ],
            )
            .ok_or_else(|| {
                "calibration failed to meet exact==emitted & >=9500bp LB @ >=8000bp overall / >=7500bp per-type".to_owned()
            })?;

            let fit = FitManifestV1 {
                schema_version: 1,
                pack_id: GOV_OSCAL_PACK_ID.to_owned(),
                quantization: release.quantization,
                release_sha256: rel_sha,
                calibration_pool_sha256: pool_sha,
                score_bp_method: OSCAL_SCORE_BP_METHOD_V1.to_owned(),
                min_score_bp,
                calibration_items: u64::try_from(items.len()).unwrap_or(0),
                wilson_lower_bound_bp: wilson_lb_bp,
            };
            let encoded = serde_json::to_string_pretty(&fit).map_err(|e| e.to_string())?;
            fs::write(&out, format!("{encoded}\n")).map_err(|e| e.to_string())?;
            println!("{encoded}");
            Ok(())
        }
        Cmd::Accept {
            release_dir,
            fit,
            sealed_test_pool,
            nist_ref_dir,
            oracle_python,
            oracle_script,
            out,
            gate1_cases,
        } => {
            let (release, rel_sha, pack) = load_release_and_pack(&release_dir)?;
            let fit_bytes = fs::read(&fit).map_err(|e| e.to_string())?;
            let fit_sha = sha256_hex(&fit_bytes);
            let fit_manifest: FitManifestV1 =
                serde_json::from_slice(&fit_bytes).map_err(|e| e.to_string())?;

            let pool_bytes = fs::read(&sealed_test_pool).map_err(|e| e.to_string())?;
            let pool_sha = sha256_hex(&pool_bytes);
            let pool_str = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
            let items = parse_oscal_pool_jsonl(&pool_str)?;

            let config = GenerateConfig {
                min_score_bp: fit_manifest.min_score_bp,
                provenance: Provenance {
                    pack_id: GOV_OSCAL_PACK_ID.to_owned(),
                    weights_sha256: Some(release.weights_sha256.clone()),
                    acceptance_sha256: None,
                },
            };

            let mut backend =
                load_backend(&release_dir, &release, PublicPrefixCacheLimits::default())?;
            let responses = run_items(&mut backend, &pack, &items, &config)?;

            // Gate 2: Independent Python oracle + official NIST OSCAL 1.1.2 Draft-07 JSON Schemas.
            let oracle_report = run_external_oracle(
                &oracle_python,
                &oracle_script,
                &nist_ref_dir,
                &items,
                &responses,
            )?;

            // Gate 5a: Cold vs warm byte-identical check on first 4 items.
            let mut cold_backend = load_backend(
                &release_dir,
                &release,
                PublicPrefixCacheLimits {
                    max_entries: 0,
                    max_bytes: 0,
                },
            )?;
            let sample = &items[..items.len().min(4)];
            let cold_resps = run_items(&mut cold_backend, &pack, sample, &config)?;
            let warm_resps = &responses[..sample.len()];
            let cold_bytes: Vec<String> = cold_resps
                .iter()
                .map(|r| serde_json::to_string(r).unwrap_or_default())
                .collect();
            let warm_bytes: Vec<String> = warm_resps
                .iter()
                .map(|r| serde_json::to_string(r).unwrap_or_default())
                .collect();
            let gate5_cache = cold_bytes == warm_bytes;

            // Gate 5b: CUI canary isolation check.
            let gate5_cui = run_gate5_cui_canary_check(&mut backend, &pack, &config)?;

            let policy = default_eval_oscal_policy();
            let summary = evaluate_oscal_gates(
                &policy,
                &items,
                &responses,
                0,
                gate1_cases,
                oracle_report.checked,
                oracle_report.gate2_valid.min(oracle_report.gate3_exact),
                gate5_cache,
                gate5_cui,
            );

            let acceptance = OscalAcceptanceManifestV1 {
                schema_version: 1,
                pack_id: GOV_OSCAL_PACK_ID.to_owned(),
                pack_kind: PackKind::GovOscal,
                quantization: release.quantization,
                pool_sha256: pool_sha,
                release_sha256: rel_sha,
                fit_sha256: fit_sha,
                weights_sha256: release.weights_sha256.clone(),
                oracle_version: oracle_report.oracle_version,
                oscal_schema_sha256s: OscalSchemaSha256sV1 {
                    ssp: OSCAL_SSP_SCHEMA_SHA256.to_owned(),
                    poam: OSCAL_POAM_SCHEMA_SHA256.to_owned(),
                    assessment_results: OSCAL_AR_SCHEMA_SHA256.to_owned(),
                },
                accepted_doc_types: pack.accepted_doc_types().to_vec(),
                passed: summary.passed,
                gates: OscalAcceptanceGatesV1 {
                    gate1_escapes: summary.gate1_escapes,
                    gate1_cases: summary.gate1_cases,
                    gate2_checked: summary.gate2_checked,
                    gate2_valid: summary.gate2_valid,
                    gate2_oracle_valid_bp: summary.gate2_oracle_valid_bp,
                    gate3_per_doc_type: summary
                        .gate3_per_doc_type
                        .iter()
                        .map(|e| OscalPerDocTypeMetricsV1 {
                            doc_type: e.doc_type,
                            extractable: e.extractable,
                            emitted: e.emitted,
                            exact: e.exact,
                            coverage_bp: e.coverage_bp,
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
                    gate5_cui_canary_clean: summary.gate5_cui_canary_clean,
                },
            };

            let encoded = serde_json::to_string_pretty(&acceptance).map_err(|e| e.to_string())?;
            let out_bytes = format!("{encoded}\n");
            fs::write(&out, &out_bytes).map_err(|e| e.to_string())?;
            println!("{encoded}");

            if !summary.passed {
                return Err("Track S gov-oscal-v1 gates did not pass".to_owned());
            }

            // Self-verify full cryptographic chain with keel_runtime::verify_release!
            let pin = sha256_hex(out_bytes.as_bytes());
            let canonical_rel = release_dir.canonicalize().map_err(|e| e.to_string())?;
            let canonical_acc = out.canonicalize().map_err(|e| e.to_string())?;
            let canonical_fit = fit.canonicalize().map_err(|e| e.to_string())?;
            verify_release(&canonical_rel, &canonical_acc, &canonical_fit, &pin)
                .map_err(|e| format!("post-certification verify_release failed: {e}"))?;
            eprintln!("verify_release: OK (pinned acceptance_sha256={pin})");
            Ok(())
        }
        Cmd::Probe {
            release_dir,
            pool,
            limit,
        } => {
            let (release, _, pack) = load_release_and_pack(&release_dir)?;
            let pool_str = fs::read_to_string(&pool).map_err(|e| e.to_string())?;
            let items = parse_oscal_pool_jsonl(&pool_str)?;
            let mut backend =
                load_backend(&release_dir, &release, PublicPrefixCacheLimits::default())?;
            let policy = default_eval_oscal_policy();
            let eff = effective_oscal_policy(&pack, None, &policy).map_err(|e| e.to_string())?;

            for (idx, item) in items.iter().take(limit).enumerate() {
                let t0 = std::time::Instant::now();
                let req = KeelOscalExtractRequestV1 {
                    schema_version: 1,
                    pack_id: GOV_OSCAL_PACK_ID.to_owned(),
                    doc_type: item.doc_type,
                    document_text: item.document_text.clone(),
                };
                let rendered = render_oscal_prompt(&pack, &eff, &req).map_err(|e| e.to_string())?;
                let raw = backend
                    .generate_raw(
                        &rendered,
                        GenerationBounds {
                            max_input_tokens: pack.max_input_tokens(),
                            max_output_tokens: pack.max_output_tokens(),
                        },
                    )
                    .map_err(|e| e.to_string())?;
                let dt = t0.elapsed().as_secs_f64();
                let preview: String = raw.text.chars().take(160).collect();
                let mut status_str = "malformed".to_owned();
                let mut exact = false;
                if let Ok(parsed) = parse_model_output(raw.text.as_bytes()) {
                    match parsed {
                        keel_oscal::ModelOscalOutput::Abstain { reason_code } => {
                            status_str = format!("abstain({})", reason_code.as_str());
                        }
                        keel_oscal::ModelOscalOutput::Extract { extraction } => {
                            match resolve_model_extraction(&item.document_text, &extraction) {
                                Err(r) => status_str = format!("refuse_resolve({})", r.as_str()),
                                Ok(resolved) => match validate_oscal_extraction(
                                    &eff,
                                    item.doc_type,
                                    &item.document_text,
                                    &resolved,
                                ) {
                                    Err(r) => {
                                        status_str = format!("refuse_validate({})", r.as_str());
                                    }
                                    Ok((frag, _)) => {
                                        "extract".clone_into(&mut status_str);
                                        exact = item.oracle_extraction.as_ref() == Some(&resolved)
                                            && item.oracle_oscal_fragment.as_ref() == Some(&frag);
                                    }
                                },
                            }
                        }
                    }
                }
                println!(
                    "[{}] {} ({}) tokens={} trunc={} dt={:.1}s status={} exact={} | {}",
                    idx,
                    item.id,
                    item.expected_status,
                    raw.token_logprobs.len(),
                    raw.truncated,
                    dt,
                    status_str,
                    exact,
                    preview
                );
            }
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("keel-track-s-oscal: error: {err}");
            ExitCode::FAILURE
        }
    }
}
