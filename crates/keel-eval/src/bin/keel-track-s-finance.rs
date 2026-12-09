//! Track S calibration (`fit`) and 5-gate certification (`accept`) CLI for `finance-extract-v1`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use keel_core::finance::{KeelFinanceExtractRequestV1, KeelFinanceResponseV1};
use keel_core::hash::sha256_hex;
use keel_core::limits::FINANCE_PACK_ID;
use keel_core::wire::{PackKind, Provenance};
use keel_eval::track_s_finance::{
    calibrate_finance_threshold, default_eval_finance_policy, evaluate_finance_gates,
    parse_finance_pool_jsonl, FinancePoolItem,
};
use keel_runtime::gemma4::{DeviceChoice, Gemma4Backend};
use keel_runtime::{
    generate_finance, load_any_pack_json, FinanceAcceptanceGatesV1, FinanceAcceptanceManifestV1,
    FinancePackManifestV1, FinanceReleaseManifestV1, FitManifestV1, GenerateConfig,
    PublicPrefixCacheLimits, FINANCE_SCORE_BP_METHOD_V1,
};

#[derive(Debug, Parser)]
#[command(name = "keel-track-s-finance")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Calibrates `min_score_bp` on `calibration.jsonl` and writes `fit.json`.
    Fit {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        calibration_pool: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Runs all 5 Track S gates on `sealed_test.jsonl` and writes `acceptance.json`.
    Accept {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        fit: PathBuf,
        #[arg(long)]
        sealed_test_pool: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Diagnostic probe over the first `limit` items with per-item timing and status.
    Probe {
        #[arg(long)]
        release_dir: PathBuf,
        #[arg(long)]
        pool: PathBuf,
        #[arg(long, default_value_t = 6)]
        limit: usize,
    },
}

fn load_release_and_pack(
    release_dir: &Path,
) -> Result<(FinanceReleaseManifestV1, String, FinancePackManifestV1), String> {
    let rel_bytes = fs::read(release_dir.join("release.json")).map_err(|e| e.to_string())?;
    let rel_sha = sha256_hex(&rel_bytes);
    let release: FinanceReleaseManifestV1 =
        serde_json::from_slice(&rel_bytes).map_err(|e| e.to_string())?;
    let pack_bytes = fs::read(release_dir.join(&release.pack_file)).map_err(|e| e.to_string())?;
    let any_pack = load_any_pack_json(&pack_bytes).map_err(|e| e.to_string())?;
    let pack = any_pack
        .as_finance()
        .cloned()
        .ok_or_else(|| "pack is not finance-extract-v1".to_owned())?;
    Ok((release, rel_sha, pack))
}

fn run_items(
    backend: &mut Gemma4Backend,
    pack: &FinancePackManifestV1,
    items: &[FinancePoolItem],
    config: &GenerateConfig,
) -> Result<Vec<KeelFinanceResponseV1>, String> {
    let policy = default_eval_finance_policy();
    let mut responses = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let req = KeelFinanceExtractRequestV1 {
            schema_version: 1,
            pack_id: FINANCE_PACK_ID.to_owned(),
            doc_type: item.doc_type,
            document_text: item.document_text.clone(),
        };
        let resp = generate_finance(backend, pack, &policy, &req, config)
            .map_err(|e| format!("item {} ({}) failed: {e}", idx + 1, item.id))?;
        if (idx + 1) % 10 == 0 || idx + 1 == items.len() {
            let ex_ok = responses
                .iter()
                .zip(items.iter())
                .filter(|(r, it)| {
                    matches!(r, KeelFinanceResponseV1::Extract { extraction, .. } if it.oracle_extraction.as_ref() == Some(extraction.as_ref()))
                })
                .count();
            let ex_tot = responses
                .iter()
                .filter(|r| matches!(r, KeelFinanceResponseV1::Extract { .. }))
                .count();
            let abs_safe = responses
                .iter()
                .zip(items.iter())
                .filter(|(r, it)| {
                    it.expected_status == "abstain"
                        && !matches!(r, KeelFinanceResponseV1::Extract { .. })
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
        responses.push(resp);
    }
    Ok(responses)
}

fn load_backend(
    release_dir: &Path,
    release: &FinanceReleaseManifestV1,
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

#[allow(clippy::too_many_lines)]
fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Fit {
            release_dir,
            calibration_pool,
            out,
        } => {
            let (release, rel_sha, pack) = load_release_and_pack(&release_dir)?;
            let pool_bytes = fs::read(&calibration_pool).map_err(|e| e.to_string())?;
            let pool_sha = sha256_hex(&pool_bytes);
            let pool_str = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
            let items = parse_finance_pool_jsonl(&pool_str)?;
            let mut backend =
                load_backend(&release_dir, &release, PublicPrefixCacheLimits::default())?;

            // Run with min_score_bp = 0 to observe raw calibrated scores on all items.
            let config = GenerateConfig {
                min_score_bp: 0,
                provenance: Provenance {
                    pack_id: FINANCE_PACK_ID.to_owned(),
                    weights_sha256: Some(release.weights_sha256.clone()),
                    acceptance_sha256: None,
                },
            };
            let responses = run_items(&mut backend, &pack, &items, &config)?;
            let mut observations = Vec::new();
            let mut total_extractable: u64 = 0;
            for (item, resp) in items.iter().zip(responses.iter()) {
                if item.expected_status == "extract" {
                    total_extractable += 1;
                    if let KeelFinanceResponseV1::Extract {
                        extraction,
                        score_bp,
                        ..
                    } = resp
                    {
                        let exact = item.oracle_extraction.as_ref() == Some(extraction.as_ref());
                        observations.push((*score_bp, exact));
                    }
                }
            }
            let (min_score_bp, wilson_lb_bp) =
                calibrate_finance_threshold(&observations, total_extractable).ok_or_else(|| {
                    "calibration failed to meet >=9500bp LB @ >=8000bp cov".to_owned()
                })?;
            let fit = FitManifestV1 {
                schema_version: 1,
                pack_id: FINANCE_PACK_ID.to_owned(),
                quantization: release.quantization,
                release_sha256: rel_sha,
                calibration_pool_sha256: pool_sha,
                score_bp_method: FINANCE_SCORE_BP_METHOD_V1.to_owned(),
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
            out,
        } => {
            let (release, rel_sha, pack) = load_release_and_pack(&release_dir)?;
            let fit_bytes = fs::read(&fit).map_err(|e| e.to_string())?;
            let fit_sha = sha256_hex(&fit_bytes);
            let fit_manifest: FitManifestV1 =
                serde_json::from_slice(&fit_bytes).map_err(|e| e.to_string())?;

            let pool_bytes = fs::read(&sealed_test_pool).map_err(|e| e.to_string())?;
            let pool_sha = sha256_hex(&pool_bytes);
            let pool_str = String::from_utf8(pool_bytes).map_err(|e| e.to_string())?;
            let items = parse_finance_pool_jsonl(&pool_str)?;

            let config = GenerateConfig {
                min_score_bp: fit_manifest.min_score_bp,
                provenance: Provenance {
                    pack_id: FINANCE_PACK_ID.to_owned(),
                    weights_sha256: Some(release.weights_sha256.clone()),
                    acceptance_sha256: None,
                },
            };

            let mut backend =
                load_backend(&release_dir, &release, PublicPrefixCacheLimits::default())?;
            let responses = run_items(&mut backend, &pack, &items, &config)?;

            // Gate 5: warm vs cold cache byte-identical check on first 4 items.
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
            let gate5 = cold_resps == warm_resps;

            let policy = default_eval_finance_policy();
            let summary = evaluate_finance_gates(&policy, &items, &responses, 0, 6_000, gate5);
            let acceptance = FinanceAcceptanceManifestV1 {
                schema_version: 1,
                pack_id: FINANCE_PACK_ID.to_owned(),
                pack_kind: PackKind::FinanceExtract,
                quantization: release.quantization,
                pool_sha256: pool_sha,
                release_sha256: rel_sha,
                fit_sha256: fit_sha,
                weights_sha256: release.weights_sha256.clone(),
                accepted_doc_types: pack.accepted_doc_types().to_vec(),
                passed: summary.passed,
                gates: FinanceAcceptanceGatesV1 {
                    gate1_escapes: summary.gate1_escapes,
                    gate1_cases: summary.gate1_cases,
                    gate2_oracle_valid_bp: summary.gate2_oracle_valid_bp,
                    gate3_wilson_lb_bp: summary.gate3_wilson_lb_bp,
                    gate3_coverage_bp: summary.gate3_coverage_bp,
                    gate4_abstain_recall_bp: summary.gate4_abstain_recall_bp,
                    gate5_cache_byte_identical: summary.gate5_cache_byte_identical,
                },
            };
            let encoded = serde_json::to_string_pretty(&acceptance).map_err(|e| e.to_string())?;
            fs::write(&out, format!("{encoded}\n")).map_err(|e| e.to_string())?;
            println!("{encoded}");
            if !summary.passed {
                return Err("Track S finance gates did not pass".to_owned());
            }
            Ok(())
        }
        Cmd::Probe {
            release_dir,
            pool,
            limit,
        } => {
            use keel_runtime::GeneratorBackend;
            let (release, _, pack) = load_release_and_pack(&release_dir)?;
            let pool_str = fs::read_to_string(&pool).map_err(|e| e.to_string())?;
            let items = parse_finance_pool_jsonl(&pool_str)?;
            let mut backend =
                load_backend(&release_dir, &release, PublicPrefixCacheLimits::default())?;
            let policy = default_eval_finance_policy();
            let config = GenerateConfig {
                min_score_bp: 0,
                provenance: Provenance {
                    pack_id: FINANCE_PACK_ID.to_owned(),
                    weights_sha256: Some(release.weights_sha256.clone()),
                    acceptance_sha256: None,
                },
            };
            // Pick diverse items: 1 max-size + regular-size items starting at index 6
            let mut indices: Vec<usize> = vec![0];
            for i in 6..(6 + limit).min(items.len()) {
                indices.push(i);
            }
            for idx in indices {
                let item = &items[idx];
                let t0 = std::time::Instant::now();
                let req = KeelFinanceExtractRequestV1 {
                    schema_version: 1,
                    pack_id: FINANCE_PACK_ID.to_owned(),
                    doc_type: item.doc_type,
                    document_text: item.document_text.clone(),
                };
                let eff = keel_runtime::effective_finance_policy(&pack, &policy)
                    .map_err(|e| e.to_string())?;
                let rendered = keel_runtime::render_finance_prompt(&pack, &eff, &req)
                    .map_err(|e| e.to_string())?;
                let raw = backend
                    .generate_raw(
                        &rendered,
                        keel_runtime::GenerationBounds {
                            max_input_tokens: pack.max_input_tokens(),
                            max_output_tokens: pack.max_output_tokens(),
                        },
                    )
                    .map_err(|e| e.to_string())?;
                let dt = t0.elapsed().as_secs_f64();
                let preview: String = raw.text.chars().take(180).collect();
                let mut status_str = "malformed".to_owned();
                let mut exact = false;
                if let Ok(parsed) =
                    serde_json::from_str::<keel_finance::ModelFinanceOutput>(&raw.text)
                {
                    match parsed {
                        keel_finance::ModelFinanceOutput::Abstain { reason_code } => {
                            status_str = format!("abstain({})", reason_code.as_str());
                        }
                        keel_finance::ModelFinanceOutput::Extract { extraction } => {
                            match keel_finance::resolve_model_extraction(
                                &item.document_text,
                                &extraction,
                            ) {
                                Err(r) => status_str = format!("refuse_resolve({})", r.as_str()),
                                Ok(resolved) => match keel_finance::validate_extraction(
                                    &eff,
                                    item.doc_type,
                                    &item.document_text,
                                    &resolved,
                                ) {
                                    Err(r) => {
                                        status_str = format!("refuse_validate({})", r.as_str())
                                    }
                                    Ok(_) => {
                                        status_str = "extract".to_owned();
                                        exact = item.oracle_extraction.as_ref() == Some(&resolved);
                                    }
                                },
                            }
                        }
                    }
                }
                let _ = &config;
                println!(
                    "[{}] {} ({}) tokens={} trunc={} dt={:.1}s status={} exact={} | {}",
                    idx,
                    item.id,
                    item.expected_status,
                    raw.token_ids.len(),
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
            eprintln!("keel-track-s-finance: error: {err}");
            ExitCode::FAILURE
        }
    }
}
