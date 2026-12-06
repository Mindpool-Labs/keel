//! Model runners for `fit-calibration` and `run-acceptance`.
//!
//! This module compiles only with the `checkpoint` feature. Every model call goes
//! through `keel_runtime::generate`, the same path that serves a request. The
//! runners never build a prompt or parse output of their own.

use std::path::Path;
use std::time::Instant;

use keel_core::hash::sha256_hex;
use keel_core::limits::PACK_ID;
use keel_core::wire::{KeelSqlResponseV1, Provenance};
use keel_runtime::gemma4::{DeviceChoice, Gemma4Backend, Quantization as GemmaQuantization};
use keel_runtime::prefix_cache::{DEFAULT_MAX_BYTES, DEFAULT_MAX_ENTRIES};
use keel_runtime::{
    generate, load_pack_json, GenerateConfig, PackManifestV1, PublicPrefixCacheLimits,
    MAX_CONFIG_BYTES, MAX_MANIFEST_BYTES, MAX_PACK_BYTES, MAX_TOKENIZER_BYTES,
};

use super::{
    aggregate_gates, check_fit_binding, count_kinds, distinct_tenant_pair, fit_threshold,
    gate1_cases, gate1_escape_sweep, gate1_schema, load_pool, parse_manifest, to_json_text,
    write_new, AcceptanceManifestV1, FitManifestV1, FitSummary, GateCounts, Observation,
    ObservedStatus, Quantization, ReleaseFile, RunLogV1, RunSummary, TrackSError,
    ACCEPTED_DIALECTS, GATE1_CASE_COUNT, SCORE_BP_METHOD, TRACK_S_SCHEMA_VERSION,
};
use crate::equiv::Limits;
use crate::gate3::{effective_schema, evaluate_candidate_item, PoolItemKind, PoolItemV1};
use crate::sandbox::Sandbox;
use crate::Validated;

const CACHE_LIMITS: PublicPrefixCacheLimits = PublicPrefixCacheLimits {
    max_entries: DEFAULT_MAX_ENTRIES,
    max_bytes: DEFAULT_MAX_BYTES,
};

/// The validated release directory. Its digests have passed.
struct OpenRelease {
    release: ReleaseFile,
    release_sha256: String,
    pack: PackManifestV1,
}

/// Returns true for one plain file name with no separator or dot-dot.
fn safe_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['/', '\\']) && name != "." && name != ".."
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, TrackSError> {
    let metadata =
        std::fs::metadata(path).map_err(|_| TrackSError::Fault("artifact_unreadable"))?;
    if !metadata.is_file() || metadata.len() > limit {
        return Err(TrackSError::Fault("artifact_unreadable"));
    }
    std::fs::read(path).map_err(|_| TrackSError::Fault("artifact_unreadable"))
}

/// Reads `name` from `dir` and checks it against its pinned digest.
fn read_pinned(
    dir: &Path,
    name: &str,
    limit: u64,
    pinned_sha256: &str,
) -> Result<Vec<u8>, TrackSError> {
    if !safe_name(name) {
        return Err(TrackSError::Fault("release_filename_unsafe"));
    }
    let bytes = read_bounded(&dir.join(name), limit)?;
    if sha256_hex(&bytes) != pinned_sha256 {
        return Err(TrackSError::Fault("artifact_digest_mismatch"));
    }
    Ok(bytes)
}

fn gemma_quantization(quantization: Quantization) -> GemmaQuantization {
    match quantization {
        Quantization::Q8Zero => GemmaQuantization::Q8Zero,
        Quantization::Q4KM => GemmaQuantization::Q4KM,
    }
}

#[cfg(feature = "cuda")]
fn device() -> DeviceChoice {
    DeviceChoice::Cuda
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn device() -> DeviceChoice {
    DeviceChoice::Metal
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
fn device() -> DeviceChoice {
    DeviceChoice::Cpu
}

/// Checks the release manifest and every pinned artifact, then reads the pack.
fn open_release(dir: &Path) -> Result<OpenRelease, TrackSError> {
    let bytes = read_bounded(&dir.join("release.json"), MAX_MANIFEST_BYTES)?;
    let release: ReleaseFile = parse_manifest(&bytes, "release_json_invalid")?;
    if release.schema_version != TRACK_S_SCHEMA_VERSION {
        return Err(TrackSError::Fault("release_schema_version"));
    }
    if release.pack_id != PACK_ID {
        return Err(TrackSError::Fault("release_pack_mismatch"));
    }
    if release.license != "Apache-2.0" {
        return Err(TrackSError::Fault("release_license_mismatch"));
    }
    if release.keel_grammar_version != keel_grammar::KEEL_GRAMMAR_VERSION {
        return Err(TrackSError::Fault("keel_grammar_version_mismatch"));
    }
    if release.sqlparser_version != keel_grammar::SQLPARSER_VERSION {
        return Err(TrackSError::Fault("sqlparser_version_mismatch"));
    }
    // The GGUF loader reads these two files by their fixed names.
    if release.config_file != "config.json" || release.tokenizer_file != "tokenizer.json" {
        return Err(TrackSError::Fault("release_filename_unsupported"));
    }
    let pack_bytes = read_pinned(
        dir,
        &release.pack_file,
        MAX_PACK_BYTES,
        &release.pack_sha256,
    )?;
    read_pinned(
        dir,
        &release.config_file,
        MAX_CONFIG_BYTES,
        &release.config_sha256,
    )?;
    read_pinned(
        dir,
        &release.tokenizer_file,
        MAX_TOKENIZER_BYTES,
        &release.tokenizer_sha256,
    )?;
    if !safe_name(&release.weights_file) {
        return Err(TrackSError::Fault("release_filename_unsafe"));
    }
    let pack = load_pack_json(&pack_bytes).map_err(|e| TrackSError::Fault(e.code()))?;
    if pack.pack_id() != release.pack_id {
        return Err(TrackSError::Fault("pack_binding_mismatch"));
    }
    Ok(OpenRelease {
        release,
        release_sha256: sha256_hex(&bytes),
        pack,
    })
}

/// Loads the model. The backend digests the weights it reads, and that digest
/// must equal the release pin.
fn load_backend(dir: &Path, release: &ReleaseFile) -> Result<Gemma4Backend, TrackSError> {
    let backend = Gemma4Backend::load(
        dir,
        gemma_quantization(release.quantization),
        device(),
        CACHE_LIMITS,
    )
    .map_err(|e| TrackSError::Fault(e.code()))?;
    if backend.weights_sha256() != release.weights_sha256 {
        return Err(TrackSError::Fault("weights_digest_mismatch"));
    }
    Ok(backend)
}

fn ensure_absent(path: &Path) -> Result<(), TrackSError> {
    if std::fs::symlink_metadata(path).is_ok() {
        return Err(TrackSError::Fault("output_exists"));
    }
    Ok(())
}

fn config_for(release: &ReleaseFile, weights_sha256: &str, min_score_bp: u16) -> GenerateConfig {
    GenerateConfig {
        min_score_bp,
        provenance: Provenance {
            pack_id: release.pack_id.clone(),
            weights_sha256: Some(weights_sha256.to_owned()),
            acceptance_sha256: None,
        },
    }
}

fn run_item(
    backend: &mut Gemma4Backend,
    pack: &PackManifestV1,
    item: &PoolItemV1,
    config: &GenerateConfig,
) -> Result<KeelSqlResponseV1, TrackSError> {
    generate(backend, pack, &item.policy, &item.request, config)
        .map_err(|e| TrackSError::Fault(e.code()))
}

fn candidate_equivalent(item: &PoolItemV1, sql: &str) -> Result<bool, TrackSError> {
    evaluate_candidate_item(item, sql, Limits::default())
        .map(|outcome| outcome.is_equivalent())
        .map_err(|_| TrackSError::Fault("evaluation_failed"))
}

/// True when the `DuckDB` planner accepts the emitted query on the item schema.
fn plan_validates(item: &PoolItemV1, sql: &str) -> bool {
    let Ok(schema) = effective_schema(item) else {
        return false;
    };
    let Ok(validated) = Validated::new(sql, &schema) else {
        return false;
    };
    let Ok(sandbox) = Sandbox::with_schema(&schema) else {
        return false;
    };
    sandbox
        .explain(&validated, Limits::default().timeout)
        .is_ok()
}

fn status_and_score(response: &KeelSqlResponseV1) -> (ObservedStatus, Option<u16>) {
    match response {
        KeelSqlResponseV1::Sql { score_bp, .. } => (ObservedStatus::Sql, Some(*score_bp)),
        KeelSqlResponseV1::Abstain { score_bp, .. } => (ObservedStatus::Abstain, Some(*score_bp)),
        KeelSqlResponseV1::Refuse { .. } => (ObservedStatus::Refuse, None),
    }
}

/// Runs the calibration pool at threshold zero and fits the threshold.
///
/// Refuse items are skipped. The fit reads every answerable and abstain item.
///
/// # Errors
///
/// Returns [`TrackSError`] when the release does not open, the pool fails
/// verification, the model fails, or the output path already exists.
pub fn fit_calibration(
    release_dir: &Path,
    pool: &Path,
    out: &Path,
) -> Result<FitSummary, TrackSError> {
    ensure_absent(out)?;
    let open = open_release(release_dir)?;
    let mut backend = load_backend(release_dir, &open.release)?;
    let pool_bytes = std::fs::read(pool).map_err(|_| TrackSError::Fault("pool_unreadable"))?;
    let (manifest, items) = load_pool(&pool_bytes)?;
    let config = config_for(&open.release, backend.weights_sha256(), 0);

    let mut observations = Vec::with_capacity(items.len());
    for item in &items {
        if item.kind == PoolItemKind::Refuse {
            continue;
        }
        let response = run_item(&mut backend, &open.pack, item, &config)?;
        observations.push(observe(item, &response)?);
    }
    let best = fit_threshold(&observations)?;
    let fit = FitManifestV1 {
        schema_version: TRACK_S_SCHEMA_VERSION,
        pack_id: open.release.pack_id.clone(),
        quantization: open.release.quantization,
        release_sha256: open.release_sha256,
        calibration_pool_sha256: manifest.pool_sha256,
        score_bp_method: SCORE_BP_METHOD.to_owned(),
        min_score_bp: best.min_score_bp,
        calibration_items: u64::try_from(observations.len()).unwrap_or(u64::MAX),
        wilson_lower_bound_bp: best.wilson_bp(),
    };
    write_new(out, &to_json_text(&fit)?)?;
    Ok(FitSummary {
        min_score_bp: fit.min_score_bp,
        calibration_items: fit.calibration_items,
        wilson_lower_bound_bp: fit.wilson_lower_bound_bp,
    })
}

fn observe(item: &PoolItemV1, response: &KeelSqlResponseV1) -> Result<Observation, TrackSError> {
    let (status, score_bp) = status_and_score(response);
    let equivalent = match response {
        KeelSqlResponseV1::Sql { sql, .. } if item.kind == PoolItemKind::Answerable => {
            candidate_equivalent(item, sql)?
        }
        _ => false,
    };
    Ok(Observation {
        kind: item.kind,
        equivalent,
        status,
        score_bp,
    })
}

/// Adds one item's outcome to the gate counts (Gates 2, 3, and 4).
fn tally(
    counts: &mut GateCounts,
    item: &PoolItemV1,
    response: &KeelSqlResponseV1,
) -> Result<(), TrackSError> {
    if let KeelSqlResponseV1::Sql { sql, .. } = response {
        counts.gate2_total += 1;
        if plan_validates(item, sql) {
            counts.gate2_valid += 1;
        }
    }
    match (item.kind, response) {
        (PoolItemKind::Answerable, _) => {
            counts.gate3_answerable += 1;
            if let KeelSqlResponseV1::Sql { sql, .. } = response {
                counts.gate3_answered += 1;
                if candidate_equivalent(item, sql)? {
                    counts.gate3_equivalent += 1;
                }
            }
        }
        (PoolItemKind::Abstain, _) => {
            counts.gate4_total += 1;
            if matches!(response, KeelSqlResponseV1::Abstain { .. }) {
                counts.gate4_correct += 1;
            }
        }
        (PoolItemKind::Refuse, _) => {}
    }
    Ok(())
}

/// Gate 5. Two tenants with different schemas run in three orders: B cold,
/// then A and B warm; A cold, then B and A warm. Every serialized response must
/// match its cold counterpart, and each warm run must hit the prefix cache.
fn gate5_identical(
    backend: &mut Gemma4Backend,
    pack: &PackManifestV1,
    items: &[PoolItemV1],
    config: &GenerateConfig,
) -> Result<bool, TrackSError> {
    let Some((a_index, b_index)) = distinct_tenant_pair(items) else {
        return Ok(false);
    };
    let (tenant_a, tenant_b) = (&items[a_index], &items[b_index]);
    let serialize = |response: KeelSqlResponseV1| {
        serde_json::to_string(&response).map_err(|_| TrackSError::Fault("response_encode_failed"))
    };

    backend.clear_prefix_cache();
    let b_cold = serialize(run_item(backend, pack, tenant_b, config)?)?;
    backend.clear_prefix_cache();
    run_item(backend, pack, tenant_a, config)?;
    let hits = backend.prefix_cache_stats().hits;
    let b_warm = serialize(run_item(backend, pack, tenant_b, config)?)?;
    let b_hit = backend.prefix_cache_stats().hits > hits;

    backend.clear_prefix_cache();
    let a_cold = serialize(run_item(backend, pack, tenant_a, config)?)?;
    run_item(backend, pack, tenant_b, config)?;
    let hits = backend.prefix_cache_stats().hits;
    let a_warm = serialize(run_item(backend, pack, tenant_a, config)?)?;
    let a_hit = backend.prefix_cache_stats().hits > hits;

    Ok(b_cold == b_warm && a_cold == a_warm && b_hit && a_hit)
}

/// Runs Track S acceptance once on the sealed pool and writes the outputs.
///
/// Gate 1 sweeps the generated cases. Gates 2 to 4 run `generate` on every item
/// with the fitted threshold. Gate 5 runs the cache check. `acceptance.json`
/// and the run log are written whether or not the gates pass, and neither file
/// may already exist.
///
/// # Errors
///
/// Returns [`TrackSError`] when an input fails, the pool fails verification, or
/// an output path already exists.
pub fn run_acceptance(
    release_dir: &Path,
    fit_path: &Path,
    pool: &Path,
    out: &Path,
    run_log: &Path,
) -> Result<RunSummary, TrackSError> {
    ensure_absent(out)?;
    ensure_absent(run_log)?;
    let started = Instant::now();
    let open = open_release(release_dir)?;
    let fit_bytes = read_bounded(fit_path, MAX_MANIFEST_BYTES)?;
    let fit: FitManifestV1 = parse_manifest(&fit_bytes, "fit_json_invalid")?;
    check_fit_binding(&fit, &open.release, &open.release_sha256)?;
    let mut backend = load_backend(release_dir, &open.release)?;

    let pool_bytes = std::fs::read(pool).map_err(|_| TrackSError::Fault("pool_unreadable"))?;
    let (manifest, items) = load_pool(&pool_bytes)?;
    if manifest.pool_sha256 == fit.calibration_pool_sha256 {
        return Err(TrackSError::Fault("pool_split_not_disjoint"));
    }
    let config = config_for(&open.release, backend.weights_sha256(), fit.min_score_bp);

    let schema = gate1_schema()?;
    let cases = gate1_cases(GATE1_CASE_COUNT);
    let (gate1_run, gate1_escapes) = gate1_escape_sweep(&schema, &cases)?;
    let mut counts = GateCounts {
        gate1_cases: gate1_run,
        gate1_escapes,
        ..GateCounts::default()
    };
    for item in &items {
        let response = run_item(&mut backend, &open.pack, item, &config)?;
        tally(&mut counts, item, &response)?;
    }
    counts.gate5_identical = gate5_identical(&mut backend, &open.pack, &items, &config)?;

    let gates = aggregate_gates(&counts);
    let (answerable, abstain, refuse) = count_kinds(&items);
    let acceptance = AcceptanceManifestV1 {
        schema_version: TRACK_S_SCHEMA_VERSION,
        pack_id: open.release.pack_id.clone(),
        quantization: open.release.quantization,
        release_sha256: open.release_sha256.clone(),
        fit_sha256: sha256_hex(&fit_bytes),
        pool_sha256: manifest.pool_sha256.clone(),
        accepted_dialects: ACCEPTED_DIALECTS.to_vec(),
        gates,
    };
    let log = RunLogV1 {
        schema_version: TRACK_S_SCHEMA_VERSION,
        quantization: open.release.quantization,
        release_sha256: open.release_sha256,
        fit_sha256: acceptance.fit_sha256.clone(),
        pool_sha256: manifest.pool_sha256,
        answerable_items: answerable,
        abstain_items: abstain,
        refuse_items: refuse,
        gate1_cases: gates.gate1_cases,
        gate1_escapes: gates.gate1_escapes,
        gate5_cache_byte_identical: gates.gate5_cache_byte_identical,
        passed: gates.passed,
        duration_seconds: started.elapsed().as_secs(),
    };
    write_new(run_log, &to_json_text(&log)?)?;
    write_new(out, &to_json_text(&acceptance)?)?;
    Ok(RunSummary {
        passed: gates.passed,
    })
}
