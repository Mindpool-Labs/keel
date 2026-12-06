//! Real-weights smoke test. Ignored by default.
//!
//! Run with `KEEL_TEST_MODEL_DIR=/path/to/release cargo test -p keel-runtime
//! --features checkpoint --release --test gemma4_smoke -- --ignored`. The directory must
//! hold `model.gguf`, `config.json`, and `tokenizer.json`, and must be canonical.

#![cfg(feature = "checkpoint")]

mod common;

use std::path::PathBuf;

use common::{config, pack_dir, policy, request};
use keel_core::reduce::{normalize_policy, reduce_schema, Reduction};
use keel_core::wire::{KeelSqlRequestV1, KeelSqlResponseV1};
use keel_runtime::gemma4::{DeviceChoice, Gemma4Backend, Quantization};
use keel_runtime::{
    generate, load_pack_json, render_prompt, GenerationBounds, GeneratorBackend, ModelRawOutput,
    PackManifestV1, PublicPrefixCacheLimits,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The output cap for this smoke test. Short output keeps CPU and Metal runs fast.
const SMOKE_OUTPUT_TOKENS: u64 = 16;

fn model_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(PathBuf::from(std::env::var("KEEL_TEST_MODEL_DIR")?))
}

/// The frozen pack with only its output cap changed. The system prompt hash still holds.
fn smoke_pack() -> Result<PackManifestV1, Box<dyn std::error::Error>> {
    let mut value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(pack_dir().join("pack.json"))?)?;
    value["max_output_tokens"] = serde_json::json!(SMOKE_OUTPUT_TOKENS);
    Ok(load_pack_json(&serde_json::to_vec(&value)?)?)
}

/// Tenant A asks a different question over the same schema.
fn tenant_a() -> KeelSqlRequestV1 {
    let mut other = request();
    other.question = "List the order count for each region.".into();
    other
}

/// Runs the backend directly, so the test sees token IDs and log probabilities.
fn raw_output(
    backend: &mut Gemma4Backend,
    pack: &PackManifestV1,
    tenant: &KeelSqlRequestV1,
) -> Result<ModelRawOutput, Box<dyn std::error::Error>> {
    let normalized = normalize_policy(&policy())?;
    let effective = match reduce_schema(
        &normalized,
        tenant.dialect,
        &tenant.schema,
        &tenant.rbac_allowlist,
    )? {
        Reduction::Accepted(effective) => effective,
        Reduction::Refused(reason) => return Err(format!("refused: {reason:?}").into()),
    };
    let rendered = render_prompt(pack, tenant, &effective)?;
    let bounds = GenerationBounds {
        max_input_tokens: pack.max_input_tokens(),
        max_output_tokens: pack.max_output_tokens(),
    };
    Ok(backend.generate_raw(&rendered, bounds)?)
}

/// Runs the full pipeline for one tenant.
fn response(
    backend: &mut Gemma4Backend,
    pack: &PackManifestV1,
    tenant: &KeelSqlRequestV1,
) -> Result<KeelSqlResponseV1, Box<dyn std::error::Error>> {
    let mut run_config = config(0);
    run_config.provenance.weights_sha256 = Some(backend.weights_sha256().to_owned());
    Ok(generate(backend, pack, &policy(), tenant, &run_config)?)
}

#[test]
#[ignore = "needs KEEL_TEST_MODEL_DIR with a Gemma-4 Q8_0 GGUF release"]
fn tenant_b_is_identical_cold_and_after_tenant_a() -> TestResult {
    let dir = model_dir()?;
    let pack = smoke_pack()?;
    let tenant_b = request();
    let mut backend = Gemma4Backend::load(
        &dir,
        Quantization::Q8Zero,
        DeviceChoice::Cpu,
        PublicPrefixCacheLimits::default(),
    )?;

    // Cold: the cache is empty before tenant B runs, so B prefills the public prefix.
    backend.clear_prefix_cache();
    let start = backend.prefix_cache_stats();
    let cold_raw = raw_output(&mut backend, &pack, &tenant_b)?;
    let after_cold = backend.prefix_cache_stats();
    assert_eq!(after_cold.misses - start.misses, 1, "cold run must miss");
    assert_eq!(after_cold.hits - start.hits, 0, "cold run must not hit");
    backend.clear_prefix_cache();
    let cold_response = response(&mut backend, &pack, &tenant_b)?;

    // Warm: tenant A fills the cache, then tenant B restores the same snapshot.
    backend.clear_prefix_cache();
    raw_output(&mut backend, &pack, &tenant_a())?;
    let before_b = backend.prefix_cache_stats();
    let warm_raw = raw_output(&mut backend, &pack, &tenant_b)?;
    let after_b = backend.prefix_cache_stats();
    assert_eq!(after_b.hits - before_b.hits, 1, "tenant B must hit after A");
    let warm_response = response(&mut backend, &pack, &tenant_b)?;

    assert_eq!(warm_raw.token_ids, cold_raw.token_ids, "token IDs diverged");
    assert_eq!(
        warm_raw.token_logprobs, cold_raw.token_logprobs,
        "log probabilities diverged"
    );
    assert_eq!(warm_raw.text, cold_raw.text, "decoded text diverged");
    assert_eq!(
        warm_raw.truncated, cold_raw.truncated,
        "truncation diverged"
    );
    assert_eq!(warm_response, cold_response, "final response diverged");
    eprintln!(
        "tenant B: {} tokens, truncated={}, response={:?}",
        cold_raw.token_ids.len(),
        cold_raw.truncated,
        cold_response
    );
    Ok(())
}
