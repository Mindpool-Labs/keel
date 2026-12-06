//! Replays `packs/sql-warehouse-v1/golden_vectors.json` through the frozen contract.

mod common;

use common::{config, pack_dir, policy, request, FixedBackend, WEIGHTS};
use keel_core::reduce::{normalize_policy, reduce_schema, Reduction};
use keel_core::wire::{KeelPolicyV1, KeelSqlRequestV1, KeelSqlResponseV1};
use keel_runtime::{
    generate, load_pack, render_prompt, GenerateConfig, ModelRawOutput, PackManifestV1,
};
use serde::Deserialize;

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFile {
    schema_version: u32,
    pack_id: String,
    weights_sha256: String,
    vectors: Vec<Vector>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Vector {
    name: String,
    kind: String,
    request: KeelSqlRequestV1,
    policy: KeelPolicyV1,
    #[serde(default)]
    model: Option<ModelFixture>,
    #[serde(default)]
    min_score_bp: Option<u16>,
    expected: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelFixture {
    text: String,
    token_logprobs: Vec<f64>,
    truncated: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PromptExpected {
    public_prefix: String,
    user_payload: String,
    prefix_sha256: String,
    prompt_sha256: String,
}

fn load_golden() -> Result<GoldenFile, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(pack_dir().join("golden_vectors.json"))?;
    Ok(serde_json::from_str(&text)?)
}

fn check_prompt(pack: &PackManifestV1, vector: &Vector) -> TestResult {
    let normalized = normalize_policy(&vector.policy)?;
    let effective = match reduce_schema(
        &normalized,
        vector.request.dialect,
        &vector.request.schema,
        &vector.request.rbac_allowlist,
    )? {
        Reduction::Accepted(effective) => effective,
        Reduction::Refused(reason) => return Err(format!("unexpected refusal {reason:?}").into()),
    };
    let rendered = render_prompt(pack, &vector.request, &effective)?;
    let expected: PromptExpected = serde_json::from_value(vector.expected.clone())?;
    assert_eq!(
        rendered.public_prefix(),
        expected.public_prefix,
        "{}",
        vector.name
    );
    assert_eq!(
        rendered.user_payload(),
        expected.user_payload,
        "{}",
        vector.name
    );
    assert_eq!(
        rendered.prefix_sha256(),
        expected.prefix_sha256,
        "{}",
        vector.name
    );
    assert_eq!(
        rendered.prompt_sha256(),
        expected.prompt_sha256,
        "{}",
        vector.name
    );
    // Trust boundary: tenant data never enters the cacheable public prefix.
    for tenant_value in ["Show monthly", "2026-10-15", "UTC", "analytics", "orders"] {
        assert!(
            !rendered.public_prefix().contains(tenant_value),
            "{}: public prefix holds tenant data",
            vector.name
        );
    }
    Ok(())
}

fn check_pipeline(pack: &PackManifestV1, weights: &str, vector: &Vector) -> TestResult {
    let fixture = vector
        .model
        .as_ref()
        .ok_or("pipeline vector needs a model fixture")?;
    let raw = ModelRawOutput {
        text: fixture.text.clone(),
        token_ids: Vec::new(),
        token_logprobs: fixture.token_logprobs.clone(),
        truncated: fixture.truncated,
    };
    let mut backend = FixedBackend::new(raw);
    let mut run_config: GenerateConfig = config(vector.min_score_bp.unwrap_or(9000));
    run_config.provenance.weights_sha256 = Some(weights.to_owned());
    let actual = generate(
        &mut backend,
        pack,
        &vector.policy,
        &vector.request,
        &run_config,
    )?;
    let expected: KeelSqlResponseV1 = serde_json::from_value(vector.expected.clone())?;
    assert_eq!(actual, expected, "{}", vector.name);
    assert_eq!(backend.calls, 1, "{}: backend call count", vector.name);
    Ok(())
}

#[test]
fn golden_vectors_replay_exactly() -> TestResult {
    let pack = load_pack(&pack_dir().join("pack.json"))?;
    let golden = load_golden()?;
    assert_eq!(golden.schema_version, 1);
    assert_eq!(golden.pack_id, pack.pack_id());
    assert_eq!(golden.weights_sha256, WEIGHTS);
    assert!(golden.vectors.len() >= 4, "at least four golden vectors");
    for vector in &golden.vectors {
        match vector.kind.as_str() {
            "prompt" => check_prompt(&pack, vector)?,
            "pipeline" => check_pipeline(&pack, &golden.weights_sha256, vector)?,
            other => return Err(format!("{}: unknown kind {other}", vector.name).into()),
        }
    }
    Ok(())
}

#[test]
fn golden_request_fixture_matches_shared_helpers() -> TestResult {
    // The shared helpers and the golden file must describe the same request.
    let golden = load_golden()?;
    let prompt_vector = golden
        .vectors
        .iter()
        .find(|v| v.name == "prompt_render_canonical")
        .ok_or("prompt vector missing")?;
    assert_eq!(
        serde_json::to_value(&prompt_vector.request)?,
        serde_json::to_value(request())?
    );
    assert_eq!(
        serde_json::to_value(&prompt_vector.policy)?,
        serde_json::to_value(policy())?
    );
    Ok(())
}
