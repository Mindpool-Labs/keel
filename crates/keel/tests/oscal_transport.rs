use std::error::Error;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use keel::daemon::route;
use keel::mcp::{dispatch, serve, MAX_LINE_BYTES};
use keel::service::{read_policy_for_release, Service};
use keel_core::hash::sha256_hex;
use keel_core::limits::{GOV_OSCAL_PACK_ID, SCHEMA_VERSION};
use keel_core::oscal::{KeelOscalPolicyV1, KeelOscalResponseV1, OscalDocType};
use keel_core::wire::{KeelPolicy, PackKind};
use keel_oscal::ACTIVE_CONTROL_FAMILIES;
use keel_runtime::{
    verify_release, wilson_lower_bound_bp, GenerationBounds, GeneratorBackend, ModelRawOutput,
    RenderedPrompt, RuntimeError, KEEL_OSCAL_VERSION, OSCAL_AR_SCHEMA_SHA256, OSCAL_CATALOG_SHA256,
    OSCAL_POAM_SCHEMA_SHA256, OSCAL_SCORE_BP_METHOD_V1, OSCAL_SSP_SCHEMA_SHA256,
};
use serde_json::{json, Value};

type TestResult = Result<(), Box<dyn Error>>;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_dir(tag: &str) -> Result<PathBuf, Box<dyn Error>> {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir()
        .canonicalize()?
        .join(format!("keel-oscal-tx-{tag}-{}-{n}", std::process::id()));
    fs::create_dir_all(&base)?;
    Ok(base)
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct MockOscalBackend {
    raw: ModelRawOutput,
}

impl MockOscalBackend {
    fn new(text: impl Into<String>, logprob: f64) -> Self {
        let text = text.into();
        let n = (text.len() / 4).max(8);
        Self {
            raw: ModelRawOutput {
                text,
                token_ids: vec![1; n],
                token_logprobs: vec![logprob; n],
                truncated: false,
            },
        }
    }
}

impl GeneratorBackend for MockOscalBackend {
    fn generate_raw(
        &mut self,
        _prompt: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        Ok(self.raw.clone())
    }
}

#[allow(clippy::too_many_lines)]
fn build_verified_oscal_service(
    tag: &str,
    model_json: impl Into<String>,
    policy_families: Vec<String>,
) -> Result<(PathBuf, Service<MockOscalBackend>), Box<dyn Error>> {
    let root = fresh_dir(tag)?;
    let release_dir = root.join("bundle");
    fs::create_dir_all(&release_dir)?;

    let pack_bytes = fs::read(repo_root().join("packs/gov-oscal-v1/pack.json"))?;
    let config_bytes = br#"{"architectures":["Gemma4ForConditionalGeneration"]}"#;
    let tokenizer_bytes = br#"{"version":"1.0"}"#;
    let weights_bytes = b"GGUF-gov-oscal-v1-transport-test";

    fs::write(release_dir.join("pack.json"), &pack_bytes)?;
    fs::write(release_dir.join("config.json"), config_bytes)?;
    fs::write(release_dir.join("tokenizer.json"), tokenizer_bytes)?;
    fs::write(release_dir.join("model.gguf"), weights_bytes)?;

    let weights_sha = sha256_hex(weights_bytes);
    let release = json!({
        "schema_version": 1,
        "pack_id": GOV_OSCAL_PACK_ID,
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
    let release_bytes = serde_json::to_vec_pretty(&release)?;
    fs::write(release_dir.join("release.json"), &release_bytes)?;
    let release_sha = sha256_hex(&release_bytes);

    let fit = json!({
        "schema_version": 1,
        "pack_id": GOV_OSCAL_PACK_ID,
        "quantization": "Q8_0",
        "release_sha256": release_sha,
        "calibration_pool_sha256": "1".repeat(64),
        "score_bp_method": OSCAL_SCORE_BP_METHOD_V1,
        "min_score_bp": 9000,
        "calibration_items": 208,
        "wilson_lower_bound_bp": 9800,
    });
    let fit_bytes = serde_json::to_vec_pretty(&fit)?;
    let fit_path = root.join("fit.json");
    fs::write(&fit_path, &fit_bytes)?;
    let fit_sha = sha256_hex(&fit_bytes);

    let emitted_per_type: u64 = 105;
    let extractable_per_type: u64 = 110;
    let cov_per_type = (emitted_per_type * 10_000) / extractable_per_type;
    let total_emitted = emitted_per_type * 3;
    let total_extractable = extractable_per_type * 3;
    let total_cov = (total_emitted * 10_000) / total_extractable;
    let total_wilson = wilson_lower_bound_bp(total_emitted, total_emitted);

    let acceptance = json!({
        "schema_version": 1,
        "pack_id": GOV_OSCAL_PACK_ID,
        "pack_kind": "gov_oscal",
        "quantization": "Q8_0",
        "pool_sha256": "2".repeat(64),
        "release_sha256": release_sha,
        "fit_sha256": fit_sha,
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
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance)?;
    let acceptance_path = root.join("acceptance.json");
    fs::write(&acceptance_path, &acceptance_bytes)?;
    let pin = sha256_hex(&acceptance_bytes);

    let verified = verify_release(&release_dir, &acceptance_path, &fit_path, &pin)?;
    let policy = KeelPolicy::Oscal(KeelOscalPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        pack_kind: PackKind::GovOscal,
        allowed_doc_types: vec![
            OscalDocType::SspControlImplementation,
            OscalDocType::PoamItem,
            OscalDocType::AssessmentFinding,
        ],
        allowed_control_families: policy_families,
        max_document_bytes: 4096,
        max_items_per_section: 8,
    });
    let service =
        Service::new_with_policy(MockOscalBackend::new(model_json, -0.01), verified, policy)
            .map_err(|code| format!("Service::new_with_policy failed: {code}"))?;
    Ok((root, service))
}

#[test]
fn oscal_http_routes_isolate_packs_report_effective_policy_and_reject_dups() -> TestResult {
    let doc = "System Name: Agency Portal\n\
               Control ID: AC-2(1)\n\
               Implementation Status: Implemented\n\
               Control Origination: SP-System\n\
               Responsible Role: Security Lead\n\
               Last Reviewed Date: 2026-03-04\n\n\
               Statements:\n\
               - smt | Automated IAM workflows enforce account lifecycle.\n\n\
               Evidence:\n\
               - Access Log | ev/ac2_1/log.pdf\n";
    let model_json = json!({
        "status": "extract",
        "extraction": {
            "doc_type": "ssp_control_implementation",
            "system_name": {"value": "Agency Portal", "anchor": "Agency Portal", "quote": "Agency Portal"},
            "control_id": {"value": "ac-2.1", "anchor": "AC-2(1)", "quote": "AC-2(1)"},
            "implementation_status": {"value": "implemented", "anchor": "Implemented", "quote": "Implemented"},
            "control_origination": {"value": "sp-system", "anchor": "SP-System", "quote": "SP-System"},
            "responsible_role": {"value": "Security Lead", "anchor": "Security Lead", "quote": "Security Lead"},
            "last_reviewed_date": {"value": "2026-03-04", "anchor": "2026-03-04", "quote": "2026-03-04"},
            "statements": [{
                "statement_id": {"value": "ac-2.1_smt", "anchor": "- smt |", "quote": "smt"},
                "description": {
                    "value": "Automated IAM workflows enforce account lifecycle.",
                    "anchor": "Automated IAM workflows enforce account lifecycle.",
                    "quote": "Automated IAM workflows enforce account lifecycle."
                }
            }],
            "evidence_refs": [{
                "title": {"value": "Access Log", "anchor": "Access Log", "quote": "Access Log"},
                "artifact_ref": {"value": "ev/ac2_1/log.pdf", "anchor": "ev/ac2_1/log.pdf", "quote": "ev/ac2_1/log.pdf"}
            }]
        }
    })
    .to_string();

    let (root, mut service) =
        build_verified_oscal_service("http", model_json, vec!["ac".to_owned(), "au".to_owned()])?;

    // Metadata reports effective policy limits & families verbatim.
    let meta_resp = route(&mut service, "GET", "/v1/keel/metadata", b"");
    assert_eq!(meta_resp.status, 200);
    let meta: Value = serde_json::from_str(&meta_resp.body)?;
    assert_eq!(meta["pack_id"], GOV_OSCAL_PACK_ID);
    assert_eq!(meta["oscal_version"], "1.1.2");
    assert_eq!(meta["allowed_control_families"], json!(["ac", "au"]));
    assert_eq!(meta["max_document_bytes"], 4096);
    assert_eq!(meta["max_items_per_section"], 8);

    // SQL, Finance, and OpenAI chat routes return 404.
    for path in [
        "/v1/keel/sql",
        "/v1/keel/validate",
        "/v1/chat/completions",
        "/v1/keel/finance/extract",
        "/v1/keel/finance/validate",
    ] {
        let resp = route(&mut service, "POST", path, b"{}");
        assert_eq!(resp.status, 404, "expected 404 on {path}");
    }

    // Valid extract succeeds with score_bp: Some(_).
    let req_body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "pack_id": GOV_OSCAL_PACK_ID,
        "doc_type": "ssp_control_implementation",
        "document_text": doc,
    }))?;
    let ext_resp = route(&mut service, "POST", "/v1/keel/oscal/extract", &req_body);
    assert_eq!(ext_resp.status, 200);
    assert_eq!(ext_resp.keel_status, Some("extract"));
    let parsed_ext: KeelOscalResponseV1 = serde_json::from_str(&ext_resp.body)?;
    let extracted_payload = match parsed_ext {
        KeelOscalResponseV1::Extract {
            extraction,
            score_bp,
            ..
        } => {
            assert!(score_bp.is_some());
            *extraction
        }
        other => return Err(format!("expected Extract, got {other:?}").into()),
    };

    // Direct /v1/keel/oscal/validate returns Extract with score_bp omitted (None).
    let val_body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "pack_id": GOV_OSCAL_PACK_ID,
        "doc_type": "ssp_control_implementation",
        "document_text": doc,
        "extraction": extracted_payload,
    }))?;
    let val_resp = route(&mut service, "POST", "/v1/keel/oscal/validate", &val_body);
    assert_eq!(val_resp.status, 200);
    assert_eq!(val_resp.keel_status, Some("extract"));
    let val_json: Value = serde_json::from_str(&val_resp.body)?;
    assert!(val_json.get("score_bp").is_none());

    // Duplicate JSON keys rejected with 400 duplicate_json_key.
    let dup = br#"{"schema_version":1,"pack_id":"gov-oscal-v1","pack_id":"sql-warehouse-v1","doc_type":"poam_item","document_text":"x"}"#;
    let dup_resp = route(&mut service, "POST", "/v1/keel/oscal/extract", dup);
    assert_eq!(dup_resp.status, 400);
    assert!(dup_resp.body.contains("duplicate_json_key"));

    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn oscal_mcp_tools_enforce_isolation_duplicate_keys_and_64kib_frame_cap() -> TestResult {
    let all_fams: Vec<String> = ACTIVE_CONTROL_FAMILIES
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let (root, mut service) = build_verified_oscal_service("mcp", "{}", all_fams)?;

    // tools/list returns ONLY keel_extract_oscal and keel_validate_oscal.
    let list_msg = br#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#;
    let reply = dispatch(&mut service, list_msg).ok_or("missing reply")?;
    let names: Vec<&str> = reply["result"]["tools"]
        .as_array()
        .ok_or("tools not array")?
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(names, vec!["keel_extract_oscal", "keel_validate_oscal"]);

    // Finance and SQL tool names are rejected.
    for bad_tool in ["keel_generate_sql", "keel_extract_finance"] {
        let call = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": bad_tool, "arguments": {}}
        });
        let r = dispatch(&mut service, &serde_json::to_vec(&call)?).ok_or("missing reply")?;
        assert!(r.get("error").is_some(), "expected error for {bad_tool}");
    }

    // Duplicate JSON key inside nested arguments fails closed.
    let dup_mcp = br#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"keel_extract_oscal","arguments":{"schema_version":1,"pack_id":"gov-oscal-v1","pack_id":"evil","doc_type":"poam_item","document_text":"x"}}}"#;
    let dup_reply = dispatch(&mut service, dup_mcp).ok_or("missing reply")?;
    assert_eq!(dup_reply["error"]["message"], "duplicate_json_key");

    // Oversized (> 64 KiB) MCP line emits one -32600 error and closes immediately.
    let mut big = vec![b'a'; MAX_LINE_BYTES + 32];
    big.push(b'\n');
    big.extend_from_slice(br#"{"jsonrpc":"2.0","id":99,"method":"ping"}"#);
    big.push(b'\n');
    let mut out = Vec::new();
    serve(&mut service, Cursor::new(big), &mut out)?;
    let out_text = String::from_utf8(out)?;
    let lines: Vec<&str> = out_text.lines().collect();
    assert_eq!(
        lines.len(),
        1,
        "must close immediately after oversized frame"
    );
    let err_obj: Value = serde_json::from_str(lines[0])?;
    assert_eq!(err_obj["error"]["code"], -32600);

    // Duplicate JSON key in policy file is refused by read_policy_for_release.
    let bad_policy_path = root.join("bad_policy.json");
    fs::write(
        &bad_policy_path,
        br#"{"schema_version":1,"pack_id":"gov-oscal-v1","pack_id":"evil"}"#,
    )?;
    let release_dir = root.join("bundle");
    let acc_path = root.join("acceptance.json");
    let fit_path = root.join("fit.json");
    let pin = sha256_hex(&fs::read(&acc_path)?);
    let verified = verify_release(&release_dir, &acc_path, &fit_path, &pin)?;
    assert_eq!(
        read_policy_for_release(&verified, &bad_policy_path),
        Err("policy_invalid_json")
    );

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
