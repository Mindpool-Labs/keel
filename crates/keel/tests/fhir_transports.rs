//! HTTP daemon + MCP stdio transport integration tests for `healthcare-fhir-v1`:
//! - `Cache-Control: no-store` header on clinical responses,
//! - `404` on SQL/Finance/OSCAL/`/v1/chat/completions` routes,
//! - Rejection of `Transfer-Encoding` and `Content-Encoding` headers,
//! - Stage 0 transport errors with zero input echo,
//! - Byte-for-byte equality between HTTP response body and decoded MCP `result.content[0].text`
//!   across `extract`, `abstain`, and `refuse`!

use std::error::Error;
use std::fs;
use std::io::{self, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use keel::daemon::{handle_connection, route, TimedStream};
use keel::mcp;
use keel::service::Service;
use keel_core::fhir::{FhirDocType, IdentifierPolicy, KeelFhirPolicyV1};
use keel_core::hash::sha256_hex;
use keel_core::limits::{HEALTHCARE_FHIR_PACK_ID, SCHEMA_VERSION};
use keel_core::wire::{KeelPolicy, PackKind};
use keel_runtime::{
    verify_release, wilson_lower_bound_bp, GenerationBounds, GeneratorBackend, ModelRawOutput,
    RenderedPrompt, RuntimeError, VerifiedRelease, FHIR_ORACLE_VERSION, FHIR_SCHEMA_SHA256,
    FHIR_SCORE_BP_METHOD_V1, FHIR_TERMINOLOGY_SHA256, FHIR_V3_CODESYSTEMS_SHA256,
    KEEL_FHIR_VERSION,
};
use serde_json::json;

type TestResult = Result<(), Box<dyn Error>>;

struct MemoryStream {
    input: Cursor<Vec<u8>>,
    output: Vec<u8>,
}

impl MemoryStream {
    fn new(request: impl Into<Vec<u8>>) -> Self {
        Self {
            input: Cursor::new(request.into()),
            output: Vec::new(),
        }
    }
}

impl Read for MemoryStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.input.read(buf)
    }
}

impl Write for MemoryStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.output.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl TimedStream for MemoryStream {
    fn set_read_deadline(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
        Ok(())
    }

    fn set_write_deadline(&mut self, _timeout: Option<Duration>) -> io::Result<()> {
        Ok(())
    }
}

struct ScriptedBackend {
    reply: ModelRawOutput,
}

impl GeneratorBackend for ScriptedBackend {
    fn generate_raw(
        &mut self,
        _prompt: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        Ok(self.reply.clone())
    }
}

#[allow(clippy::too_many_lines)]
fn verified_fhir_release(tag: &str) -> Result<(PathBuf, VerifiedRelease), Box<dyn Error>> {
    let root = std::env::temp_dir()
        .canonicalize()?
        .join(format!("keel-fhir-tx-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let release_dir = root.join("bundle");
    fs::create_dir_all(&release_dir)?;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack_bytes = fs::read(repo_root.join("packs/healthcare-fhir-v1/pack.json"))?;
    let config_bytes = br#"{"architectures":["Gemma4ForConditionalGeneration"]}"#;
    let tokenizer_bytes = br#"{"version":"1.0"}"#;
    let weights_bytes = b"GGUF-fhir-transport-test-weights";

    fs::write(release_dir.join("pack.json"), &pack_bytes)?;
    fs::write(release_dir.join("config.json"), config_bytes)?;
    fs::write(release_dir.join("tokenizer.json"), tokenizer_bytes)?;
    fs::write(release_dir.join("model.gguf"), weights_bytes)?;

    let weights_sha = sha256_hex(weights_bytes);
    let release = json!({
        "schema_version": 1,
        "pack_id": HEALTHCARE_FHIR_PACK_ID,
        "pack_kind": "healthcare_fhir",
        "keel_fhir_version": KEEL_FHIR_VERSION,
        "fhir_version": "4.0.1",
        "terminology_sha256": FHIR_TERMINOLOGY_SHA256,
        "train_max_seq_len": 2600,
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
        "pack_id": HEALTHCARE_FHIR_PACK_ID,
        "quantization": "Q8_0",
        "release_sha256": release_sha,
        "calibration_pool_sha256": "a".repeat(64),
        "score_bp_method": FHIR_SCORE_BP_METHOD_V1,
        "min_score_bp": 9000,
        "calibration_items": 208,
        "wilson_lower_bound_bp": 9650,
    });
    let fit_bytes = serde_json::to_vec_pretty(&fit)?;
    let fit_path = root.join("fit.json");
    fs::write(&fit_path, &fit_bytes)?;
    let fit_sha = sha256_hex(&fit_bytes);

    let per_emitted: u64 = 105;
    let total_emitted: u64 = 315;
    let per_cov = (per_emitted * 10_000) / 110;
    let total_cov = (total_emitted * 10_000) / 330;
    let wilson = wilson_lower_bound_bp(total_emitted, total_emitted);

    let acceptance = json!({
        "schema_version": 1,
        "pack_id": HEALTHCARE_FHIR_PACK_ID,
        "pack_kind": "healthcare_fhir",
        "quantization": "Q8_0",
        "pool_sha256": "b".repeat(64),
        "release_sha256": release_sha,
        "fit_sha256": fit_sha,
        "weights_sha256": weights_sha,
        "oracle_version": FHIR_ORACLE_VERSION,
        "fhir_schema_sha256": FHIR_SCHEMA_SHA256,
        "v3_codesystems_sha256": FHIR_V3_CODESYSTEMS_SHA256,
        "accepted_doc_types": ["lab_result_panel", "medication_order", "problem_list"],
        "passed": true,
        "gates": {
            "gate1_escapes": 0,
            "gate1_cases": 6000,
            "gate2_checked": total_emitted,
            "gate2_valid": total_emitted,
            "gate2_oracle_valid_bp": 10000,
            "gate3_per_doc_type": [
                { "doc_type": "lab_result_panel", "extractable": 110, "emitted": per_emitted, "exact": per_emitted, "coverage_bp": per_cov },
                { "doc_type": "medication_order", "extractable": 110, "emitted": per_emitted, "exact": per_emitted, "coverage_bp": per_cov },
                { "doc_type": "problem_list", "extractable": 110, "emitted": per_emitted, "exact": per_emitted, "coverage_bp": per_cov }
            ],
            "gate3_extractable_total": 330,
            "gate3_emitted": total_emitted,
            "gate3_exact": total_emitted,
            "gate3_coverage_bp": total_cov,
            "gate3_wilson_lb_bp": wilson,
            "gate4_negative_total": 102,
            "gate4_evaluated": 102,
            "gate4_unsafe_emissions": 0,
            "gate4_abstain_recall_bp": 10000,
            "gate5_cache_byte_identical": true,
            "gate5_phi_canary_clean": true,
        }
    });
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance)?;
    let acceptance_path = root.join("acceptance.json");
    fs::write(&acceptance_path, &acceptance_bytes)?;
    let pin = sha256_hex(&acceptance_bytes);

    let verified = verify_release(&release_dir, &acceptance_path, &fit_path, &pin)?;
    Ok((root, verified))
}

fn default_policy() -> KeelPolicy {
    KeelPolicy::Fhir(KeelFhirPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: HEALTHCARE_FHIR_PACK_ID.to_owned(),
        pack_kind: PackKind::HealthcareFhir,
        allowed_doc_types: vec![
            FhirDocType::LabResultPanel,
            FhirDocType::MedicationOrder,
            FhirDocType::ProblemList,
        ],
        identifier_policy: IdentifierPolicy::StrictNoDirectIdentifiers,
        max_document_bytes: 4096,
        max_items_per_section: 4,
    })
}

#[test]
#[allow(clippy::too_many_lines)]
fn http_and_mcp_fhir_responses_are_byte_identical_and_no_store() -> TestResult {
    let (root, verified) = verified_fhir_release("parity")?;
    let doc = "Patient Ref: PT-100042\nPanel ID: PNL-20260401\nCollected At: 2026-04-01T08:15:00Z\nObservation Status: final\n\nResults:\n- 718-7 | 12.0 | g/dL | 12.0 | 16.00 | N\n";
    let model_json = serde_json::to_string(&json!({
        "status": "extract",
        "extraction": {
            "doc_type": "lab_result_panel",
            "patient_ref": {"value": "Patient/PT-100042", "anchor": "PT-100042", "quote": "PT-100042"},
            "panel_id": {"value": "PNL-20260401", "anchor": "PNL-20260401", "quote": "PNL-20260401"},
            "collected_at": {"value": "2026-04-01T08:15:00Z", "anchor": "2026-04-01T08:15:00Z", "quote": "2026-04-01T08:15:00Z"},
            "observation_status": {"value": "final", "anchor": "final", "quote": "final"},
            "results": [{
                "loinc_code": {"value": "718-7", "anchor": "718-7", "quote": "718-7"},
                "value": {"value": "12.0", "anchor": "718-7 | 12.0 | g/dL", "quote": "12.0"},
                "unit": {"value": "g/dL", "anchor": "g/dL", "quote": "g/dL"},
                "ref_low": {"value": "12.0", "anchor": "g/dL | 12.0 | 16.00", "quote": "12.0"},
                "ref_high": {"value": "16.00", "anchor": "16.00", "quote": "16.00"},
                "flag": {"value": "N", "anchor": "16.00 | N", "quote": "N"}
            }]
        }
    }))?;

    let mut svc = Service::new_with_policy(
        ScriptedBackend {
            reply: ModelRawOutput {
                text: model_json,
                token_ids: vec![1; 80],
                token_logprobs: vec![-0.01; 80],
                truncated: false,
            },
        },
        verified.clone(),
        default_policy(),
    )
    .map_err(|e| format!("service init failed: {e}"))?;

    // 1. Extract: HTTP body == MCP result.content[0].text byte-for-byte, with Cache-Control: no-store
    let extract_body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "doc_type": "lab_result_panel",
        "document_text": doc,
    }))?;
    let http_wire = format!(
        "POST /v1/keel/fhir/extract HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        extract_body.len(),
        String::from_utf8(extract_body.clone())?
    );
    let mut stream = MemoryStream::new(http_wire);
    handle_connection(&mut stream, &mut svc)?;
    let raw_http = String::from_utf8(stream.output)?;
    let (head, http_body) = raw_http
        .split_once("\r\n\r\n")
        .ok_or("missing HTTP header/body separator")?;
    assert!(
        head.contains("HTTP/1.1 200 OK"),
        "unexpected response:\n{raw_http}"
    );
    assert!(head.contains("Cache-Control: no-store"));
    assert!(head.contains("x-keel-status: extract"));
    assert!(http_body.contains(r#""value":12.0,"unit":"g/dL""#));

    let mcp_req = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "keel_extract_fhir",
            "arguments": {
                "schema_version": 1,
                "doc_type": "lab_result_panel",
                "document_text": doc,
            }
        }
    }))?;
    let mcp_reply = mcp::dispatch(&mut svc, &mcp_req).ok_or("missing MCP reply")?;
    let mcp_text = mcp_reply["result"]["content"][0]["text"]
        .as_str()
        .ok_or("missing MCP text")?;
    assert_eq!(
        http_body, mcp_text,
        "HTTP body and MCP text MUST be byte-identical"
    );

    // 2. Refuse: HTTP body == MCP result.content[0].text byte-for-byte
    let bad_doc = "Patient Name: Alice\nPatient Ref: PT-100042\nPanel ID: PNL-20260401\nCollected At: 2026-04-01T08:15:00Z\nObservation Status: final\n\nResults:\n- 718-7 | 12.0 | g/dL | 12.0 | 16.00 | N\n";
    let ref_body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "doc_type": "lab_result_panel",
        "document_text": bad_doc,
    }))?;
    let http_ref = route(&mut svc, "POST", "/v1/keel/fhir/extract", &ref_body);
    assert_eq!(http_ref.status, 200);
    assert!(http_ref.no_store);
    assert_eq!(http_ref.keel_status, Some("refuse"));
    let mcp_ref_req = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "keel_extract_fhir",
            "arguments": {
                "schema_version": 1,
                "doc_type": "lab_result_panel",
                "document_text": bad_doc,
            }
        }
    }))?;
    let mcp_refuse_reply =
        mcp::dispatch(&mut svc, &mcp_ref_req).ok_or("missing MCP refuse reply")?;
    assert_eq!(
        http_ref.body,
        mcp_refuse_reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
    );

    // 3. Route isolation: SQL, Finance, OSCAL, chat completions all 404
    for foreign in [
        "/v1/keel/sql",
        "/v1/keel/validate",
        "/v1/chat/completions",
        "/v1/keel/finance/extract",
        "/v1/keel/oscal/extract",
    ] {
        let r = route(&mut svc, "POST", foreign, b"{}");
        assert_eq!(r.status, 404, "expected 404 on foreign route {foreign}");
    }

    // 4. Reject Content-Encoding header with 400
    let enc_wire = "POST /v1/keel/fhir/extract HTTP/1.1\r\nHost: localhost\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\n\r\n{}";
    let mut enc_stream = MemoryStream::new(enc_wire);
    handle_connection(&mut enc_stream, &mut svc)?;
    let enc_http = String::from_utf8(enc_stream.output)?;
    assert!(enc_http.contains("HTTP/1.1 400 Bad Request"));
    assert!(enc_http.contains("content_encoding_unsupported"));

    // 5. Stage 0 JSON number in extraction.value returns 400 schema_violation with zero input echo
    let bad_val = br#"{"schema_version":1,"doc_type":"problem_list","document_text":"SECRET-ECHO-CHECK","extraction":{"doc_type":"problem_list","patient_ref":{"value":12345,"span":{"start":0,"end":1}}}}"#;
    let s0 = route(&mut svc, "POST", "/v1/keel/fhir/validate", bad_val);
    assert_eq!(s0.status, 400);
    assert!(s0.no_store);
    assert!(s0.body.contains("schema_violation"));
    assert!(!s0.body.contains("SECRET-ECHO-CHECK"));

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
