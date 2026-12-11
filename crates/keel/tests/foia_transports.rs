//! HTTP daemon + MCP stdio transport integration tests for `gov-foia-cui-v1`:
//! - `Cache-Control: no-store` + `Content-Type: application/json` on every FOIA/CUI response,
//! - `404` on SQL/Finance/OSCAL/FHIR/`/v1/chat/completions` routes and rejection of foreign
//!   MCP tools,
//! - Rejection of `Transfer-Encoding` and `Content-Encoding` headers and `> 64 KiB` bodies,
//! - Stage 0 transport errors with zero input echo, `id: null`, and zero tokenizer/runtime calls,
//! - Full MCP `initialize` -> `notifications/initialized` (no reply) -> `tools/list` ->
//!   `tools/call` handshake,
//! - Byte-for-byte equality between the HTTP response body and the decoded MCP
//!   `result.content[0].text` across `extract`, `abstain`, `refuse`, and `/validate`.

use std::error::Error;
use std::fs;
use std::io::{self, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use keel::daemon::{handle_connection, route, TimedStream};
use keel::mcp;
use keel::service::Service;
use keel_core::foia::{FoiaDocType, FoiaPiiFloorPolicy, KeelFoiaPolicyV1};
use keel_core::hash::sha256_hex;
use keel_core::limits::{FOIA_CUI_SPEC_VERSION, GOV_FOIA_CUI_PACK_ID, SCHEMA_VERSION};
use keel_core::span::ByteSpan;
use keel_core::wire::{KeelPolicy, PackKind};
use keel_foia::parse_foia_document;
use keel_runtime::{
    verify_release, wilson_lower_bound_bp, GenerationBounds, GeneratorBackend, ModelRawOutput,
    RenderedPrompt, RuntimeError, VerifiedRelease, FOIA_CATALOG_SHA256, FOIA_ORACLE_VERSION,
    FOIA_PACKAGE_SCHEMA_SHA256, FOIA_SCORE_BP_METHOD_V1, KEEL_FOIA_VERSION,
};
use serde_json::{json, Value};

type TestResult = Result<(), Box<dyn Error>>;

const FOIA_DOC: &str = "Case ID: FOIA-2026-8473921\nDocument ID: DOC-918273645\nAgency Code: DOJ\nReview Date: March 3, 2026\nOverall Disposition: partial release\n\nRedactions:\n| Item ID | Exemption Code | CUI Category | PII Class | Action | Page Ref |\n| --- | --- | --- | --- | --- | --- |\n| RED-001 | (b)(6) | PRVCY | email | redact | p.2-4 |\n| RED-002 | (b)(1) | NONE | none | withhold | p.5 |\n";

const ECHO: &str = "SECRET-ECHO-CHECK-7731";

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

/// Request-scoped spies shared with the test after the backend moves into the service.
#[derive(Clone, Default)]
struct Spies {
    tokenizer: Arc<AtomicUsize>,
    inference: Arc<AtomicUsize>,
}

impl Spies {
    fn snapshot(&self) -> (usize, usize) {
        (
            self.tokenizer.load(Ordering::SeqCst),
            self.inference.load(Ordering::SeqCst),
        )
    }
}

struct ScriptedBackend {
    reply: ModelRawOutput,
    spies: Spies,
}

impl GeneratorBackend for ScriptedBackend {
    fn generate_raw(
        &mut self,
        _prompt: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.spies.tokenizer.fetch_add(1, Ordering::SeqCst);
        self.spies.inference.fetch_add(1, Ordering::SeqCst);
        Ok(self.reply.clone())
    }
}

fn fresh_root(tag: &str) -> Result<PathBuf, Box<dyn Error>> {
    let root = std::env::temp_dir()
        .canonicalize()?
        .join(format!("keel-foia-tx-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("bundle"))?;
    Ok(root)
}

#[allow(clippy::too_many_lines)]
fn verified_foia_release(tag: &str) -> Result<(PathBuf, VerifiedRelease), Box<dyn Error>> {
    let root = fresh_root(tag)?;
    let release_dir = root.join("bundle");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack_bytes = fs::read(repo_root.join("packs/gov-foia-cui-v1/pack.json"))?;
    let config_bytes = br#"{"architectures":["Gemma4ForConditionalGeneration"]}"#;
    let tokenizer_bytes = br#"{"version":"1.0"}"#;
    let weights_bytes = b"GGUF-foia-transport-test-weights";

    fs::write(release_dir.join("pack.json"), &pack_bytes)?;
    fs::write(release_dir.join("config.json"), config_bytes)?;
    fs::write(release_dir.join("tokenizer.json"), tokenizer_bytes)?;
    fs::write(release_dir.join("model.gguf"), weights_bytes)?;

    let weights_sha = sha256_hex(weights_bytes);
    let release = json!({
        "schema_version": 1,
        "pack_id": GOV_FOIA_CUI_PACK_ID,
        "pack_kind": "gov_foia_cui",
        "keel_foia_version": KEEL_FOIA_VERSION,
        "foia_cui_spec_version": FOIA_CUI_SPEC_VERSION,
        "catalog_sha256": FOIA_CATALOG_SHA256,
        "package_schema_sha256": FOIA_PACKAGE_SCHEMA_SHA256,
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
        "pack_id": GOV_FOIA_CUI_PACK_ID,
        "quantization": "Q8_0",
        "release_sha256": release_sha,
        "calibration_pool_sha256": "a".repeat(64),
        "score_bp_method": FOIA_SCORE_BP_METHOD_V1,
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
        "pack_id": GOV_FOIA_CUI_PACK_ID,
        "pack_kind": "gov_foia_cui",
        "quantization": "Q8_0",
        "pool_sha256": "b".repeat(64),
        "release_sha256": release_sha,
        "fit_sha256": fit_sha,
        "weights_sha256": weights_sha,
        "oracle_version": FOIA_ORACLE_VERSION,
        "package_schema_sha256": FOIA_PACKAGE_SCHEMA_SHA256,
        "catalog_sha256": FOIA_CATALOG_SHA256,
        "accepted_doc_types": ["foia_exemption_review", "cui_marking_triage", "redaction_boundary_triage"],
        "passed": true,
        "gates": {
            "gate1_escapes": 0,
            "gate1_cases": 6120,
            "gate1_evaluated": 6120,
            "gate2_checked": total_emitted,
            "gate2_valid": total_emitted,
            "gate2_oracle_valid_bp": 10000,
            "gate3_per_doc_type": [
                { "doc_type": "foia_exemption_review", "extractable": 110, "emitted": per_emitted, "exact": per_emitted, "coverage_bp": per_cov },
                { "doc_type": "cui_marking_triage", "extractable": 110, "emitted": per_emitted, "exact": per_emitted, "coverage_bp": per_cov },
                { "doc_type": "redaction_boundary_triage", "extractable": 110, "emitted": per_emitted, "exact": per_emitted, "coverage_bp": per_cov }
            ],
            "gate3_extractable_total": 330,
            "gate3_emitted": total_emitted,
            "gate3_exact": total_emitted,
            "gate3_coverage_bp": total_cov,
            "gate3_wilson_lb_bp": wilson,
            "gate4_negative_total": 102,
            "gate4_evaluated": 102,
            "gate4_unsafe_emissions": 0,
            "gate4_exact_negative_outcomes": 102,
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
    Ok((root, verified))
}

fn default_policy() -> KeelPolicy {
    KeelPolicy::Foia(KeelFoiaPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_FOIA_CUI_PACK_ID.to_owned(),
        pack_kind: PackKind::GovFoiaCui,
        allowed_doc_types: vec![
            FoiaDocType::FoiaExemptionReview,
            FoiaDocType::CuiMarkingTriage,
            FoiaDocType::RedactionBoundaryTriage,
        ],
        pii_floor_policy: FoiaPiiFloorPolicy::StrictNoRawPiiNoClassified,
        max_document_bytes: 4096,
        max_items_per_section: 4,
    })
}

fn count_overlapping(hay: &str, needle: &str) -> usize {
    if needle.is_empty() || needle.len() > hay.len() {
        return 0;
    }
    hay.as_bytes()
        .windows(needle.len())
        .filter(|w| *w == needle.as_bytes())
        .count()
}

fn anchor_for(doc: &str, span: ByteSpan) -> Option<(String, String)> {
    let s = span.start as usize;
    let e = span.end as usize;
    let quote = doc.get(s..e)?;
    let line_start = doc.get(..s)?.rfind('\n').map_or(0, |i| i + 1);
    let line_end = doc
        .get(e..)?
        .find(['\r', '\n'])
        .map_or(doc.len(), |i| e + i);
    let max_left = s - line_start;
    let max_right = line_end - e;
    for extra in 0..=(max_left + max_right) {
        for left in 0..=extra.min(max_left) {
            let right = extra - left;
            if right > max_right {
                continue;
            }
            let anchor = doc.get(s - left..e + right)?;
            if count_overlapping(doc, anchor) == 1 && count_overlapping(anchor, quote) == 1 {
                return Some((anchor.to_owned(), quote.to_owned()));
            }
        }
    }
    None
}

fn to_model_value(doc: &str, value: &Value) -> Result<Value, Box<dyn Error>> {
    match value {
        Value::Object(map) if map.contains_key("span") => {
            let span: ByteSpan = serde_json::from_value(map["span"].clone())?;
            let (anchor, quote) = anchor_for(doc, span).ok_or("no unique anchor")?;
            Ok(json!({ "value": map["value"], "anchor": anchor, "quote": quote }))
        }
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                out.insert(k.clone(), to_model_value(doc, v)?);
            }
            Ok(Value::Object(out))
        }
        Value::Array(items) => Ok(Value::Array(
            items
                .iter()
                .map(|v| to_model_value(doc, v))
                .collect::<Result<_, _>>()?,
        )),
        other => Ok(other.clone()),
    }
}

fn canonical_extraction(doc: &str) -> Result<Value, Box<dyn Error>> {
    let parsed = parse_foia_document(FoiaDocType::FoiaExemptionReview, doc, 4)
        .map_err(keel_core::foia::FoiaRefuseReasonCode::as_str)?;
    Ok(serde_json::to_value(parsed.extraction())?)
}

fn model_output(doc: &str) -> Result<String, Box<dyn Error>> {
    let extraction = to_model_value(doc, &canonical_extraction(doc)?)?;
    Ok(serde_json::to_string(
        &json!({ "status": "extract", "extraction": extraction }),
    )?)
}

fn service_with(
    tag: &str,
    logprob: f64,
) -> Result<(PathBuf, Service<ScriptedBackend>, Spies), Box<dyn Error>> {
    let (root, verified) = verified_foia_release(tag)?;
    let spies = Spies::default();
    let svc = Service::new_with_policy(
        ScriptedBackend {
            reply: ModelRawOutput {
                text: model_output(FOIA_DOC)?,
                token_ids: vec![1; 80],
                token_logprobs: vec![logprob; 80],
                truncated: false,
            },
            spies: spies.clone(),
        },
        verified,
        default_policy(),
    )
    .map_err(|e| format!("service init failed: {e}"))?;
    Ok((root, svc, spies))
}

fn extract_args(doc: &str) -> Value {
    json!({ "schema_version": 1, "doc_type": "foia_exemption_review", "document_text": doc })
}

/// Sends one HTTP request over the in-memory connection and returns `(head, body)`.
fn http_exchange(
    svc: &mut Service<ScriptedBackend>,
    path: &str,
    body: &[u8],
) -> Result<(String, String), Box<dyn Error>> {
    let mut wire = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .into_bytes();
    wire.extend_from_slice(body);
    let mut stream = MemoryStream::new(wire);
    handle_connection(&mut stream, svc)?;
    let raw = String::from_utf8(stream.output)?;
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .ok_or("missing HTTP header/body separator")?;
    Ok((head.to_owned(), body.to_owned()))
}

fn mcp_call(
    svc: &mut Service<ScriptedBackend>,
    id: u64,
    tool: &str,
    args: &Value,
) -> Result<Value, Box<dyn Error>> {
    let frame = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": tool, "arguments": args },
    }))?;
    Ok(mcp::dispatch(svc, &frame).ok_or("missing MCP reply")?)
}

fn mcp_text(reply: &Value) -> Result<&str, Box<dyn Error>> {
    Ok(reply["result"]["content"][0]["text"]
        .as_str()
        .ok_or("missing MCP result.content[0].text")?)
}

fn assert_foia_headers(head: &str, status_line: &str) {
    let head = format!("{head}\r\n");
    assert!(head.starts_with(status_line), "unexpected head:\n{head}");
    assert!(head.contains("\r\nCache-Control: no-store\r\n"), "{head}");
    assert!(
        head.contains("\r\nContent-Type: application/json\r\n"),
        "{head}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn http_and_mcp_foia_responses_are_byte_identical_and_no_store() -> TestResult {
    let (root, mut svc, spies) = service_with("parity", -0.01)?;
    let extract_body = serde_json::to_vec(&extract_args(FOIA_DOC))?;

    // 1. Extract: HTTP body == MCP result.content[0].text byte-for-byte.
    let (head, http_body) = http_exchange(&mut svc, "/v1/keel/foia/extract", &extract_body)?;
    assert_foia_headers(&head, "HTTP/1.1 200 OK");
    assert!(head.contains("x-keel-status: extract"));
    assert!(http_body.contains(r#""status":"extract""#));
    assert!(http_body.contains(r#""score_bp":"#));
    assert_eq!(spies.snapshot(), (1, 1));
    let reply = mcp_call(&mut svc, 1, "keel_extract_foia", &extract_args(FOIA_DOC))?;
    assert_eq!(http_body, mcp_text(&reply)?, "extract parity");
    assert_eq!(reply["result"]["isError"], json!(false));

    // 2. Stage A refusal: parity, and zero tokenizer/runtime calls on both transports.
    let bad_doc = FOIA_DOC.replace(
        "Agency Code: DOJ",
        "Agency Code: DOJ\nRequester Name: Jane Roe",
    );
    let before = spies.snapshot();
    let (head, http_ref) = http_exchange(
        &mut svc,
        "/v1/keel/foia/extract",
        &serde_json::to_vec(&extract_args(&bad_doc))?,
    )?;
    assert_foia_headers(&head, "HTTP/1.1 200 OK");
    assert!(head.contains("x-keel-status: refuse"));
    assert!(http_ref.contains(r#""reason_code":"raw_pii_detected""#));
    assert!(!http_ref.contains("Jane Roe"));
    let reply = mcp_call(&mut svc, 2, "keel_extract_foia", &extract_args(&bad_doc))?;
    assert_eq!(http_ref, mcp_text(&reply)?, "refuse parity");
    assert_eq!(
        spies.snapshot(),
        before,
        "Stage A refusal: 0 tokenizer/runtime calls"
    );

    // 3. Direct /validate (Stage B1): parity, score omitted, zero tokenizer/runtime calls.
    let validate_args = json!({
        "schema_version": 1,
        "doc_type": "foia_exemption_review",
        "document_text": FOIA_DOC,
        "extraction": canonical_extraction(FOIA_DOC)?,
    });
    let (head, http_val) = http_exchange(
        &mut svc,
        "/v1/keel/foia/validate",
        &serde_json::to_vec(&validate_args)?,
    )?;
    assert_foia_headers(&head, "HTTP/1.1 200 OK");
    assert!(http_val.contains(r#""status":"extract""#));
    assert!(!http_val.contains("score_bp"));
    let reply = mcp_call(&mut svc, 3, "keel_validate_foia", &validate_args)?;
    assert_eq!(http_val, mcp_text(&reply)?, "validate parity");

    let mut tampered = validate_args.clone();
    tampered["extraction"]["agency_code"]["value"] = json!("DOD");
    let (_, http_val_ref) = http_exchange(
        &mut svc,
        "/v1/keel/foia/validate",
        &serde_json::to_vec(&tampered)?,
    )?;
    assert!(http_val_ref.contains(r#""reason_code":"span_mismatch""#));
    let reply = mcp_call(&mut svc, 4, "keel_validate_foia", &tampered)?;
    assert_eq!(http_val_ref, mcp_text(&reply)?, "validate refuse parity");
    assert_eq!(
        spies.snapshot(),
        before,
        "/validate: 0 tokenizer/runtime calls"
    );

    // 4. Abstain(low_confidence) parity on a low-confidence worker.
    let (low_root, mut low_svc, _) = service_with("low", -0.5)?;
    let (head, http_abs) = http_exchange(&mut low_svc, "/v1/keel/foia/extract", &extract_body)?;
    assert_foia_headers(&head, "HTTP/1.1 200 OK");
    assert!(head.contains("x-keel-status: abstain"));
    assert!(http_abs.contains(r#""reason_code":"low_confidence""#));
    let reply = mcp_call(
        &mut low_svc,
        5,
        "keel_extract_foia",
        &extract_args(FOIA_DOC),
    )?;
    assert_eq!(http_abs, mcp_text(&reply)?, "abstain parity");

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&low_root);
    Ok(())
}

#[test]
fn mcp_stdio_handshake_lists_only_foia_tools() -> TestResult {
    let (root, mut svc, _) = service_with("stdio", -0.01)?;
    let (_, http_body) = http_exchange(
        &mut svc,
        "/v1/keel/foia/extract",
        &serde_json::to_vec(&extract_args(FOIA_DOC))?,
    )?;

    let frames = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "keel_extract_foia", "arguments": extract_args(FOIA_DOC)}}),
    ];
    let mut input = Vec::new();
    for frame in &frames {
        input.extend_from_slice(serde_json::to_string(frame)?.as_bytes());
        input.push(b'\n');
    }
    let mut output = Vec::new();
    mcp::serve(&mut svc, Cursor::new(input), &mut output)?;
    let replies: Vec<Value> = String::from_utf8(output)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;

    assert_eq!(replies.len(), 3, "notifications/initialized gets no reply");
    assert_eq!(replies[0]["id"], json!(1));
    assert!(replies[0]["result"]["protocolVersion"].is_string());
    assert_eq!(replies[1]["id"], json!(2));
    let names: Vec<&str> = replies[1]["result"]["tools"]
        .as_array()
        .ok_or("tools array")?
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(names, vec!["keel_extract_foia", "keel_validate_foia"]);
    for tool in replies[1]["result"]["tools"].as_array().ok_or("tools")? {
        assert!(tool["inputSchema"].is_object());
    }
    assert_eq!(replies[2]["id"], json!(3));
    assert_eq!(mcp_text(&replies[2])?, http_body, "stdio tools/call parity");

    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn foreign_pack_routes_and_tools_are_rejected() -> TestResult {
    let (root, mut svc, spies) = service_with("foreign", -0.01)?;
    for foreign in [
        "/v1/keel/sql",
        "/v1/keel/validate",
        "/v1/chat/completions",
        "/v1/keel/finance/extract",
        "/v1/keel/finance/validate",
        "/v1/keel/oscal/extract",
        "/v1/keel/oscal/validate",
        "/v1/keel/fhir/extract",
        "/v1/keel/fhir/validate",
    ] {
        let r = route(&mut svc, "POST", foreign, b"{}");
        assert_eq!(r.status, 404, "expected 404 on foreign route {foreign}");
        assert!(r.no_store);
        let (head, _) = http_exchange(&mut svc, foreign, b"{}")?;
        assert_foia_headers(&head, "HTTP/1.1 404 Not Found");
    }
    let r = route(&mut svc, "GET", "/v1/keel/foia/extract", b"");
    assert_eq!(r.status, 405);
    assert_eq!(r.allow, Some("POST"));

    for tool in [
        "keel_generate_sql",
        "keel_validate_sql",
        "keel_extract_finance",
        "keel_validate_finance",
        "keel_extract_oscal",
        "keel_validate_oscal",
        "keel_extract_fhir",
        "keel_validate_fhir",
    ] {
        let reply = mcp_call(&mut svc, 9, tool, &extract_args(FOIA_DOC))?;
        assert_eq!(reply["error"]["code"], json!(-32602), "{tool}");
        assert_eq!(reply["error"]["message"], json!("unknown tool"), "{tool}");
        assert!(reply.get("result").is_none());
    }
    assert_eq!(spies.snapshot(), (0, 0));

    let metadata = route(&mut svc, "GET", "/v1/keel/metadata", b"");
    assert_eq!(metadata.status, 200);
    assert!(metadata.no_store);
    assert!(metadata.body.contains(r#""pack_kind":"gov_foia_cui""#));
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn stage0_faults_are_content_free_with_zero_backend_calls() -> TestResult {
    let (root, mut svc, spies) = service_with("stage0", -0.01)?;
    let doc = format!("{ECHO}\n{FOIA_DOC}");

    // MCP: duplicate decoded keys at every nesting level -> -32600, id null, zero echo.
    let span_dup = format!(
        r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":"keel_validate_foia","arguments":{{"schema_version":1,"doc_type":"foia_exemption_review","document_text":"{ECHO}","extraction":{{"case_id":{{"value":"x","span":{{"start":0,"start":1,"end":2}}}}}}}}}}}}"#
    );
    let frames = [
        format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","id":7,"method":"tools/list"}}"#),
        format!(
            r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":"keel_extract_foia","name":"keel_extract_foia","arguments":{{}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":"keel_extract_foia","arguments":{{"schema_version":1,"doc_type":"foia_exemption_review","document_text":"{ECHO}","document_text":"x"}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":"keel_validate_foia","arguments":{{"schema_version":1,"doc_type":"foia_exemption_review","document_text":"{ECHO}","extraction":{{"case_id":{{}},"case_id":{{}}}}}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":"keel_extract_foia","arguments":{{"schema_version":1,"doc_type":"foia_exemption_review","document_text":"{ECHO}","document_text":"x"}}}}}}"#
        ),
        span_dup,
    ];
    for frame in &frames {
        let reply = mcp::dispatch(&mut svc, frame.as_bytes()).ok_or("missing reply")?;
        assert_eq!(reply["id"], Value::Null, "{frame}");
        assert_eq!(reply["error"]["code"], json!(-32600), "{frame}");
        assert_eq!(reply["error"]["message"], json!("duplicate_json_key"));
        assert!(!reply.to_string().contains(ECHO));
    }

    // MCP: unparseable frame, batch array, and positional array -> content-free, id null.
    for frame in [
        format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/list""#),
        format!(r#"[{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/list"}}]"#),
        format!(r#"["2.0","{ECHO}","tools/list",{{}}]"#),
        format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/list"}} trailing"#),
    ] {
        let reply = mcp::dispatch(&mut svc, frame.as_bytes()).ok_or("missing reply")?;
        assert_eq!(reply["id"], Value::Null, "{frame}");
        let code = reply["error"]["code"].as_i64().ok_or("code")?;
        assert!(code == -32600 || code == -32602, "{frame}: {code}");
        assert!(!reply.to_string().contains(ECHO));
    }

    // MCP: FOIA argument schema faults -> -32602 schema_violation, id null, zero echo.
    let mut number_value = json!({
        "schema_version": 1,
        "doc_type": "foia_exemption_review",
        "document_text": doc,
        "extraction": canonical_extraction(FOIA_DOC)?,
    });
    number_value["extraction"]["case_id"]["value"] = json!(12345);
    let mut float_span = number_value.clone();
    float_span["extraction"]["case_id"]["value"] = json!("FOIA-2026-8473921");
    float_span["extraction"]["case_id"]["span"]["start"] = json!(1.5);
    for (tool, args) in [
        ("keel_validate_foia", number_value.clone()),
        ("keel_validate_foia", float_span),
        (
            "keel_extract_foia",
            json!({"schema_version": 2, "doc_type": "foia_exemption_review", "document_text": doc}),
        ),
        (
            "keel_extract_foia",
            json!({"schema_version": 1, "doc_type": "lab_result_panel", "document_text": doc}),
        ),
        (
            "keel_extract_foia",
            json!({"schema_version": 1, "doc_type": "foia_exemption_review", "document_text": doc, "extra": ECHO}),
        ),
        (
            "keel_extract_foia",
            json!([1, "foia_exemption_review", doc]),
        ),
    ] {
        let reply = mcp_call(&mut svc, 11, tool, &args)?;
        assert_eq!(reply["id"], Value::Null, "{args}");
        assert_eq!(reply["error"]["code"], json!(-32602), "{args}");
        assert_eq!(
            reply["error"]["message"],
            json!("schema_violation"),
            "{args}"
        );
        assert!(!reply.to_string().contains(ECHO));
    }

    // HTTP: Stage 0 faults -> 400 schema_violation / duplicate_json_key, no-store, zero echo.
    let (head, body) = http_exchange(
        &mut svc,
        "/v1/keel/foia/validate",
        &serde_json::to_vec(&number_value)?,
    )?;
    assert_foia_headers(&head, "HTTP/1.1 400 Bad Request");
    assert_eq!(body, r#"{"error":"schema_violation"}"#);
    let dup = format!(
        r#"{{"schema_version":1,"doc_type":"foia_exemption_review","document_text":"{ECHO}","document_text":"x"}}"#
    );
    let (head, body) = http_exchange(&mut svc, "/v1/keel/foia/extract", dup.as_bytes())?;
    assert_foia_headers(&head, "HTTP/1.1 400 Bad Request");
    assert_eq!(body, r#"{"error":"duplicate_json_key"}"#);

    // HTTP: > 64 KiB body -> 413 before any read of the body; no-store.
    let wire = format!(
        "POST /v1/keel/foia/extract HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
        64 * 1024 + 1
    );
    let mut stream = MemoryStream::new(wire);
    handle_connection(&mut stream, &mut svc)?;
    let raw = String::from_utf8(stream.output)?;
    assert_foia_headers(&raw, "HTTP/1.1 413 Payload Too Large");

    // HTTP: Transfer-Encoding and Content-Encoding are rejected.
    for header in ["Transfer-Encoding: chunked", "Content-Encoding: gzip"] {
        let wire = format!(
            "POST /v1/keel/foia/extract HTTP/1.1\r\nHost: localhost\r\n{header}\r\nContent-Length: 2\r\n\r\n{{}}"
        );
        let mut stream = MemoryStream::new(wire);
        handle_connection(&mut stream, &mut svc)?;
        let raw = String::from_utf8(stream.output)?;
        assert_foia_headers(&raw, "HTTP/1.1 400 Bad Request");
    }

    assert_eq!(
        spies.snapshot(),
        (0, 0),
        "Stage 0: 0 tokenizer/runtime calls"
    );
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

/// Asserts a content-free FOIA MCP error reply: `id: null`, the expected code, no result,
/// and no caller bytes.
fn assert_null_id_error(reply: &Value, code: i64, frame: &str) {
    assert_eq!(reply["id"], Value::Null, "{frame}");
    assert_eq!(reply["error"]["code"], json!(code), "{frame}");
    assert!(reply.get("result").is_none(), "{frame}");
    assert!(!reply.to_string().contains(ECHO), "{frame}");
}

#[test]
fn invalid_mcp_params_and_tool_errors_never_echo_the_id() -> TestResult {
    let (root, mut svc, spies) = service_with("m1", -0.01)?;
    let cases = [
        // Handshake methods with non-object params.
        (
            format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/list","params":[]}}"#),
            -32602,
        ),
        (
            format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"initialize","params":"x"}}"#),
            -32602,
        ),
        (
            format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"ping","params":7}}"#),
            -32602,
        ),
        // tools/call faults before FOIA argument parsing.
        (
            format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":[]}}"#),
            -32602,
        ),
        (
            format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call"}}"#),
            -32602,
        ),
        (
            format!(
                r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"arguments":{{}}}}}}"#
            ),
            -32602,
        ),
        (
            format!(
                r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":7}}}}"#
            ),
            -32602,
        ),
        (
            format!(
                r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":"keel_generate_sql","arguments":{{}}}}}}"#
            ),
            -32602,
        ),
        // A numeric id is not echoed either.
        (
            r#"{"jsonrpc":"2.0","id":424242,"method":"tools/list","params":[]}"#.to_owned(),
            -32602,
        ),
        // Unknown method.
        (
            format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"resources/list"}}"#),
            -32601,
        ),
    ];
    for (frame, code) in &cases {
        let reply = mcp::dispatch(&mut svc, frame.as_bytes()).ok_or("missing reply")?;
        assert_null_id_error(&reply, *code, frame);
        assert!(!reply.to_string().contains("424242"), "{frame}");
    }

    // A well-formed request still echoes its own id.
    let ok = mcp::dispatch(
        &mut svc,
        br#"{"jsonrpc":"2.0","id":"ok-1","method":"tools/list","params":{}}"#,
    )
    .ok_or("missing reply")?;
    assert_eq!(ok["id"], json!("ok-1"));
    assert!(ok["result"]["tools"].is_array());

    assert_eq!(spies.snapshot(), (0, 0));
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn unknown_envelope_fields_and_blank_lines_are_refused() -> TestResult {
    let (root, mut svc, spies) = service_with("m3", -0.01)?;

    // Unknown top-level members fail the strict envelope, on every method.
    for frame in [
        format!(r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/list","unexpected":true}}"#),
        format!(
            r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"initialize","params":{{}},"{ECHO}":1}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":"{ECHO}","method":"tools/call","params":{{"name":"keel_extract_foia","arguments":{}}},"meta":{{}}}}"#,
            extract_args(FOIA_DOC)
        ),
        r#"{"jsonrpc":"2.0","method":"notifications/initialized","extra":1}"#.to_owned(),
    ] {
        let reply = mcp::dispatch(&mut svc, frame.as_bytes()).ok_or("missing reply")?;
        assert_null_id_error(&reply, -32600, &frame);
    }

    // stdio: a whitespace-only line gets one content-free reply, and the valid
    // handshake still works in the same session.
    let mut input = Vec::new();
    input.extend_from_slice(b" \n");
    input.extend_from_slice(b"\t\r\n");
    for frame in [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "unexpected": true}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "keel_extract_foia", "arguments": extract_args(FOIA_DOC)}}),
    ] {
        input.extend_from_slice(serde_json::to_string(&frame)?.as_bytes());
        input.push(b'\n');
    }
    let mut output = Vec::new();
    mcp::serve(&mut svc, Cursor::new(input), &mut output)?;
    let replies: Vec<Value> = String::from_utf8(output)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;

    assert_eq!(replies.len(), 6, "{replies:?}");
    for blank in &replies[..2] {
        assert_null_id_error(blank, -32600, "blank line");
        assert_eq!(blank["error"]["message"], json!("parse_error"));
    }
    assert_eq!(replies[2]["id"], json!(1));
    assert!(replies[2]["result"]["protocolVersion"].is_string());
    assert_null_id_error(&replies[3], -32600, "tools/list with unknown member");
    assert_eq!(replies[4]["id"], json!(3));
    assert!(replies[4]["result"]["tools"].is_array());
    assert_eq!(replies[5]["id"], json!(4));
    assert!(mcp_text(&replies[5])?.contains(r#""status":"extract""#));
    assert_eq!(spies.snapshot(), (1, 1), "only the valid tools/call ran");

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
