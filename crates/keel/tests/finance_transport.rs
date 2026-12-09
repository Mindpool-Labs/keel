use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use keel::daemon::route;
use keel::mcp::{dispatch, MAX_LINE_BYTES};
use keel::service::Service;
use keel_core::finance::{FinanceDocType, KeelFinancePolicyV1};
use keel_core::hash::sha256_hex;
use keel_core::limits::{FINANCE_PACK_ID, MAX_REQUEST_BYTES};
use keel_core::wire::{KeelPolicy, PackKind};
use keel_runtime::{
    verify_release, GenerationBounds, GeneratorBackend, ModelRawOutput, RenderedPrompt,
    RuntimeError, FINANCE_SCORE_BP_METHOD_V1, KEEL_FINANCE_VERSION,
};
use serde_json::json;

type TestResult = Result<(), Box<dyn Error>>;
static COUNTER: AtomicU64 = AtomicU64::new(0);

struct FixedBackend(String);

impl GeneratorBackend for FixedBackend {
    fn generate_raw(
        &mut self,
        _rendered: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        Ok(ModelRawOutput {
            text: self.0.clone(),
            token_ids: vec![1; 40],
            token_logprobs: vec![-0.01; 40],
            truncated: false,
        })
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn build_verified_finance_service(
    model_reply: &str,
) -> Result<(PathBuf, Service<FixedBackend>), Box<dyn Error>> {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir()
        .canonicalize()?
        .join(format!("keel-fin-transport-{}-{n}", std::process::id()));
    let release_dir = root.join("bundle");
    fs::create_dir_all(&release_dir)?;

    let pack_bytes = fs::read(repo_root().join("packs/finance-extract-v1/pack.json"))?;
    let config_bytes = br#"{"architectures":["Gemma4ForConditionalGeneration"]}"#;
    let tokenizer_bytes = br#"{"version":"1.0"}"#;
    let weights_bytes = b"GGUF-finance-transport-test";

    fs::write(release_dir.join("pack.json"), &pack_bytes)?;
    fs::write(release_dir.join("config.json"), config_bytes)?;
    fs::write(release_dir.join("tokenizer.json"), tokenizer_bytes)?;
    fs::write(release_dir.join("model.gguf"), weights_bytes)?;

    let weights_sha = sha256_hex(weights_bytes);
    let release = json!({
        "schema_version": 1,
        "pack_id": FINANCE_PACK_ID,
        "pack_kind": "finance_extract",
        "keel_finance_version": KEEL_FINANCE_VERSION,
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
        "pack_id": FINANCE_PACK_ID,
        "quantization": "Q8_0",
        "release_sha256": release_sha,
        "calibration_pool_sha256": "c".repeat(64),
        "score_bp_method": FINANCE_SCORE_BP_METHOD_V1,
        "min_score_bp": 9000,
        "calibration_items": 100,
        "wilson_lower_bound_bp": 9600,
    });
    let fit_bytes = serde_json::to_vec_pretty(&fit)?;
    let fit_path = root.join("fit.json");
    fs::write(&fit_path, &fit_bytes)?;
    let fit_sha = sha256_hex(&fit_bytes);

    let acceptance = json!({
        "schema_version": 1,
        "pack_id": FINANCE_PACK_ID,
        "pack_kind": "finance_extract",
        "quantization": "Q8_0",
        "pool_sha256": "d".repeat(64),
        "release_sha256": release_sha,
        "fit_sha256": fit_sha,
        "weights_sha256": weights_sha,
        "accepted_doc_types": ["invoice", "balance_sheet", "income_statement"],
        "passed": true,
        "gates": {
            "gate1_escapes": 0,
            "gate1_cases": 6000,
            "gate2_oracle_valid_bp": 10000,
            "gate3_wilson_lb_bp": 9600,
            "gate3_coverage_bp": 8800,
            "gate4_abstain_recall_bp": 9700,
            "gate5_cache_byte_identical": true,
        }
    });
    let acceptance_bytes = serde_json::to_vec_pretty(&acceptance)?;
    let acceptance_path = root.join("acceptance.json");
    fs::write(&acceptance_path, &acceptance_bytes)?;
    let pin = sha256_hex(&acceptance_bytes);

    let verified = verify_release(&release_dir, &acceptance_path, &fit_path, &pin)?;
    let policy = KeelPolicy::Finance(KeelFinancePolicyV1 {
        schema_version: 1,
        pack_id: FINANCE_PACK_ID.to_owned(),
        pack_kind: PackKind::FinanceExtract,
        allowed_doc_types: vec![
            FinanceDocType::Invoice,
            FinanceDocType::BalanceSheet,
            FinanceDocType::IncomeStatement,
        ],
        allowed_currencies: vec!["USD".to_owned()],
        max_document_bytes: 8192,
        max_line_items: 10,
        max_total_statement_lines: 20,
    });
    let service = Service::new_with_policy(FixedBackend(model_reply.to_owned()), verified, policy)
        .map_err(std::io::Error::other)?;
    Ok((root, service))
}

#[test]
fn finance_daemon_and_mcp_routes_enforce_pack_isolation_and_64kib_cap() -> TestResult {
    assert_eq!(MAX_LINE_BYTES, MAX_REQUEST_BYTES);
    assert_eq!(MAX_LINE_BYTES, 64 * 1024);

    let doc = concat!(
        "Vendor: Acme Corp\n",
        "Invoice ID: INV-7\n",
        "Invoice Date: 2026-03-04\n",
        "Currency: USD\n",
        "Audit | 2 | $25.00 | $50.00\n",
        "Subtotal: $50.00\n",
        "Total Due: $50.00\n",
    );
    let reply = r#"{
        "status": "extract",
        "extraction": {
            "doc_type": "invoice",
            "vendor": {"value": "Acme Corp", "anchor": "Vendor: Acme Corp", "quote": "Acme Corp"},
            "invoice_id": {"value": "INV-7", "anchor": "Invoice ID: INV-7", "quote": "INV-7"},
            "invoice_date": {"value": "2026-03-04", "anchor": "Invoice Date: 2026-03-04", "quote": "2026-03-04"},
            "currency": {"value": "USD", "anchor": "Currency: USD", "quote": "USD"},
            "line_items": [{
                "description": {"value": "Audit", "anchor": "Audit | 2", "quote": "Audit"},
                "quantity": {"value": "2", "anchor": "Audit | 2 |", "quote": "2"},
                "unit_price": {"value": "25.00", "anchor": "| 2 | $25.00 |", "quote": "$25.00"},
                "line_total": {"value": "50.00", "anchor": "| $50.00\nSubtotal:", "quote": "$50.00"}
            }],
            "subtotal": {"value": "50.00", "anchor": "Subtotal: $50.00", "quote": "$50.00"},
            "total_amount": {"value": "50.00", "anchor": "Total Due: $50.00", "quote": "$50.00"}
        }
    }"#;
    let (root, mut service) = build_verified_finance_service(reply)?;

    // Finance daemon returns 404 on SQL routes & OpenAI chat route.
    assert_eq!(
        route(&mut service, "POST", "/v1/keel/sql", b"{}").status,
        404
    );
    assert_eq!(
        route(&mut service, "POST", "/v1/keel/validate", b"{}").status,
        404
    );
    assert_eq!(
        route(&mut service, "POST", "/v1/chat/completions", b"{}").status,
        404
    );

    // Metadata advertises finance_extract.
    let meta = route(&mut service, "GET", "/v1/keel/metadata", b"");
    assert_eq!(meta.status, 200);
    assert!(meta.body.contains("\"pack_kind\":\"finance_extract\""));

    // Extract route works.
    let req_body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "pack_id": FINANCE_PACK_ID,
        "doc_type": "invoice",
        "document_text": doc,
    }))?;
    let resp = route(&mut service, "POST", "/v1/keel/finance/extract", &req_body);
    assert_eq!(resp.status, 200);
    assert_eq!(resp.keel_status, Some("extract"));

    // MCP lists finance tools and rejects SQL tools.
    let list_msg = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list"
    }))?;
    let list_reply = dispatch(&mut service, &list_msg).ok_or("expected reply")?;
    let list_str = list_reply.to_string();
    assert!(list_str.contains("keel_extract_finance"));
    assert!(list_str.contains("keel_validate_finance"));
    assert!(!list_str.contains("keel_generate_sql"));

    let bad_tool = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": { "name": "keel_generate_sql", "arguments": {} }
    }))?;
    let bad_reply = dispatch(&mut service, &bad_tool).ok_or("expected reply")?;
    assert!(bad_reply.to_string().contains("unknown tool"));

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
