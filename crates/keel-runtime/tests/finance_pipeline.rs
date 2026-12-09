use std::error::Error;
use std::path::Path;

use keel_core::finance::{
    FinanceAbstainReasonCode, FinanceDocType, KeelFinanceExtractRequestV1, KeelFinancePolicyV1,
    KeelFinanceResponseV1,
};
use keel_core::hash::sha256_hex;
use keel_core::limits::FINANCE_PACK_ID;
use keel_core::wire::{PackKind, Provenance};
use keel_runtime::{
    generate_finance, load_any_pack, render_finance_prompt, score_bp_non_quote, GenerateConfig,
    GenerationBounds, GeneratorBackend, ModelRawOutput, PublicPrefixCache, PublicPrefixCacheLimits,
    PublicPrefixKey, RenderedPrompt, RuntimeError,
};

type TestResult = Result<(), Box<dyn Error>>;

struct MockBackend {
    response: ModelRawOutput,
    seen_prefixes: Vec<String>,
    seen_suffixes: Vec<String>,
}

impl GeneratorBackend for MockBackend {
    fn generate_raw(
        &mut self,
        rendered: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.seen_prefixes.push(rendered.public_prefix().to_owned());
        self.seen_suffixes.push(rendered.user_payload().to_owned());
        Ok(self.response.clone())
    }
}

fn load_fin_pack() -> Result<keel_runtime::FinancePackManifestV1, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../packs/finance-extract-v1/pack.json")
        .canonicalize()?;
    let any = load_any_pack(&path)?;
    any.as_finance()
        .cloned()
        .ok_or_else(|| "expected finance pack".into())
}

fn fin_policy() -> KeelFinancePolicyV1 {
    KeelFinancePolicyV1 {
        schema_version: 1,
        pack_id: FINANCE_PACK_ID.to_owned(),
        pack_kind: PackKind::FinanceExtract,
        allowed_doc_types: vec![
            FinanceDocType::Invoice,
            FinanceDocType::BalanceSheet,
            FinanceDocType::IncomeStatement,
        ],
        allowed_currencies: vec!["USD".to_owned(), "EUR".to_owned()],
        max_document_bytes: 8192,
        max_line_items: 10,
        max_total_statement_lines: 20,
    }
}

fn fin_config(min_score_bp: u16) -> GenerateConfig {
    GenerateConfig {
        min_score_bp,
        provenance: Provenance {
            pack_id: FINANCE_PACK_ID.to_owned(),
            weights_sha256: Some("a".repeat(64)),
            acceptance_sha256: Some("b".repeat(64)),
        },
    }
}

#[test]
fn non_quote_score_excludes_anchor_and_quote_and_gates_low_confidence() -> TestResult {
    let pack = load_fin_pack()?;
    let policy = fin_policy();
    let doc = concat!(
        "Vendor: Acme Corp\n",
        "Invoice ID: INV-99\n",
        "Invoice Date: 2026-03-04\n",
        "Currency: USD\n",
        "Consulting | 2 | $50.00 | $100.00\n",
        "Subtotal: $100.00\n",
        "Total Due: $100.00\n",
    );
    let model_json = r#"{
        "status": "extract",
        "extraction": {
            "doc_type": "invoice",
            "vendor": {"value": "Acme Corp", "anchor": "Vendor: Acme Corp", "quote": "Acme Corp"},
            "invoice_id": {"value": "INV-99", "anchor": "Invoice ID: INV-99", "quote": "INV-99"},
            "invoice_date": {"value": "2026-03-04", "anchor": "Invoice Date: 2026-03-04", "quote": "2026-03-04"},
            "currency": {"value": "USD", "anchor": "Currency: USD", "quote": "USD"},
            "line_items": [{
                "description": {"value": "Consulting", "anchor": "Consulting | 2", "quote": "Consulting"},
                "quantity": {"value": "2", "anchor": "| 2 | $50.00", "quote": "2"},
                "unit_price": {"value": "50.00", "anchor": "| 2 | $50.00 |", "quote": "$50.00"},
                "line_total": {"value": "100.00", "anchor": "| $100.00\nSubtotal:", "quote": "$100.00"}
            }],
            "subtotal": {"value": "100.00", "anchor": "Subtotal: $100.00", "quote": "$100.00"},
            "total_amount": {"value": "100.00", "anchor": "Total Due: $100.00", "quote": "$100.00"}
        }
    }"#;

    let req = KeelFinanceExtractRequestV1 {
        schema_version: 1,
        pack_id: FINANCE_PACK_ID.to_owned(),
        doc_type: FinanceDocType::Invoice,
        document_text: doc.to_owned(),
    };

    // High confidence -> Extract.
    let mut backend = MockBackend {
        response: ModelRawOutput {
            text: model_json.to_owned(),
            token_ids: vec![1; 40],
            token_logprobs: vec![-0.02; 40],
            truncated: false,
        },
        seen_prefixes: Vec::new(),
        seen_suffixes: Vec::new(),
    };
    let resp = generate_finance(&mut backend, &pack, &policy, &req, &fin_config(9000))?;
    assert_eq!(resp.status_str(), "extract");

    // Low confidence below min_score_bp -> Abstain(LowConfidence).
    let mut low_backend = MockBackend {
        response: ModelRawOutput {
            text: model_json.to_owned(),
            token_ids: vec![1; 40],
            token_logprobs: vec![-0.5; 40],
            truncated: false,
        },
        seen_prefixes: Vec::new(),
        seen_suffixes: Vec::new(),
    };
    let low_resp = generate_finance(&mut low_backend, &pack, &policy, &req, &fin_config(9000))?;
    assert!(matches!(
        low_resp,
        KeelFinanceResponseV1::Abstain {
            reason_code: FinanceAbstainReasonCode::LowConfidence,
            ..
        }
    ));

    // Empty logprobs -> mandatory Abstain(LowConfidence).
    assert_eq!(score_bp_non_quote(model_json, &[]), None);
    Ok(())
}

#[test]
fn alternating_documents_never_leak_into_public_prefix_cache() -> TestResult {
    let pack = load_fin_pack()?;
    let policy = fin_policy();
    let req_a = KeelFinanceExtractRequestV1 {
        schema_version: 1,
        pack_id: FINANCE_PACK_ID.to_owned(),
        doc_type: FinanceDocType::Invoice,
        document_text: "SECRET_TENANT_A_DOC_12345".to_owned(),
    };
    let req_b = KeelFinanceExtractRequestV1 {
        schema_version: 1,
        pack_id: FINANCE_PACK_ID.to_owned(),
        doc_type: FinanceDocType::BalanceSheet,
        document_text: "SECRET_TENANT_B_DOC_67890".to_owned(),
    };

    let prompt_a = render_finance_prompt(&pack, &policy, &req_a)?;
    let prompt_b = render_finance_prompt(&pack, &policy, &req_b)?;

    assert_eq!(prompt_a.public_prefix(), prompt_b.public_prefix());
    assert!(prompt_a.public_prefix().contains(pack.system_prompt()));
    assert!(!prompt_a.public_prefix().contains("SECRET_TENANT_A"));
    assert!(!prompt_b.public_prefix().contains("SECRET_TENANT_B"));
    assert_eq!(prompt_a.prefix_sha256(), prompt_b.prefix_sha256());

    let mut cache: PublicPrefixCache<Vec<u8>> =
        PublicPrefixCache::new(PublicPrefixCacheLimits::default())?;
    let key = PublicPrefixKey {
        pack_id: FINANCE_PACK_ID.to_owned(),
        weights_sha256: "a".repeat(64),
        prefix_token_sha256: sha256_hex(prompt_a.public_prefix().as_bytes()),
    };
    assert!(cache.insert(key.clone(), b"kv-prefix".to_vec(), 9));
    assert_eq!(cache.get(&key), Some(&b"kv-prefix".to_vec()));
    assert_eq!(cache.stats().hits, 1);
    Ok(())
}
