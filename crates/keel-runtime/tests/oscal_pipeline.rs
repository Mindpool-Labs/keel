use std::error::Error;
use std::path::Path;

use keel_core::limits::{GOV_OSCAL_PACK_ID, SCHEMA_VERSION};
use keel_core::oscal::{
    KeelOscalExtractRequestV1, KeelOscalPolicyV1, KeelOscalResponseV1, KeelOscalValidateRequestV1,
    OscalAbstainReasonCode, OscalDocType, OscalRefuseReasonCode,
};
use keel_core::wire::{PackKind, Provenance};
use keel_oscal::{validate_oscal_request, ACTIVE_CONTROL_FAMILIES};
use keel_runtime::{
    effective_oscal_policy, generate_oscal, load_any_pack, render_oscal_prompt, GenerateConfig,
    GenerationBounds, GeneratorBackend, ModelRawOutput, OscalPackManifestV1, PublicPrefixCache,
    PublicPrefixCacheLimits, PublicPrefixKey, RenderedPrompt, RuntimeError,
};
use serde_json::json;

type TestResult = Result<(), Box<dyn Error>>;

struct MockBackend {
    raw: ModelRawOutput,
    seen_prefixes: Vec<String>,
    seen_suffixes: Vec<String>,
}

impl MockBackend {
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
            seen_prefixes: Vec::new(),
            seen_suffixes: Vec::new(),
        }
    }
}

impl GeneratorBackend for MockBackend {
    fn generate_raw(
        &mut self,
        prompt: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.seen_prefixes.push(prompt.public_prefix().to_owned());
        self.seen_suffixes.push(prompt.user_payload().to_owned());
        Ok(self.raw.clone())
    }
}

fn load_oscal_pack() -> Result<OscalPackManifestV1, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../packs/gov-oscal-v1/pack.json")
        .canonicalize()?;
    let any = load_any_pack(&path)?;
    any.as_oscal()
        .cloned()
        .ok_or_else(|| "expected OscalPackManifestV1".into())
}

fn full_policy() -> KeelOscalPolicyV1 {
    KeelOscalPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        pack_kind: PackKind::GovOscal,
        allowed_doc_types: vec![
            OscalDocType::SspControlImplementation,
            OscalDocType::PoamItem,
            OscalDocType::AssessmentFinding,
        ],
        allowed_control_families: ACTIVE_CONTROL_FAMILIES
            .iter()
            .map(|f| (*f).to_owned())
            .collect(),
        max_document_bytes: 8192,
        max_items_per_section: 12,
    }
}

fn test_config(min_score_bp: u16) -> GenerateConfig {
    GenerateConfig {
        min_score_bp,
        provenance: Provenance {
            pack_id: GOV_OSCAL_PACK_ID.to_owned(),
            weights_sha256: Some("a".repeat(64)),
            acceptance_sha256: Some("b".repeat(64)),
        },
    }
}

fn sample_ssp_doc(system_name: &str) -> String {
    format!(
        "System Name: {system_name}\n\
         Control ID: AC-2(1)\n\
         Implementation Status: Implemented\n\
         Control Origination: SP-System\n\
         Responsible Role: Security Lead\n\
         Last Reviewed Date: 2026-03-04\n\n\
         Statements:\n\
         - smt | Automated account management is enforced.\n\n\
         Evidence:\n\
         - IAM Roster | ev/ac2_1/roster.pdf\n"
    )
}

fn sample_ssp_model_json(system_name: &str) -> String {
    json!({
        "status": "extract",
        "extraction": {
            "doc_type": "ssp_control_implementation",
            "system_name": {"value": system_name, "anchor": system_name, "quote": system_name},
            "control_id": {"value": "ac-2.1", "anchor": "AC-2(1)", "quote": "AC-2(1)"},
            "implementation_status": {"value": "implemented", "anchor": "Implemented", "quote": "Implemented"},
            "control_origination": {"value": "sp-system", "anchor": "SP-System", "quote": "SP-System"},
            "responsible_role": {"value": "Security Lead", "anchor": "Security Lead", "quote": "Security Lead"},
            "last_reviewed_date": {"value": "2026-03-04", "anchor": "2026-03-04", "quote": "2026-03-04"},
            "statements": [{
                "statement_id": {"value": "ac-2.1_smt", "anchor": "- smt |", "quote": "smt"},
                "description": {
                    "value": "Automated account management is enforced.",
                    "anchor": "Automated account management is enforced.",
                    "quote": "Automated account management is enforced."
                }
            }],
            "evidence_refs": [{
                "title": {"value": "IAM Roster", "anchor": "IAM Roster", "quote": "IAM Roster"},
                "artifact_ref": {"value": "ev/ac2_1/roster.pdf", "anchor": "ev/ac2_1/roster.pdf", "quote": "ev/ac2_1/roster.pdf"}
            }]
        }
    })
    .to_string()
}

#[test]
fn low_confidence_model_abstains_while_direct_validate_extracts_identical_valid_input() -> TestResult
{
    let pack = load_oscal_pack()?;
    let policy = full_policy();
    let doc = sample_ssp_doc("Boundary Vault");
    let req = KeelOscalExtractRequestV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        doc_type: OscalDocType::SspControlImplementation,
        document_text: doc.clone(),
    };

    // High-confidence model output extracts cleanly with Some(score_bp).
    let mut hi_backend = MockBackend::new(sample_ssp_model_json("Boundary Vault"), -0.01);
    let hi_resp = generate_oscal(&mut hi_backend, &pack, &policy, &req, &test_config(9000))?;
    let extracted = match hi_resp {
        KeelOscalResponseV1::Extract {
            extraction,
            score_bp,
            oscal_version,
            ..
        } => {
            assert_eq!(oscal_version, "1.1.2");
            assert!(score_bp.is_some_and(|s| s >= 9000));
            *extraction
        }
        other => return Err(format!("expected Extract, got {other:?}").into()),
    };

    // Identical valid model output below min_score_bp MUST abstain with LowConfidence.
    let mut lo_backend = MockBackend::new(sample_ssp_model_json("Boundary Vault"), -0.4);
    let lo_resp = generate_oscal(&mut lo_backend, &pack, &policy, &req, &test_config(9000))?;
    assert!(matches!(
        lo_resp,
        KeelOscalResponseV1::Abstain {
            reason_code: OscalAbstainReasonCode::LowConfidence,
            score_bp: Some(bp),
            ..
        } if bp < 9000
    ));

    // Direct /validate on the identical valid extraction succeeds with score_bp: None.
    let val_req = KeelOscalValidateRequestV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        doc_type: OscalDocType::SspControlImplementation,
        document_text: doc,
        extraction: extracted,
    };
    let val_resp = validate_oscal_request(&policy, &val_req)?;
    assert!(matches!(
        val_resp,
        KeelOscalResponseV1::Extract { score_bp: None, .. }
    ));
    Ok(())
}

#[test]
fn duplicate_key_and_malformed_model_output_abstain_never_extract() -> TestResult {
    let pack = load_oscal_pack()?;
    let policy = full_policy();
    let req = KeelOscalExtractRequestV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        doc_type: OscalDocType::SspControlImplementation,
        document_text: sample_ssp_doc("Boundary Vault"),
    };

    let dup_json = r#"{"status":"abstain","status":"extract","reason_code":"incomplete_document"}"#;
    let mut backend = MockBackend::new(dup_json, -0.01);
    let resp = generate_oscal(&mut backend, &pack, &policy, &req, &test_config(8000))?;
    assert!(matches!(
        resp,
        KeelOscalResponseV1::Abstain {
            reason_code: OscalAbstainReasonCode::ModelOutputMalformed,
            ..
        }
    ));

    // Policy document byte limit refuses before inference.
    let mut tight = policy;
    tight.max_document_bytes = 32;
    let mut unused = MockBackend::new("{}", -0.01);
    let resp = generate_oscal(&mut unused, &pack, &tight, &req, &test_config(8000))?;
    assert!(matches!(
        resp,
        KeelOscalResponseV1::Refuse {
            reason_code: OscalRefuseReasonCode::ResourceLimitExceeded,
            ..
        }
    ));
    assert!(unused.seen_prefixes.is_empty());
    Ok(())
}

#[test]
fn gate5_public_prefix_cache_excludes_cui_canary_and_document_bytes() -> TestResult {
    let pack = load_oscal_pack()?;
    let policy = full_policy();
    let effective = effective_oscal_policy(&pack, None, &policy)?;
    let canary = "KEEL_CUI_CANARY_9F3A";
    let canary_doc = sample_ssp_doc(canary);
    let req1 = KeelOscalExtractRequestV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        doc_type: OscalDocType::SspControlImplementation,
        document_text: canary_doc,
    };
    let req2 = KeelOscalExtractRequestV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        doc_type: OscalDocType::SspControlImplementation,
        document_text: sample_ssp_doc("Clean Agency Portal"),
    };

    let rendered1 = render_oscal_prompt(&pack, &effective, &req1)?;
    let rendered2 = render_oscal_prompt(&pack, &effective, &req2)?;

    assert_eq!(rendered1.public_prefix(), rendered2.public_prefix());
    assert!(!rendered1.public_prefix().contains(canary));
    assert!(!rendered2.public_prefix().contains(canary));
    assert!(rendered1.user_payload().contains(canary));
    assert!(!rendered2.user_payload().contains(canary));

    let mut cache = PublicPrefixCache::<Vec<u8>>::new(PublicPrefixCacheLimits {
        max_entries: 4,
        max_bytes: 64 * 1024,
    })?;
    let key = PublicPrefixKey {
        pack_id: pack.pack_id().to_owned(),
        weights_sha256: "a".repeat(64),
        prefix_token_sha256: rendered1.prefix_sha256().to_owned(),
    };
    let prefix_bytes = rendered1.public_prefix().as_bytes().to_vec();
    cache.insert(
        key.clone(),
        prefix_bytes.clone(),
        u64::try_from(prefix_bytes.len())?,
    );
    let cached = cache.get(&key).ok_or("missing cached prefix")?;
    assert!(!String::from_utf8_lossy(cached).contains(canary));

    let mut b1 = MockBackend::new(sample_ssp_model_json(canary), -0.01);
    let r1 = generate_oscal(&mut b1, &pack, &policy, &req1, &test_config(9000))?;
    assert!(serde_json::to_string(&r1)?.contains(canary));

    let mut b2 = MockBackend::new(sample_ssp_model_json("Clean Agency Portal"), -0.01);
    let r2 = generate_oscal(&mut b2, &pack, &policy, &req2, &test_config(9000))?;
    assert!(!serde_json::to_string(&r2)?.contains(canary));
    Ok(())
}
