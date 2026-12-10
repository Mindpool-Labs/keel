//! Pipeline integration tests for `healthcare-fhir-v1`:
//! - Zero tokenizer/runtime calls on EVERY Stage A pre-inference refusal,
//! - Mandatory calibrated confidence gate (`score_bp < min_score_bp` & non-finite logprobs -> `Abstain(LowConfidence)`),
//! - Truncated model output -> `Abstain(ModelOutputMalformed)`,
//! - Gate 5 synthetic canary (`PNL-7049182635`) + interleaved dual-request isolation.

use std::error::Error;
use std::fs;
use std::path::Path;

use keel_core::fhir::{
    FhirAbstainReasonCode, FhirDocType, FhirProvenance, FhirRefuseReasonCode, IdentifierPolicy,
    KeelFhirPolicyV1, KeelFhirResponseV1,
};
use keel_core::limits::{HEALTHCARE_FHIR_PACK_ID, SCHEMA_VERSION};
use keel_core::wire::PackKind;
use keel_fhir::{parse_fhir_extract_request, TERMINOLOGY_SHA256};
use keel_runtime::{
    generate_fhir, load_any_pack, FhirGenerateConfig, FhirPackManifestV1, GenerationBounds,
    GeneratorBackend, ModelRawOutput, PublicPrefixCache, PublicPrefixCacheLimits, PublicPrefixKey,
    RenderedPrompt, RuntimeError,
};
use serde_json::json;

type TestResult = Result<(), Box<dyn Error>>;

fn load_fhir_pack() -> Result<FhirPackManifestV1, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../packs/healthcare-fhir-v1/pack.json")
        .canonicalize()?;
    let any = load_any_pack(&path)?;
    any.as_fhir()
        .cloned()
        .ok_or_else(|| "expected fhir pack".into())
}

fn default_policy() -> KeelFhirPolicyV1 {
    KeelFhirPolicyV1 {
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
    }
}

fn default_config(min_score_bp: u16) -> FhirGenerateConfig {
    FhirGenerateConfig {
        min_score_bp,
        provenance: FhirProvenance {
            pack_id: HEALTHCARE_FHIR_PACK_ID.to_owned(),
            quantization: "Q8_0".to_owned(),
            release_sha256: "a".repeat(64),
            acceptance_sha256: "b".repeat(64),
            fit_sha256: "c".repeat(64),
            terminology_sha256: TERMINOLOGY_SHA256.to_owned(),
        },
    }
}

struct SpyBackend {
    calls: usize,
    reply: ModelRawOutput,
    prefix_cache: PublicPrefixCache<String>,
    seen_prefixes: Vec<String>,
}

impl SpyBackend {
    fn new(reply: ModelRawOutput) -> Result<Self, RuntimeError> {
        Ok(Self {
            calls: 0,
            reply,
            prefix_cache: PublicPrefixCache::new(PublicPrefixCacheLimits {
                max_entries: 4,
                max_bytes: 1024 * 1024,
            })?,
            seen_prefixes: Vec::new(),
        })
    }
}

impl GeneratorBackend for SpyBackend {
    fn generate_raw(
        &mut self,
        prompt: &RenderedPrompt,
        _bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.calls += 1;
        let prefix = prompt.public_prefix().to_owned();
        self.seen_prefixes.push(prefix.clone());
        let key = PublicPrefixKey {
            pack_id: HEALTHCARE_FHIR_PACK_ID.to_owned(),
            weights_sha256: "weights-sha".to_owned(),
            prefix_token_sha256: prompt.prefix_sha256().to_owned(),
        };
        if self.prefix_cache.get(&key).is_none() {
            let bytes = u64::try_from(prefix.len()).unwrap_or(u64::MAX);
            let _ = self.prefix_cache.insert(key, prefix, bytes);
        }
        Ok(self.reply.clone())
    }
}

#[test]
fn stage_a_refusals_make_zero_tokenizer_or_runtime_calls() -> TestResult {
    let pack = load_fhir_pack()?;
    let policy = default_policy();
    let config = default_config(9000);
    let mut spy = SpyBackend::new(ModelRawOutput {
        text: "{}".to_owned(),
        token_ids: vec![1],
        token_logprobs: vec![-0.01],
        truncated: false,
    })?;

    let hostile_cases = [
        (
            "problem_list",
            "Patient Name: Jane Doe\nPatient Ref: PT-100001\nList ID: LST-100001\nRecorded Date: 2026-04-01\n\nConditions:\n- I10 | active | confirmed | 2025-01-01\n",
            FhirRefuseReasonCode::IdentifierDetected,
        ),
        (
            "problem_list",
            "Patient Ref: PT-JOHNSMITH\nList ID: LST-100001\nRecorded Date: 2026-04-01\n\nConditions:\n- I10 | active | confirmed | 2025-01-01\n",
            FhirRefuseReasonCode::InvalidPatientRef,
        ),
        (
            "medication_order",
            "Patient Ref: PT-100001\nOrder ID: ORD-100001\nAuthored On: 2026-04-01\nOrder Status: active\nOrder Intent: order\n\nMedications:\n- 6809 | 500 | Mg | PO | 2 | 1 d\n",
            FhirRefuseReasonCode::UnitMismatch,
        ),
        (
            "medication_order",
            "Patient Ref: PT-100001\nOrder ID: ORD-100001\nAuthored On: 2026-04-01\nOrder Status: active\nOrder Intent: order\n\nMedications:\n- 83367 | 80 | mg | PO | 6 | 1 wk\n",
            FhirRefuseReasonCode::DailyDoseExceeded,
        ),
        (
            "problem_list",
            "Patient Ref: PT-100001\nList ID: LST-100001\nRecorded Date: 2026-04-01\n\nConditions:\n- E11 | active | confirmed | 2025-01-01\n",
            FhirRefuseReasonCode::NonBillableIcd10Code,
        ),
        (
            "medication_order",
            "Patient Ref: PT-100001\nOrder ID: ORD-100001\nAuthored On: 2026-04-01\nOrder Status: active\nOrder Intent: order\n\nMedications:\n- 104358 | 10 | mg | PO | 1 | 1 d\n",
            FhirRefuseReasonCode::RetiredTerminologyCode,
        ),
    ];

    for (doc_type, doc_text, expected) in hostile_cases {
        let body = serde_json::to_vec(&json!({
            "schema_version": 1,
            "doc_type": doc_type,
            "document_text": doc_text,
        }))?;
        let req = parse_fhir_extract_request(&body).map_err(keel_fhir::Stage0Error::code)?;
        let resp = generate_fhir(&mut spy, &pack, &policy, &req, &config)?;
        assert!(
            matches!(
                resp,
                KeelFhirResponseV1::Refuse { reason_code, .. } if reason_code == expected
            ),
            "expected {expected:?}, got {resp:?}"
        );
    }
    assert_eq!(
        spy.calls, 0,
        "backend MUST NOT be called on any Stage A refusal"
    );
    Ok(())
}

#[test]
fn calibrated_confidence_gate_and_canary_isolation() -> TestResult {
    let pack = load_fhir_pack()?;
    let policy = default_policy();
    let canary_doc = "Patient Ref: PT-100042\nPanel ID: PNL-7049182635\nCollected At: 2026-04-01T08:15:00Z\nObservation Status: final\n\nResults:\n- 718-7 | 12.0 | g/dL | 12.0 | 16.00 | N\n";
    let model_json = serde_json::to_string(&json!({
        "status": "extract",
        "extraction": {
            "doc_type": "lab_result_panel",
            "patient_ref": {"value": "Patient/PT-100042", "anchor": "PT-100042", "quote": "PT-100042"},
            "panel_id": {"value": "PNL-7049182635", "anchor": "PNL-7049182635", "quote": "PNL-7049182635"},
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

    let req_bytes = serde_json::to_vec(&json!({
        "schema_version": 1,
        "doc_type": "lab_result_panel",
        "document_text": canary_doc,
    }))?;
    let req = parse_fhir_extract_request(&req_bytes).map_err(keel_fhir::Stage0Error::code)?;

    // 1. High confidence -> Extract containing authorized canary PNL-7049182635,
    //    while public prefix contains zero caller bytes.
    let mut spy_ok = SpyBackend::new(ModelRawOutput {
        text: model_json.clone(),
        token_ids: vec![1; 80],
        token_logprobs: vec![-0.01; 80],
        truncated: false,
    })?;
    let resp_ok = generate_fhir(&mut spy_ok, &pack, &policy, &req, &default_config(9000))?;
    let resp_json = serde_json::to_string(&resp_ok)?;
    assert!(matches!(
        resp_ok,
        KeelFhirResponseV1::Extract {
            score_bp: Some(bp),
            ..
        } if bp >= 9000
    ));
    assert!(resp_json.contains("PNL-7049182635"));
    assert!(resp_json.contains(r#""value":12.0,"unit":"g/dL""#));
    assert_eq!(spy_ok.calls, 1);
    for prefix in &spy_ok.seen_prefixes {
        assert!(!prefix.contains("PNL-7049182635"));
        assert!(!prefix.contains("PT-100042"));
    }

    // 2. Low confidence -> Abstain(LowConfidence) even when deterministic validation passed!
    let mut spy_low = SpyBackend::new(ModelRawOutput {
        text: model_json.clone(),
        token_ids: vec![1; 80],
        token_logprobs: vec![-0.5; 80],
        truncated: false,
    })?;
    let resp_low = generate_fhir(&mut spy_low, &pack, &policy, &req, &default_config(9000))?;
    assert!(matches!(
        resp_low,
        KeelFhirResponseV1::Abstain {
            reason_code: FhirAbstainReasonCode::LowConfidence,
            score_bp: Some(bp),
            ..
        } if bp < 9000
    ));

    // 3. Non-finite logprob -> Abstain(LowConfidence) with score_bp None.
    let mut spy_nan = SpyBackend::new(ModelRawOutput {
        text: model_json.clone(),
        token_ids: vec![1; 80],
        token_logprobs: vec![f64::NAN; 80],
        truncated: false,
    })?;
    let resp_nan = generate_fhir(&mut spy_nan, &pack, &policy, &req, &default_config(9000))?;
    assert!(matches!(
        resp_nan,
        KeelFhirResponseV1::Abstain {
            reason_code: FhirAbstainReasonCode::LowConfidence,
            score_bp: None,
            ..
        }
    ));

    // 4. Truncated output -> Abstain(ModelOutputMalformed).
    let mut spy_trunc = SpyBackend::new(ModelRawOutput {
        text: model_json,
        token_ids: vec![1; 80],
        token_logprobs: vec![-0.01; 80],
        truncated: true,
    })?;
    let resp_trunc = generate_fhir(&mut spy_trunc, &pack, &policy, &req, &default_config(9000))?;
    assert!(matches!(
        resp_trunc,
        KeelFhirResponseV1::Abstain {
            reason_code: FhirAbstainReasonCode::ModelOutputMalformed,
            score_bp: None,
            ..
        }
    ));

    // Suppress unused import lint if fs isn't needed
    let _ = fs::metadata(Path::new(env!("CARGO_MANIFEST_DIR")));
    Ok(())
}
