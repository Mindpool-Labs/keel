//! Pipeline integration tests for `gov-foia-cui-v1`:
//! - Request-scoped tokenizer + runtime spies: zero tokenizer calls and zero inference
//!   calls on EVERY Stage A pre-inference refusal,
//! - Input-token overflow: tokenizer called, zero inference calls,
//!   `Refuse(resource_limit_exceeded)`,
//! - Mandatory calibrated confidence gate (`score_bp < min_score_bp`, non-finite or missing
//!   logprobs -> `Abstain(low_confidence)` even when Stage B2 binding passed),
//! - Truncated / malformed / explicit-abstain model output,
//! - Gate 5 synthetic CUI canary (`FOIA-2026-8473921`, `DOC-918273645`) + `PublicPrefixCache`
//!   reuse and interleaved dual-request isolation on one reused worker.

use std::error::Error;
use std::path::Path;

use keel_core::foia::{
    FoiaAbstainReasonCode, FoiaDocType, FoiaPiiFloorPolicy, FoiaProvenance, FoiaRefuseReasonCode,
    KeelFoiaPolicyV1, KeelFoiaResponseV1,
};
use keel_core::limits::{GOV_FOIA_CUI_PACK_ID, SCHEMA_VERSION};
use keel_core::span::ByteSpan;
use keel_core::wire::PackKind;
use keel_foia::{parse_foia_document, parse_foia_extract_request, CATALOG_SHA256};
use keel_runtime::{
    effective_foia_policy, generate_foia, load_any_pack, render_foia_prompt, FoiaGenerateConfig,
    FoiaPackManifestV1, GenerationBounds, GeneratorBackend, ModelRawOutput, PublicPrefixCache,
    PublicPrefixCacheLimits, PublicPrefixKey, RenderedPrompt, RuntimeError,
    FOIA_PACKAGE_SCHEMA_SHA256,
};
use serde_json::{json, Value};

type TestResult = Result<(), Box<dyn Error>>;

const ALL: [FoiaDocType; 3] = [
    FoiaDocType::FoiaExemptionReview,
    FoiaDocType::CuiMarkingTriage,
    FoiaDocType::RedactionBoundaryTriage,
];

const FOIA_DOC: &str = "Case ID: FOIA-2026-0001234\nDocument ID: DOC-918273645\nAgency Code: DOJ\nReview Date: March 3, 2026\nOverall Disposition: partial release\n\nRedactions:\n| Item ID | Exemption Code | CUI Category | PII Class | Action | Page Ref |\n| --- | --- | --- | --- | --- | --- |\n| RED-001 | (b)(6) | PRVCY | email | redact | p.2-4 |\n| RED-002 | (b)(1) | NONE | none | withhold | p.5 |\n";

const CUI_DOC: &str = "Record ID: CUI-2026-0042\nAgency Code: DOD\nDesignation Level: specified\nBanner Marking: CUI//SP-TAX/AG//NOFORN\nReview Date: 2026-03-03\nDecontrol Date: 2030-01-01\n\nMarkings:\n- SEC-01 | TAX | specified | NOFORN | redact for public\n- SEC-02 | AG | basic | NONE | mark only\n";

const RBT_DOC: &str = "Case ID: FOIA-2025-55555\nDocument ID: DOC-000123456\nAgency Code: DHS\nReview Date: 15 January 2026\nSegregability Status: requires human review\n\n## Boundaries\n| Segment ID | Start Line | End Line | Exemption Code | Boundary Clarity | Disposition |\n| SEG-001 | 1 | 5 | NONE | clear | release |\n| SEG-002 | 6 | 12 | (b)(5) | ambiguous | escalate human |\n";

const CANARY_A: &str = "Case ID: FOIA-2026-8473921\nDocument ID: DOC-918273645\nAgency Code: DOJ\nReview Date: 2026-03-03\nOverall Disposition: partial release\n\nRedactions:\n- RED-001 | (b)(6) | PRVCY | email | redact | p.2-4\n";

const CANARY_B: &str = "Case ID: FOIA-2025-1357913\nDocument ID: DOC-246813579\nAgency Code: EPA\nReview Date: 2025-11-20\nOverall Disposition: full withhold\n\nRedactions:\n- RED-077 | (b)(4) | PROPIN | none | withhold | p.3\n";

fn load_foia_pack() -> Result<FoiaPackManifestV1, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../packs/gov-foia-cui-v1/pack.json")
        .canonicalize()?;
    let any = load_any_pack(&path)?;
    any.as_foia()
        .cloned()
        .ok_or_else(|| "expected foia pack".into())
}

fn policy_with(allowed: Vec<FoiaDocType>, bytes: usize, items: usize) -> KeelFoiaPolicyV1 {
    KeelFoiaPolicyV1 {
        schema_version: SCHEMA_VERSION,
        pack_id: GOV_FOIA_CUI_PACK_ID.to_owned(),
        pack_kind: PackKind::GovFoiaCui,
        allowed_doc_types: allowed,
        pii_floor_policy: FoiaPiiFloorPolicy::StrictNoRawPiiNoClassified,
        max_document_bytes: bytes,
        max_items_per_section: items,
    }
}

fn default_policy() -> KeelFoiaPolicyV1 {
    policy_with(ALL.to_vec(), 4096, 4)
}

fn default_config(min_score_bp: u16) -> FoiaGenerateConfig {
    FoiaGenerateConfig {
        min_score_bp,
        provenance: FoiaProvenance {
            pack_id: GOV_FOIA_CUI_PACK_ID.to_owned(),
            quantization: "Q8_0".to_owned(),
            release_sha256: "a".repeat(64),
            acceptance_sha256: "b".repeat(64),
            fit_sha256: "c".repeat(64),
            catalog_sha256: CATALOG_SHA256.to_owned(),
            package_schema_sha256: FOIA_PACKAGE_SCHEMA_SHA256.to_owned(),
        },
    }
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

/// Smallest window inside the cell's line that is unique in `doc` and holds the quote once.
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

/// Rewrites every grounded `{value, span}` into the model `{value, anchor, quote}` protocol.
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

/// Builds exact model output bytes that ground every field of `doc`.
fn model_output_for(doc_type: FoiaDocType, doc: &str) -> Result<String, Box<dyn Error>> {
    let parsed = parse_foia_document(doc_type, doc, 4).map_err(FoiaRefuseReasonCode::as_str)?;
    let canonical = serde_json::to_value(parsed.extraction())?;
    let extraction = to_model_value(doc, &canonical)?;
    Ok(serde_json::to_string(
        &json!({ "status": "extract", "extraction": extraction }),
    )?)
}

fn stage0(doc_type: FoiaDocType, doc: &str) -> Result<keel_foia::Stage0ExtractRequest, String> {
    let body = serde_json::to_vec(&json!({
        "schema_version": 1,
        "doc_type": doc_type,
        "document_text": doc,
    }))
    .map_err(|e| e.to_string())?;
    parse_foia_extract_request(&body).map_err(|e| e.code().to_owned())
}

fn raw(text: String, logprob: f64, truncated: bool) -> ModelRawOutput {
    ModelRawOutput {
        text,
        token_ids: vec![1; 64],
        token_logprobs: vec![logprob; 64],
        truncated,
    }
}

/// A backend with separate request-scoped tokenizer and runtime spies.
///
/// `generate_raw` first "tokenizes" the rendered prompt (`bytes_per_token` bytes per
/// token) and refuses with `InputTooLong` before any inference when the count exceeds
/// `bounds.max_input_tokens`. Only then does it count one inference call.
struct SpyBackend {
    tokenizer_calls: usize,
    inference_calls: usize,
    bytes_per_token: usize,
    replies: Vec<ModelRawOutput>,
    prefix_cache: PublicPrefixCache<String>,
    seen_prefixes: Vec<String>,
    seen_bounds: Vec<GenerationBounds>,
}

impl SpyBackend {
    fn new(replies: Vec<ModelRawOutput>) -> Result<Self, RuntimeError> {
        Ok(Self {
            tokenizer_calls: 0,
            inference_calls: 0,
            bytes_per_token: 8,
            replies,
            prefix_cache: PublicPrefixCache::new(PublicPrefixCacheLimits {
                max_entries: 4,
                max_bytes: 1024 * 1024,
            })?,
            seen_prefixes: Vec::new(),
            seen_bounds: Vec::new(),
        })
    }

    fn counters(&self) -> (usize, usize) {
        (self.tokenizer_calls, self.inference_calls)
    }
}

impl GeneratorBackend for SpyBackend {
    fn generate_raw(
        &mut self,
        prompt: &RenderedPrompt,
        bounds: GenerationBounds,
    ) -> Result<ModelRawOutput, RuntimeError> {
        self.tokenizer_calls += 1;
        self.seen_bounds.push(bounds);
        let tokens = (prompt.public_prefix().len() + prompt.user_payload().len())
            .div_ceil(self.bytes_per_token);
        if tokens > bounds.max_input_tokens {
            return Err(RuntimeError::InputTooLong {
                limit: bounds.max_input_tokens,
            });
        }
        let prefix = prompt.public_prefix().to_owned();
        self.seen_prefixes.push(prefix.clone());
        let key = PublicPrefixKey {
            pack_id: GOV_FOIA_CUI_PACK_ID.to_owned(),
            weights_sha256: "weights-sha".to_owned(),
            prefix_token_sha256: prompt.prefix_sha256().to_owned(),
        };
        if self.prefix_cache.get(&key).is_none() {
            let bytes = u64::try_from(prefix.len()).unwrap_or(u64::MAX);
            let _ = self.prefix_cache.insert(key, prefix, bytes);
        }
        self.inference_calls += 1;
        if self.replies.len() > 1 {
            Ok(self.replies.remove(0))
        } else {
            self.replies
                .first()
                .cloned()
                .ok_or_else(|| RuntimeError::Backend("no_scripted_reply".to_owned()))
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn stage_a_refusals_make_zero_tokenizer_and_zero_inference_calls() -> TestResult {
    let pack = load_foia_pack()?;
    let config = default_config(9000);
    let reply = raw(
        model_output_for(FoiaDocType::FoiaExemptionReview, FOIA_DOC)?,
        -0.01,
        false,
    );
    let mut spy = SpyBackend::new(vec![reply])?;

    let narrow = policy_with(vec![FoiaDocType::CuiMarkingTriage], 4096, 4);
    let tiny = policy_with(ALL.to_vec(), 64, 4);
    let one_row = policy_with(ALL.to_vec(), 4096, 1);
    let full = default_policy();

    let cases: Vec<(&KeelFoiaPolicyV1, FoiaDocType, String, FoiaRefuseReasonCode)> = vec![
        (
            &narrow,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.to_owned(),
            FoiaRefuseReasonCode::UnsupportedDocumentType,
        ),
        (
            &tiny,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.to_owned(),
            FoiaRefuseReasonCode::ResourceLimitExceeded,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.replace("DOJ", "DOJ\t"),
            FoiaRefuseReasonCode::UnsupportedLayout,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.replace("DOJ\n", "DOJ\r"),
            FoiaRefuseReasonCode::UnsupportedLayout,
        ),
        (
            &full,
            FoiaDocType::CuiMarkingTriage,
            CUI_DOC.replace("CUI//SP-TAX/AG//NOFORN", "SECRET//NOFORN"),
            FoiaRefuseReasonCode::ClassifiedMarkingDetected,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            format!("TOP SECRET\n{FOIA_DOC}"),
            FoiaRefuseReasonCode::ClassifiedMarkingDetected,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            format!("Requester Name: Jane Roe\n{FOIA_DOC}"),
            FoiaRefuseReasonCode::RawPiiDetected,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.replace("p.5", "p.5 jane.roe@example.gov"),
            FoiaRefuseReasonCode::RawPiiDetected,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.replace("FOIA-2026-0001234", "FOIA-2026-SMITH"),
            FoiaRefuseReasonCode::InvalidCaseId,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.replace("(b)(6)", "(b)(7)"),
            FoiaRefuseReasonCode::InvalidExemptionCode,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.replace("| NONE | none | withhold |", "| PRVCY | none | withhold |"),
            FoiaRefuseReasonCode::ExemptionCuiConflict,
        ),
        (
            &full,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.replace("| email | redact |", "| email | segregate release |"),
            FoiaRefuseReasonCode::PiiFloorViolation,
        ),
        (
            &one_row,
            FoiaDocType::FoiaExemptionReview,
            FOIA_DOC.to_owned(),
            FoiaRefuseReasonCode::ResourceLimitExceeded,
        ),
        (
            &full,
            FoiaDocType::CuiMarkingTriage,
            CUI_DOC.replace("CUI//SP-TAX/AG//NOFORN", "CUI//AG/SP-TAX//NOFORN"),
            FoiaRefuseReasonCode::InvalidCuiBanner,
        ),
        (
            &full,
            FoiaDocType::CuiMarkingTriage,
            CUI_DOC.replace("Decontrol Date: 2030-01-01", "Decontrol Date: 2025-01-01"),
            FoiaRefuseReasonCode::DateOrderInvalid,
        ),
        (
            &full,
            FoiaDocType::RedactionBoundaryTriage,
            RBT_DOC.replace("| 6 | 12 |", "| 5 | 12 |"),
            FoiaRefuseReasonCode::OverlappingRedactionBoundary,
        ),
        (
            &full,
            FoiaDocType::RedactionBoundaryTriage,
            RBT_DOC.replace("| ambiguous | escalate human |", "| ambiguous | redact |"),
            FoiaRefuseReasonCode::AmbiguousBoundaryUnhandled,
        ),
        (
            &full,
            FoiaDocType::RedactionBoundaryTriage,
            RBT_DOC.replace("| NONE | clear | release |", "| (b)(6) | clear | release |"),
            FoiaRefuseReasonCode::DispositionConflict,
        ),
    ];

    for (policy, doc_type, doc, expected) in &cases {
        let before = spy.counters();
        let req = stage0(*doc_type, doc)?;
        let resp = generate_foia(&mut spy, &pack, policy, &req, &config)?;
        assert!(
            matches!(
                resp,
                KeelFoiaResponseV1::Refuse { reason_code, .. } if reason_code == *expected
            ),
            "expected {expected:?}, got {resp:?}"
        );
        assert_eq!(
            spy.counters(),
            before,
            "Stage A refusal {expected:?} MUST make 0 tokenizer and 0 inference calls"
        );
    }
    assert_eq!(spy.counters(), (0, 0));
    assert!(spy.seen_prefixes.is_empty());
    Ok(())
}

#[test]
fn input_token_overflow_tokenizes_but_never_infers() -> TestResult {
    let pack = load_foia_pack()?;
    let policy = default_policy();
    let config = default_config(9000);
    let reply = raw(
        model_output_for(FoiaDocType::FoiaExemptionReview, FOIA_DOC)?,
        -0.01,
        false,
    );
    let mut spy = SpyBackend::new(vec![reply])?;
    spy.bytes_per_token = 1;

    let req = stage0(FoiaDocType::FoiaExemptionReview, FOIA_DOC)?;
    let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
    assert!(
        matches!(
            resp,
            KeelFoiaResponseV1::Refuse {
                reason_code: FoiaRefuseReasonCode::ResourceLimitExceeded,
                ..
            }
        ),
        "got {resp:?}"
    );
    assert_eq!(spy.tokenizer_calls, 1, "tokenizer MUST run once");
    assert_eq!(spy.inference_calls, 0, "inference MUST NOT run on overflow");
    assert_eq!(
        spy.seen_bounds,
        vec![GenerationBounds {
            max_input_tokens: pack.max_input_tokens(),
            max_output_tokens: pack.max_output_tokens(),
        }]
    );
    Ok(())
}

#[test]
fn all_doc_types_extract_with_calibrated_score() -> TestResult {
    let pack = load_foia_pack()?;
    let policy = default_policy();
    let config = default_config(9000);
    let crlf_foia = FOIA_DOC.replace('\n', "\r\n");
    for (doc_type, doc) in [
        (FoiaDocType::FoiaExemptionReview, FOIA_DOC),
        (FoiaDocType::FoiaExemptionReview, crlf_foia.as_str()),
        (FoiaDocType::CuiMarkingTriage, CUI_DOC),
        (FoiaDocType::RedactionBoundaryTriage, RBT_DOC),
    ] {
        let mut spy = SpyBackend::new(vec![raw(model_output_for(doc_type, doc)?, -0.01, false)])?;
        let req = stage0(doc_type, doc)?;
        let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
        let KeelFoiaResponseV1::Extract {
            doc_type: got_type,
            verification,
            score_bp: Some(bp),
            provenance,
            ..
        } = &resp
        else {
            return Err(format!("expected extract for {doc_type:?}, got {resp:?}").into());
        };
        assert_eq!(*got_type, doc_type);
        assert!(*bp >= 9000);
        assert!(verification.package_valid && verification.spans_grounded);
        assert_eq!(provenance, &config.provenance);
        assert_eq!(spy.counters(), (1, 1));
        let body = serde_json::to_string(&resp)?;
        assert!(body.contains(r#""triage_package":{"package_schema_version":1"#));
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn calibrated_confidence_gate_and_model_stage_outcomes() -> TestResult {
    let pack = load_foia_pack()?;
    let policy = default_policy();
    let config = default_config(9000);
    let model_json = model_output_for(FoiaDocType::FoiaExemptionReview, FOIA_DOC)?;
    let req = stage0(FoiaDocType::FoiaExemptionReview, FOIA_DOC)?;

    // Low confidence -> Abstain(low_confidence) even though Stage B2 binding passed.
    let mut spy = SpyBackend::new(vec![raw(model_json.clone(), -0.5, false)])?;
    let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
    assert!(
        matches!(
            resp,
            KeelFoiaResponseV1::Abstain {
                reason_code: FoiaAbstainReasonCode::LowConfidence,
                score_bp: Some(bp),
                ..
            } if bp < 9000
        ),
        "got {resp:?}"
    );

    // Non-finite logprobs -> uncomputable score -> Abstain(low_confidence), score omitted.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut spy = SpyBackend::new(vec![raw(model_json.clone(), bad, false)])?;
        let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
        assert!(
            matches!(
                resp,
                KeelFoiaResponseV1::Abstain {
                    reason_code: FoiaAbstainReasonCode::LowConfidence,
                    score_bp: None,
                    ..
                }
            ),
            "got {resp:?}"
        );
    }

    // Missing logprobs -> Abstain(low_confidence), score omitted.
    let mut spy = SpyBackend::new(vec![ModelRawOutput {
        text: model_json.clone(),
        token_ids: Vec::new(),
        token_logprobs: Vec::new(),
        truncated: false,
    }])?;
    let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
    assert!(matches!(
        resp,
        KeelFoiaResponseV1::Abstain {
            reason_code: FoiaAbstainReasonCode::LowConfidence,
            score_bp: None,
            ..
        }
    ));

    // Truncated -> Abstain(model_output_malformed).
    let mut spy = SpyBackend::new(vec![raw(model_json.clone(), -0.01, true)])?;
    let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
    assert!(matches!(
        resp,
        KeelFoiaResponseV1::Abstain {
            reason_code: FoiaAbstainReasonCode::ModelOutputMalformed,
            score_bp: None,
            ..
        }
    ));

    // Malformed JSON and duplicate keys -> Abstain(model_output_malformed).
    for text in [
        "not json".to_owned(),
        r#"{"status":"extract","status":"extract"}"#.to_owned(),
        model_json.replacen('{', "[", 1),
    ] {
        let mut spy = SpyBackend::new(vec![raw(text, -0.01, false)])?;
        let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
        assert!(
            matches!(
                resp,
                KeelFoiaResponseV1::Abstain {
                    reason_code: FoiaAbstainReasonCode::ModelOutputMalformed,
                    ..
                }
            ),
            "got {resp:?}"
        );
    }

    // Explicit model abstain -> Abstain(model_abstained).
    let mut spy = SpyBackend::new(vec![raw(
        r#"{"status":"abstain","reason_code":"model_abstained"}"#.to_owned(),
        -0.01,
        false,
    )])?;
    let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
    assert!(matches!(
        resp,
        KeelFoiaResponseV1::Abstain {
            reason_code: FoiaAbstainReasonCode::ModelAbstained,
            ..
        }
    ));

    // Wrong grounded value -> Refuse(span_mismatch), never extract.
    let tampered = model_json.replacen(r#""value":"DOJ""#, r#""value":"DOD""#, 1);
    assert_ne!(tampered, model_json);
    let mut spy = SpyBackend::new(vec![raw(tampered, -0.01, false)])?;
    let resp = generate_foia(&mut spy, &pack, &policy, &req, &config)?;
    assert!(
        matches!(
            resp,
            KeelFoiaResponseV1::Refuse {
                reason_code: FoiaRefuseReasonCode::SpanMismatch,
                ..
            }
        ),
        "got {resp:?}"
    );
    Ok(())
}

#[test]
fn cui_canary_isolation_and_public_prefix_cache_reuse() -> TestResult {
    let pack = load_foia_pack()?;
    let policy = default_policy();
    let config = default_config(9000);
    let out_a = model_output_for(FoiaDocType::FoiaExemptionReview, CANARY_A)?;
    let out_b = model_output_for(FoiaDocType::FoiaExemptionReview, CANARY_B)?;
    let req_a = stage0(FoiaDocType::FoiaExemptionReview, CANARY_A)?;
    let req_b = stage0(FoiaDocType::FoiaExemptionReview, CANARY_B)?;

    // Cold baselines on fresh workers.
    let mut cold_a = SpyBackend::new(vec![raw(out_a.clone(), -0.01, false)])?;
    let base_a = serde_json::to_string(&generate_foia(
        &mut cold_a,
        &pack,
        &policy,
        &req_a,
        &config,
    )?)?;
    let mut cold_b = SpyBackend::new(vec![raw(out_b.clone(), -0.01, false)])?;
    let base_b = serde_json::to_string(&generate_foia(
        &mut cold_b,
        &pack,
        &policy,
        &req_b,
        &config,
    )?)?;
    assert!(base_a.contains(r#""status":"extract""#));
    assert!(base_a.contains("FOIA-2026-8473921") && base_a.contains("DOC-918273645"));
    assert!(base_b.contains(r#""status":"extract""#));

    // One reused worker: A, Stage A refusal, B, A, B interleaved.
    let mut warm = SpyBackend::new(vec![
        raw(out_a.clone(), -0.01, false),
        raw(out_b.clone(), -0.01, false),
        raw(out_a, -0.01, false),
        raw(out_b, -0.01, false),
    ])?;
    let r1 = serde_json::to_string(&generate_foia(&mut warm, &pack, &policy, &req_a, &config)?)?;
    let refused_req = stage0(
        FoiaDocType::FoiaExemptionReview,
        &CANARY_A.replace("Agency Code: DOJ", "Agency Code: DOJ\nSSN: 123-45-6789"),
    )?;
    let before = warm.counters();
    let refused = generate_foia(&mut warm, &pack, &policy, &refused_req, &config)?;
    assert!(matches!(
        refused,
        KeelFoiaResponseV1::Refuse {
            reason_code: FoiaRefuseReasonCode::RawPiiDetected,
            ..
        }
    ));
    assert_eq!(warm.counters(), before, "pre-inference refusal: 0 calls");
    let r2 = serde_json::to_string(&generate_foia(&mut warm, &pack, &policy, &req_b, &config)?)?;
    let r3 = serde_json::to_string(&generate_foia(&mut warm, &pack, &policy, &req_a, &config)?)?;
    let r4 = serde_json::to_string(&generate_foia(&mut warm, &pack, &policy, &req_b, &config)?)?;

    assert_eq!(r1, base_a);
    assert_eq!(r3, base_a);
    assert_eq!(r2, base_b);
    assert_eq!(r4, base_b);
    for b_resp in [&r2, &r4] {
        assert!(!b_resp.contains("FOIA-2026-8473921") && !b_resp.contains("DOC-918273645"));
    }
    for a_resp in [&r1, &r3] {
        assert!(!a_resp.contains("FOIA-2025-1357913") && !a_resp.contains("DOC-246813579"));
    }

    // The public prefix is the static system prompt only, identical across requests and
    // equal to a fresh prefix-only baseline; the cache holds one entry that is reused.
    let fresh = stage0(FoiaDocType::CuiMarkingTriage, CUI_DOC)?;
    let baseline = render_foia_prompt(&pack, fresh.as_ref())?
        .public_prefix()
        .to_owned();
    assert!(baseline.contains(pack.system_prompt()));
    assert!(!baseline.contains("CUI-2026-0042"));
    assert_eq!(warm.seen_prefixes.len(), 4);
    for prefix in &warm.seen_prefixes {
        assert_eq!(prefix, &baseline);
        for canary in [
            "FOIA-2026-8473921",
            "DOC-918273645",
            "FOIA-2025-1357913",
            "DOC-246813579",
        ] {
            assert!(!prefix.contains(canary));
        }
    }
    let stats = warm.prefix_cache.stats();
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.insertions, 1);
    assert_eq!(stats.hits, 3);
    Ok(())
}

#[test]
fn render_prompt_keeps_caller_bytes_out_of_public_prefix() -> TestResult {
    let pack = load_foia_pack()?;
    let req = stage0(FoiaDocType::FoiaExemptionReview, CANARY_A)?;
    let rendered = render_foia_prompt(&pack, req.as_ref())?;
    let other = stage0(FoiaDocType::RedactionBoundaryTriage, RBT_DOC)?;
    let other_rendered = render_foia_prompt(&pack, other.as_ref())?;
    assert_eq!(rendered.public_prefix(), other_rendered.public_prefix());
    assert_eq!(rendered.prefix_sha256(), other_rendered.prefix_sha256());
    assert!(rendered.public_prefix().contains(pack.system_prompt()));
    assert!(!rendered.public_prefix().contains("FOIA-2026-8473921"));
    assert!(rendered.user_payload().contains("FOIA-2026-8473921"));
    assert!(rendered
        .user_payload()
        .contains(r#""prompt_format":"keel-foia-json-v1""#));
    Ok(())
}

#[test]
fn effective_policy_and_config_fail_closed() -> TestResult {
    let pack = load_foia_pack()?;
    let eff = effective_foia_policy(&pack, None, &policy_with(ALL.to_vec(), 100_000, 2))?;
    assert_eq!(eff.max_document_bytes, 4096);
    assert_eq!(eff.max_items_per_section, 2);
    assert_eq!(eff.pack_kind, PackKind::GovFoiaCui);

    let mut wrong_kind = default_policy();
    wrong_kind.pack_kind = PackKind::HealthcareFhir;
    assert!(effective_foia_policy(&pack, None, &wrong_kind).is_err());
    assert!(effective_foia_policy(&pack, None, &policy_with(Vec::new(), 4096, 4)).is_err());
    assert!(effective_foia_policy(&pack, None, &policy_with(ALL.to_vec(), 0, 4)).is_err());
    assert!(effective_foia_policy(&pack, None, &policy_with(ALL.to_vec(), 4096, 5)).is_err());
    let dup = vec![FoiaDocType::CuiMarkingTriage, FoiaDocType::CuiMarkingTriage];
    assert!(effective_foia_policy(&pack, None, &policy_with(dup, 4096, 4)).is_err());

    let policy = default_policy();
    let req = stage0(FoiaDocType::FoiaExemptionReview, FOIA_DOC)?;
    let mut spy = SpyBackend::new(vec![raw("{}".to_owned(), -0.01, false)])?;
    assert!(matches!(
        generate_foia(&mut spy, &pack, &policy, &req, &default_config(0)),
        Err(RuntimeError::InvalidConfig("min_score_bp_out_of_range"))
    ));
    assert!(matches!(
        generate_foia(&mut spy, &pack, &policy, &req, &default_config(10_001)),
        Err(RuntimeError::InvalidConfig("min_score_bp_out_of_range"))
    ));
    let mut foreign = default_config(9000);
    foreign.provenance.pack_id = "healthcare-fhir-v1".to_owned();
    assert!(matches!(
        generate_foia(&mut spy, &pack, &policy, &req, &foreign),
        Err(RuntimeError::InvalidConfig("provenance_pack_mismatch"))
    ));
    assert_eq!(spy.counters(), (0, 0));
    Ok(())
}
