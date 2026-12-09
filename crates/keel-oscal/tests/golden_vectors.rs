//! Cross-language golden vector verification: asserts 100% exact equality between
//! Rust `keel-oscal` and the independent Python NIST OSCAL 1.1.2 oracle
//! (`schemas/oscal-golden-vectors-v1.json`).

use std::error::Error;

use keel_core::limits::{GOV_OSCAL_PACK_ID, SCHEMA_VERSION};
use keel_core::oscal::{
    KeelOscalPolicyV1, KeelOscalResponseV1, KeelOscalValidateRequestV1, OscalDocType,
    OscalExtraction, OscalFragment, OscalRefuseReasonCode,
};
use keel_core::wire::PackKind;
use keel_oscal::{
    parse_oscal_document, parse_oscal_validate_request, validate_oscal_extraction,
    validate_oscal_request, verify_oscal_fragment, ParseLimits, ACTIVE_CONTROL_FAMILIES,
    MAX_DOCUMENT_BYTES, MAX_ITEMS_PER_SECTION, OSCAL_VERSION,
};
use serde::Deserialize;

type TestResult = Result<(), Box<dyn Error>>;

const GOLDEN_JSON: &str = include_str!("../../../schemas/oscal-golden-vectors-v1.json");

#[derive(Deserialize)]
struct GoldenBundle {
    positive_vectors: Vec<PositiveVector>,
    negative_vectors: Vec<NegativeVector>,
    duplicate_json_key_raw: String,
}

#[derive(Deserialize)]
struct PositiveVector {
    id: String,
    doc_type: OscalDocType,
    document_text: String,
    expected_extraction: OscalExtraction,
    expected_oscal_fragment: OscalFragment,
}

#[derive(Deserialize)]
struct NegativeVector {
    id: String,
    doc_type: OscalDocType,
    document_text: String,
    expected_reason_code: OscalRefuseReasonCode,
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
        max_document_bytes: MAX_DOCUMENT_BYTES,
        max_items_per_section: MAX_ITEMS_PER_SECTION,
    }
}

#[test]
fn golden_positive_vectors_match_python_oracle_byte_for_byte() -> TestResult {
    let bundle: GoldenBundle = serde_json::from_str(GOLDEN_JSON)?;
    let policy = full_policy();

    assert_eq!(bundle.positive_vectors.len(), 6);
    for vec in &bundle.positive_vectors {
        let (frag, verif) = validate_oscal_extraction(
            &policy,
            vec.doc_type,
            &vec.document_text,
            &vec.expected_extraction,
        )
        .map_err(|reason| format!("positive vector {} refused: {reason:?}", vec.id))?;

        assert!(verif.schema_valid, "{}", vec.id);
        assert!(verif.catalog_verified, "{}", vec.id);
        assert!(verif.enums_grounded, "{}", vec.id);
        assert!(verif.spans_grounded, "{}", vec.id);
        assert!(verif.rows_bound, "{}", vec.id);
        assert!(verif.dates_ordered, "{}", vec.id);
        assert!(verif.oscal_fragment_valid, "{}", vec.id);
        assert_eq!(
            frag, vec.expected_oscal_fragment,
            "oscal_fragment mismatch for {}",
            vec.id
        );
        assert_eq!(
            serde_json::to_string(&frag)?,
            serde_json::to_string(&vec.expected_oscal_fragment)?,
            "canonical JSON mismatch for {}",
            vec.id
        );

        let req = KeelOscalValidateRequestV1 {
            schema_version: SCHEMA_VERSION,
            pack_id: GOV_OSCAL_PACK_ID.to_owned(),
            doc_type: vec.doc_type,
            document_text: vec.document_text.clone(),
            extraction: vec.expected_extraction.clone(),
        };
        let resp = validate_oscal_request(&policy, &req)?;
        match resp {
            KeelOscalResponseV1::Extract {
                oscal_version,
                oscal_fragment,
                score_bp,
                ..
            } => {
                assert_eq!(oscal_version, OSCAL_VERSION);
                assert_eq!(score_bp, None, "direct /validate MUST omit score_bp");
                assert_eq!(*oscal_fragment, vec.expected_oscal_fragment);
            }
            other => {
                return Err(format!("expected Extract for {}, got {other:?}", vec.id).into());
            }
        }
    }
    Ok(())
}

#[test]
fn golden_negative_vectors_rejected_with_exact_reason() -> TestResult {
    let bundle: GoldenBundle = serde_json::from_str(GOLDEN_JSON)?;
    let policy = full_policy();

    assert_eq!(bundle.negative_vectors.len(), 9);
    for vec in &bundle.negative_vectors {
        let res = parse_oscal_document(
            vec.doc_type,
            &vec.document_text,
            &ParseLimits {
                allowed_control_families: &policy.allowed_control_families,
                max_items_per_section: policy.max_items_per_section,
            },
        );
        assert_eq!(
            res.err(),
            Some(vec.expected_reason_code),
            "reason mismatch for negative vector {}",
            vec.id
        );
    }

    let dup_err = parse_oscal_validate_request(bundle.duplicate_json_key_raw.as_bytes());
    assert_eq!(dup_err, Err(OscalRefuseReasonCode::DuplicateJsonKey));
    Ok(())
}

#[test]
fn verify_oscal_fragment_rejects_feff_bom_prefix() -> TestResult {
    let bundle: GoldenBundle = serde_json::from_str(GOLDEN_JSON)?;
    let mut frag = bundle
        .positive_vectors
        .first()
        .ok_or("missing positive vector")?
        .expected_oscal_fragment
        .clone();
    if let OscalFragment::Ssp(ref mut ssp) = frag {
        if let Some(prop) = ssp.implemented_requirement.props.first_mut() {
            prop.value.insert(0, '\u{FEFF}');
        }
    }
    assert!(verify_oscal_fragment(&frag).is_err());
    Ok(())
}
