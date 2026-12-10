//! Cross-language byte-identical parity tests between Rust `keel-fhir` and the
//! independent Python oracle (`tools/fhir_oracle.py` + official HL7 FHIR R4 schema)
//! via `schemas/fhir-golden-vectors-v1.json`.

use std::error::Error;
use std::fs;
use std::path::Path;

use keel_core::fhir::{FhirDocType, FhirExtractionV1, FhirVerification};
use keel_fhir::{
    pre_validate_fhir_document, validate_fhir_extraction, FhirEffectivePolicy, TERMINOLOGY_SHA256,
};
use serde::Deserialize;

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Deserialize)]
struct GoldenVectorsFile {
    schema_version: u32,
    pack_id: String,
    fhir_version: String,
    terminology_sha256: String,
    positive_vectors: Vec<PositiveVector>,
    negative_vectors: Vec<NegativeVector>,
}

#[derive(Deserialize)]
struct PositiveVector {
    case_id: String,
    doc_type: FhirDocType,
    document_text: String,
    expected_extraction_json: String,
    expected_fhir_bundle_json: String,
    expected_verification: FhirVerification,
}

#[derive(Deserialize)]
struct NegativeVector {
    case_id: String,
    doc_type: FhirDocType,
    document_text: String,
    expected_reason_code: String,
}

fn load_vectors() -> Result<GoldenVectorsFile, Box<dyn Error>> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/fhir-golden-vectors-v1.json");
    let raw = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}

fn default_policy() -> Result<FhirEffectivePolicy, Box<dyn Error>> {
    Ok(FhirEffectivePolicy::new(
        vec![
            FhirDocType::LabResultPanel,
            FhirDocType::MedicationOrder,
            FhirDocType::ProblemList,
        ],
        4096,
        4,
    )?)
}

#[test]
fn rust_and_python_oracle_agree_byte_for_byte_on_all_positive_golden_vectors() -> TestResult {
    let vectors = load_vectors()?;
    assert_eq!(vectors.schema_version, 1);
    assert_eq!(vectors.pack_id, "healthcare-fhir-v1");
    assert_eq!(vectors.fhir_version, "4.0.1");
    assert_eq!(vectors.terminology_sha256, TERMINOLOGY_SHA256);
    assert!(!vectors.positive_vectors.is_empty());

    let policy = default_policy()?;
    for vec in &vectors.positive_vectors {
        let validated = pre_validate_fhir_document(&policy, vec.doc_type, &vec.document_text)
            .map_err(|code| format!("{} unexpectedly refused: {}", vec.case_id, code.as_str()))?;
        let submitted: FhirExtractionV1 = serde_json::from_str(&vec.expected_extraction_json)?;
        let verified =
            validate_fhir_extraction(&policy, vec.doc_type, &vec.document_text, &submitted)
                .map_err(|code| format!("{} /validate refused: {}", vec.case_id, code.as_str()))?;

        let got_ext = serde_json::to_string(&verified.extraction)?;
        let got_bundle = serde_json::to_string(&verified.fhir_bundle)?;
        assert_eq!(
            got_ext, vec.expected_extraction_json,
            "extraction byte mismatch on {}",
            vec.case_id
        );
        assert_eq!(
            got_bundle, vec.expected_fhir_bundle_json,
            "fhir_bundle byte mismatch on {}",
            vec.case_id
        );
        assert_eq!(
            verified.verification, vec.expected_verification,
            "verification mismatch on {}",
            vec.case_id
        );
        assert_eq!(validated.doc_type(), vec.doc_type);
    }
    Ok(())
}

#[test]
fn rust_and_python_oracle_agree_on_all_negative_golden_vectors() -> TestResult {
    let vectors = load_vectors()?;
    assert!(!vectors.negative_vectors.is_empty());
    let policy = default_policy()?;

    for vec in &vectors.negative_vectors {
        let err = pre_validate_fhir_document(&policy, vec.doc_type, &vec.document_text)
            .err()
            .ok_or_else(|| format!("{} unexpectedly passed Stage A", vec.case_id))?;
        assert_eq!(
            err.as_str(),
            vec.expected_reason_code,
            "refusal reason_code mismatch on {}",
            vec.case_id
        );
    }
    Ok(())
}
