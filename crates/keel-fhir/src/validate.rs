//! Single deterministic decision function for `healthcare-fhir-v1` (Spec 03 §1 Goal 4).
//!
//! - [`pre_validate_fhir_document`]: Stage A, identical on `/extract` and
//!   `/validate`. Runs before any tokenizer or runtime call.
//! - [`validate_fhir_extraction`]: Stage A + Stage B1 for direct `/validate`.
//! - [`validate_model_fhir_output`]: Stage B2 steps 3-4 for model `/extract`
//!   (raw output parse, `{value, anchor, quote}` resolution, binding, bundle).
//!   The calibrated confidence gate (step 5) belongs to the runtime pipeline.

use std::collections::BTreeSet;

use keel_core::fhir::{
    FhirAbstainReasonCode, FhirBundle, FhirDocType, FhirExtractionV1, FhirProvenance,
    FhirRefuseReasonCode, FhirVerification, IdentifierPolicy, KeelFhirPolicyV1, KeelFhirResponseV1,
};
use keel_core::limits::{FHIR_VERSION, HEALTHCARE_FHIR_PACK_ID, SCHEMA_VERSION};
use keel_core::wire::PackKind;
use thiserror::Error;

use crate::doc_parse::{parse_fhir_document, ParsedFhirDocument};
use crate::fhir_bundle::{synthesize_fhir_bundle, verify_fhir_bundle};
use crate::json_shape::{parse_model_fhir_output, Stage0ValidateRequest};
use crate::span_resolve::{
    bind_submitted, flatten_extraction, resolve_model_extraction, ModelFhirOutput,
};
use crate::{MAX_DOCUMENT_BYTES, MAX_ITEMS_PER_SECTION};

type Code = FhirRefuseReasonCode;

/// A deployment policy fault. Content-free by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Error)]
pub enum FhirPolicyError {
    #[error("unsupported_schema_version")]
    UnsupportedSchemaVersion,
    #[error("unsupported_pack_id")]
    UnsupportedPackId,
    #[error("pack_kind_mismatch")]
    PackKindMismatch,
    #[error("allowed_doc_types_empty")]
    AllowedDocTypesEmpty,
    #[error("allowed_doc_types_duplicate")]
    AllowedDocTypesDuplicate,
    #[error("allowed_doc_types_not_accepted")]
    AllowedDocTypesNotAccepted,
    #[error("max_document_bytes_out_of_range")]
    MaxDocumentBytesOutOfRange,
    #[error("max_items_per_section_out_of_range")]
    MaxItemsPerSectionOutOfRange,
}

/// The effective, immutable startup limits enforced on every request.
///
/// Build it with [`FhirEffectivePolicy::derive_effective`] from
/// `pack ∩ acceptance ∩ policy`. [`FhirEffectivePolicy::new`] only enforces
/// the closed bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FhirEffectivePolicy {
    allowed_doc_types: Vec<FhirDocType>,
    max_document_bytes: usize,
    max_items_per_section: usize,
}

impl FhirEffectivePolicy {
    /// Builds an effective policy.
    ///
    /// # Errors
    ///
    /// Returns [`FhirPolicyError`] for an empty or duplicated doc-type list,
    /// `max_document_bytes` outside `1..=4096`, or `max_items_per_section`
    /// outside `1..=4`.
    pub fn new(
        allowed_doc_types: Vec<FhirDocType>,
        max_document_bytes: usize,
        max_items_per_section: usize,
    ) -> Result<Self, FhirPolicyError> {
        if allowed_doc_types.is_empty() {
            return Err(FhirPolicyError::AllowedDocTypesEmpty);
        }
        let mut seen = BTreeSet::new();
        if !allowed_doc_types.iter().all(|d| seen.insert(d.as_str())) {
            return Err(FhirPolicyError::AllowedDocTypesDuplicate);
        }
        if !(1..=MAX_DOCUMENT_BYTES).contains(&max_document_bytes) {
            return Err(FhirPolicyError::MaxDocumentBytesOutOfRange);
        }
        if !(1..=MAX_ITEMS_PER_SECTION).contains(&max_items_per_section) {
            return Err(FhirPolicyError::MaxItemsPerSectionOutOfRange);
        }
        Ok(Self {
            allowed_doc_types,
            max_document_bytes,
            max_items_per_section,
        })
    }

    /// Derives the immutable startup policy `pack ∩ acceptance ∩ policy` (Spec 03 §3.2).
    ///
    /// - `policy.allowed_doc_types` is a non-empty, duplicate-free subset of
    ///   `pack_doc_types ∩ acceptance_doc_types`. `None` for
    ///   `acceptance_doc_types` means the acceptance record adds no restriction.
    /// - `max_document_bytes = min(pack, policy)`, with both inputs in `1..=4096`
    ///   for the pack and `>= 1` for the policy.
    /// - `max_items_per_section = min(pack, policy)`, with both inputs in `1..=4`.
    ///
    /// # Errors
    ///
    /// Returns [`FhirPolicyError`] when any closed field or bound is wrong.
    pub fn derive_effective(
        pack_doc_types: &[FhirDocType],
        acceptance_doc_types: Option<&[FhirDocType]>,
        policy: &KeelFhirPolicyV1,
        pack_max_document_bytes: usize,
        pack_max_items_per_section: usize,
    ) -> Result<Self, FhirPolicyError> {
        if policy.schema_version != SCHEMA_VERSION {
            return Err(FhirPolicyError::UnsupportedSchemaVersion);
        }
        if policy.pack_id != HEALTHCARE_FHIR_PACK_ID {
            return Err(FhirPolicyError::UnsupportedPackId);
        }
        if policy.pack_kind != PackKind::HealthcareFhir {
            return Err(FhirPolicyError::PackKindMismatch);
        }
        let IdentifierPolicy::StrictNoDirectIdentifiers = policy.identifier_policy;
        if policy.allowed_doc_types.is_empty() {
            return Err(FhirPolicyError::AllowedDocTypesEmpty);
        }
        let mut seen = BTreeSet::new();
        if !policy
            .allowed_doc_types
            .iter()
            .all(|d| seen.insert(d.as_str()))
        {
            return Err(FhirPolicyError::AllowedDocTypesDuplicate);
        }
        let accepted = |d: &FhirDocType| {
            pack_doc_types.contains(d) && acceptance_doc_types.is_none_or(|a| a.contains(d))
        };
        if !policy.allowed_doc_types.iter().all(accepted) {
            return Err(FhirPolicyError::AllowedDocTypesNotAccepted);
        }
        let byte_range = 1..=MAX_DOCUMENT_BYTES;
        if !byte_range.contains(&pack_max_document_bytes) || policy.max_document_bytes == 0 {
            return Err(FhirPolicyError::MaxDocumentBytesOutOfRange);
        }
        let item_range = 1..=MAX_ITEMS_PER_SECTION;
        if !item_range.contains(&pack_max_items_per_section)
            || !item_range.contains(&policy.max_items_per_section)
        {
            return Err(FhirPolicyError::MaxItemsPerSectionOutOfRange);
        }
        Self::new(
            policy.allowed_doc_types.clone(),
            pack_max_document_bytes.min(policy.max_document_bytes),
            pack_max_items_per_section.min(policy.max_items_per_section),
        )
    }

    #[must_use]
    pub fn allowed_doc_types(&self) -> &[FhirDocType] {
        &self.allowed_doc_types
    }

    #[must_use]
    pub const fn max_document_bytes(&self) -> usize {
        self.max_document_bytes
    }

    #[must_use]
    pub const fn max_items_per_section(&self) -> usize {
        self.max_items_per_section
    }
}

/// A fully verified extraction with its canonical bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FhirVerifiedExtraction {
    pub extraction: FhirExtractionV1,
    pub fhir_bundle: FhirBundle,
    pub verification: FhirVerification,
}

/// Outcome of Stage B2 steps 3-4 on raw model output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelFhirOutcome {
    Extract(Box<FhirVerifiedExtraction>),
    Abstain(FhirAbstainReasonCode),
    Refuse(FhirRefuseReasonCode),
}

/// A document that passed Stage A under an effective policy.
///
/// The only constructor is [`pre_validate_fhir_document`]. The type owns the
/// exact `document_text` together with its canonical parse, so Stage B2 cannot
/// pair a parse with a different text or skip the Stage A policy checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedFhirDocument {
    document_text: String,
    parsed: ParsedFhirDocument,
}

impl ValidatedFhirDocument {
    #[must_use]
    pub const fn doc_type(&self) -> FhirDocType {
        self.parsed.doc_type()
    }

    #[must_use]
    pub fn document_text(&self) -> &str {
        &self.document_text
    }

    #[must_use]
    pub const fn parsed(&self) -> &ParsedFhirDocument {
        &self.parsed
    }
}

/// Stage A: the typed pre-inference input gate.
///
/// # Errors
///
/// Returns the first failed check in the exact Stage A precedence.
pub fn pre_validate_fhir_document(
    policy: &FhirEffectivePolicy,
    doc_type: FhirDocType,
    document_text: &str,
) -> Result<ValidatedFhirDocument, Code> {
    if !policy.allowed_doc_types.contains(&doc_type) {
        return Err(Code::UnsupportedDocumentType);
    }
    if document_text.len() > policy.max_document_bytes {
        return Err(Code::ResourceLimitExceeded);
    }
    let parsed = parse_fhir_document(doc_type, document_text, policy.max_items_per_section)?;
    Ok(ValidatedFhirDocument {
        document_text: document_text.to_owned(),
        parsed,
    })
}

fn saturating_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Synthesizes and self-checks the bundle, then builds the verification summary.
fn finish(parsed: &ParsedFhirDocument) -> Result<FhirVerifiedExtraction, Code> {
    let fhir_bundle = synthesize_fhir_bundle(parsed)?;
    verify_fhir_bundle(&fhir_bundle, parsed.item_count())?;
    Ok(FhirVerifiedExtraction {
        extraction: parsed.extraction().clone(),
        fhir_bundle,
        verification: FhirVerification {
            schema_valid: true,
            identifier_scan_passed: true,
            terminology_verified: true,
            units_verified: true,
            bounds_verified: true,
            source_interval_consistent: true,
            enums_grounded: true,
            spans_grounded: true,
            rows_bound: true,
            dates_ordered: true,
            fhir_bundle_valid: true,
            field_count: saturating_u32(parsed.field_count()),
            item_count: saturating_u32(parsed.item_count()),
        },
    })
}

/// Stage A + Stage B1 for direct `/v1/keel/fhir/validate`.
///
/// # Errors
///
/// Returns the first Stage A refusal, the first §2.4 binding mismatch, or a
/// bundle self-check failure.
pub fn validate_fhir_extraction(
    policy: &FhirEffectivePolicy,
    doc_type: FhirDocType,
    document_text: &str,
    extraction: &FhirExtractionV1,
) -> Result<FhirVerifiedExtraction, Code> {
    let validated = pre_validate_fhir_document(policy, doc_type, document_text)?;
    if extraction.doc_type() != doc_type {
        return Err(Code::RowBindingFailed);
    }
    bind_submitted(
        validated.document_text(),
        &flatten_extraction(validated.parsed().extraction()),
        &flatten_extraction(extraction),
    )?;
    finish(validated.parsed())
}

/// Stage B2 steps 3-4 for model `/v1/keel/fhir/extract`.
///
/// `doc` is the Stage A result; it carries both the text and its parse.
#[must_use]
pub fn validate_model_fhir_output(
    doc: &ValidatedFhirDocument,
    raw_model_output: &[u8],
) -> ModelFhirOutcome {
    let document_text = doc.document_text();
    let parsed = doc.parsed();
    let extraction = match parse_model_fhir_output(raw_model_output) {
        Ok(ModelFhirOutput::Extract { extraction }) => extraction,
        Ok(ModelFhirOutput::Abstain { .. }) => {
            return ModelFhirOutcome::Abstain(FhirAbstainReasonCode::ModelAbstained);
        }
        Err(_) => return ModelFhirOutcome::Abstain(FhirAbstainReasonCode::ModelOutputMalformed),
    };
    if extraction.doc_type() != parsed.doc_type() {
        return ModelFhirOutcome::Abstain(FhirAbstainReasonCode::ModelOutputMalformed);
    }
    let submitted = resolve_model_extraction(document_text, &extraction);
    let bound = bind_submitted(
        document_text,
        &flatten_extraction(parsed.extraction()),
        &submitted,
    );
    match bound.and_then(|()| finish(parsed)) {
        Ok(verified) => ModelFhirOutcome::Extract(Box::new(verified)),
        Err(code) => ModelFhirOutcome::Refuse(code),
    }
}

/// Builds the typed `/validate` response (`score_bp` omitted).
///
/// Only a [`Stage0ValidateRequest`] is accepted, so `schema_version == 1` and
/// `extraction.doc_type == doc_type` already hold.
#[must_use]
pub fn validate_fhir_request(
    policy: &FhirEffectivePolicy,
    request: &Stage0ValidateRequest,
    provenance: &FhirProvenance,
) -> KeelFhirResponseV1 {
    let request = request.as_ref();
    match validate_fhir_extraction(
        policy,
        request.doc_type,
        &request.document_text,
        &request.extraction,
    ) {
        Ok(v) => KeelFhirResponseV1::Extract {
            schema_version: SCHEMA_VERSION,
            doc_type: request.doc_type,
            fhir_version: FHIR_VERSION.to_owned(),
            extraction: Box::new(v.extraction),
            fhir_bundle: Box::new(v.fhir_bundle),
            verification: v.verification,
            score_bp: None,
            provenance: provenance.clone(),
        },
        Err(reason_code) => KeelFhirResponseV1::Refuse {
            schema_version: SCHEMA_VERSION,
            doc_type: request.doc_type,
            reason_code,
            provenance: provenance.clone(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_policy_bounds() {
        let all = vec![
            FhirDocType::LabResultPanel,
            FhirDocType::MedicationOrder,
            FhirDocType::ProblemList,
        ];
        assert!(FhirEffectivePolicy::new(all.clone(), 4096, 4).is_ok());
        assert_eq!(
            FhirEffectivePolicy::new(vec![], 4096, 4).err(),
            Some(FhirPolicyError::AllowedDocTypesEmpty)
        );
        assert_eq!(
            FhirEffectivePolicy::new(
                vec![FhirDocType::ProblemList, FhirDocType::ProblemList],
                4096,
                4
            )
            .err(),
            Some(FhirPolicyError::AllowedDocTypesDuplicate)
        );
        assert_eq!(
            FhirEffectivePolicy::new(all.clone(), 4097, 4).err(),
            Some(FhirPolicyError::MaxDocumentBytesOutOfRange)
        );
        assert_eq!(
            FhirEffectivePolicy::new(all.clone(), 0, 4).err(),
            Some(FhirPolicyError::MaxDocumentBytesOutOfRange)
        );
        assert_eq!(
            FhirEffectivePolicy::new(all.clone(), 4096, 5).err(),
            Some(FhirPolicyError::MaxItemsPerSectionOutOfRange)
        );
        assert_eq!(
            FhirEffectivePolicy::new(all, 4096, 0).err(),
            Some(FhirPolicyError::MaxItemsPerSectionOutOfRange)
        );
    }

    fn policy_file(doc_types: Vec<FhirDocType>, bytes: usize, items: usize) -> KeelFhirPolicyV1 {
        KeelFhirPolicyV1 {
            schema_version: SCHEMA_VERSION,
            pack_id: HEALTHCARE_FHIR_PACK_ID.to_owned(),
            pack_kind: PackKind::HealthcareFhir,
            allowed_doc_types: doc_types,
            identifier_policy: IdentifierPolicy::StrictNoDirectIdentifiers,
            max_document_bytes: bytes,
            max_items_per_section: items,
        }
    }

    const ALL: [FhirDocType; 3] = [
        FhirDocType::LabResultPanel,
        FhirDocType::MedicationOrder,
        FhirDocType::ProblemList,
    ];

    #[test]
    fn derive_effective_takes_min_of_pack_and_policy() {
        let policy = policy_file(vec![FhirDocType::ProblemList], 8192, 4);
        let derived = FhirEffectivePolicy::derive_effective(&ALL, Some(&ALL), &policy, 4096, 1);
        assert_eq!(
            derived,
            FhirEffectivePolicy::new(vec![FhirDocType::ProblemList], 4096, 1)
        );
        let policy = policy_file(vec![FhirDocType::ProblemList], 100, 2);
        let derived = FhirEffectivePolicy::derive_effective(&ALL, None, &policy, 4096, 4);
        assert_eq!(
            derived
                .as_ref()
                .map(FhirEffectivePolicy::max_document_bytes),
            Ok(100)
        );
        assert_eq!(
            derived
                .as_ref()
                .map(FhirEffectivePolicy::max_items_per_section),
            Ok(2)
        );
    }

    #[test]
    fn derive_effective_fails_closed() {
        let derive = |p: &KeelFhirPolicyV1, acceptance: Option<&[FhirDocType]>| {
            FhirEffectivePolicy::derive_effective(&ALL, acceptance, p, 4096, 4).err()
        };
        let ok = policy_file(vec![FhirDocType::ProblemList], 4096, 4);
        assert_eq!(derive(&ok, Some(&ALL)), None);

        let acceptance = [FhirDocType::LabResultPanel, FhirDocType::MedicationOrder];
        assert_eq!(
            derive(&ok, Some(&acceptance)),
            Some(FhirPolicyError::AllowedDocTypesNotAccepted)
        );
        assert_eq!(
            FhirEffectivePolicy::derive_effective(
                &[FhirDocType::LabResultPanel],
                None,
                &ok,
                4096,
                4
            )
            .err(),
            Some(FhirPolicyError::AllowedDocTypesNotAccepted)
        );
        assert_eq!(
            derive(&policy_file(vec![], 4096, 4), None),
            Some(FhirPolicyError::AllowedDocTypesEmpty)
        );
        let dup = vec![FhirDocType::ProblemList, FhirDocType::ProblemList];
        assert_eq!(
            derive(&policy_file(dup, 4096, 4), None),
            Some(FhirPolicyError::AllowedDocTypesDuplicate)
        );
        let pl = || vec![FhirDocType::ProblemList];
        assert_eq!(
            derive(&policy_file(pl(), 0, 4), None),
            Some(FhirPolicyError::MaxDocumentBytesOutOfRange)
        );
        for items in [0, 5] {
            assert_eq!(
                derive(&policy_file(pl(), 4096, items), None),
                Some(FhirPolicyError::MaxItemsPerSectionOutOfRange)
            );
        }
        for (bytes, items, want) in [
            (0, 4, FhirPolicyError::MaxDocumentBytesOutOfRange),
            (4097, 4, FhirPolicyError::MaxDocumentBytesOutOfRange),
            (4096, 0, FhirPolicyError::MaxItemsPerSectionOutOfRange),
            (4096, 5, FhirPolicyError::MaxItemsPerSectionOutOfRange),
        ] {
            assert_eq!(
                FhirEffectivePolicy::derive_effective(&ALL, None, &ok, bytes, items).err(),
                Some(want)
            );
        }
        let mut wrong = ok.clone();
        wrong.schema_version = 2;
        assert_eq!(
            derive(&wrong, None),
            Some(FhirPolicyError::UnsupportedSchemaVersion)
        );
        let mut wrong = ok.clone();
        wrong.pack_id = "gov-oscal-v1".to_owned();
        assert_eq!(
            derive(&wrong, None),
            Some(FhirPolicyError::UnsupportedPackId)
        );
        let mut wrong = ok;
        wrong.pack_kind = PackKind::GovOscal;
        assert_eq!(
            derive(&wrong, None),
            Some(FhirPolicyError::PackKindMismatch)
        );
    }

    #[test]
    fn label_trim_keeps_internal_spaces() {
        let policy = FhirEffectivePolicy::new(ALL.to_vec(), 4096, 4);
        assert!(policy.is_ok());
        let Ok(policy) = policy else { return };
        assert_eq!(
            pre_validate_fhir_document(&policy, FhirDocType::ProblemList, "  Patient Name  : x\n")
                .err(),
            Some(Code::IdentifierDetected)
        );
        assert_eq!(
            pre_validate_fhir_document(&policy, FhirDocType::ProblemList, "Patient   Name: x\n")
                .err(),
            Some(Code::UnsupportedLayout)
        );
    }

    #[test]
    fn validated_document_owns_text_and_parse() {
        const LAB: &str = "Patient Ref: PT-100001\nPanel ID: PNL-200001\nCollected At: 2026-01-15T08:30:00Z\nStatus: Final\n\nResults:\n| LOINC Code | Value | Unit | Ref Low | Ref High | Flag |\n| --- | --- | --- | --- | --- | --- |\n| 718-7 | 13.4 | g/dL | 12.0 | 17.5 | N |\n";
        let policy = FhirEffectivePolicy::new(ALL.to_vec(), 4096, 4);
        assert!(policy.is_ok());
        let Ok(policy) = policy else { return };
        let doc = pre_validate_fhir_document(&policy, FhirDocType::LabResultPanel, LAB);
        assert!(doc.is_ok(), "{doc:?}");
        let Ok(doc) = doc else { return };
        assert_eq!(doc.document_text(), LAB);
        assert_eq!(doc.doc_type(), FhirDocType::LabResultPanel);
        assert_eq!(
            Ok(doc.parsed()),
            parse_fhir_document(FhirDocType::LabResultPanel, LAB, 4).as_ref()
        );
        assert_eq!(
            validate_model_fhir_output(
                &doc,
                br#"{"status":"abstain","reason_code":"model_abstained"}"#
            ),
            ModelFhirOutcome::Abstain(FhirAbstainReasonCode::ModelAbstained)
        );
        assert_eq!(
            validate_model_fhir_output(
                &doc,
                br#"{"status":"abstain","reason_code":{"model_abstained":null}}"#
            ),
            ModelFhirOutcome::Abstain(FhirAbstainReasonCode::ModelOutputMalformed)
        );
    }

    #[test]
    fn stage_a_policy_checks_come_first() {
        let policy = FhirEffectivePolicy::new(vec![FhirDocType::ProblemList], 16, 4);
        assert!(policy.is_ok());
        let Ok(policy) = policy else { return };
        assert_eq!(
            pre_validate_fhir_document(&policy, FhirDocType::LabResultPanel, "\u{0}").err(),
            Some(Code::UnsupportedDocumentType)
        );
        assert_eq!(
            pre_validate_fhir_document(&policy, FhirDocType::ProblemList, &"\u{0}".repeat(17))
                .err(),
            Some(Code::ResourceLimitExceeded)
        );
        assert_eq!(
            pre_validate_fhir_document(&policy, FhirDocType::ProblemList, "\u{0}").err(),
            Some(Code::UnsupportedLayout)
        );
    }
}
