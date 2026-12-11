//! Single deterministic decision function for `gov-foia-cui-v1` (Spec 04 §1 Goal 4).
//!
//! - [`pre_validate_foia_document`]: Stage A, identical on `/extract` and
//!   `/validate`. Runs before any tokenizer or runtime call.
//! - [`validate_foia_extraction`]: Stage A + Stage B1 for direct `/validate`.
//! - [`validate_model_foia_output`]: Stage B2 steps 3-4 for model `/extract`
//!   (raw output parse, `{value, anchor, quote}` resolution, binding, package).
//!   The token budget (step 2) and the calibrated confidence gate (step 5)
//!   belong to the runtime pipeline.

use std::collections::BTreeSet;
use std::fmt;

use keel_core::foia::{
    FoiaAbstainReasonCode, FoiaCuiTriagePackageV1, FoiaDocType, FoiaExtractionV1,
    FoiaPiiFloorPolicy, FoiaProvenance, FoiaRefuseReasonCode, FoiaVerification, KeelFoiaPolicyV1,
    KeelFoiaResponseV1,
};
use keel_core::limits::{GOV_FOIA_CUI_PACK_ID, SCHEMA_VERSION};
use keel_core::wire::PackKind;

use crate::doc_parse::{parse_foia_document, ParsedFoiaDocument};
use crate::json_shape::{parse_model_foia_output, Stage0ValidateRequest};
use crate::span_resolve::{
    bind_submitted, flatten_extraction, resolve_model_extraction, ModelFoiaOutput,
};
use crate::triage_package::{synthesize_triage_package, verify_triage_package};
use crate::{MAX_DOCUMENT_BYTES, MAX_ITEMS_PER_SECTION};

type Code = FoiaRefuseReasonCode;

/// A deployment policy fault. Content-free by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FoiaPolicyError {
    UnsupportedSchemaVersion,
    UnsupportedPackId,
    PackKindMismatch,
    AllowedDocTypesEmpty,
    AllowedDocTypesDuplicate,
    AllowedDocTypesNotAccepted,
    MaxDocumentBytesOutOfRange,
    MaxItemsPerSectionOutOfRange,
}

impl FoiaPolicyError {
    /// Fixed content-free error code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::UnsupportedSchemaVersion => "unsupported_schema_version",
            Self::UnsupportedPackId => "unsupported_pack_id",
            Self::PackKindMismatch => "pack_kind_mismatch",
            Self::AllowedDocTypesEmpty => "allowed_doc_types_empty",
            Self::AllowedDocTypesDuplicate => "allowed_doc_types_duplicate",
            Self::AllowedDocTypesNotAccepted => "allowed_doc_types_not_accepted",
            Self::MaxDocumentBytesOutOfRange => "max_document_bytes_out_of_range",
            Self::MaxItemsPerSectionOutOfRange => "max_items_per_section_out_of_range",
        }
    }
}

impl fmt::Display for FoiaPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl std::error::Error for FoiaPolicyError {}

/// The effective, immutable startup limits enforced on every request.
///
/// Build it with [`FoiaEffectivePolicy::derive_effective`] from
/// `pack ∩ acceptance ∩ policy`. [`FoiaEffectivePolicy::new`] only enforces
/// the closed bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoiaEffectivePolicy {
    allowed_doc_types: Vec<FoiaDocType>,
    max_document_bytes: usize,
    max_items_per_section: usize,
}

fn check_doc_type_list(list: &[FoiaDocType]) -> Result<(), FoiaPolicyError> {
    if list.is_empty() {
        return Err(FoiaPolicyError::AllowedDocTypesEmpty);
    }
    let mut seen = BTreeSet::new();
    if !list.iter().all(|d| seen.insert(d.as_str())) {
        return Err(FoiaPolicyError::AllowedDocTypesDuplicate);
    }
    Ok(())
}

impl FoiaEffectivePolicy {
    /// Builds an effective policy.
    ///
    /// # Errors
    ///
    /// Returns [`FoiaPolicyError`] for an empty or duplicated doc-type list,
    /// `max_document_bytes` outside `1..=4096`, or `max_items_per_section`
    /// outside `1..=4`.
    pub fn new(
        allowed_doc_types: Vec<FoiaDocType>,
        max_document_bytes: usize,
        max_items_per_section: usize,
    ) -> Result<Self, FoiaPolicyError> {
        check_doc_type_list(&allowed_doc_types)?;
        if !(1..=MAX_DOCUMENT_BYTES).contains(&max_document_bytes) {
            return Err(FoiaPolicyError::MaxDocumentBytesOutOfRange);
        }
        if !(1..=MAX_ITEMS_PER_SECTION).contains(&max_items_per_section) {
            return Err(FoiaPolicyError::MaxItemsPerSectionOutOfRange);
        }
        Ok(Self {
            allowed_doc_types,
            max_document_bytes,
            max_items_per_section,
        })
    }

    /// Derives the immutable startup policy `effective_foia_policy(pack,
    /// acceptance, policy)` (Spec 04 §3.2).
    ///
    /// - `policy.allowed_doc_types` is a non-empty, duplicate-free subset of
    ///   `pack_doc_types ∩ acceptance_doc_types`.
    /// - `policy.pii_floor_policy` is `strict_no_raw_pii_no_classified`.
    /// - `max_document_bytes = min(pack, policy)` with the pack in `1..=4096`
    ///   and the policy `>= 1`.
    /// - `max_items_per_section = min(pack, policy)` with both in `1..=4`.
    ///
    /// # Errors
    ///
    /// Returns [`FoiaPolicyError`] when any closed field or bound is wrong.
    pub fn derive_effective(
        pack_doc_types: &[FoiaDocType],
        acceptance_doc_types: &[FoiaDocType],
        policy: &KeelFoiaPolicyV1,
        pack_max_document_bytes: usize,
        pack_max_items_per_section: usize,
    ) -> Result<Self, FoiaPolicyError> {
        if policy.schema_version != SCHEMA_VERSION {
            return Err(FoiaPolicyError::UnsupportedSchemaVersion);
        }
        if policy.pack_id != GOV_FOIA_CUI_PACK_ID {
            return Err(FoiaPolicyError::UnsupportedPackId);
        }
        if policy.pack_kind != PackKind::GovFoiaCui {
            return Err(FoiaPolicyError::PackKindMismatch);
        }
        let FoiaPiiFloorPolicy::StrictNoRawPiiNoClassified = policy.pii_floor_policy;
        check_doc_type_list(&policy.allowed_doc_types)?;
        let accepted =
            |d: &FoiaDocType| pack_doc_types.contains(d) && acceptance_doc_types.contains(d);
        if !policy.allowed_doc_types.iter().all(accepted) {
            return Err(FoiaPolicyError::AllowedDocTypesNotAccepted);
        }
        if !(1..=MAX_DOCUMENT_BYTES).contains(&pack_max_document_bytes)
            || policy.max_document_bytes == 0
        {
            return Err(FoiaPolicyError::MaxDocumentBytesOutOfRange);
        }
        let item_range = 1..=MAX_ITEMS_PER_SECTION;
        if !item_range.contains(&pack_max_items_per_section)
            || !item_range.contains(&policy.max_items_per_section)
        {
            return Err(FoiaPolicyError::MaxItemsPerSectionOutOfRange);
        }
        Self::new(
            policy.allowed_doc_types.clone(),
            pack_max_document_bytes.min(policy.max_document_bytes),
            pack_max_items_per_section.min(policy.max_items_per_section),
        )
    }

    #[must_use]
    pub fn allowed_doc_types(&self) -> &[FoiaDocType] {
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

/// A fully verified extraction with its canonical triage package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoiaVerifiedExtraction {
    pub extraction: FoiaExtractionV1,
    pub triage_package: FoiaCuiTriagePackageV1,
    pub verification: FoiaVerification,
}

/// Outcome of Stage B2 steps 3-4 on raw model output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelFoiaOutcome {
    Extract(Box<FoiaVerifiedExtraction>),
    Abstain(FoiaAbstainReasonCode),
    Refuse(FoiaRefuseReasonCode),
}

/// A document that passed Stage A under an effective policy.
///
/// The only constructor is [`pre_validate_foia_document`]. The type owns the
/// exact `document_text` together with its canonical parse, so Stage B2 cannot
/// pair a parse with a different text or skip the Stage A policy checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedFoiaDocument {
    document_text: String,
    parsed: ParsedFoiaDocument,
}

impl ValidatedFoiaDocument {
    #[must_use]
    pub const fn doc_type(&self) -> FoiaDocType {
        self.parsed.doc_type()
    }

    #[must_use]
    pub fn document_text(&self) -> &str {
        &self.document_text
    }

    #[must_use]
    pub const fn parsed(&self) -> &ParsedFoiaDocument {
        &self.parsed
    }
}

/// Stage A: the typed pre-inference input gate.
///
/// # Errors
///
/// Returns the first failed check in the exact Stage A precedence.
pub fn pre_validate_foia_document(
    policy: &FoiaEffectivePolicy,
    doc_type: FoiaDocType,
    document_text: &str,
) -> Result<ValidatedFoiaDocument, Code> {
    if !policy.allowed_doc_types.contains(&doc_type) {
        return Err(Code::UnsupportedDocumentType);
    }
    if document_text.len() > policy.max_document_bytes {
        return Err(Code::ResourceLimitExceeded);
    }
    let parsed = parse_foia_document(doc_type, document_text, policy.max_items_per_section)?;
    Ok(ValidatedFoiaDocument {
        document_text: document_text.to_owned(),
        parsed,
    })
}

/// Synthesizes and self-checks the package, then builds the verification summary.
fn finish(parsed: &ParsedFoiaDocument) -> Result<FoiaVerifiedExtraction, Code> {
    let triage_package = synthesize_triage_package(parsed)?;
    verify_triage_package(&triage_package, parsed.doc_type(), parsed.item_count())?;
    Ok(FoiaVerifiedExtraction {
        extraction: parsed.extraction().clone(),
        triage_package,
        verification: FoiaVerification {
            schema_valid: true,
            classified_guard_passed: true,
            raw_pii_guard_passed: true,
            privacy_exemption_floor_passed: true,
            catalog_verified: true,
            banner_consistent: true,
            boundaries_non_overlapping: true,
            ambiguity_escalated: true,
            enums_grounded: true,
            spans_grounded: true,
            rows_bound: true,
            dates_ordered: true,
            package_valid: true,
            field_count: parsed.field_count(),
            item_count: parsed.item_count(),
        },
    })
}

/// Stage A + Stage B1 for direct `/v1/keel/foia/validate`.
///
/// # Errors
///
/// Returns the first Stage A refusal, the first §2.4 binding mismatch, or a
/// package self-check failure.
pub fn validate_foia_extraction(
    policy: &FoiaEffectivePolicy,
    doc_type: FoiaDocType,
    document_text: &str,
    extraction: &FoiaExtractionV1,
) -> Result<FoiaVerifiedExtraction, Code> {
    let validated = pre_validate_foia_document(policy, doc_type, document_text)?;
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

/// Stage B2 steps 3-4 for model `/v1/keel/foia/extract`.
///
/// `doc` is the Stage A result; it carries both the text and its parse.
/// Malformed output or a wrong-variant extraction is
/// `abstain(model_output_malformed)`; an explicit abstain object is
/// `abstain(model_abstained)`; any grounding or binding failure is a refusal.
#[must_use]
pub fn validate_model_foia_output(
    doc: &ValidatedFoiaDocument,
    raw_model_output: &[u8],
) -> ModelFoiaOutcome {
    let document_text = doc.document_text();
    let parsed = doc.parsed();
    let extraction = match parse_model_foia_output(raw_model_output) {
        Ok(ModelFoiaOutput::Extract { extraction }) => extraction,
        Ok(ModelFoiaOutput::Abstain { .. }) => {
            return ModelFoiaOutcome::Abstain(FoiaAbstainReasonCode::ModelAbstained);
        }
        Err(_) => return ModelFoiaOutcome::Abstain(FoiaAbstainReasonCode::ModelOutputMalformed),
    };
    if extraction.doc_type() != parsed.doc_type() {
        return ModelFoiaOutcome::Abstain(FoiaAbstainReasonCode::ModelOutputMalformed);
    }
    let submitted = resolve_model_extraction(document_text, &extraction);
    let bound = bind_submitted(
        document_text,
        &flatten_extraction(parsed.extraction()),
        &submitted,
    );
    match bound.and_then(|()| finish(parsed)) {
        Ok(verified) => ModelFoiaOutcome::Extract(Box::new(verified)),
        Err(code) => ModelFoiaOutcome::Refuse(code),
    }
}

/// Builds the typed `refuse` response.
#[must_use]
pub fn refuse_response(
    doc_type: FoiaDocType,
    reason_code: FoiaRefuseReasonCode,
    provenance: &FoiaProvenance,
) -> KeelFoiaResponseV1 {
    KeelFoiaResponseV1::Refuse {
        schema_version: SCHEMA_VERSION,
        doc_type,
        reason_code,
        provenance: provenance.clone(),
    }
}

/// Builds the typed `/validate` response (`score_bp` omitted).
///
/// Only a [`Stage0ValidateRequest`] is accepted, so `schema_version == 1` and
/// the extraction variant matches `doc_type` already.
#[must_use]
pub fn validate_foia_request(
    policy: &FoiaEffectivePolicy,
    request: &Stage0ValidateRequest,
    provenance: &FoiaProvenance,
) -> KeelFoiaResponseV1 {
    let request = request.as_ref();
    match validate_foia_extraction(
        policy,
        request.doc_type,
        &request.document_text,
        &request.extraction,
    ) {
        Ok(v) => KeelFoiaResponseV1::Extract {
            schema_version: SCHEMA_VERSION,
            doc_type: request.doc_type,
            extraction: v.extraction,
            triage_package: v.triage_package,
            verification: v.verification,
            score_bp: None,
            provenance: provenance.clone(),
        },
        Err(reason_code) => refuse_response(request.doc_type, reason_code, provenance),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [FoiaDocType; 3] = [
        FoiaDocType::FoiaExemptionReview,
        FoiaDocType::CuiMarkingTriage,
        FoiaDocType::RedactionBoundaryTriage,
    ];

    fn policy(allowed: Vec<FoiaDocType>, bytes: usize, items: usize) -> KeelFoiaPolicyV1 {
        KeelFoiaPolicyV1 {
            schema_version: 1,
            pack_id: GOV_FOIA_CUI_PACK_ID.to_owned(),
            pack_kind: PackKind::GovFoiaCui,
            allowed_doc_types: allowed,
            pii_floor_policy: FoiaPiiFloorPolicy::StrictNoRawPiiNoClassified,
            max_document_bytes: bytes,
            max_items_per_section: items,
        }
    }

    #[test]
    fn effective_policy_bounds_and_intersection() {
        assert!(FoiaEffectivePolicy::new(ALL.to_vec(), 4096, 4).is_ok());
        assert_eq!(
            FoiaEffectivePolicy::new(vec![], 4096, 4).err(),
            Some(FoiaPolicyError::AllowedDocTypesEmpty)
        );
        assert_eq!(
            FoiaEffectivePolicy::new(ALL.to_vec(), 4097, 4).err(),
            Some(FoiaPolicyError::MaxDocumentBytesOutOfRange)
        );
        assert_eq!(
            FoiaEffectivePolicy::new(ALL.to_vec(), 4096, 5).err(),
            Some(FoiaPolicyError::MaxItemsPerSectionOutOfRange)
        );
        let derived = FoiaEffectivePolicy::derive_effective(
            &ALL,
            &ALL,
            &policy(ALL.to_vec(), 100_000, 2),
            4096,
            4,
        );
        assert_eq!(
            derived
                .as_ref()
                .map(FoiaEffectivePolicy::max_document_bytes),
            Ok(4096)
        );
        assert_eq!(
            derived
                .as_ref()
                .map(FoiaEffectivePolicy::max_items_per_section),
            Ok(2)
        );
        let narrow = [FoiaDocType::CuiMarkingTriage];
        assert_eq!(
            FoiaEffectivePolicy::derive_effective(
                &ALL,
                &narrow,
                &policy(ALL.to_vec(), 4096, 4),
                4096,
                4
            )
            .err(),
            Some(FoiaPolicyError::AllowedDocTypesNotAccepted)
        );
        let mut wrong_kind = policy(ALL.to_vec(), 4096, 4);
        wrong_kind.pack_kind = PackKind::HealthcareFhir;
        assert_eq!(
            FoiaEffectivePolicy::derive_effective(&ALL, &ALL, &wrong_kind, 4096, 4).err(),
            Some(FoiaPolicyError::PackKindMismatch)
        );
        let dup = vec![FoiaDocType::CuiMarkingTriage, FoiaDocType::CuiMarkingTriage];
        assert_eq!(
            FoiaEffectivePolicy::derive_effective(&ALL, &ALL, &policy(dup, 4096, 4), 4096, 4).err(),
            Some(FoiaPolicyError::AllowedDocTypesDuplicate)
        );
        assert_eq!(
            FoiaEffectivePolicy::derive_effective(&ALL, &ALL, &policy(ALL.to_vec(), 0, 4), 4096, 4)
                .err(),
            Some(FoiaPolicyError::MaxDocumentBytesOutOfRange)
        );
    }
}
