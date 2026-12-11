//! Wire and policy types for Keel.
//!
//! This crate holds the `serde` types for the Phase 0 contracts, the
//! `DuckDB` identifier folding rules, the policy intersection that builds
//! `effective_schema`, and SHA-256 helpers. It has no SQL parser and no
//! database driver.

pub mod error;
pub mod fhir;
pub mod finance;
pub mod foia;
pub mod hash;
pub mod identifier;
pub mod json_guard;
pub mod limits;
pub mod oscal;
pub mod reduce;
pub mod span;
pub mod wire;

pub use error::CoreError;
pub use fhir::{
    ConditionRow, FhirAbstainReasonCode, FhirBundle, FhirBundleEntry, FhirCodeableConcept,
    FhirCoding, FhirCondition, FhirDecimal, FhirDecimalError, FhirDocType, FhirDosageInstruction,
    FhirDoseAndRate, FhirExtractionV1, FhirMedicationRequest, FhirObservation, FhirProvenance,
    FhirQuantity, FhirReference, FhirReferenceRange, FhirRefuseReasonCode, FhirResource,
    FhirTiming, FhirTimingRepeat, FhirVerification, GroundedPeriod, IdentifierPolicy,
    KeelFhirExtractRequestV1, KeelFhirPolicyV1, KeelFhirResponseV1, KeelFhirValidateRequestV1,
    LabResultPanelExtraction, LabResultRow, MedicationOrderExtraction, MedicationRow,
    ProblemListExtraction, FHIR_DECIMAL_SCALE,
};
pub use finance::{
    BalanceSheetExtraction, FinanceAbstainReasonCode, FinanceDocType, FinanceExtraction,
    FinanceRefuseReasonCode, FinanceVerification, GroundedDate, GroundedDecimal, GroundedText,
    IncomeStatementExtraction, InvoiceExtraction, InvoiceLineItem, KeelFinanceExtractRequestV1,
    KeelFinancePolicyV1, KeelFinanceResponseV1, KeelFinanceValidateRequestV1, RoundingMode,
    StatementLine,
};
pub use foia::{
    CuiMarkingPackageEntry, CuiMarkingRow, CuiMarkingTriageExtraction, CuiMarkingTriagePackage,
    FoiaAbstainReasonCode, FoiaCuiTriagePackageV1, FoiaDocType, FoiaExemptionReviewExtraction,
    FoiaExemptionReviewPackage, FoiaExtractionV1, FoiaPiiFloorPolicy, FoiaProvenance,
    FoiaRedactionPackageEntry, FoiaRedactionRow, FoiaRefuseReasonCode, FoiaVerification,
    KeelFoiaExtractRequestV1, KeelFoiaPolicyV1, KeelFoiaResponseV1, KeelFoiaValidateRequestV1,
    RedactionBoundaryPackageEntry, RedactionBoundaryRow, RedactionBoundaryTriageExtraction,
    RedactionBoundaryTriagePackage, FOIA_AUTHORITY_FRAMEWORK_V1,
};
pub use json_guard::{check_no_duplicate_keys, from_slice_strict, JsonGuardError};
pub use oscal::{
    AssessmentFindingExtraction, AssessmentMethod, AssessmentObservation, AssessmentOscalFragment,
    ControlOrigination, FindingStatus, GroundedUtcTimestamp, ImplementationStatus,
    KeelOscalExtractRequestV1, KeelOscalPolicyV1, KeelOscalResponseV1, KeelOscalValidateRequestV1,
    OscalAbstainReasonCode, OscalDocType, OscalExtraction, OscalFinding, OscalFindingTarget,
    OscalFindingTargetStatus, OscalFragment, OscalImplementedRequirement, OscalObservation,
    OscalPoamItem, OscalProp, OscalRefuseReasonCode, OscalRelatedObservation, OscalRelatedRisk,
    OscalRelevantEvidence, OscalRisk, OscalSspStatement, OscalVerification, PoamItemExtraction,
    PoamMilestone, PoamOscalFragment, PoamStatus, RiskLevel, SspControlImplementationExtraction,
    SspEvidenceRef, SspOscalFragment, SspStatement,
};
pub use reduce::{
    normalize_policy, reduce_schema, EffectiveColumn, EffectiveSchema, NormalizedPolicy, Reduction,
};
pub use span::{extract_span, ByteSpan, SpanError, MAX_ANCHOR_BYTES, MAX_SPAN_BYTES};
pub use wire::{
    pack_kind_for_id, AbstainReasonCode, ColumnRef, ColumnSpec, Dialect, KeelPolicy, KeelPolicyV1,
    KeelSqlRequestV1, KeelSqlResponseV1, KeelValidateRequestV1, PackKind, Provenance,
    RbacAllowlist, RefuseReasonCode, SchemaSpec, TableSpec, Verification,
};
