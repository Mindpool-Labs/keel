//! Deterministic validation for `gov-oscal-v1` (Spec 02 §1.3, §2.4, §4).
//!
//! Both entry paths (direct `/v1/keel/oscal/validate` and model output after
//! `{value, anchor, quote}` resolution) run [`validate_oscal_extraction`]:
//!
//! 1. Policy and envelope checks (doc type allowed, document size, tag match).
//! 2. [`parse_oscal_document`] builds the unique canonical parse (catalog, enum,
//!    date/timestamp, temporal-order, and coupling invariants).
//! 3. Binding: row/optional shape, submitted span bounds, global zero span
//!    overlap, then field-for-field span and canonical-value equality in
//!    source order.
//! 4. Fragment synthesis and internal UUID/reference verification.

use std::collections::BTreeSet;

use keel_core::json_guard::{check_no_duplicate_keys, JsonGuardError};
use keel_core::limits::{GOV_OSCAL_PACK_ID, SCHEMA_VERSION};
use keel_core::oscal::{
    AssessmentFindingExtraction, AssessmentMethod, ControlOrigination, FindingStatus,
    ImplementationStatus, KeelOscalPolicyV1, KeelOscalResponseV1, KeelOscalValidateRequestV1,
    OscalDocType, OscalExtraction, OscalFragment, OscalRefuseReasonCode, OscalVerification,
    PoamItemExtraction, PoamStatus, RiskLevel, SspControlImplementationExtraction,
};
use keel_core::span::{extract_span, ByteSpan, SpanError};
use keel_core::wire::{PackKind, Provenance};
use thiserror::Error;

use crate::date::{parse_canonical_date, parse_utc_timestamp, UtcTimestamp};
use crate::doc_parse::{
    check_canonical_control_id, is_safe_artifact_ref, is_valid_objective_for, is_valid_record_id,
    is_valid_statement_for, parse_oscal_document, ParseLimits,
};
use crate::enums::ClosedOscalEnum;
use crate::is_active_control_family;
use crate::json_shape::is_object_only_shape;
use crate::oscal_fragment::{synthesize_oscal_fragment, verify_oscal_fragment};
use crate::OSCAL_VERSION;

type Code = OscalRefuseReasonCode;

/// Hard ceiling on `max_document_bytes` (pack and policy).
pub const MAX_DOCUMENT_BYTES: usize = 8192;
/// Hard ceiling on `max_items_per_section` (pack and policy).
pub const MAX_ITEMS_PER_SECTION: usize = 12;

/// A deployment or envelope fault (maps to HTTP `400`). Content-free by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum OscalPolicyError {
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
    #[error("allowed_control_families_empty")]
    AllowedControlFamiliesEmpty,
    #[error("allowed_control_families_duplicate")]
    AllowedControlFamiliesDuplicate,
    #[error("allowed_control_family_unsupported")]
    AllowedControlFamilyUnsupported,
    #[error("max_document_bytes_out_of_range")]
    MaxDocumentBytesOutOfRange,
    #[error("max_items_per_section_out_of_range")]
    MaxItemsPerSectionOutOfRange,
    #[error("document_text_empty")]
    DocumentTextEmpty,
}

impl OscalPolicyError {
    /// Fixed content-free reason string.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::UnsupportedSchemaVersion => "unsupported_schema_version",
            Self::UnsupportedPackId => "unsupported_pack_id",
            Self::PackKindMismatch => "pack_kind_mismatch",
            Self::AllowedDocTypesEmpty => "allowed_doc_types_empty",
            Self::AllowedDocTypesDuplicate => "allowed_doc_types_duplicate",
            Self::AllowedControlFamiliesEmpty => "allowed_control_families_empty",
            Self::AllowedControlFamiliesDuplicate => "allowed_control_families_duplicate",
            Self::AllowedControlFamilyUnsupported => "allowed_control_family_unsupported",
            Self::MaxDocumentBytesOutOfRange => "max_document_bytes_out_of_range",
            Self::MaxItemsPerSectionOutOfRange => "max_items_per_section_out_of_range",
            Self::DocumentTextEmpty => "document_text_empty",
        }
    }
}

/// Checks deployment policy invariants before serving requests.
///
/// # Errors
///
/// Returns [`OscalPolicyError`] when the policy violates any closed bound or allowlist rule.
pub fn validate_oscal_policy(policy: &KeelOscalPolicyV1) -> Result<(), OscalPolicyError> {
    if policy.schema_version != SCHEMA_VERSION {
        return Err(OscalPolicyError::UnsupportedSchemaVersion);
    }
    if policy.pack_id != GOV_OSCAL_PACK_ID {
        return Err(OscalPolicyError::UnsupportedPackId);
    }
    if policy.pack_kind != PackKind::GovOscal {
        return Err(OscalPolicyError::PackKindMismatch);
    }
    if policy.allowed_doc_types.is_empty() {
        return Err(OscalPolicyError::AllowedDocTypesEmpty);
    }
    let mut seen_docs = BTreeSet::new();
    for doc_type in &policy.allowed_doc_types {
        if !seen_docs.insert(doc_type.as_str()) {
            return Err(OscalPolicyError::AllowedDocTypesDuplicate);
        }
    }
    if policy.allowed_control_families.is_empty() {
        return Err(OscalPolicyError::AllowedControlFamiliesEmpty);
    }
    let mut seen_fams = BTreeSet::new();
    for family in &policy.allowed_control_families {
        if !is_active_control_family(family) {
            return Err(OscalPolicyError::AllowedControlFamilyUnsupported);
        }
        if !seen_fams.insert(family.as_str()) {
            return Err(OscalPolicyError::AllowedControlFamiliesDuplicate);
        }
    }
    if policy.max_document_bytes == 0 || policy.max_document_bytes > MAX_DOCUMENT_BYTES {
        return Err(OscalPolicyError::MaxDocumentBytesOutOfRange);
    }
    if policy.max_items_per_section == 0 || policy.max_items_per_section > MAX_ITEMS_PER_SECTION {
        return Err(OscalPolicyError::MaxItemsPerSectionOutOfRange);
    }
    Ok(())
}

/// Strictly parses a `/v1/keel/oscal/validate` request body.
///
/// # Errors
///
/// `duplicate_json_key` (any depth), `parse_error` (syntax or trailing bytes),
/// or `schema_violation` (unknown field, missing field, wrong type, or a
/// positional array in place of an object).
pub fn parse_oscal_validate_request(bytes: &[u8]) -> Result<KeelOscalValidateRequestV1, Code> {
    check_no_duplicate_keys(bytes).map_err(|e| match e {
        JsonGuardError::DuplicateKey => Code::DuplicateJsonKey,
        JsonGuardError::MalformedJson => Code::ParseError,
    })?;
    let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|_| Code::ParseError)?;
    if !is_object_only_shape(&value) {
        return Err(Code::SchemaViolation);
    }
    serde_json::from_value(value).map_err(|_| Code::SchemaViolation)
}

/// Validates a `POST /v1/keel/oscal/validate` request without running any model.
///
/// Returns `extract` with `score_bp: None` or `refuse` with the first violated rule.
///
/// # Errors
///
/// Returns [`OscalPolicyError`] when the policy or request envelope is malformed.
pub fn validate_oscal_request(
    policy: &KeelOscalPolicyV1,
    request: &KeelOscalValidateRequestV1,
) -> Result<KeelOscalResponseV1, OscalPolicyError> {
    validate_oscal_policy(policy)?;
    if request.schema_version != SCHEMA_VERSION {
        return Err(OscalPolicyError::UnsupportedSchemaVersion);
    }
    if request.pack_id != GOV_OSCAL_PACK_ID {
        return Err(OscalPolicyError::UnsupportedPackId);
    }
    if request.document_text.is_empty() {
        return Err(OscalPolicyError::DocumentTextEmpty);
    }
    let provenance = Provenance {
        pack_id: GOV_OSCAL_PACK_ID.to_owned(),
        weights_sha256: None,
        acceptance_sha256: None,
    };
    Ok(
        match validate_oscal_extraction(
            policy,
            request.doc_type,
            &request.document_text,
            &request.extraction,
        ) {
            Ok((fragment, verification)) => KeelOscalResponseV1::Extract {
                schema_version: SCHEMA_VERSION,
                doc_type: request.doc_type,
                oscal_version: OSCAL_VERSION.to_owned(),
                extraction: Box::new(request.extraction.clone()),
                oscal_fragment: Box::new(fragment),
                verification,
                score_bp: None,
                provenance,
            },
            Err(reason_code) => KeelOscalResponseV1::Refuse {
                schema_version: SCHEMA_VERSION,
                doc_type: request.doc_type,
                reason_code,
                provenance,
            },
        },
    )
}

// ---------------------------------------------------------------------------
// Binding (submitted extraction vs. canonical parse)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnumKind {
    Implementation,
    Origination,
    Risk,
    Poam,
    Finding,
    Method,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    ControlId,
    StatementId,
    ObjectiveId,
    RecordId,
    ArtifactRef,
    Date,
    Timestamp,
    Enum(EnumKind),
}

#[derive(Debug, Clone, Copy)]
struct FieldRef<'a> {
    kind: Kind,
    value: &'a str,
    span: ByteSpan,
}

#[derive(Debug, Default)]
struct Flat<'a> {
    fields: Vec<FieldRef<'a>>,
    row_counts: Vec<usize>,
}

impl<'a> Flat<'a> {
    fn push(&mut self, kind: Kind, value: &'a str, span: ByteSpan) {
        self.fields.push(FieldRef { kind, value, span });
    }
}

fn flatten(x: &OscalExtraction) -> Flat<'_> {
    let mut f = Flat::default();
    match x {
        OscalExtraction::SspControlImplementation(s) => flatten_ssp(&mut f, s),
        OscalExtraction::PoamItem(p) => flatten_poam(&mut f, p),
        OscalExtraction::AssessmentFinding(a) => flatten_assessment(&mut f, a),
    }
    f
}

fn flatten_ssp<'a>(f: &mut Flat<'a>, s: &'a SspControlImplementationExtraction) {
    {
        f.push(Kind::Text, &s.system_name.value, s.system_name.span);
        f.push(Kind::ControlId, &s.control_id.value, s.control_id.span);
        f.push(
            Kind::Enum(EnumKind::Implementation),
            &s.implementation_status.value,
            s.implementation_status.span,
        );
        f.push(
            Kind::Enum(EnumKind::Origination),
            &s.control_origination.value,
            s.control_origination.span,
        );
        f.push(
            Kind::Text,
            &s.responsible_role.value,
            s.responsible_role.span,
        );
        f.push(
            Kind::Date,
            &s.last_reviewed_date.value,
            s.last_reviewed_date.span,
        );
        for st in &s.statements {
            f.push(
                Kind::StatementId,
                &st.statement_id.value,
                st.statement_id.span,
            );
            f.push(Kind::Text, &st.description.value, st.description.span);
        }
        for ev in &s.evidence_refs {
            f.push(Kind::Text, &ev.title.value, ev.title.span);
            f.push(
                Kind::ArtifactRef,
                &ev.artifact_ref.value,
                ev.artifact_ref.span,
            );
        }
        f.row_counts = vec![s.statements.len(), s.evidence_refs.len()];
    }
}

fn flatten_poam<'a>(f: &mut Flat<'a>, p: &'a PoamItemExtraction) {
    {
        f.push(Kind::Text, &p.system_name.value, p.system_name.span);
        f.push(Kind::RecordId, &p.poam_id.value, p.poam_id.span);
        f.push(Kind::ControlId, &p.control_id.value, p.control_id.span);
        f.push(Kind::Text, &p.weakness_title.value, p.weakness_title.span);
        f.push(
            Kind::Enum(EnumKind::Risk),
            &p.risk_level.value,
            p.risk_level.span,
        );
        f.push(
            Kind::Enum(EnumKind::Poam),
            &p.poam_status.value,
            p.poam_status.span,
        );
        f.push(Kind::Date, &p.detected_date.value, p.detected_date.span);
        f.push(
            Kind::Date,
            &p.scheduled_completion_date.value,
            p.scheduled_completion_date.span,
        );
        f.push(
            Kind::Text,
            &p.remediation_owner.value,
            p.remediation_owner.span,
        );
        if let Some(actual) = &p.actual_completion_date {
            f.push(Kind::Date, &actual.value, actual.span);
        }
        for ms in &p.milestones {
            f.push(Kind::Text, &ms.description.value, ms.description.span);
            f.push(Kind::Date, &ms.target_date.value, ms.target_date.span);
        }
        f.row_counts = vec![p.milestones.len()];
    }
}

fn flatten_assessment<'a>(f: &mut Flat<'a>, a: &'a AssessmentFindingExtraction) {
    {
        f.push(Kind::Text, &a.system_name.value, a.system_name.span);
        f.push(Kind::RecordId, &a.finding_id.value, a.finding_id.span);
        f.push(Kind::ControlId, &a.control_id.value, a.control_id.span);
        f.push(
            Kind::ObjectiveId,
            &a.objective_id.value,
            a.objective_id.span,
        );
        f.push(
            Kind::Enum(EnumKind::Finding),
            &a.finding_status.value,
            a.finding_status.span,
        );
        f.push(
            Kind::Enum(EnumKind::Method),
            &a.assessment_method.value,
            a.assessment_method.span,
        );
        f.push(Kind::Text, &a.assessor_role.value, a.assessor_role.span);
        for o in &a.observations {
            f.push(
                Kind::RecordId,
                &o.observation_id.value,
                o.observation_id.span,
            );
            f.push(Kind::Timestamp, &o.collected_at.value, o.collected_at.span);
            f.push(Kind::Text, &o.description.value, o.description.span);
            f.push(
                Kind::ArtifactRef,
                &o.evidence_ref.value,
                o.evidence_ref.span,
            );
        }
        f.row_counts = vec![a.observations.len()];
    }
}

fn control_value(x: &OscalExtraction) -> &str {
    match x {
        OscalExtraction::SspControlImplementation(s) => s.control_id.value.as_str(),
        OscalExtraction::PoamItem(p) => p.control_id.value.as_str(),
        OscalExtraction::AssessmentFinding(a) => a.control_id.value.as_str(),
    }
}

const fn span_error_code(e: SpanError) -> Code {
    match e {
        SpanError::EmptySpan => Code::SpanMismatch,
        SpanError::OutOfBounds | SpanError::InvalidUtf8Boundary => Code::SpanOutOfBounds,
        SpanError::TooLarge => Code::ResourceLimitExceeded,
    }
}

fn check_enum_canonical(kind: EnumKind, value: &str) -> bool {
    match kind {
        EnumKind::Implementation => ImplementationStatus::parse_canonical(value).is_some(),
        EnumKind::Origination => ControlOrigination::parse_canonical(value).is_some(),
        EnumKind::Risk => RiskLevel::parse_canonical(value).is_some(),
        EnumKind::Poam => PoamStatus::parse_canonical(value).is_some(),
        EnumKind::Finding => FindingStatus::parse_canonical(value).is_some(),
        EnumKind::Method => AssessmentMethod::parse_canonical(value).is_some(),
    }
}

/// Checks a submitted value against its canonical wire grammar and catalog.
fn check_value_kind(
    kind: Kind,
    value: &str,
    control_id: &str,
    limits: &ParseLimits<'_>,
) -> Result<(), Code> {
    let (ok, code) = match kind {
        Kind::Text => (true, Code::SchemaViolation),
        Kind::ControlId => return check_canonical_control_id(value, limits),
        Kind::StatementId => (
            is_valid_statement_for(value, control_id),
            Code::InvalidStatementId,
        ),
        Kind::ObjectiveId => (
            is_valid_objective_for(value, control_id),
            Code::InvalidObjectiveId,
        ),
        Kind::RecordId => (is_valid_record_id(value), Code::SchemaViolation),
        Kind::ArtifactRef => (is_safe_artifact_ref(value), Code::InvalidArtifactRef),
        Kind::Date => (parse_canonical_date(value).is_some(), Code::InvalidDate),
        Kind::Timestamp => (
            parse_utc_timestamp(value)
                .map(UtcTimestamp::to_iso_string)
                .as_deref()
                == Some(value),
            Code::InvalidTimestamp,
        ),
        Kind::Enum(e) => (check_enum_canonical(e, value), Code::InvalidEnum),
    };
    if ok {
        Ok(())
    } else {
        Err(code)
    }
}

/// Section row counts and optional-scalar presence, read without allocation.
fn section_shape(x: &OscalExtraction) -> ([usize; 2], bool) {
    match x {
        OscalExtraction::SspControlImplementation(s) => {
            ([s.statements.len(), s.evidence_refs.len()], false)
        }
        OscalExtraction::PoamItem(p) => {
            ([p.milestones.len(), 0], p.actual_completion_date.is_some())
        }
        OscalExtraction::AssessmentFinding(a) => ([a.observations.len(), 0], false),
    }
}

/// Binds `submitted` to the canonical parse: shape (before any flattening),
/// bounds, overlap, then field-for-field span and value equality in source order.
fn bind(
    doc: &str,
    parsed: &OscalExtraction,
    submitted: &OscalExtraction,
    limits: &ParseLimits<'_>,
) -> Result<(), Code> {
    let (got_rows, got_optional) = section_shape(submitted);
    let (want_rows, want_optional) = section_shape(parsed);
    if got_rows != want_rows {
        return Err(Code::RowBindingFailed);
    }
    if got_optional != want_optional {
        return Err(Code::StatusDateMismatch);
    }

    let want = flatten(parsed);
    let got = flatten(submitted);

    for field in &got.fields {
        extract_span(doc, field.span).map_err(span_error_code)?;
    }

    let mut spans: Vec<ByteSpan> = got.fields.iter().map(|f| f.span).collect();
    spans.sort_unstable();
    if spans.windows(2).any(|pair| match pair {
        [left, right] => left.overlaps(*right),
        _ => false,
    }) {
        return Err(Code::SpanReuse);
    }

    if got.fields.len() != want.fields.len() {
        return Err(Code::RowBindingFailed);
    }
    let control_id = control_value(parsed);
    for (g, w) in got.fields.iter().zip(want.fields.iter()) {
        if g.kind != w.kind {
            return Err(Code::RowBindingFailed);
        }
        if g.span != w.span {
            return Err(Code::SpanMismatch);
        }
        check_value_kind(g.kind, g.value, control_id, limits)?;
        if g.value != w.value {
            return Err(match g.kind {
                Kind::Enum(_) => Code::StatusGroundingMismatch,
                _ => Code::SpanMismatch,
            });
        }
    }
    Ok(())
}

fn saturating_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Core deterministic validator shared by `/oscal/validate` and the model pipeline.
///
/// # Errors
///
/// Returns the exact [`OscalRefuseReasonCode`] for the first violated invariant.
pub fn validate_oscal_extraction(
    policy: &KeelOscalPolicyV1,
    doc_type: OscalDocType,
    doc: &str,
    extraction: &OscalExtraction,
) -> Result<(OscalFragment, OscalVerification), Code> {
    if validate_oscal_policy(policy).is_err() {
        return Err(Code::SchemaViolation);
    }
    if doc.is_empty() {
        return Err(Code::SchemaViolation);
    }
    if doc.len() > policy.max_document_bytes {
        return Err(Code::ResourceLimitExceeded);
    }
    if !policy.allowed_doc_types.contains(&doc_type) {
        return Err(Code::UnsupportedDocumentType);
    }
    if extraction.doc_type() != doc_type {
        return Err(Code::SchemaViolation);
    }

    let limits = ParseLimits {
        allowed_control_families: &policy.allowed_control_families,
        max_items_per_section: policy.max_items_per_section,
    };
    let parsed = parse_oscal_document(doc_type, doc, &limits)?;
    bind(doc, parsed.extraction(), extraction, &limits)?;

    let fragment = synthesize_oscal_fragment(parsed.extraction())?;
    verify_oscal_fragment(&fragment)?;

    let flat = flatten(parsed.extraction());
    let item_count = flat
        .row_counts
        .iter()
        .fold(0_usize, |acc, n| acc.saturating_add(*n));
    let verification = OscalVerification {
        schema_valid: true,
        catalog_verified: true,
        enums_grounded: true,
        spans_grounded: true,
        rows_bound: true,
        dates_ordered: true,
        oscal_fragment_valid: true,
        field_count: saturating_u32(flat.fields.len()),
        item_count: saturating_u32(item_count),
    };
    Ok((fragment, verification))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(field: &str, milestones: &str) -> String {
        format!(
            r#"{{"schema_version":{SCHEMA_VERSION},"pack_id":"{GOV_OSCAL_PACK_ID}","doc_type":"poam_item","document_text":"x","extraction":{{"doc_type":"poam_item","system_name":{field},"poam_id":{field},"control_id":{field},"weakness_title":{field},"risk_level":{field},"poam_status":{field},"detected_date":{field},"scheduled_completion_date":{field},"remediation_owner":{field},"milestones":{milestones}}}}}"#
        )
    }

    #[test]
    fn validate_request_rejects_positional_arrays() {
        let f = r#"{"value":"v","span":{"start":0,"end":1}}"#;
        let ms = format!(r#"[{{"description":{f},"target_date":{f}}}]"#);
        assert!(parse_oscal_validate_request(request(f, &ms).as_bytes()).is_ok());

        for (field, milestones) in [
            (r#"["v",[0,1]]"#.to_owned(), ms.clone()),
            (r#"{"value":"v","span":[0,1]}"#.to_owned(), ms.clone()),
            (f.to_owned(), format!("[[{f},{f}]]")),
            (
                f.to_owned(),
                r#"[{"description":{"value":"v","span":[0,1]},"target_date":{"value":"v","span":{"start":0,"end":1}}}]"#
                    .to_owned(),
            ),
        ] {
            assert_eq!(
                parse_oscal_validate_request(request(&field, &milestones).as_bytes()),
                Err(Code::SchemaViolation),
                "{field} {milestones}"
            );
        }
        let positional_root =
            format!(r#"[{SCHEMA_VERSION},"{GOV_OSCAL_PACK_ID}","poam_item","x",{{}}]"#);
        assert_eq!(
            parse_oscal_validate_request(positional_root.as_bytes()),
            Err(Code::SchemaViolation)
        );
    }
}
