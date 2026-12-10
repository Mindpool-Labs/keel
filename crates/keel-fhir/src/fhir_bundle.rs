//! Deterministic HL7 FHIR R4 `Bundle` synthesis with RFC 4122/9562 `UUIDv5` IDs (Spec 03 §4.5).
//!
//! - Pure-Rust FIPS 180-4 SHA-1, used only for `UUIDv5` name hashing. The
//!   algorithm is the same code as `keel-oscal`'s audited SHA-1; it is carried
//!   here because Wave 1 may not add a crate dependency. RFC 3174 vectors and
//!   independently computed `UUIDv5` golden vectors pin it.
//! - `UUIDv5` over the fixed namespace [`KEEL_FHIR_UUIDV5_NAMESPACE`] and the
//!   length-delimited tuple `(len as u32).to_be_bytes() || bytes` per element.
//! - Exact [`FhirDecimal`] lexemes flow into every `Quantity.value`.
//! - [`verify_fhir_bundle`] checks distinct canonical `UUIDv5` IDs, `fullUrl ==
//!   "urn:uuid:" + id` for every entry, and the fixed bundle header.

use keel_core::fhir::{
    FhirBundle, FhirBundleEntry, FhirCodeableConcept, FhirCoding, FhirCondition, FhirDocType,
    FhirDosageInstruction, FhirDoseAndRate, FhirExtractionV1, FhirMedicationRequest,
    FhirObservation, FhirQuantity, FhirReference, FhirReferenceRange, FhirRefuseReasonCode,
    FhirResource, FhirTiming, FhirTimingRepeat, LabResultPanelExtraction,
    MedicationOrderExtraction, ProblemListExtraction,
};
use keel_core::limits::HEALTHCARE_FHIR_PACK_ID;

use crate::decimal::FhirDecimal;
use crate::doc_parse::{
    ParsedFhirDocument, TypedConditionRow, TypedLabRow, TypedMedicationRow, TypedRecord,
};
use crate::enums::{ObservationStatus, OrderIntent, OrderStatus};

type Code = FhirRefuseReasonCode;

/// Canonical text form of the fixed `UUIDv5` namespace.
pub const KEEL_FHIR_UUIDV5_NAMESPACE_STR: &str = "c4b8d190-3f2a-5e7c-8a4d-91f3b7c2e5a1";

/// Fixed `UUIDv5` namespace `c4b8d190-3f2a-5e7c-8a4d-91f3b7c2e5a1`.
pub const KEEL_FHIR_UUIDV5_NAMESPACE: [u8; 16] = [
    0xc4, 0xb8, 0xd1, 0x90, 0x3f, 0x2a, 0x5e, 0x7c, 0x8a, 0x4d, 0x91, 0xf3, 0xb7, 0xc2, 0xe5, 0xa1,
];

const NAME_VERSION: &str = "v1";
const URN_UUID_PREFIX: &str = "urn:uuid:";

const SYSTEM_LOINC: &str = "http://loinc.org";
const SYSTEM_RXNORM: &str = "http://www.nlm.nih.gov/research/umls/rxnorm";
const SYSTEM_ICD10CM: &str = "http://hl7.org/fhir/sid/icd-10-cm";
const SYSTEM_UCUM: &str = "http://unitsofmeasure.org";
const SYSTEM_OBS_CATEGORY: &str = "http://terminology.hl7.org/CodeSystem/observation-category";
const SYSTEM_OBS_INTERPRETATION: &str =
    "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation";
const SYSTEM_ROUTE: &str = "http://terminology.hl7.org/CodeSystem/v3-RouteOfAdministration";
const SYSTEM_CONDITION_CLINICAL: &str = "http://terminology.hl7.org/CodeSystem/condition-clinical";
const SYSTEM_CONDITION_VER_STATUS: &str =
    "http://terminology.hl7.org/CodeSystem/condition-ver-status";
const SYSTEM_CONDITION_CATEGORY: &str = "http://terminology.hl7.org/CodeSystem/condition-category";

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-1
// ---------------------------------------------------------------------------

const SHA1_INIT: [u32; 5] = [
    0x6745_2301,
    0xEFCD_AB89,
    0x98BA_DCFE,
    0x1032_5476,
    0xC3D2_E1F0,
];

#[allow(clippy::many_single_char_names)] // FIPS 180-4 §6.1.2 working-variable names.
fn sha1_compress(state: &mut [u32; 5], block: &[u8]) {
    let mut w: Vec<u32> = Vec::with_capacity(80);
    for word in block.chunks_exact(4) {
        let bytes: [u8; 4] = word.try_into().unwrap_or([0; 4]);
        w.push(u32::from_be_bytes(bytes));
    }
    for t in 16_usize..80 {
        let at = |back: usize| {
            t.checked_sub(back)
                .and_then(|i| w.get(i))
                .copied()
                .unwrap_or(0)
        };
        let v = (at(3) ^ at(8) ^ at(14) ^ at(16)).rotate_left(1);
        w.push(v);
    }

    let [mut a, mut b, mut c, mut d, mut e] = *state;
    for (t, wt) in w.iter().enumerate() {
        let (f, k) = match t {
            0..=19 => ((b & c) | (!b & d), 0x5A82_7999_u32),
            20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
            40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
            _ => (b ^ c ^ d, 0xCA62_C1D6),
        };
        let temp = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(*wt);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = temp;
    }
    let [s0, s1, s2, s3, s4] = state;
    *s0 = s0.wrapping_add(a);
    *s1 = s1.wrapping_add(b);
    *s2 = s2.wrapping_add(c);
    *s3 = s3.wrapping_add(d);
    *s4 = s4.wrapping_add(e);
}

/// Computes the FIPS 180-4 SHA-1 digest of `data`.
#[must_use]
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let bit_len = u64::try_from(data.len())
        .unwrap_or(u64::MAX)
        .wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len().saturating_add(72));
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() & 63 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut state = SHA1_INIT;
    for block in msg.chunks_exact(64) {
        sha1_compress(&mut state, block);
    }
    let mut out = [0_u8; 20];
    for (chunk, word) in out.chunks_exact_mut(4).zip(state.iter()) {
        chunk.copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// RFC 4122 / RFC 9562 UUIDv5
// ---------------------------------------------------------------------------

/// Computes the RFC 9562 `UUIDv5` bytes for `name` in `namespace`.
#[must_use]
pub fn uuid_v5_bytes(namespace: &[u8; 16], name: &[u8]) -> [u8; 16] {
    let mut input = Vec::with_capacity(name.len().saturating_add(16));
    input.extend_from_slice(namespace);
    input.extend_from_slice(name);
    let digest = sha1(&input);
    let mut out = [0_u8; 16];
    for (dst, src) in out.iter_mut().zip(digest.iter()) {
        *dst = *src;
    }
    if let Some(b) = out.get_mut(6) {
        *b = (*b & 0x0f) | 0x50;
    }
    if let Some(b) = out.get_mut(8) {
        *b = (*b & 0x3f) | 0x80;
    }
    out
}

const fn hex_nibble(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0'.wrapping_add(nibble)) as char,
        _ => (b'a'.wrapping_add(nibble.wrapping_sub(10))) as char,
    }
}

/// Formats 16 bytes as a lowercase hyphenated UUID string.
#[must_use]
pub fn format_uuid(bytes: &[u8; 16]) -> String {
    let mut out = String::with_capacity(36);
    for (i, byte) in bytes.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        out.push(hex_nibble(byte >> 4));
        out.push(hex_nibble(byte & 0x0f));
    }
    out
}

/// Parses a hyphenated UUID string (either hex case) into bytes.
#[must_use]
pub fn parse_uuid(text: &str) -> Option<[u8; 16]> {
    if text.len() != 36 || !text.is_ascii() {
        return None;
    }
    for (i, b) in text.bytes().enumerate() {
        if matches!(i, 8 | 13 | 18 | 23) != (b == b'-') {
            return None;
        }
    }
    let mut hex = text.bytes().filter(|b| *b != b'-');
    let mut out = [0_u8; 16];
    for dst in &mut out {
        let hi = char::from(hex.next()?).to_digit(16)?;
        let lo = char::from(hex.next()?).to_digit(16)?;
        *dst = u8::try_from(hi.checked_mul(16)?.checked_add(lo)?).ok()?;
    }
    Some(out)
}

/// Returns `true` when `text` is a canonical lowercase RFC 9562 `UUIDv5` string.
#[must_use]
pub fn is_canonical_uuid_v5(text: &str) -> bool {
    let Some(bytes) = parse_uuid(text) else {
        return false;
    };
    let version_ok = bytes.get(6).is_some_and(|b| b >> 4 == 5);
    let variant_ok = bytes.get(8).is_some_and(|b| b & 0xc0 == 0x80);
    version_ok && variant_ok && format_uuid(&bytes) == text
}

/// Encodes a canonical name tuple as `(len as u32).to_be_bytes() || bytes` per element.
///
/// # Errors
///
/// Returns `resource_limit_exceeded` when an element exceeds `u32::MAX` bytes.
pub fn encode_name_tuple(elements: &[&str]) -> Result<Vec<u8>, Code> {
    let mut out = Vec::new();
    for element in elements {
        let len = u32::try_from(element.len()).map_err(|_| Code::ResourceLimitExceeded)?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(element.as_bytes());
    }
    Ok(out)
}

/// Computes the Keel FHIR `UUIDv5` string for one canonical name tuple.
///
/// # Errors
///
/// Returns `resource_limit_exceeded` when the tuple cannot be encoded.
pub fn keel_fhir_uuid_v5(elements: &[&str]) -> Result<String, Code> {
    let name = encode_name_tuple(elements)?;
    Ok(format_uuid(&uuid_v5_bytes(
        &KEEL_FHIR_UUIDV5_NAMESPACE,
        &name,
    )))
}

// ---------------------------------------------------------------------------
// Synthesis
// ---------------------------------------------------------------------------

fn coding(system: &str, code: &str, display: Option<&str>) -> FhirCoding {
    FhirCoding {
        system: system.to_owned(),
        code: code.to_owned(),
        display: display.map(str::to_owned),
    }
}

fn concept(system: &str, code: &str, display: Option<&str>) -> FhirCodeableConcept {
    FhirCodeableConcept {
        coding: vec![coding(system, code, display)],
    }
}

fn quantity(value: &FhirDecimal, unit: &str) -> FhirQuantity {
    FhirQuantity {
        value: value.clone(),
        unit: unit.to_owned(),
        system: SYSTEM_UCUM.to_owned(),
        code: unit.to_owned(),
    }
}

fn subject(patient_ref: &str) -> FhirReference {
    FhirReference {
        reference: patient_ref.to_owned(),
    }
}

struct Ids<'a> {
    doc_type: &'a str,
    patient_ref: &'a str,
    record_id: &'a str,
}

impl Ids<'_> {
    fn uuid(&self, kind: &str, code: &str) -> Result<String, Code> {
        keel_fhir_uuid_v5(&[
            NAME_VERSION,
            HEALTHCARE_FHIR_PACK_ID,
            self.doc_type,
            self.patient_ref,
            self.record_id,
            kind,
            code,
        ])
    }

    fn bundle(&self, entry: Vec<FhirBundleEntry>) -> Result<FhirBundle, Code> {
        Ok(FhirBundle {
            resource_type: "Bundle".to_owned(),
            id: self.uuid("bundle", "")?,
            bundle_type: "collection".to_owned(),
            entry,
        })
    }
}

fn entry(id: &str, resource: FhirResource) -> FhirBundleEntry {
    FhirBundleEntry {
        full_url: format!("{URN_UUID_PREFIX}{id}"),
        resource,
    }
}

fn synthesize_lab(
    x: &LabResultPanelExtraction,
    status: ObservationStatus,
    rows: &[TypedLabRow],
) -> Result<FhirBundle, Code> {
    let ids = Ids {
        doc_type: FhirDocType::LabResultPanel.as_str(),
        patient_ref: &x.patient_ref.value,
        record_id: &x.panel_id.value,
    };
    if rows.len() != x.results.len() {
        return Err(Code::RowBindingFailed);
    }
    let mut entries = Vec::with_capacity(rows.len());
    for (row, ext) in rows.iter().zip(&x.results) {
        let unit = ext.unit.value.as_str();
        let id = ids.uuid("observation", row.entry.code)?;
        let obs = FhirObservation {
            resource_type: "Observation".to_owned(),
            id: id.clone(),
            status: status.as_str().to_owned(),
            category: vec![concept(SYSTEM_OBS_CATEGORY, "laboratory", None)],
            code: concept(SYSTEM_LOINC, row.entry.code, Some(row.entry.display)),
            subject: subject(&x.patient_ref.value),
            effective_date_time: x.collected_at.value.clone(),
            value_quantity: quantity(&row.value, unit),
            interpretation: vec![concept(SYSTEM_OBS_INTERPRETATION, row.flag.as_str(), None)],
            reference_range: vec![FhirReferenceRange {
                low: quantity(&row.ref_low, unit),
                high: quantity(&row.ref_high, unit),
            }],
        };
        entries.push(entry(&id, FhirResource::Observation(obs)));
    }
    ids.bundle(entries)
}

fn synthesize_medication(
    x: &MedicationOrderExtraction,
    status: OrderStatus,
    intent: OrderIntent,
    rows: &[TypedMedicationRow],
) -> Result<FhirBundle, Code> {
    let ids = Ids {
        doc_type: FhirDocType::MedicationOrder.as_str(),
        patient_ref: &x.patient_ref.value,
        record_id: &x.order_id.value,
    };
    if rows.len() != x.medications.len() {
        return Err(Code::RowBindingFailed);
    }
    let mut entries = Vec::with_capacity(rows.len());
    for (row, ext) in rows.iter().zip(&x.medications) {
        let id = ids.uuid("medication-request", row.entry.code)?;
        let med = FhirMedicationRequest {
            resource_type: "MedicationRequest".to_owned(),
            id: id.clone(),
            status: status.as_str().to_owned(),
            intent: intent.as_str().to_owned(),
            medication_codeable_concept: concept(
                SYSTEM_RXNORM,
                row.entry.code,
                Some(row.entry.display),
            ),
            subject: subject(&x.patient_ref.value),
            authored_on: x.authored_on.value.clone(),
            dosage_instruction: vec![FhirDosageInstruction {
                route: concept(SYSTEM_ROUTE, row.route.as_str(), None),
                timing: FhirTiming {
                    repeat: FhirTimingRepeat {
                        frequency: row.frequency,
                        period: row.period.value(),
                        period_unit: row.period.unit().as_str().to_owned(),
                    },
                },
                dose_and_rate: vec![FhirDoseAndRate {
                    dose_quantity: quantity(&row.dose, &ext.unit.value),
                }],
            }],
        };
        entries.push(entry(&id, FhirResource::MedicationRequest(med)));
    }
    ids.bundle(entries)
}

fn synthesize_problem(
    x: &ProblemListExtraction,
    rows: &[TypedConditionRow],
) -> Result<FhirBundle, Code> {
    let ids = Ids {
        doc_type: FhirDocType::ProblemList.as_str(),
        patient_ref: &x.patient_ref.value,
        record_id: &x.list_id.value,
    };
    if rows.len() != x.conditions.len() {
        return Err(Code::RowBindingFailed);
    }
    let mut entries = Vec::with_capacity(rows.len());
    for (row, ext) in rows.iter().zip(&x.conditions) {
        let id = ids.uuid("condition", row.entry.code)?;
        let cond = FhirCondition {
            resource_type: "Condition".to_owned(),
            id: id.clone(),
            clinical_status: concept(SYSTEM_CONDITION_CLINICAL, row.clinical.as_str(), None),
            verification_status: concept(
                SYSTEM_CONDITION_VER_STATUS,
                row.verification.as_str(),
                None,
            ),
            category: vec![concept(
                SYSTEM_CONDITION_CATEGORY,
                "problem-list-item",
                None,
            )],
            code: concept(SYSTEM_ICD10CM, row.entry.code, Some(row.entry.display)),
            subject: subject(&x.patient_ref.value),
            onset_date_time: ext.onset_date.value.clone(),
            recorded_date: x.recorded_date.value.clone(),
        };
        entries.push(entry(&id, FhirResource::Condition(cond)));
    }
    ids.bundle(entries)
}

/// Synthesizes the canonical FHIR R4 `Bundle` (`type: "collection"`) for a Stage A parse.
///
/// # Errors
///
/// Returns `row_binding_failed` if the typed rows and the extraction disagree
/// (an internal invariant), or `resource_limit_exceeded` on tuple encoding.
pub fn synthesize_fhir_bundle(parsed: &ParsedFhirDocument) -> Result<FhirBundle, Code> {
    match (parsed.extraction(), parsed.typed()) {
        (FhirExtractionV1::LabResultPanel(x), TypedRecord::Lab { status, rows }) => {
            synthesize_lab(x, *status, rows)
        }
        (
            FhirExtractionV1::MedicationOrder(x),
            TypedRecord::Medication {
                status,
                intent,
                rows,
            },
        ) => synthesize_medication(x, *status, *intent, rows),
        (FhirExtractionV1::ProblemList(x), TypedRecord::Problem { rows }) => {
            synthesize_problem(x, rows)
        }
        _ => Err(Code::RowBindingFailed),
    }
}

const fn resource_id(resource: &FhirResource) -> &String {
    match resource {
        FhirResource::Observation(r) => &r.id,
        FhirResource::MedicationRequest(r) => &r.id,
        FhirResource::Condition(r) => &r.id,
    }
}

/// Verifies the synthesized bundle's internal identity invariants.
///
/// # Errors
///
/// Returns `duplicate_terminology_code` when two IDs collide (only reachable
/// through identical name tuples), else `row_binding_failed` for a malformed
/// header, a non-canonical `UUIDv5`, or `fullUrl != "urn:uuid:" + id`.
pub fn verify_fhir_bundle(bundle: &FhirBundle, expected_entries: usize) -> Result<(), Code> {
    if bundle.resource_type != "Bundle"
        || bundle.bundle_type != "collection"
        || bundle.entry.len() != expected_entries
        || bundle.entry.is_empty()
        || !is_canonical_uuid_v5(&bundle.id)
    {
        return Err(Code::RowBindingFailed);
    }
    let mut seen: Vec<&str> = vec![bundle.id.as_str()];
    for e in &bundle.entry {
        let id = resource_id(&e.resource);
        if !is_canonical_uuid_v5(id)
            || e.full_url.strip_prefix(URN_UUID_PREFIX) != Some(id.as_str())
        {
            return Err(Code::RowBindingFailed);
        }
        if seen.contains(&id.as_str()) {
            return Err(Code::DuplicateTerminologyCode);
        }
        seen.push(id);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        let mut out = String::new();
        for b in bytes {
            out.push(hex_nibble(b >> 4));
            out.push(hex_nibble(b & 0x0f));
        }
        out
    }

    #[test]
    fn sha1_rfc3174_and_padding_vectors() {
        assert_eq!(
            hex(&sha1(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            hex(&sha1(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(
            hex(&sha1(&vec![b'a'; 1_000_000])),
            "34aa973cd4c4daa4f61eeb2bdbad27316534016f"
        );
        let test4 = b"01234567012345670123456701234567".repeat(20);
        assert_eq!(
            hex(&sha1(&test4)),
            "dea356a2cddd90c7a7ecedc5ebb563934f460452"
        );
        assert_eq!(hex(&sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(
            hex(&sha1(&[b'a'; 55])),
            "c1c8bbdc22796e28c0e15163d20899b65621d65a"
        );
        assert_eq!(
            hex(&sha1(&[b'a'; 56])),
            "c2db330f6083854c99d4b5bfb6e8f29f201be699"
        );
        assert_eq!(
            hex(&sha1(&[b'a'; 64])),
            "0098ba824b5c16427bd7a1122a5a442a25ec644d"
        );
    }

    #[test]
    fn uuid_v5_rfc9562_vector_and_namespace() {
        let dns = parse_uuid("6ba7b810-9dad-11d1-80b4-00c04fd430c8").unwrap_or([0; 16]);
        let uuid = format_uuid(&uuid_v5_bytes(&dns, b"www.example.com"));
        assert_eq!(uuid, "2ed6657d-e927-568b-95e1-2665a8aea6a2");
        assert!(is_canonical_uuid_v5(&uuid));
        assert_eq!(
            parse_uuid(KEEL_FHIR_UUIDV5_NAMESPACE_STR),
            Some(KEEL_FHIR_UUIDV5_NAMESPACE)
        );
        assert_eq!(
            format_uuid(&KEEL_FHIR_UUIDV5_NAMESPACE),
            KEEL_FHIR_UUIDV5_NAMESPACE_STR
        );
        assert!(!is_canonical_uuid_v5(
            "2ED6657D-E927-568B-95E1-2665A8AEA6A2"
        ));
        assert!(!is_canonical_uuid_v5(
            "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
        ));
        assert!(parse_uuid("6ba7b810-9dad-11d1-80b4_00c04fd430c8").is_none());
    }

    #[test]
    fn keel_fhir_uuid_v5_golden_vectors_match_independent_python() {
        // Computed with CPython `hashlib.sha1` + `uuid.UUID(bytes=..., version=5)`
        // over the same length-delimited tuple encoding.
        let cases: [(&[&str], &str); 4] = [
            (
                &[
                    "v1",
                    "healthcare-fhir-v1",
                    "lab_result_panel",
                    "Patient/PT-100001",
                    "PNL-200001",
                    "bundle",
                    "",
                ],
                "6a9e492b-35ab-544c-bae9-680f534454a1",
            ),
            (
                &[
                    "v1",
                    "healthcare-fhir-v1",
                    "lab_result_panel",
                    "Patient/PT-100001",
                    "PNL-200001",
                    "observation",
                    "718-7",
                ],
                "09bab455-8364-5ea6-97c7-5caa70b7094c",
            ),
            (
                &[
                    "v1",
                    "healthcare-fhir-v1",
                    "medication_order",
                    "Patient/PT-100001",
                    "ORD-300001",
                    "medication-request",
                    "11289",
                ],
                "f560702b-103c-5a39-aa52-b5a7ba8d1bc8",
            ),
            (
                &[
                    "v1",
                    "healthcare-fhir-v1",
                    "problem_list",
                    "Patient/PT-100001",
                    "LST-400001",
                    "condition",
                    "E11.9",
                ],
                "08cf7f63-47bd-54c6-aaf3-0a12e0ffa0c5",
            ),
        ];
        for (tuple, want) in cases {
            assert_eq!(keel_fhir_uuid_v5(tuple).as_deref(), Ok(want));
        }
    }

    #[test]
    fn lab_bundle_preserves_lexemes_and_identity() -> Result<(), Box<dyn std::error::Error>> {
        let doc = "Patient Ref: PT-100001\nPanel ID: PNL-200001\nCollected At: 2026-01-15T08:30:00Z\nStatus: final\nResults:\n- 718-7 | 12.0 | g/dL | 11.50 | 17.5 | N\n";
        let parsed = crate::doc_parse::parse_fhir_document(FhirDocType::LabResultPanel, doc, 4)
            .map_err(FhirRefuseReasonCode::as_str)?;
        let bundle = synthesize_fhir_bundle(&parsed).map_err(FhirRefuseReasonCode::as_str)?;
        assert_eq!(verify_fhir_bundle(&bundle, 1), Ok(()));
        let json = serde_json::to_string(&bundle)?;
        assert!(json.starts_with(r#"{"resourceType":"Bundle","id":"6a9e492b-35ab-544c-bae9-680f534454a1","type":"collection","entry":[{"fullUrl":"urn:uuid:09bab455-8364-5ea6-97c7-5caa70b7094c","resource":{"resourceType":"Observation","id":"09bab455-8364-5ea6-97c7-5caa70b7094c","status":"final""#), "{json}");
        assert!(json.contains(r#""valueQuantity":{"value":12.0,"unit":"g/dL","system":"http://unitsofmeasure.org","code":"g/dL"}"#));
        assert!(json.contains(r#""low":{"value":11.50,"#));
        assert!(json.contains(r#""code":{"coding":[{"system":"http://loinc.org","code":"718-7","display":"Hemoglobin [Mass/volume] in Blood"}]}"#));
        assert!(json.contains(r#""interpretation":[{"coding":[{"system":"http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation","code":"N"}]}]"#));

        let mut broken = bundle.clone();
        if let Some(e) = broken.entry.get_mut(0) {
            e.full_url = format!("urn:uuid:{}", bundle.id);
        }
        assert_eq!(verify_fhir_bundle(&broken, 1), Err(Code::RowBindingFailed));
        let mut dup = bundle.clone();
        dup.entry.extend(bundle.entry.iter().cloned());
        assert_eq!(
            verify_fhir_bundle(&dup, 2),
            Err(Code::DuplicateTerminologyCode)
        );
        assert_eq!(verify_fhir_bundle(&bundle, 2), Err(Code::RowBindingFailed));
        Ok(())
    }

    #[test]
    fn name_tuple_is_length_delimited() {
        assert_eq!(
            encode_name_tuple(&["v1", "", "ab"]),
            Ok(vec![
                0, 0, 0, 2, b'v', b'1', 0, 0, 0, 0, 0, 0, 0, 2, b'a', b'b'
            ])
        );
        assert_ne!(
            keel_fhir_uuid_v5(&["ab", "c"]),
            keel_fhir_uuid_v5(&["a", "bc"])
        );
    }
}
