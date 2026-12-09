//! Deterministic OSCAL 1.1.2 fragment synthesis with RFC 4122/9562 `UUIDv5` IDs (Spec 02 §4.5).
//!
//! - Pure-Rust FIPS 180-4 SHA-1 (used only for `UUIDv5` name hashing).
//! - `UUIDv5` over the fixed namespace [`KEEL_OSCAL_UUIDV5_NAMESPACE`] and a
//!   length-delimited canonical tuple: `(len as u32).to_be_bytes() || bytes` per element.
//! - Zero fabricated fields, timestamps, lifecycles, or URIs.
//! - [`verify_oscal_fragment`] asserts distinct definition UUIDs, strict 1-to-1
//!   ordered resolution of every typed reference, and OSCAL `StringDatatype`
//!   conformance of every emitted text value.

use std::collections::BTreeSet;

use keel_core::limits::GOV_OSCAL_PACK_ID;
use keel_core::oscal::{
    AssessmentFindingExtraction, AssessmentMethod, AssessmentOscalFragment, FindingStatus,
    OscalExtraction, OscalFinding, OscalFindingTarget, OscalFindingTargetStatus, OscalFragment,
    OscalImplementedRequirement, OscalObservation, OscalPoamItem, OscalProp, OscalRefuseReasonCode,
    OscalRelatedObservation, OscalRelatedRisk, OscalRelevantEvidence, OscalRisk, OscalSspStatement,
    PoamItemExtraction, PoamOscalFragment, PoamStatus, SspControlImplementationExtraction,
    SspOscalFragment,
};

use crate::enums::ClosedOscalEnum;

type Code = OscalRefuseReasonCode;

/// Keel property namespace for every synthesized `prop`.
pub const KEEL_OSCAL_PROP_NS: &str = "https://keel.mindpool.io/ns/oscal-v1";

/// Canonical text form of the fixed `UUIDv5` namespace.
pub const KEEL_OSCAL_UUIDV5_NAMESPACE_STR: &str = "e7f4a210-6c3b-5a9d-9f1e-02a4b8c6d1e0";

/// Fixed `UUIDv5` namespace `e7f4a210-6c3b-5a9d-9f1e-02a4b8c6d1e0`.
pub const KEEL_OSCAL_UUIDV5_NAMESPACE: [u8; 16] = [
    0xe7, 0xf4, 0xa2, 0x10, 0x6c, 0x3b, 0x5a, 0x9d, 0x9f, 0x1e, 0x02, 0xa4, 0xb8, 0xc6, 0xd1, 0xe0,
];

const NAME_VERSION: &str = "v1";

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

/// Parses a lowercase or uppercase hyphenated UUID string into bytes.
#[must_use]
pub fn parse_uuid(text: &str) -> Option<[u8; 16]> {
    if text.len() != 36 || !text.is_ascii() {
        return None;
    }
    let mut out = [0_u8; 16];
    let mut hex = text.bytes().enumerate().filter_map(|(i, b)| {
        if matches!(i, 8 | 13 | 18 | 23) {
            None
        } else {
            Some(b)
        }
    });
    for (i, b) in text.bytes().enumerate() {
        if matches!(i, 8 | 13 | 18 | 23) && b != b'-' {
            return None;
        }
    }
    for dst in &mut out {
        let hi = char::from(hex.next()?).to_digit(16)?;
        let lo = char::from(hex.next()?).to_digit(16)?;
        *dst = u8::try_from(hi.checked_mul(16)?.checked_add(lo)?).ok()?;
    }
    if hex.next().is_some() {
        return None;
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

/// Computes the Keel `UUIDv5` string for one canonical name tuple.
///
/// # Errors
///
/// Returns `resource_limit_exceeded` when the tuple cannot be encoded.
pub fn keel_uuid_v5(elements: &[&str]) -> Result<String, Code> {
    let name = encode_name_tuple(elements)?;
    Ok(format_uuid(&uuid_v5_bytes(
        &KEEL_OSCAL_UUIDV5_NAMESPACE,
        &name,
    )))
}

// ---------------------------------------------------------------------------
// Synthesis
// ---------------------------------------------------------------------------

fn prop(name: &str, value: &str) -> OscalProp {
    OscalProp {
        name: name.to_owned(),
        ns: KEEL_OSCAL_PROP_NS.to_owned(),
        class: None,
        value: value.to_owned(),
        remarks: None,
    }
}

fn synthesize_ssp(x: &SspControlImplementationExtraction) -> Result<SspOscalFragment, Code> {
    let doc_type = "ssp_control_implementation";
    let system = x.system_name.value.as_str();
    let control = x.control_id.value.as_str();
    let ir_uuid = keel_uuid_v5(&[
        NAME_VERSION,
        GOV_OSCAL_PACK_ID,
        doc_type,
        system,
        control,
        "implemented-requirement",
        "",
    ])?;

    let mut props = vec![
        prop("implementation-status", &x.implementation_status.value),
        prop("control-origination", &x.control_origination.value),
        prop("system-name", system),
        prop("responsible-role", &x.responsible_role.value),
        prop("last-reviewed-date", &x.last_reviewed_date.value),
    ];
    for (idx, ev) in x.evidence_refs.iter().enumerate() {
        props.push(OscalProp {
            name: "evidence-ref".to_owned(),
            ns: KEEL_OSCAL_PROP_NS.to_owned(),
            class: Some(format!("evidence-{idx}")),
            value: ev.artifact_ref.value.clone(),
            remarks: Some(ev.title.value.clone()),
        });
    }

    let mut statements = Vec::with_capacity(x.statements.len());
    for st in &x.statements {
        let statement_id = st.statement_id.value.as_str();
        statements.push(OscalSspStatement {
            statement_id: statement_id.to_owned(),
            uuid: keel_uuid_v5(&[
                NAME_VERSION,
                GOV_OSCAL_PACK_ID,
                doc_type,
                system,
                control,
                "statement",
                statement_id,
            ])?,
            remarks: st.description.value.clone(),
        });
    }

    Ok(SspOscalFragment {
        implemented_requirement: OscalImplementedRequirement {
            uuid: ir_uuid,
            control_id: control.to_owned(),
            props,
            statements,
        },
    })
}

fn synthesize_poam(x: &PoamItemExtraction) -> Result<PoamOscalFragment, Code> {
    let doc_type = "poam_item";
    let system = x.system_name.value.as_str();
    let poam_id = x.poam_id.value.as_str();
    let control = x.control_id.value.as_str();
    let tuple = |kind: &'static str| {
        keel_uuid_v5(&[
            NAME_VERSION,
            GOV_OSCAL_PACK_ID,
            doc_type,
            system,
            poam_id,
            control,
            kind,
            "",
        ])
    };
    let poam_uuid = tuple("poam-item")?;
    let risk_uuid = tuple("risk")?;
    let status = PoamStatus::parse_canonical(&x.poam_status.value).ok_or(Code::InvalidEnum)?;
    let title = x.weakness_title.value.as_str();

    let mut props = vec![
        prop("poam-id", poam_id),
        prop("control-id", control),
        prop("system-name", system),
        prop("remediation-owner", &x.remediation_owner.value),
        prop("detected-date", &x.detected_date.value),
        prop(
            "scheduled-completion-date",
            &x.scheduled_completion_date.value,
        ),
    ];
    if let Some(actual) = &x.actual_completion_date {
        props.push(prop("actual-completion-date", &actual.value));
    }
    for (idx, ms) in x.milestones.iter().enumerate() {
        props.push(OscalProp {
            name: "milestone".to_owned(),
            ns: KEEL_OSCAL_PROP_NS.to_owned(),
            class: Some(format!("milestone-{idx}")),
            value: ms.target_date.value.clone(),
            remarks: Some(ms.description.value.clone()),
        });
    }

    Ok(PoamOscalFragment {
        poam_item: OscalPoamItem {
            uuid: poam_uuid,
            title: title.to_owned(),
            description: title.to_owned(),
            props,
            related_risks: vec![OscalRelatedRisk {
                risk_uuid: risk_uuid.clone(),
            }],
        },
        risk: OscalRisk {
            uuid: risk_uuid,
            title: title.to_owned(),
            description: title.to_owned(),
            statement: format!("Control {control}: {title}"),
            status,
            props: vec![prop("risk-level", &x.risk_level.value)],
        },
    })
}

fn synthesize_assessment(x: &AssessmentFindingExtraction) -> Result<AssessmentOscalFragment, Code> {
    let doc_type = "assessment_finding";
    let system = x.system_name.value.as_str();
    let finding_id = x.finding_id.value.as_str();
    let control = x.control_id.value.as_str();
    let objective = x.objective_id.value.as_str();
    let status =
        FindingStatus::parse_canonical(&x.finding_status.value).ok_or(Code::InvalidEnum)?;
    let method =
        AssessmentMethod::parse_canonical(&x.assessment_method.value).ok_or(Code::InvalidEnum)?;
    let tuple = |kind: &'static str, key: &str| {
        keel_uuid_v5(&[
            NAME_VERSION,
            GOV_OSCAL_PACK_ID,
            doc_type,
            system,
            finding_id,
            control,
            kind,
            key,
        ])
    };

    let mut observations = Vec::with_capacity(x.observations.len());
    let mut related_observations = Vec::with_capacity(x.observations.len());
    for obs in &x.observations {
        let obs_uuid = tuple("observation", &obs.observation_id.value)?;
        related_observations.push(OscalRelatedObservation {
            observation_uuid: obs_uuid.clone(),
        });
        observations.push(OscalObservation {
            uuid: obs_uuid,
            description: obs.description.value.clone(),
            methods: vec![method],
            collected: obs.collected_at.value.clone(),
            props: vec![prop("observation-id", &obs.observation_id.value)],
            relevant_evidence: vec![OscalRelevantEvidence {
                description: obs.evidence_ref.value.clone(),
            }],
        });
    }

    Ok(AssessmentOscalFragment {
        finding: OscalFinding {
            uuid: tuple("finding", "")?,
            title: format!("Assessment finding {finding_id} ({objective})"),
            description: format!("Assessed {objective} as {}", status.as_str()),
            props: vec![
                prop("finding-id", finding_id),
                prop("control-id", control),
                prop("system-name", system),
                prop("assessor-role", &x.assessor_role.value),
            ],
            target: OscalFindingTarget {
                target_type: "objective-id".to_owned(),
                target_id: objective.to_owned(),
                status: OscalFindingTargetStatus { state: status },
            },
            related_observations,
        },
        observations,
    })
}

/// Synthesizes the closed Keel `oscal_fragment` from a validated canonical extraction.
///
/// # Errors
///
/// Returns `invalid_enum` when a canonical enum value is not in the closed table,
/// or `resource_limit_exceeded` when a name tuple cannot be encoded.
pub fn synthesize_oscal_fragment(extraction: &OscalExtraction) -> Result<OscalFragment, Code> {
    match extraction {
        OscalExtraction::SspControlImplementation(x) => synthesize_ssp(x).map(OscalFragment::Ssp),
        OscalExtraction::PoamItem(x) => synthesize_poam(x).map(OscalFragment::Poam),
        OscalExtraction::AssessmentFinding(x) => {
            synthesize_assessment(x).map(OscalFragment::Assessment)
        }
    }
}

// ---------------------------------------------------------------------------
// Internal verifier
// ---------------------------------------------------------------------------

fn all_distinct_v5<'a>(uuids: impl IntoIterator<Item = &'a str>) -> bool {
    let mut seen = BTreeSet::new();
    uuids
        .into_iter()
        .all(|u| is_canonical_uuid_v5(u) && seen.insert(u))
}

fn props_in_ns(props: &[OscalProp]) -> bool {
    props.iter().all(|p| p.ns == KEEL_OSCAL_PROP_NS)
}

/// OSCAL 1.1.2 `StringDatatype` (`^\S(.*\S)?$`): non-empty, no leading or
/// trailing whitespace (including ECMAScript `\u{FEFF}` BOM/whitespace), and no line terminator.
fn is_oscal_string(s: &str) -> bool {
    let edge_ok = |c: Option<char>| c.is_some_and(|c| !c.is_whitespace() && c != '\u{FEFF}');
    edge_ok(s.chars().next())
        && edge_ok(s.chars().next_back())
        && !s.contains(['\n', '\r', '\u{2028}', '\u{2029}'])
}

/// Every prop `value` (and `remarks`, when present) is an OSCAL string.
fn props_strings_ok(props: &[OscalProp]) -> bool {
    props
        .iter()
        .all(|p| is_oscal_string(&p.value) && p.remarks.as_deref().is_none_or(is_oscal_string))
}

/// Every emitted `StringDatatype` value in the fragment is an OSCAL string.
fn strings_ok(fragment: &OscalFragment) -> bool {
    match fragment {
        OscalFragment::Ssp(f) => {
            let ir = &f.implemented_requirement;
            props_strings_ok(&ir.props) && ir.statements.iter().all(|s| is_oscal_string(&s.remarks))
        }
        OscalFragment::Poam(f) => {
            let (item, risk) = (&f.poam_item, &f.risk);
            [
                item.title.as_str(),
                &item.description,
                &risk.title,
                &risk.description,
                &risk.statement,
            ]
            .into_iter()
            .all(is_oscal_string)
                && props_strings_ok(&item.props)
                && props_strings_ok(&risk.props)
        }
        OscalFragment::Assessment(f) => {
            is_oscal_string(&f.finding.title)
                && is_oscal_string(&f.finding.description)
                && props_strings_ok(&f.finding.props)
                && f.observations.iter().all(|o| {
                    is_oscal_string(&o.description)
                        && props_strings_ok(&o.props)
                        && o.relevant_evidence
                            .iter()
                            .all(|e| is_oscal_string(&e.description))
                })
        }
    }
}

/// Verifies definition-UUID uniqueness, strict ordered reference resolution,
/// and `StringDatatype` conformance of every emitted text value.
///
/// # Errors
///
/// Returns `schema_violation` on any duplicate definition UUID, malformed
/// `UUIDv5`, foreign property namespace, reference that does not resolve 1-to-1
/// and in order to its definition, or empty / whitespace-edged text value.
pub fn verify_oscal_fragment(fragment: &OscalFragment) -> Result<(), Code> {
    let ok = match fragment {
        OscalFragment::Ssp(f) => {
            let ir = &f.implemented_requirement;
            let defs = std::iter::once(ir.uuid.as_str())
                .chain(ir.statements.iter().map(|s| s.uuid.as_str()));
            all_distinct_v5(defs) && props_in_ns(&ir.props)
        }
        OscalFragment::Poam(f) => {
            all_distinct_v5([f.poam_item.uuid.as_str(), f.risk.uuid.as_str()])
                && matches!(
                    f.poam_item.related_risks.as_slice(),
                    [only] if only.risk_uuid == f.risk.uuid
                )
                && props_in_ns(&f.poam_item.props)
                && props_in_ns(&f.risk.props)
        }
        OscalFragment::Assessment(f) => {
            let defs = std::iter::once(f.finding.uuid.as_str())
                .chain(f.observations.iter().map(|o| o.uuid.as_str()));
            all_distinct_v5(defs)
                && !f.observations.is_empty()
                && f.finding.related_observations.len() == f.observations.len()
                && f.finding
                    .related_observations
                    .iter()
                    .zip(f.observations.iter())
                    .all(|(r, o)| r.observation_uuid == o.uuid)
                && props_in_ns(&f.finding.props)
                && f.observations.iter().all(|o| props_in_ns(&o.props))
        }
    } && strings_ok(fragment);
    if ok {
        Ok(())
    } else {
        Err(Code::SchemaViolation)
    }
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
    fn sha1_rfc3174_test_vectors() {
        // RFC 3174 §7.3 TEST1..TEST4.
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
    }

    #[test]
    fn sha1_padding_boundaries() {
        // Lengths around the 55/56/63/64-byte padding boundaries.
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
    fn uuid_v5_rfc9562_test_vector() {
        // RFC 9562 Appendix A.4: DNS namespace, name "www.example.com".
        let dns = parse_uuid("6ba7b810-9dad-11d1-80b4-00c04fd430c8");
        assert!(dns.is_some());
        let dns = dns.unwrap_or([0; 16]);
        let uuid = format_uuid(&uuid_v5_bytes(&dns, b"www.example.com"));
        assert_eq!(uuid, "2ed6657d-e927-568b-95e1-2665a8aea6a2");
        assert!(is_canonical_uuid_v5(&uuid));
    }

    #[test]
    fn namespace_constant_matches_text_form() {
        assert_eq!(
            parse_uuid(KEEL_OSCAL_UUIDV5_NAMESPACE_STR),
            Some(KEEL_OSCAL_UUIDV5_NAMESPACE)
        );
        assert_eq!(
            format_uuid(&KEEL_OSCAL_UUIDV5_NAMESPACE),
            KEEL_OSCAL_UUIDV5_NAMESPACE_STR
        );
    }

    #[test]
    fn name_tuple_is_length_delimited() {
        let enc = encode_name_tuple(&["v1", "", "ab"]);
        assert_eq!(
            enc,
            Ok(vec![
                0, 0, 0, 2, b'v', b'1', 0, 0, 0, 0, 0, 0, 0, 2, b'a', b'b'
            ])
        );
        // Length delimiting prevents concatenation collisions.
        assert_ne!(keel_uuid_v5(&["ab", "c"]), keel_uuid_v5(&["a", "bc"]));
    }

    #[test]
    fn keel_uuid_v5_golden_vectors_match_independent_python() {
        // Computed with CPython `hashlib.sha1` + `uuid` over the same tuple encoding.
        let cases: [(&[&str], &str); 4] = [
            (
                &[
                    "v1",
                    "gov-oscal-v1",
                    "ssp_control_implementation",
                    "Orion Ledger",
                    "ac-2.1",
                    "implemented-requirement",
                    "",
                ],
                "e1c64c69-5567-53c7-bb8c-5e381e094613",
            ),
            (
                &[
                    "v1",
                    "gov-oscal-v1",
                    "ssp_control_implementation",
                    "Orion Ledger",
                    "ac-2.1",
                    "statement",
                    "ac-2.1_smt",
                ],
                "ca3160c6-0a82-555a-8124-585078ff2cf6",
            ),
            (
                &[
                    "v1",
                    "gov-oscal-v1",
                    "poam_item",
                    "Système Orion",
                    "POAM-0001",
                    "au-6",
                    "risk",
                    "",
                ],
                "83503798-2062-5bf4-84ab-eddb3e7183be",
            ),
            (
                &[
                    "v1",
                    "gov-oscal-v1",
                    "assessment_finding",
                    "Orion Ledger",
                    "FND-0001",
                    "ac-2",
                    "observation",
                    "OBS-1",
                ],
                "5cf297ef-10aa-5ff5-aadd-df49408af394",
            ),
        ];
        for (tuple, want) in cases {
            assert_eq!(keel_uuid_v5(tuple).as_deref(), Ok(want));
        }
    }

    fn fragment_for(doc_type: keel_core::oscal::OscalDocType, doc: &str) -> OscalFragment {
        let fams: Vec<String> = crate::ACTIVE_CONTROL_FAMILIES
            .iter()
            .map(|f| (*f).to_owned())
            .collect();
        let limits = crate::ParseLimits {
            allowed_control_families: &fams,
            max_items_per_section: 12,
        };
        let parsed = crate::parse_oscal_document(doc_type, doc, &limits);
        let Ok(parsed) = parsed else {
            unreachable!("fixture must parse: {parsed:?}");
        };
        let fragment = synthesize_oscal_fragment(parsed.extraction());
        let Ok(fragment) = fragment else {
            unreachable!("fixture must synthesize: {fragment:?}");
        };
        assert_eq!(verify_oscal_fragment(&fragment), Ok(()));
        fragment
    }

    const POAM: &str = "System Name: Orion Ledger\n\
POA&M ID: POAM-0001\n\
Control ID: AU-6\n\
Weakness Title: Audit review gaps\n\
Risk Level: High\n\
POA&M Status: Open\n\
Detected Date: 2026-01-10\n\
Scheduled Completion Date: 2026-06-30\n\
Remediation Owner: ISSO\n\
\n\
Milestones:\n\
- Deploy SIEM rules | 2026-03-01\n";

    const ASSESSMENT: &str = "System Name: Orion Ledger\n\
Finding ID: FND-0001\n\
Control ID: AC-2\n\
Objective ID: a\n\
Finding Status: Satisfied\n\
Assessment Method: Examine\n\
Assessor Role: 3PAO\n\
\n\
## Observations\n\
- OBS-1 | 2026-03-04T10:00:00Z | Accounts reviewed. | evidence/obs-1.txt\n\
- OBS-2 | 2026-03-05T10:00:00Z | Roles reviewed. | evidence/obs-2.txt\n";

    #[test]
    fn poam_related_risk_must_be_exactly_the_one_risk() {
        let OscalFragment::Poam(base) =
            fragment_for(keel_core::oscal::OscalDocType::PoamItem, POAM)
        else {
            unreachable!("wrong fragment type");
        };
        let mut repeated = base.clone();
        repeated.poam_item.related_risks.push(OscalRelatedRisk {
            risk_uuid: base.risk.uuid.clone(),
        });
        let mut empty = base.clone();
        empty.poam_item.related_risks.clear();
        let mut foreign = base.clone();
        if let Some(r) = foreign.poam_item.related_risks.first_mut() {
            r.risk_uuid = base.poam_item.uuid.clone();
        }
        for bad in [repeated, empty, foreign] {
            assert_eq!(
                verify_oscal_fragment(&OscalFragment::Poam(bad)),
                Err(Code::SchemaViolation)
            );
        }
    }

    #[test]
    fn assessment_related_observations_must_match_in_order() {
        let OscalFragment::Assessment(base) = fragment_for(
            keel_core::oscal::OscalDocType::AssessmentFinding,
            ASSESSMENT,
        ) else {
            unreachable!("wrong fragment type");
        };
        let mut reordered = base.clone();
        reordered.finding.related_observations.reverse();
        let mut repeated = base.clone();
        if let (Some(first), Some(second)) = (
            base.finding.related_observations.first(),
            repeated.finding.related_observations.get_mut(1),
        ) {
            second.observation_uuid = first.observation_uuid.clone();
        }
        let mut omitted = base.clone();
        omitted.finding.related_observations.pop();
        for bad in [reordered, repeated, omitted] {
            assert_eq!(
                verify_oscal_fragment(&OscalFragment::Assessment(bad)),
                Err(Code::SchemaViolation)
            );
        }
    }

    #[test]
    fn string_datatype_values_must_be_trimmed_and_non_empty() {
        let OscalFragment::Poam(base) =
            fragment_for(keel_core::oscal::OscalDocType::PoamItem, POAM)
        else {
            unreachable!("wrong fragment type");
        };
        for bad in ["", " x", "x ", "x\u{3000}", "\u{2003}x", "a\nb"] {
            let mut title = base.clone();
            title.poam_item.title = bad.to_owned();
            let mut statement = base.clone();
            statement.risk.statement = bad.to_owned();
            let mut value = base.clone();
            if let Some(p) = value.poam_item.props.first_mut() {
                p.value = bad.to_owned();
            }
            let mut remarks = base.clone();
            if let Some(p) = remarks.poam_item.props.last_mut() {
                p.remarks = Some(bad.to_owned());
            }
            for f in [title, statement, value, remarks] {
                assert_eq!(
                    verify_oscal_fragment(&OscalFragment::Poam(f)),
                    Err(Code::SchemaViolation),
                    "{bad:?}"
                );
            }
        }
        let OscalFragment::Assessment(base) = fragment_for(
            keel_core::oscal::OscalDocType::AssessmentFinding,
            ASSESSMENT,
        ) else {
            unreachable!("wrong fragment type");
        };
        let mut evidence = base.clone();
        if let Some(e) = evidence
            .observations
            .first_mut()
            .and_then(|o| o.relevant_evidence.first_mut())
        {
            e.description = "x ".to_owned();
        }
        assert_eq!(
            verify_oscal_fragment(&OscalFragment::Assessment(evidence)),
            Err(Code::SchemaViolation)
        );
    }

    #[test]
    fn rejects_non_canonical_uuids() {
        assert!(!is_canonical_uuid_v5(
            "2ED6657D-E927-568B-95E1-2665A8AEA6A2"
        ));
        assert!(!is_canonical_uuid_v5(
            "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
        ));
        assert!(!is_canonical_uuid_v5("2ed6657de927568b95e12665a8aea6a2"));
        assert!(!is_canonical_uuid_v5("2ed6657d-e927-568b-95e1-2665a8aea6a"));
    }
}
