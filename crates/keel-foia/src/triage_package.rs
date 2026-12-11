//! Deterministic `FoiaCuiTriagePackageV1` synthesis with RFC 4122/9562 `UUIDv5`
//! IDs (Spec 04 §4.4).
//!
//! - Pure-Rust FIPS 180-4 SHA-1, used only for `UUIDv5` name hashing. The
//!   algorithm is the same code as `keel-fhir`'s audited SHA-1; it is carried
//!   here because Wave 1 may not add a crate dependency. RFC 3174 vectors and
//!   independently computed `UUIDv5` golden vectors pin it.
//! - `UUIDv5` over [`KEEL_FOIA_UUIDV5_NAMESPACE`] and the length-delimited
//!   7-element tuple `(len as u32).to_be_bytes() || bytes` per element. Every
//!   element is the canonical normalized value (dates as `YYYY-MM-DD`).
//! - [`verify_triage_package`] re-checks the fixed header, entry count, and
//!   pairwise-distinct canonical `UUIDv5` IDs.

use keel_core::foia::{
    CuiMarkingPackageEntry, CuiMarkingTriageExtraction, CuiMarkingTriagePackage,
    FoiaCuiTriagePackageV1, FoiaDocType, FoiaExemptionReviewExtraction, FoiaExemptionReviewPackage,
    FoiaExtractionV1, FoiaRedactionPackageEntry, FoiaRefuseReasonCode,
    RedactionBoundaryPackageEntry, RedactionBoundaryTriageExtraction,
    RedactionBoundaryTriagePackage, FOIA_AUTHORITY_FRAMEWORK_V1,
};
use keel_core::limits::GOV_FOIA_CUI_PACK_ID;

use crate::doc_parse::{ParsedFoiaDocument, TypedRecord};

type Code = FoiaRefuseReasonCode;

/// Canonical text form of the fixed `UUIDv5` namespace.
pub const KEEL_FOIA_UUIDV5_NAMESPACE_STR: &str = "7e2a94c1-6b18-5f0d-9c3a-41d8e5f2b609";

/// Fixed `UUIDv5` namespace `7e2a94c1-6b18-5f0d-9c3a-41d8e5f2b609`.
pub const KEEL_FOIA_UUIDV5_NAMESPACE: [u8; 16] = [
    0x7e, 0x2a, 0x94, 0xc1, 0x6b, 0x18, 0x5f, 0x0d, 0x9c, 0x3a, 0x41, 0xd8, 0xe5, 0xf2, 0xb6, 0x09,
];

/// `package_schema_version` emitted in every package.
pub const PACKAGE_SCHEMA_VERSION: u32 = 1;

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

/// Formats bytes as lowercase hex.
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for b in bytes {
        out.push(hex_nibble(b >> 4));
        out.push(hex_nibble(b & 0x0f));
    }
    out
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

/// Computes the Keel FOIA `UUIDv5` string for one 7-element canonical name tuple.
///
/// # Errors
///
/// Returns `resource_limit_exceeded` when the tuple cannot be encoded.
pub fn keel_foia_uuid_v5(elements: &[&str; 7]) -> Result<String, Code> {
    let name = encode_name_tuple(elements)?;
    Ok(format_uuid(&uuid_v5_bytes(
        &KEEL_FOIA_UUIDV5_NAMESPACE,
        &name,
    )))
}

// ---------------------------------------------------------------------------
// Synthesis
// ---------------------------------------------------------------------------

fn header(doc_type: FoiaDocType) -> (u32, String, String) {
    (
        PACKAGE_SCHEMA_VERSION,
        doc_type.as_str().to_owned(),
        FOIA_AUTHORITY_FRAMEWORK_V1.to_owned(),
    )
}

fn synthesize_exemption(
    x: &FoiaExemptionReviewExtraction,
    typed: &TypedRecord,
) -> Result<FoiaCuiTriagePackageV1, Code> {
    let TypedRecord::Exemption { rows, .. } = typed else {
        return Err(Code::RowBindingFailed);
    };
    if rows.len() != x.redactions.len() {
        return Err(Code::RowBindingFailed);
    }
    let kind = FoiaDocType::FoiaExemptionReview.as_str();
    let (package_schema_version, record_type, authority_framework) =
        header(FoiaDocType::FoiaExemptionReview);
    let package_id = keel_foia_uuid_v5(&[
        NAME_VERSION,
        GOV_FOIA_CUI_PACK_ID,
        kind,
        &x.case_id.value,
        &x.document_id.value,
        &x.agency_code.value,
        &x.review_date.value,
    ])?;
    let mut entries = Vec::with_capacity(rows.len());
    for (row, t) in x.redactions.iter().zip(rows.iter()) {
        entries.push(FoiaRedactionPackageEntry {
            entry_id: keel_foia_uuid_v5(&[
                NAME_VERSION,
                GOV_FOIA_CUI_PACK_ID,
                kind,
                &x.case_id.value,
                &x.document_id.value,
                "redaction",
                &row.item_id.value,
            ])?,
            item_id: row.item_id.value.clone(),
            exemption_code: t.exemption.code.to_owned(),
            exemption_title: t.exemption.title.to_owned(),
            cui_category: row.cui_category.value.clone(),
            cui_category_name: t.cui.map(|c| c.name.to_owned()),
            pii_class: t.pii.as_str().to_owned(),
            action: t.action.as_str().to_owned(),
            page_ref: row.page_ref.value.clone(),
        });
    }
    Ok(FoiaCuiTriagePackageV1::FoiaExemptionReview(
        FoiaExemptionReviewPackage {
            package_schema_version,
            package_id,
            record_type,
            authority_framework,
            case_id: x.case_id.value.clone(),
            document_id: x.document_id.value.clone(),
            agency_code: x.agency_code.value.clone(),
            review_date: x.review_date.value.clone(),
            overall_disposition: x.overall_disposition.value.clone(),
            entries,
        },
    ))
}

fn synthesize_marking(
    x: &CuiMarkingTriageExtraction,
    typed: &TypedRecord,
) -> Result<FoiaCuiTriagePackageV1, Code> {
    let TypedRecord::Marking { rows, .. } = typed else {
        return Err(Code::RowBindingFailed);
    };
    if rows.len() != x.markings.len() {
        return Err(Code::RowBindingFailed);
    }
    let kind = FoiaDocType::CuiMarkingTriage.as_str();
    let (package_schema_version, record_type, authority_framework) =
        header(FoiaDocType::CuiMarkingTriage);
    let package_id = keel_foia_uuid_v5(&[
        NAME_VERSION,
        GOV_FOIA_CUI_PACK_ID,
        kind,
        &x.record_id.value,
        &x.agency_code.value,
        &x.review_date.value,
        &x.decontrol_date.value,
    ])?;
    let mut entries = Vec::with_capacity(rows.len());
    for (row, t) in x.markings.iter().zip(rows.iter()) {
        entries.push(CuiMarkingPackageEntry {
            entry_id: keel_foia_uuid_v5(&[
                NAME_VERSION,
                GOV_FOIA_CUI_PACK_ID,
                kind,
                &x.record_id.value,
                &x.agency_code.value,
                "marking",
                &row.portion_id.value,
            ])?,
            portion_id: row.portion_id.value.clone(),
            cui_category: t.cui.code.to_owned(),
            cui_category_name: t.cui.name.to_owned(),
            authority_type: t.authority.as_str().to_owned(),
            ldc: row.ldc.value.clone(),
            redaction_action: t.action.as_str().to_owned(),
        });
    }
    Ok(FoiaCuiTriagePackageV1::CuiMarkingTriage(
        CuiMarkingTriagePackage {
            package_schema_version,
            package_id,
            record_type,
            authority_framework,
            record_id: x.record_id.value.clone(),
            agency_code: x.agency_code.value.clone(),
            designation_level: x.designation_level.value.clone(),
            banner_marking: x.banner_marking.value.clone(),
            review_date: x.review_date.value.clone(),
            decontrol_date: x.decontrol_date.value.clone(),
            entries,
        },
    ))
}

fn synthesize_boundary(
    x: &RedactionBoundaryTriageExtraction,
    typed: &TypedRecord,
) -> Result<FoiaCuiTriagePackageV1, Code> {
    let TypedRecord::Boundary { rows, .. } = typed else {
        return Err(Code::RowBindingFailed);
    };
    if rows.len() != x.boundaries.len() {
        return Err(Code::RowBindingFailed);
    }
    let kind = FoiaDocType::RedactionBoundaryTriage.as_str();
    let (package_schema_version, record_type, authority_framework) =
        header(FoiaDocType::RedactionBoundaryTriage);
    let package_id = keel_foia_uuid_v5(&[
        NAME_VERSION,
        GOV_FOIA_CUI_PACK_ID,
        kind,
        &x.case_id.value,
        &x.document_id.value,
        &x.agency_code.value,
        &x.review_date.value,
    ])?;
    let mut entries = Vec::with_capacity(rows.len());
    for (row, t) in x.boundaries.iter().zip(rows.iter()) {
        entries.push(RedactionBoundaryPackageEntry {
            entry_id: keel_foia_uuid_v5(&[
                NAME_VERSION,
                GOV_FOIA_CUI_PACK_ID,
                kind,
                &x.case_id.value,
                &x.document_id.value,
                "boundary",
                &row.segment_id.value,
            ])?,
            segment_id: row.segment_id.value.clone(),
            start_line: t.start_line,
            end_line: t.end_line,
            exemption_code: row.exemption_code.value.clone(),
            exemption_title: t.exemption.map(|e| e.title.to_owned()),
            boundary_clarity: t.clarity.as_str().to_owned(),
            disposition: t.disposition.as_str().to_owned(),
        });
    }
    Ok(FoiaCuiTriagePackageV1::RedactionBoundaryTriage(
        RedactionBoundaryTriagePackage {
            package_schema_version,
            package_id,
            record_type,
            authority_framework,
            case_id: x.case_id.value.clone(),
            document_id: x.document_id.value.clone(),
            agency_code: x.agency_code.value.clone(),
            review_date: x.review_date.value.clone(),
            segregability_status: x.segregability_status.value.clone(),
            entries,
        },
    ))
}

/// Synthesizes the canonical triage package from one Stage A parse.
///
/// # Errors
///
/// Returns `row_binding_failed` if the parse is internally inconsistent, or
/// `resource_limit_exceeded` if a name tuple cannot be encoded.
pub fn synthesize_triage_package(
    parsed: &ParsedFoiaDocument,
) -> Result<FoiaCuiTriagePackageV1, Code> {
    match parsed.extraction() {
        FoiaExtractionV1::FoiaExemptionReview(x) => synthesize_exemption(x, parsed.typed()),
        FoiaExtractionV1::CuiMarkingTriage(x) => synthesize_marking(x, parsed.typed()),
        FoiaExtractionV1::RedactionBoundaryTriage(x) => synthesize_boundary(x, parsed.typed()),
    }
}

fn header_ok(
    version: u32,
    package_id: &str,
    record_type: &str,
    framework: &str,
    doc_type: FoiaDocType,
) -> bool {
    version == PACKAGE_SCHEMA_VERSION
        && is_canonical_uuid_v5(package_id)
        && record_type == doc_type.as_str()
        && framework == FOIA_AUTHORITY_FRAMEWORK_V1
}

fn ids_distinct<'a>(package_id: &'a str, entry_ids: impl Iterator<Item = &'a str>) -> bool {
    let mut seen: Vec<&str> = vec![package_id];
    for id in entry_ids {
        if !is_canonical_uuid_v5(id) || seen.contains(&id) {
            return false;
        }
        seen.push(id);
    }
    true
}

/// Self-checks a synthesized package: fixed header, `1..=4` entries matching
/// `item_count`, and pairwise-distinct canonical `UUIDv5` IDs.
///
/// # Errors
///
/// Returns `row_binding_failed` on any inconsistency.
pub fn verify_triage_package(
    package: &FoiaCuiTriagePackageV1,
    doc_type: FoiaDocType,
    item_count: usize,
) -> Result<(), Code> {
    let ok = match package {
        FoiaCuiTriagePackageV1::FoiaExemptionReview(p) => {
            doc_type == FoiaDocType::FoiaExemptionReview
                && header_ok(
                    p.package_schema_version,
                    &p.package_id,
                    &p.record_type,
                    &p.authority_framework,
                    doc_type,
                )
                && p.entries.len() == item_count
                && ids_distinct(&p.package_id, p.entries.iter().map(|e| e.entry_id.as_str()))
        }
        FoiaCuiTriagePackageV1::CuiMarkingTriage(p) => {
            doc_type == FoiaDocType::CuiMarkingTriage
                && header_ok(
                    p.package_schema_version,
                    &p.package_id,
                    &p.record_type,
                    &p.authority_framework,
                    doc_type,
                )
                && p.entries.len() == item_count
                && ids_distinct(&p.package_id, p.entries.iter().map(|e| e.entry_id.as_str()))
        }
        FoiaCuiTriagePackageV1::RedactionBoundaryTriage(p) => {
            doc_type == FoiaDocType::RedactionBoundaryTriage
                && header_ok(
                    p.package_schema_version,
                    &p.package_id,
                    &p.record_type,
                    &p.authority_framework,
                    doc_type,
                )
                && p.entries.len() == item_count
                && ids_distinct(&p.package_id, p.entries.iter().map(|e| e.entry_id.as_str()))
        }
    };
    if ok && (1..=crate::MAX_ITEMS_PER_SECTION).contains(&item_count) {
        Ok(())
    } else {
        Err(Code::RowBindingFailed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha1_rfc3174_and_padding_vectors() {
        assert_eq!(
            to_hex(&sha1(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            to_hex(&sha1(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(
            to_hex(&sha1(b"")),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            to_hex(&sha1(&[b'a'; 55])),
            "c1c8bbdc22796e28c0e15163d20899b65621d65a"
        );
        assert_eq!(
            to_hex(&sha1(&[b'a'; 56])),
            "c2db330f6083854c99d4b5bfb6e8f29f201be699"
        );
        assert_eq!(
            to_hex(&sha1(&[b'a'; 64])),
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
            parse_uuid(KEEL_FOIA_UUIDV5_NAMESPACE_STR),
            Some(KEEL_FOIA_UUIDV5_NAMESPACE)
        );
        assert_eq!(
            format_uuid(&KEEL_FOIA_UUIDV5_NAMESPACE),
            KEEL_FOIA_UUIDV5_NAMESPACE_STR
        );
        assert!(!is_canonical_uuid_v5(
            "2ED6657D-E927-568B-95E1-2665A8AEA6A2"
        ));
    }

    #[test]
    fn name_tuple_is_length_delimited() {
        let encoded = encode_name_tuple(&["ab", "", "c"]);
        assert_eq!(
            encoded,
            Ok(vec![0, 0, 0, 2, b'a', b'b', 0, 0, 0, 0, 0, 0, 0, 1, b'c'])
        );
        assert_ne!(
            keel_foia_uuid_v5(&["v1", "a", "bc", "d", "e", "f", "g"]),
            keel_foia_uuid_v5(&["v1", "ab", "c", "d", "e", "f", "g"])
        );
    }
}
