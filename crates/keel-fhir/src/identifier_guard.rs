//! Whole-document ASCII character guard and direct-identifier denylist (Spec 03 §2.4).
//!
//! Both checks run over 100% of `document_text` before any structural parse,
//! tokenizer call, or model inference:
//!
//! 1. [`check_document_characters`]: only printable ASCII (`0x20..=0x7E`), `\n`,
//!    and `\r` immediately followed by `\n` are permitted. Any other byte
//!    (including `\t`, `0x7F`, a bare `\r`, or any byte `>= 0x80`) fails closed
//!    with `unsupported_layout`.
//! 2. [`scan_direct_identifiers`]: a forbidden scalar label or any deterministic
//!    direct-identifier pattern anywhere fails closed with `identifier_detected`.
//!
//! Every pattern is matched by a small hand-written scanner over ASCII bytes.
//! There is no regex engine, no backtracking beyond fixed token lists, and no
//! field exemption.

use keel_core::fhir::FhirRefuseReasonCode;

type Code = FhirRefuseReasonCode;

/// Forbidden direct-identifier scalar labels (ASCII case-insensitive, trimmed).
pub const FORBIDDEN_IDENTIFIER_LABELS: [&str; 33] = [
    "patient name",
    "name",
    "full name",
    "first name",
    "last name",
    "dob",
    "date of birth",
    "birth date",
    "ssn",
    "social security",
    "social security number",
    "mrn",
    "medical record number",
    "accession id",
    "accession number",
    "phone",
    "telephone",
    "mobile",
    "fax",
    "email",
    "e-mail",
    "address",
    "street",
    "street address",
    "city",
    "zip",
    "zip code",
    "postal code",
    "account number",
    "member id",
    "policy number",
    "insurance id",
    "beneficiary id",
];

/// Birth/address tokens matched on ASCII alphanumeric word boundaries.
const BOUNDED_TOKENS: [&[u8]; 7] = [
    b"ssn",
    b"dob",
    b"date of birth",
    b"street",
    b"avenue",
    b"boulevard",
    b"apt",
];

/// URI scheme markers matched as plain substrings.
const URI_MARKERS: [&[u8]; 4] = [b"http://", b"https://", b"mailto:", b"tel:"];

const DIGITS_HYPHEN: &[u8] = b"0123456789-";
const DIGITS_DOT: &[u8] = b"0123456789.";
const PHONE_SEPARATORS: &[u8] = b"- .";

/// Runs the whole-document ASCII character guard.
///
/// # Errors
///
/// Returns `unsupported_layout` on any byte outside printable ASCII, `\n`, or
/// `\r\n`.
pub fn check_document_characters(doc: &str) -> Result<(), Code> {
    let bytes = doc.as_bytes();
    for (idx, byte) in bytes.iter().enumerate() {
        match byte {
            0x20..=0x7E | b'\n' => {}
            b'\r' => {
                let next = idx.checked_add(1).and_then(|n| bytes.get(n));
                if next != Some(&b'\n') {
                    return Err(Code::UnsupportedLayout);
                }
            }
            _ => return Err(Code::UnsupportedLayout),
        }
    }
    Ok(())
}

/// Runs the whole-document direct-identifier denylist.
///
/// Callers MUST run [`check_document_characters`] first; this scan assumes ASCII.
///
/// # Errors
///
/// Returns `identifier_detected` when any forbidden label or pattern matches.
pub fn scan_direct_identifiers(doc: &str) -> Result<(), Code> {
    if has_forbidden_label(doc) || has_identifier_pattern(doc) {
        return Err(Code::IdentifierDetected);
    }
    Ok(())
}

/// Returns `true` when any line has a forbidden direct-identifier label before its first `:`.
///
/// The label is trimmed of leading and trailing ASCII spaces only (internal
/// spaces are kept as-is), and the comparison is ASCII case-insensitive
/// (Spec 03 §2.4).
#[must_use]
pub fn has_forbidden_label(doc: &str) -> bool {
    doc.split('\n').any(|raw| {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        line.split_once(':').is_some_and(|(label, _)| {
            let label = label.trim_matches(' ');
            FORBIDDEN_IDENTIFIER_LABELS
                .iter()
                .any(|f| f.eq_ignore_ascii_case(label))
        })
    })
}

/// Returns `true` when any deterministic direct-identifier pattern occurs anywhere.
#[must_use]
pub fn has_identifier_pattern(doc: &str) -> bool {
    let lower = doc.to_ascii_lowercase();
    let hay = lower.as_bytes();
    has_ssn(hay)
        || has_email(hay)
        || has_phone(hay)
        || has_zip_plus_four(hay)
        || BOUNDED_TOKENS.iter().any(|t| has_bounded_token(hay, t))
        || URI_MARKERS.iter().any(|m| contains_subslice(hay, m))
        || has_ipv4(hay)
}

/// US SSN `\d{3}-\d{2}-\d{4}` on `[^0-9-]` boundaries.
#[must_use]
pub fn has_ssn(hay: &[u8]) -> bool {
    const SSN: [Tok; 5] = [
        Tok::Digits(3, 3),
        Tok::Lit(b"-"),
        Tok::Digits(2, 2),
        Tok::Lit(b"-"),
        Tok::Digits(4, 4),
    ];
    pattern_found(hay, &SSN, Some(DIGITS_HYPHEN))
}

/// US phone/fax: `\(\d{3}\)[- .]?\d{3}[- .]\d{4}` anywhere, or
/// `\d{3}[- .]\d{3}[- .]\d{4}` on `[^0-9-]` boundaries.
#[must_use]
pub fn has_phone(hay: &[u8]) -> bool {
    const PAREN: [Tok; 7] = [
        Tok::Lit(b"("),
        Tok::Digits(3, 3),
        Tok::Lit(b")"),
        Tok::OptLit(PHONE_SEPARATORS),
        Tok::Digits(3, 3),
        Tok::Lit(PHONE_SEPARATORS),
        Tok::Digits(4, 4),
    ];
    const PLAIN: [Tok; 5] = [
        Tok::Digits(3, 3),
        Tok::Lit(PHONE_SEPARATORS),
        Tok::Digits(3, 3),
        Tok::Lit(PHONE_SEPARATORS),
        Tok::Digits(4, 4),
    ];
    pattern_found(hay, &PAREN, None) || pattern_found(hay, &PLAIN, Some(DIGITS_HYPHEN))
}

/// ZIP+4 `\d{5}-\d{4}` on `[^0-9-]` boundaries.
#[must_use]
pub fn has_zip_plus_four(hay: &[u8]) -> bool {
    const ZIP4: [Tok; 3] = [Tok::Digits(5, 5), Tok::Lit(b"-"), Tok::Digits(4, 4)];
    pattern_found(hay, &ZIP4, Some(DIGITS_HYPHEN))
}

/// IPv4 `\d{1,3}(\.\d{1,3}){3}` on `[^0-9.]` boundaries.
#[must_use]
pub fn has_ipv4(hay: &[u8]) -> bool {
    const IPV4: [Tok; 7] = [
        Tok::Digits(1, 3),
        Tok::Lit(b"."),
        Tok::Digits(1, 3),
        Tok::Lit(b"."),
        Tok::Digits(1, 3),
        Tok::Lit(b"."),
        Tok::Digits(1, 3),
    ];
    pattern_found(hay, &IPV4, Some(DIGITS_DOT))
}

/// Email `[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}` (input already lowercase).
#[must_use]
pub fn has_email(hay: &[u8]) -> bool {
    let is_local =
        |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-');
    let is_domain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-');
    for (at, byte) in hay.iter().enumerate() {
        if *byte != b'@' {
            continue;
        }
        let local_ok = at
            .checked_sub(1)
            .and_then(|i| hay.get(i))
            .is_some_and(|b| is_local(*b));
        if !local_ok {
            continue;
        }
        let Some(after) = at.checked_add(1).and_then(|i| hay.get(i..)) else {
            continue;
        };
        let run_len = after.iter().take_while(|b| is_domain(**b)).count();
        let Some(run) = after.get(..run_len) else {
            continue;
        };
        // `[A-Za-z0-9.-]+` needs >= 1 byte before the final `.`; the TLD needs
        // >= 2 letters, all of which are inside the domain run.
        let found = run.iter().enumerate().skip(1).any(|(k, b)| {
            *b == b'.'
                && k.checked_add(1)
                    .and_then(|i| run.get(i))
                    .is_some_and(u8::is_ascii_alphabetic)
                && k.checked_add(2)
                    .and_then(|i| run.get(i))
                    .is_some_and(u8::is_ascii_alphabetic)
        });
        if found {
            return true;
        }
    }
    false
}

/// Returns `true` when `token` occurs with `[^A-Za-z0-9]` (or text edge) on both sides.
#[must_use]
pub fn has_bounded_token(hay: &[u8], token: &[u8]) -> bool {
    if token.is_empty() || token.len() > hay.len() {
        return false;
    }
    hay.windows(token.len())
        .enumerate()
        .filter(|(_, w)| *w == token)
        .any(|(start, _)| {
            let before_ok = start
                .checked_sub(1)
                .and_then(|i| hay.get(i))
                .is_none_or(|b| !b.is_ascii_alphanumeric());
            let after_ok = start
                .checked_add(token.len())
                .and_then(|i| hay.get(i))
                .is_none_or(|b| !b.is_ascii_alphanumeric());
            before_ok && after_ok
        })
}

fn contains_subslice(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

// ---------------------------------------------------------------------------
// Fixed token-list matcher
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum Tok {
    /// `min..=max` ASCII digits.
    Digits(usize, usize),
    /// Exactly one byte from the set.
    Lit(&'static [u8]),
    /// Zero or one byte from the set.
    OptLit(&'static [u8]),
}

/// Pushes every end offset at which `toks` matches starting at `pos`.
fn match_ends(hay: &[u8], pos: usize, toks: &[Tok], out: &mut Vec<usize>) {
    let Some((first, rest)) = toks.split_first() else {
        out.push(pos);
        return;
    };
    match *first {
        Tok::Digits(min, max) => {
            let mut taken = 0_usize;
            let mut cursor = pos;
            while taken < max && hay.get(cursor).is_some_and(u8::is_ascii_digit) {
                taken = taken.saturating_add(1);
                cursor = cursor.saturating_add(1);
                if taken >= min {
                    match_ends(hay, cursor, rest, out);
                }
            }
        }
        Tok::Lit(set) => {
            if hay.get(pos).is_some_and(|b| set.contains(b)) {
                match_ends(hay, pos.saturating_add(1), rest, out);
            }
        }
        Tok::OptLit(set) => {
            match_ends(hay, pos, rest, out);
            if hay.get(pos).is_some_and(|b| set.contains(b)) {
                match_ends(hay, pos.saturating_add(1), rest, out);
            }
        }
    }
}

/// Returns `true` when `toks` matches anywhere in `hay`. When `boundary` is
/// set, the byte before the match and the byte after it MUST NOT be in it
/// (text edges always pass).
fn pattern_found(hay: &[u8], toks: &[Tok], boundary: Option<&[u8]>) -> bool {
    let outside = |idx: Option<usize>| -> bool {
        match (boundary, idx.and_then(|i| hay.get(i))) {
            (Some(set), Some(b)) => !set.contains(b),
            _ => true,
        }
    };
    let mut ends = Vec::new();
    for start in 0..hay.len() {
        if !outside(start.checked_sub(1)) {
            continue;
        }
        ends.clear();
        match_ends(hay, start, toks, &mut ends);
        if ends.iter().any(|end| outside(Some(*end))) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terminology_data::{
        ACTIVE_ICD10_CODES, ACTIVE_LOINC_CODES, ACTIVE_RXNORM_CODES, NON_BILLABLE_ICD10_HEADERS,
        RETIRED_RXNORM_CODES,
    };

    fn flagged(s: &str) -> bool {
        scan_direct_identifiers(s).is_err()
    }

    #[test]
    fn character_guard_allows_printable_ascii_and_newlines_only() {
        assert_eq!(check_document_characters("a b\nc\r\nd~"), Ok(()));
        assert_eq!(check_document_characters(""), Ok(()));
        for bad in [
            "a\tb",
            "a\rb",
            "a\r",
            "\r",
            "a\u{7f}",
            "caf\u{e9}",
            "a\u{0}b",
            "x\u{200b}",
        ] {
            assert_eq!(
                check_document_characters(bad),
                Err(Code::UnsupportedLayout),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn forbidden_labels_match_trimmed_case_insensitive() {
        for label in FORBIDDEN_IDENTIFIER_LABELS {
            assert!(flagged(&format!("{label}: x")), "{label}");
            assert!(flagged(&format!("  {}  : x", label.to_ascii_uppercase())));
        }
        assert!(flagged("  Patient Name  : x"));
        assert!(!has_forbidden_label("Patient   Name: x"));
        assert!(!flagged("Patient   Name: x"));
        assert!(!flagged("Patient\tName: x"));
        assert!(!flagged("Patient Ref: PT-123456"));
        assert!(!flagged("Panel ID: PNL-123456"));
        assert!(!flagged("Namesake Value: 1"));
    }

    #[test]
    fn ssn_pattern_respects_digit_hyphen_boundaries() {
        assert!(flagged("123-45-6789"));
        assert!(flagged("x 123-45-6789 y"));
        assert!(flagged("|123-45-6789|"));
        assert!(!flagged("1123-45-6789"));
        assert!(!flagged("123-45-67890"));
        assert!(!flagged("-123-45-6789"));
        assert!(!flagged("123-45-6789-"));
        assert!(!flagged("12-345-6789"));
        assert!(flagged("SSN 1"));
        assert!(flagged("x-ssn-y"));
        assert!(!flagged("assn"));
        assert!(!flagged("ssns"));
    }

    #[test]
    fn email_phone_zip_uri_ipv4_patterns() {
        assert!(flagged("a@b.co"));
        assert!(flagged("x john.doe+1@mail-host.example.org y"));
        assert!(!flagged("a@b.c"));
        assert!(!flagged("@b.co"));
        assert!(!flagged("a@.co"));
        assert!(flagged("a@x.y.co"));
        assert!(!flagged("a@b1.c2"));

        assert!(flagged("(555) 123-4567"));
        assert!(flagged("(555)123-4567"));
        assert!(flagged("+1 (555) 123-4567"));
        assert!(flagged("555-123-4567"));
        assert!(flagged("555.123.4567"));
        assert!(flagged("555 123 4567"));
        assert!(!flagged("5555-123-4567"));
        assert!(!flagged("555-123-45678"));
        assert!(!flagged("555-1234-567"));
        assert!(!flagged("555/123/4567"));

        assert!(flagged("12345-6789"));
        assert!(!flagged("12345-678"));
        assert!(!flagged("123456-7890"));
        assert!(!flagged("10839-9"));

        for uri in ["http://x", "HTTPS://x", "mailto:a", "Tel:5"] {
            assert!(flagged(uri), "{uri}");
        }

        assert!(flagged("10.0.0.1"));
        assert!(flagged("x 192.168.1.20 y"));
        assert!(!flagged("1.2.3"));
        assert!(!flagged("1.2.3.4.5"));
        assert!(!flagged("1234.2.3.4"));
        assert!(!flagged("1.2.3.4567"));
        assert!(!flagged(".1.2.3.4"));
        assert!(!flagged("13.4"));
    }

    #[test]
    fn bounded_birth_and_address_tokens() {
        for t in [
            "DOB",
            "date of birth",
            "Street",
            "avenue",
            "Boulevard",
            "apt",
        ] {
            assert!(flagged(t), "{t}");
            assert!(flagged(&format!("| {t} |")), "{t}");
            assert!(flagged(&format!("1-{t}-2")), "{t}");
        }
        for benign in ["adobe", "streets", "capture", "apts", "avenues", "dobs"] {
            assert!(!flagged(benign), "{benign}");
        }
    }

    #[test]
    fn zero_false_positives_across_all_terminology_entries_and_ids() {
        let mut fields: Vec<String> = Vec::new();
        for e in ACTIVE_LOINC_CODES {
            fields.extend([e.code, e.display, e.ucum_unit].map(str::to_owned));
            fields.extend(e.unit_synonyms.iter().map(|s| (*s).to_owned()));
        }
        for e in ACTIVE_RXNORM_CODES {
            fields.extend([e.code, e.display, e.ucum_unit].map(str::to_owned));
            fields.extend(e.unit_synonyms.iter().map(|s| (*s).to_owned()));
            fields.extend(e.allowed_routes.iter().map(|s| (*s).to_owned()));
        }
        for e in ACTIVE_ICD10_CODES {
            fields.extend([e.code, e.display].map(str::to_owned));
        }
        fields.extend(NON_BILLABLE_ICD10_HEADERS.iter().map(|s| (*s).to_owned()));
        fields.extend(RETIRED_RXNORM_CODES.iter().map(|s| (*s).to_owned()));
        for digits in [
            "123456",
            "1234567890",
            "1234567890123456",
            "000000",
            "5551234567",
        ] {
            for prefix in ["PT-", "Patient/PT-", "PNL-", "ORD-", "LST-"] {
                fields.push(format!("{prefix}{digits}"));
            }
        }
        assert_eq!(
            ACTIVE_LOINC_CODES.len()
                + ACTIVE_RXNORM_CODES.len()
                + ACTIVE_ICD10_CODES.len()
                + NON_BILLABLE_ICD10_HEADERS.len()
                + RETIRED_RXNORM_CODES.len(),
            164
        );
        for f in &fields {
            assert!(!flagged(f), "false positive: {f}");
            assert!(!flagged(&format!("| {f} |")), "false positive in cell: {f}");
            assert!(
                !flagged(&format!("- {f} | x")),
                "false positive in bullet: {f}"
            );
        }
        let all = fields.join(" | ");
        assert!(!flagged(&all));
    }
}
