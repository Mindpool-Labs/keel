//! Whole-document raw-PII guard (Spec 04 §2.4).
//!
//! Runs over 100% of the verified ASCII `document_text` after the
//! classified-marking guard and before any structural parse. A hit fails
//! closed with `raw_pii_detected`:
//!
//! 1. a scalar label (text before the first `:` of a line, trimmed of ASCII
//!    spaces, ASCII case-insensitive) in [`FORBIDDEN_PII_LABELS`];
//! 2. a formatted raw-PII pattern anywhere (ASCII case-insensitive): US SSN,
//!    email address, US phone/fax number, ZIP+4, URI scheme marker, or IPv4.
//!
//! Symbolic `PII Class` enum cells (`ssn`, `dob`, `home_address`) are not
//! patterns and never match. Every pattern is a small hand-written scanner
//! over ASCII bytes; there is no regex engine.

use keel_core::foia::FoiaRefuseReasonCode;

type Code = FoiaRefuseReasonCode;

/// Forbidden direct-PII scalar labels (ASCII case-insensitive, trimmed).
pub const FORBIDDEN_PII_LABELS: [&str; 38] = [
    "name",
    "full name",
    "first name",
    "last name",
    "subject name",
    "requester name",
    "person name",
    "dob",
    "date of birth",
    "birth date",
    "ssn",
    "social security",
    "social security number",
    "ein",
    "tin",
    "passport",
    "passport number",
    "driver license",
    "phone",
    "telephone",
    "mobile",
    "fax",
    "email",
    "e-mail",
    "address",
    "street",
    "street address",
    "home address",
    "city",
    "zip",
    "zip code",
    "postal code",
    "account number",
    "bank account",
    "routing number",
    "credit card",
    "mrn",
    "medical record number",
];

/// URI scheme markers matched as plain substrings.
pub const URI_MARKERS: [&str; 4] = ["http://", "https://", "mailto:", "tel:"];

const DIGITS_HYPHEN: &[u8] = b"0123456789-";
const DIGITS_DOT: &[u8] = b"0123456789.";
const PHONE_SEPARATORS: &[u8] = b"- .";

/// Runs the whole-document raw-PII guard.
///
/// Callers MUST run the ASCII character guard first; this scan assumes ASCII.
///
/// # Errors
///
/// Returns `raw_pii_detected` when any forbidden label or pattern matches.
pub fn check_raw_pii(doc: &str) -> Result<(), Code> {
    if has_forbidden_label(doc) || has_pii_pattern(doc) {
        return Err(Code::RawPiiDetected);
    }
    Ok(())
}

/// Returns `true` when any line has a forbidden direct-PII label before its first `:`.
#[must_use]
pub fn has_forbidden_label(doc: &str) -> bool {
    doc.split('\n').any(|raw| {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        line.split_once(':').is_some_and(|(label, _)| {
            let label = label.trim_matches(' ');
            FORBIDDEN_PII_LABELS
                .iter()
                .any(|f| f.eq_ignore_ascii_case(label))
        })
    })
}

/// Returns `true` when any formatted raw-PII pattern occurs anywhere.
#[must_use]
pub fn has_pii_pattern(doc: &str) -> bool {
    let lower = doc.to_ascii_lowercase();
    let hay = lower.as_bytes();
    has_ssn(hay)
        || has_email(hay)
        || has_phone(hay)
        || has_zip_plus_four(hay)
        || URI_MARKERS
            .iter()
            .any(|m| contains_subslice(hay, m.as_bytes()))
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

/// US phone/fax: `(\+1[- ]?)?\(\d{3}\)[- .]?\d{3}[- .]\d{4}` anywhere (the
/// optional `+1` prefix cannot change whether a match exists), or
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
        // >= 2 letters, all inside the domain run.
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
    use crate::catalog_data::{CUI_CATEGORIES, FEDERAL_AGENCIES, FOIA_EXEMPTIONS, NARA_LDCS};
    use crate::enums::PiiClass;

    fn flagged(s: &str) -> bool {
        check_raw_pii(s).is_err()
    }

    #[test]
    fn forbidden_labels_match_trimmed_case_insensitive() {
        for label in FORBIDDEN_PII_LABELS {
            assert!(flagged(&format!("{label}: x")), "{label}");
            assert!(flagged(&format!("  {}  : x", label.to_ascii_uppercase())));
        }
        assert!(flagged("Requester Name: J"));
        assert!(!flagged("Case ID: FOIA-2026-0001"));
        assert!(!flagged("Record ID: CUI-2026-0042"));
        assert!(!flagged("Namesake: 1"));
    }

    #[test]
    fn formatted_patterns() {
        for hit in [
            "123-45-6789",
            "a@b.co",
            "(555) 123-4567",
            "+1 (555) 123-4567",
            "555-123-4567",
            "555.123.4567",
            "12345-6789",
            "http://x",
            "HTTPS://x",
            "mailto:a",
            "TEL:5",
            "10.0.0.1",
        ] {
            assert!(flagged(hit), "{hit}");
        }
        for miss in [
            "1123-45-6789",
            "-123-45-6789",
            "a@b.c",
            "5555-123-4567",
            "12345-678",
            "1.2.3",
            "1.2.3.4.5",
            "2026-03-03",
            "FOIA-2026-12345678",
            "DOC-1234567890123456",
            "p.12-345",
            "ssn",
            "dob",
            "home_address",
        ] {
            assert!(!flagged(miss), "{miss}");
        }
    }

    #[test]
    fn zero_false_positives_on_catalog_and_enums() {
        let mut fields: Vec<String> = Vec::new();
        fields.extend(FOIA_EXEMPTIONS.iter().map(|e| e.code.to_owned()));
        fields.extend(CUI_CATEGORIES.iter().map(|e| e.code.to_owned()));
        fields.extend(NARA_LDCS.iter().map(|l| (*l).to_owned()));
        fields.extend(FEDERAL_AGENCIES.iter().map(|a| (*a).to_owned()));
        for p in PiiClass::ALL {
            fields.extend(p.aliases().iter().map(|a| (*a).to_owned()));
        }
        for f in &fields {
            assert!(!flagged(f), "false positive: {f}");
            assert!(!flagged(&format!("| {f} |")), "{f}");
        }
    }
}
