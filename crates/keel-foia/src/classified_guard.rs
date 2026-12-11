//! Whole-document classified-marking guard (Spec 04 §2.4).
//!
//! Runs over 100% of the verified ASCII `document_text` after the character
//! guard and before the raw-PII guard and any structural parse. Matching is
//! ASCII case-insensitive. A hit fails closed with `classified_marking_detected`.
//!
//! 1. Multi-word phrases on `[^A-Za-z0-9]` (or text edge) boundaries on both
//!    sides: `top secret`, `restricted data`, `formerly restricted data`.
//! 2. Slash-delimited markings:
//!    - prefixes with a left boundary only: `ts//`, `ts/sci`, `s//`, `c//`,
//!      `secret//`, `confidential//`;
//!    - components immediately preceded by `/` (so both `/<tok>` and
//!      `//<tok>`) with a right boundary: `sci`, `sap`, `tk`, `si`, `hcs`,
//!      `orcon`, `imcon`, `frd`, `rd`, `cnwdi`, `nato`, `fgi`.
//! 3. Standalone tokens on both boundaries: `ts`, `secret`, `confidential`,
//!    `sci`, `sap`, `rd`, `frd`, `orcon`, `cnwdi`, `hcs`, `imcon`.
//!
//! Parenthesized single letters such as `(c)` and `(s)` never match, so
//! `(b)(7)(C)` is unaffected. `NOFORN` alone is a NARA CUI LDC and never
//! matches; `SECRET//NOFORN`, `TS//NOFORN`, and `S//NF` match rules 2-3.

use keel_core::foia::FoiaRefuseReasonCode;

type Code = FoiaRefuseReasonCode;

/// Rule 1: multi-word classified phrases (bounded both sides).
pub const CLASSIFIED_PHRASES: [&str; 3] =
    ["top secret", "restricted data", "formerly restricted data"];

/// Rule 2a: slash-delimited classified prefixes (left boundary only).
pub const CLASSIFIED_PREFIXES: [&str; 6] =
    ["ts//", "ts/sci", "s//", "c//", "secret//", "confidential//"];

/// Rule 2b: components immediately preceded by `/` (right boundary only).
pub const CLASSIFIED_SLASH_COMPONENTS: [&str; 12] = [
    "sci", "sap", "tk", "si", "hcs", "orcon", "imcon", "frd", "rd", "cnwdi", "nato", "fgi",
];

/// Rule 3: standalone classified level and caveat tokens (bounded both sides).
pub const CLASSIFIED_TOKENS: [&str; 11] = [
    "ts",
    "secret",
    "confidential",
    "sci",
    "sap",
    "rd",
    "frd",
    "orcon",
    "cnwdi",
    "hcs",
    "imcon",
];

fn is_boundary(hay: &[u8], idx: Option<usize>) -> bool {
    idx.and_then(|i| hay.get(i))
        .is_none_or(|b| !b.is_ascii_alphanumeric())
}

/// Every start offset at which `needle` occurs in `hay`.
fn occurrences<'a>(hay: &'a [u8], needle: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
    let width = needle.len().max(1);
    hay.windows(width)
        .enumerate()
        .filter(move |(_, w)| !needle.is_empty() && *w == needle)
        .map(|(start, _)| start)
}

fn left_bounded(hay: &[u8], start: usize) -> bool {
    is_boundary(hay, start.checked_sub(1))
}

fn right_bounded(hay: &[u8], start: usize, len: usize) -> bool {
    match start.checked_add(len) {
        Some(end) => is_boundary(hay, Some(end)),
        None => false,
    }
}

fn has_bounded(hay: &[u8], needle: &str) -> bool {
    let n = needle.as_bytes();
    occurrences(hay, n).any(|s| left_bounded(hay, s) && right_bounded(hay, s, n.len()))
}

fn has_left_bounded_prefix(hay: &[u8], needle: &str) -> bool {
    occurrences(hay, needle.as_bytes()).any(|s| left_bounded(hay, s))
}

fn has_slash_component(hay: &[u8], token: &str) -> bool {
    let n = token.as_bytes();
    occurrences(hay, n).any(|s| {
        let slash_before = s
            .checked_sub(1)
            .and_then(|i| hay.get(i))
            .is_some_and(|b| *b == b'/');
        slash_before && right_bounded(hay, s, n.len())
    })
}

/// Returns `true` when any classified-marking rule matches anywhere in `doc`.
#[must_use]
pub fn has_classified_marking(doc: &str) -> bool {
    let lower = doc.to_ascii_lowercase();
    let hay = lower.as_bytes();
    CLASSIFIED_PHRASES.iter().any(|p| has_bounded(hay, p))
        || CLASSIFIED_PREFIXES
            .iter()
            .any(|p| has_left_bounded_prefix(hay, p))
        || CLASSIFIED_SLASH_COMPONENTS
            .iter()
            .any(|t| has_slash_component(hay, t))
        || CLASSIFIED_TOKENS.iter().any(|t| has_bounded(hay, t))
}

/// Runs the whole-document classified-marking guard.
///
/// Callers MUST run the ASCII character guard first.
///
/// # Errors
///
/// Returns `classified_marking_detected` when any rule matches.
pub fn check_classified_markings(doc: &str) -> Result<(), Code> {
    if has_classified_marking(doc) {
        return Err(Code::ClassifiedMarkingDetected);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog_data::{CUI_CATEGORIES, FEDERAL_AGENCIES, FOIA_EXEMPTIONS, NARA_LDCS};

    #[test]
    fn classified_markings_match() {
        for hit in [
            "TOP SECRET",
            "top secret",
            "x Top Secret y",
            "TS//NOFORN",
            "S//NF",
            "SECRET//NOFORN",
            "C//REL",
            "TS/SCI",
            "CUI//AG/TK",
            "CUI//AG//TK",
            "RESTRICTED DATA",
            "FORMERLY RESTRICTED DATA",
            "SAP",
            "FRD",
            "RD",
            "SCI",
            "TS",
            "secret",
            "Confidential",
            "ORCON",
            "CNWDI",
            "HCS",
            "IMCON",
            "x/SI",
            "x/NATO",
            "x/FGI",
            "|TS|",
            "(ts)",
            "confidential//x",
        ] {
            assert!(has_classified_marking(hit), "{hit}");
        }
    }

    #[test]
    fn zero_false_positives_on_catalog_and_enums() {
        let mut fields: Vec<String> = Vec::new();
        fields.extend(FOIA_EXEMPTIONS.iter().map(|e| e.code.to_owned()));
        fields.extend(CUI_CATEGORIES.iter().map(|e| e.code.to_owned()));
        fields.extend(CUI_CATEGORIES.iter().map(|e| format!("SP-{}", e.code)));
        fields.extend(NARA_LDCS.iter().map(|l| (*l).to_owned()));
        fields.extend(FEDERAL_AGENCIES.iter().map(|a| (*a).to_owned()));
        for banner in [
            "CUI//SP-TAX/AG//NOFORN",
            "CUI//FNC//NOFORN",
            "CUI//SP-SSI/SP-TAX/FNC//FED ONLY/NOCON/NOFORN",
            "CUI//PRVCY//DL ONLY",
            "(b)(7)(C)",
            "(b)(7)(c)",
            "segregate release",
            "requires human review",
            "Scheduled Decontrol Date: 2030-01-01",
            "Dissemination Control",
            "3rd",
            "starts",
            "secrets",
        ] {
            fields.push(banner.to_owned());
        }
        for f in &fields {
            assert!(!has_classified_marking(f), "false positive: {f}");
            assert!(!has_classified_marking(&format!("| {f} |")), "{f}");
        }
    }
}
