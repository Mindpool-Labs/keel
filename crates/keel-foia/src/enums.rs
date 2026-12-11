//! Closed enumerations, surrogate identifier grammars, page references, and
//! line numbers (Spec 04 §4.2, §4.3).
//!
//! Enumerations match the entire cell after ASCII lowercase and single-space
//! normalization. Identifier, page-reference, and line-number grammars are
//! exact, case-sensitive, ASCII-only, and parsed with checked `u32` arithmetic.

/// Lowercases ASCII and collapses runs of spaces to one space (trimmed).
#[must_use]
pub fn normalize_enum_cell(cell: &str) -> String {
    let mut out = String::with_capacity(cell.len());
    for word in cell.split(' ').filter(|w| !w.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&word.to_ascii_lowercase());
    }
    out
}

macro_rules! closed_enum {
    (
        $(#[$meta:meta])*
        $name:ident {
            $($variant:ident => $canonical:literal [$($alias:literal),*]),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $($variant),+
        }

        impl $name {
            /// Every variant in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Canonical snake-case wire value.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $canonical),+
                }
            }

            /// Accepted source spellings (canonical first), already normalized.
            #[must_use]
            pub const fn aliases(self) -> &'static [&'static str] {
                match self {
                    $(Self::$variant => &[$canonical $(, $alias)*]),+
                }
            }

            /// Parses one cell (entire-cell match after normalization).
            #[must_use]
            pub fn parse_cell(cell: &str) -> Option<Self> {
                let normalized = normalize_enum_cell(cell);
                Self::ALL
                    .iter()
                    .copied()
                    .find(|v| v.aliases().contains(&normalized.as_str()))
            }
        }
    };
}

closed_enum! {
    /// `overall_disposition` (`foia_exemption_review`).
    OverallDisposition {
        PartialRelease => "partial_release" ["partial release"],
        FullWithhold => "full_withhold" ["full withhold"],
        ReferToOriginator => "refer_to_originator" ["refer to originator", "refer"],
    }
}

closed_enum! {
    /// `pii_class` (`foia_exemption_review`).
    PiiClass {
        None => "none" [],
        Ssn => "ssn" [],
        Email => "email" [],
        Phone => "phone" [],
        Dob => "dob" [],
        HomeAddress => "home_address" ["home address"],
        FinancialAccount => "financial_account" ["financial account"],
        MedicalRecord => "medical_record" ["medical record"],
        PersonalName => "personal_name" ["personal name"],
    }
}

closed_enum! {
    /// `action` (`foia_exemption_review`).
    Action {
        Redact => "redact" [],
        Withhold => "withhold" [],
        SegregateRelease => "segregate_release" ["segregate release"],
        Refer => "refer" [],
    }
}

closed_enum! {
    /// `designation_level` (`cui_marking_triage`).
    DesignationLevel {
        Basic => "basic" ["cui basic"],
        Specified => "specified" ["cui specified"],
    }
}

closed_enum! {
    /// `authority_type` (`cui_marking_triage`).
    AuthorityType {
        Basic => "basic" [],
        Specified => "specified" [],
    }
}

closed_enum! {
    /// `redaction_action` (`cui_marking_triage`).
    RedactionAction {
        MarkOnly => "mark_only" ["mark only"],
        RedactForPublic => "redact_for_public" ["redact for public"],
        WithholdFull => "withhold_full" ["withhold full"],
    }
}

closed_enum! {
    /// `segregability_status` (`redaction_boundary_triage`).
    SegregabilityStatus {
        Segregable => "segregable" [],
        NonSegregable => "non_segregable" ["non segregable"],
        RequiresHumanReview => "requires_human_review" ["requires human review"],
    }
}

closed_enum! {
    /// `boundary_clarity` (`redaction_boundary_triage`).
    BoundaryClarity {
        Clear => "clear" [],
        Ambiguous => "ambiguous" [],
    }
}

closed_enum! {
    /// `disposition` (`redaction_boundary_triage`).
    Disposition {
        Release => "release" [],
        Redact => "redact" [],
        Withhold => "withhold" [],
        EscalateHuman => "escalate_human" ["escalate human"],
    }
}

// ---------------------------------------------------------------------------
// Surrogate identifier grammars
// ---------------------------------------------------------------------------

/// Returns `true` when every byte is an ASCII digit and the length is in `min..=max`.
fn digits_in(s: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
}

/// `^<prefix>(19|20)[0-9]{2}-[0-9]{4,8}$`.
fn year_serial_id(s: &str, prefix: &str) -> bool {
    let Some(rest) = s.strip_prefix(prefix) else {
        return false;
    };
    let Some((year, serial)) = rest.split_once('-') else {
        return false;
    };
    digits_in(year, 4, 4)
        && (year.starts_with("19") || year.starts_with("20"))
        && digits_in(serial, 4, 8)
}

/// `^<prefix>[0-9]{min,max}$`.
fn prefixed_digits(s: &str, prefix: &str, min: usize, max: usize) -> bool {
    s.strip_prefix(prefix)
        .is_some_and(|rest| digits_in(rest, min, max))
}

/// `case_id`: `^FOIA-(19|20)[0-9]{2}-[0-9]{4,8}$`.
#[must_use]
pub fn is_valid_case_id(s: &str) -> bool {
    year_serial_id(s, "FOIA-")
}

/// `document_id`: `^DOC-[0-9]{6,16}$`.
#[must_use]
pub fn is_valid_document_id(s: &str) -> bool {
    prefixed_digits(s, "DOC-", 6, 16)
}

/// `record_id` (`cui_marking_triage`): `^CUI-(19|20)[0-9]{2}-[0-9]{4,8}$`.
#[must_use]
pub fn is_valid_record_id(s: &str) -> bool {
    year_serial_id(s, "CUI-")
}

/// `item_id` (`foia_exemption_review`): `^RED-[0-9]{3,6}$`.
#[must_use]
pub fn is_valid_item_id(s: &str) -> bool {
    prefixed_digits(s, "RED-", 3, 6)
}

/// `portion_id` (`cui_marking_triage`): `^SEC-[0-9]{2,4}$`.
#[must_use]
pub fn is_valid_portion_id(s: &str) -> bool {
    prefixed_digits(s, "SEC-", 2, 4)
}

/// `segment_id` (`redaction_boundary_triage`): `^SEG-[0-9]{3,6}$`.
#[must_use]
pub fn is_valid_segment_id(s: &str) -> bool {
    prefixed_digits(s, "SEG-", 3, 6)
}

// ---------------------------------------------------------------------------
// Page references and line numbers
// ---------------------------------------------------------------------------

/// Parses `[1-9][0-9]{0,3}` into `1..=9999` with checked arithmetic.
#[must_use]
pub fn parse_line_number(s: &str) -> Option<u32> {
    let first = *s.as_bytes().first()?;
    if first == b'0' || s.len() > 4 {
        return None;
    }
    let mut acc: u32 = 0;
    for b in s.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc
            .checked_mul(10)?
            .checked_add(u32::from(b.wrapping_sub(b'0')))?;
    }
    Some(acc)
}

/// A parsed `page_ref`: one page `p.A` or a strictly ascending range `p.A-B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageRef {
    Single(u32),
    Range(u32, u32),
}

/// Parses `^p\.([1-9][0-9]{0,3})(?:-([1-9][0-9]{0,3}))?$`; a range needs `A < B`.
#[must_use]
pub fn parse_page_ref(s: &str) -> Option<PageRef> {
    let rest = s.strip_prefix("p.")?;
    match rest.split_once('-') {
        None => parse_line_number(rest).map(PageRef::Single),
        Some((a, b)) => {
            let a = parse_line_number(a)?;
            let b = parse_line_number(b)?;
            (a < b).then_some(PageRef::Range(a, b))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_aliases_normalize() {
        assert_eq!(
            OverallDisposition::parse_cell("Partial  Release"),
            Some(OverallDisposition::PartialRelease)
        );
        assert_eq!(
            OverallDisposition::parse_cell("REFER"),
            Some(OverallDisposition::ReferToOriginator)
        );
        assert_eq!(
            OverallDisposition::parse_cell("refer_to_originator"),
            Some(OverallDisposition::ReferToOriginator)
        );
        assert_eq!(OverallDisposition::parse_cell("partial-release"), None);
        assert_eq!(
            PiiClass::parse_cell("Home Address"),
            Some(PiiClass::HomeAddress)
        );
        assert_eq!(
            PiiClass::parse_cell("home_address"),
            Some(PiiClass::HomeAddress)
        );
        assert_eq!(PiiClass::parse_cell("homeaddress"), None);
        assert_eq!(
            DesignationLevel::parse_cell("CUI Specified"),
            Some(DesignationLevel::Specified)
        );
        assert_eq!(AuthorityType::parse_cell("cui basic"), None);
        assert_eq!(
            Disposition::parse_cell("Escalate Human"),
            Some(Disposition::EscalateHuman)
        );
        assert_eq!(
            Action::parse_cell("segregate_release"),
            Some(Action::SegregateRelease)
        );
        assert_eq!(Action::parse_cell("segregate_ release"), None);
    }

    #[test]
    fn identifier_grammars() {
        assert!(is_valid_case_id("FOIA-2026-0001"));
        assert!(is_valid_case_id("FOIA-1999-12345678"));
        assert!(!is_valid_case_id("FOIA-2126-0001"));
        assert!(!is_valid_case_id("FOIA-2026-123"));
        assert!(!is_valid_case_id("FOIA-2026-123456789"));
        assert!(!is_valid_case_id("FOIA-2026-SMITH"));
        assert!(!is_valid_case_id("foia-2026-0001"));
        assert!(!is_valid_case_id("FOIA-2026-0001-1"));
        assert!(is_valid_document_id("DOC-123456"));
        assert!(is_valid_document_id("DOC-1234567890123456"));
        assert!(!is_valid_document_id("DOC-12345"));
        assert!(!is_valid_document_id("DOC-12345678901234567"));
        assert!(is_valid_record_id("CUI-2026-0042"));
        assert!(!is_valid_record_id("CUI-2026-JONES"));
        assert!(is_valid_item_id("RED-001"));
        assert!(!is_valid_item_id("RED-01"));
        assert!(is_valid_portion_id("SEC-01"));
        assert!(!is_valid_portion_id("SEC-1"));
        assert!(!is_valid_portion_id("SEC-12345"));
        assert!(is_valid_segment_id("SEG-001"));
        assert!(!is_valid_segment_id("SEG-0001234"));
    }

    #[test]
    fn page_refs_and_lines() {
        assert_eq!(parse_page_ref("p.1"), Some(PageRef::Single(1)));
        assert_eq!(parse_page_ref("p.2-4"), Some(PageRef::Range(2, 4)));
        assert_eq!(parse_page_ref("p.9999"), Some(PageRef::Single(9999)));
        for bad in [
            "p.0", "p.01", "p.10000", "p.4-2", "p.4-4", "P.4", "p4", "p.4-", "p.-4", "p.1-2-3",
            "p. 4", "pp.4", "p.4-05",
        ] {
            assert_eq!(parse_page_ref(bad), None, "{bad}");
        }
        assert_eq!(parse_line_number("1"), Some(1));
        assert_eq!(parse_line_number("9999"), Some(9999));
        for bad in ["0", "01", "10000", "-1", "+1", "1.0", "", "a"] {
            assert_eq!(parse_line_number(bad), None, "{bad}");
        }
    }
}
