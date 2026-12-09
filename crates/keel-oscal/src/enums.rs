//! Closed OSCAL 1.1.2 enumerations with entire-cell exact matching (Spec 02 §4.3).
//!
//! A source cell is normalized by ASCII-lowercasing it and collapsing every
//! internal run of ASCII spaces (`0x20`) to one space. The whole normalized
//! cell MUST then equal exactly one synonym in the closed table. Partial
//! matches, extra words, negations, punctuation, and unsupported values (for
//! example `"critical"`) fail closed.

use keel_core::oscal::{
    AssessmentMethod, ControlOrigination, FindingStatus, ImplementationStatus, PoamStatus,
    RiskLevel,
};

/// Normalizes an enum source cell: ASCII lowercase plus single-space collapse.
///
/// Leading and trailing ASCII spaces are dropped. No other character is changed.
#[must_use]
pub fn normalize_enum_cell(cell: &str) -> String {
    let mut out = String::with_capacity(cell.len());
    let mut pending_space = false;
    for ch in cell.chars() {
        if ch == ' ' {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

/// One closed enumeration with a source synonym table and a canonical form.
pub trait ClosedOscalEnum: Sized + Copy + 'static {
    /// Closed `(synonym, value)` table. Synonyms are normalized lowercase.
    const SYNONYMS: &'static [(&'static str, Self)];
    /// Every variant, in declaration order.
    const ALL: &'static [Self];

    /// Canonical OSCAL 1.1.2 wire value.
    fn canonical(self) -> &'static str;

    /// Parses an entire source cell. Exact count == 1 synonym match is required.
    #[must_use]
    fn parse_source(cell: &str) -> Option<Self> {
        let norm = normalize_enum_cell(cell);
        let mut found: Option<Self> = None;
        let mut count: u8 = 0;
        for (synonym, value) in Self::SYNONYMS {
            if *synonym == norm {
                found = Some(*value);
                count = count.saturating_add(1);
            }
        }
        if count == 1 {
            found
        } else {
            None
        }
    }

    /// Parses an exact canonical wire value (case-sensitive).
    #[must_use]
    fn parse_canonical(value: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|v| v.canonical() == value)
    }
}

impl ClosedOscalEnum for ImplementationStatus {
    const SYNONYMS: &'static [(&'static str, Self)] = &[
        ("implemented", Self::Implemented),
        ("fully implemented", Self::Implemented),
        ("partially implemented", Self::PartiallyImplemented),
        ("partially-implemented", Self::PartiallyImplemented),
        ("partial", Self::PartiallyImplemented),
        ("planned", Self::Planned),
        ("planned implementation", Self::Planned),
        ("alternative", Self::Alternative),
        ("alternative implementation", Self::Alternative),
        ("not applicable", Self::NotApplicable),
        ("not-applicable", Self::NotApplicable),
        ("n/a", Self::NotApplicable),
    ];
    const ALL: &'static [Self] = &[
        Self::Implemented,
        Self::PartiallyImplemented,
        Self::Planned,
        Self::Alternative,
        Self::NotApplicable,
    ];

    fn canonical(self) -> &'static str {
        self.as_str()
    }
}

impl ClosedOscalEnum for ControlOrigination {
    const SYNONYMS: &'static [(&'static str, Self)] = &[
        ("service provider corporate", Self::SpCorporate),
        ("sp-corporate", Self::SpCorporate),
        ("sp corporate", Self::SpCorporate),
        ("service provider system specific", Self::SpSystem),
        ("sp-system", Self::SpSystem),
        ("sp system specific", Self::SpSystem),
        ("system-specific", Self::SpSystem),
        ("system specific", Self::SpSystem),
        ("configured by customer", Self::CustomerConfigured),
        ("customer-configured", Self::CustomerConfigured),
        ("customer configured", Self::CustomerConfigured),
        ("provided by customer", Self::CustomerProvided),
        ("customer-provided", Self::CustomerProvided),
        ("customer provided", Self::CustomerProvided),
        ("inherited", Self::Inherited),
        ("sp-inherited", Self::Inherited),
        ("inherited from infrastructure", Self::Inherited),
    ];
    const ALL: &'static [Self] = &[
        Self::SpCorporate,
        Self::SpSystem,
        Self::CustomerConfigured,
        Self::CustomerProvided,
        Self::Inherited,
    ];

    fn canonical(self) -> &'static str {
        self.as_str()
    }
}

impl ClosedOscalEnum for RiskLevel {
    const SYNONYMS: &'static [(&'static str, Self)] = &[
        ("low", Self::Low),
        ("low risk", Self::Low),
        ("moderate", Self::Moderate),
        ("moderate risk", Self::Moderate),
        ("medium", Self::Moderate),
        ("medium risk", Self::Moderate),
        ("high", Self::High),
        ("high risk", Self::High),
    ];
    const ALL: &'static [Self] = &[Self::Low, Self::Moderate, Self::High];

    fn canonical(self) -> &'static str {
        self.as_str()
    }
}

impl ClosedOscalEnum for PoamStatus {
    const SYNONYMS: &'static [(&'static str, Self)] = &[
        ("open", Self::Open),
        ("investigating", Self::Investigating),
        ("remediating", Self::Remediating),
        ("in progress", Self::Remediating),
        ("deviation requested", Self::DeviationRequested),
        ("deviation-requested", Self::DeviationRequested),
        ("deviation approved", Self::DeviationApproved),
        ("deviation-approved", Self::DeviationApproved),
        ("closed", Self::Closed),
        ("remediated", Self::Closed),
        ("completed", Self::Closed),
    ];
    const ALL: &'static [Self] = &[
        Self::Open,
        Self::Investigating,
        Self::Remediating,
        Self::DeviationRequested,
        Self::DeviationApproved,
        Self::Closed,
    ];

    fn canonical(self) -> &'static str {
        self.as_str()
    }
}

impl ClosedOscalEnum for FindingStatus {
    const SYNONYMS: &'static [(&'static str, Self)] = &[
        ("satisfied", Self::Satisfied),
        ("pass", Self::Satisfied),
        ("passed", Self::Satisfied),
        ("met", Self::Satisfied),
        ("not satisfied", Self::NotSatisfied),
        ("not-satisfied", Self::NotSatisfied),
        ("other than satisfied", Self::NotSatisfied),
        ("fail", Self::NotSatisfied),
        ("failed", Self::NotSatisfied),
        ("not met", Self::NotSatisfied),
    ];
    const ALL: &'static [Self] = &[Self::Satisfied, Self::NotSatisfied];

    fn canonical(self) -> &'static str {
        self.as_str()
    }
}

impl ClosedOscalEnum for AssessmentMethod {
    const SYNONYMS: &'static [(&'static str, Self)] = &[
        ("examine", Self::Examine),
        ("document review", Self::Examine),
        ("interview", Self::Interview),
        ("personnel interview", Self::Interview),
        ("test", Self::Test),
        ("technical test", Self::Test),
        ("automated test", Self::Test),
    ];
    const ALL: &'static [Self] = &[Self::Examine, Self::Interview, Self::Test];

    fn canonical(self) -> &'static str {
        self.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synonyms_unique<E: ClosedOscalEnum>() -> bool {
        let mut seen = std::collections::BTreeSet::new();
        E::SYNONYMS.iter().all(|(s, _)| seen.insert(*s))
    }

    #[test]
    fn synonym_tables_are_unique_and_normalized() {
        assert!(synonyms_unique::<ImplementationStatus>());
        assert!(synonyms_unique::<ControlOrigination>());
        assert!(synonyms_unique::<RiskLevel>());
        assert!(synonyms_unique::<PoamStatus>());
        assert!(synonyms_unique::<FindingStatus>());
        assert!(synonyms_unique::<AssessmentMethod>());
        for (s, _) in ImplementationStatus::SYNONYMS {
            assert_eq!(normalize_enum_cell(s), *s);
        }
    }

    #[test]
    fn normalization_collapses_spaces_and_lowercases_ascii_only() {
        assert_eq!(
            normalize_enum_cell("  Other   Than  Satisfied "),
            "other than satisfied"
        );
        assert_eq!(normalize_enum_cell("IN PROGRESS"), "in progress");
        assert_eq!(normalize_enum_cell("ÉXAMINE"), "Éxamine");
    }

    #[test]
    fn entire_cell_matches() {
        assert_eq!(
            FindingStatus::parse_source("Other Than Satisfied"),
            Some(FindingStatus::NotSatisfied)
        );
        assert_eq!(
            FindingStatus::parse_source("Not  Met"),
            Some(FindingStatus::NotSatisfied)
        );
        assert_eq!(
            ImplementationStatus::parse_source("Partially Implemented"),
            Some(ImplementationStatus::PartiallyImplemented)
        );
        assert_eq!(
            ImplementationStatus::parse_source("N/A"),
            Some(ImplementationStatus::NotApplicable)
        );
        assert_eq!(
            ControlOrigination::parse_source("Service Provider System Specific"),
            Some(ControlOrigination::SpSystem)
        );
        assert_eq!(
            RiskLevel::parse_source("Medium Risk"),
            Some(RiskLevel::Moderate)
        );
        assert_eq!(
            PoamStatus::parse_source("In Progress"),
            Some(PoamStatus::Remediating)
        );
        assert_eq!(
            AssessmentMethod::parse_source("Automated Test"),
            Some(AssessmentMethod::Test)
        );
    }

    #[test]
    fn partial_negated_and_unsupported_cells_fail_closed() {
        for cell in [
            "not implemented",
            "implemented partially",
            "fully implemented except ac-2",
            "implemented.",
            "\"implemented\"",
            "partially",
            "",
        ] {
            assert_eq!(ImplementationStatus::parse_source(cell), None, "{cell}");
        }
        for cell in [
            "critical",
            "very high",
            "high-risk",
            "severe",
            "low/moderate",
        ] {
            assert_eq!(RiskLevel::parse_source(cell), None, "{cell}");
        }
        for cell in [
            "not fully satisfied",
            "satisfied?",
            "partially satisfied",
            "unsatisfied",
        ] {
            assert_eq!(FindingStatus::parse_source(cell), None, "{cell}");
        }
        for cell in ["not closed", "reopened", "closed-pending"] {
            assert_eq!(PoamStatus::parse_source(cell), None, "{cell}");
        }
        for cell in ["examined", "test and interview"] {
            assert_eq!(AssessmentMethod::parse_source(cell), None, "{cell}");
        }
    }

    #[test]
    fn canonical_parsing_is_exact() {
        assert_eq!(
            AssessmentMethod::parse_canonical("EXAMINE"),
            Some(AssessmentMethod::Examine)
        );
        assert_eq!(AssessmentMethod::parse_canonical("examine"), None);
        assert_eq!(
            PoamStatus::parse_canonical("deviation-approved"),
            Some(PoamStatus::DeviationApproved)
        );
        assert_eq!(PoamStatus::parse_canonical("in progress"), None);
        assert_eq!(RiskLevel::parse_canonical("critical"), None);
        for v in ControlOrigination::ALL {
            assert_eq!(ControlOrigination::parse_canonical(v.canonical()), Some(*v));
        }
    }
}
