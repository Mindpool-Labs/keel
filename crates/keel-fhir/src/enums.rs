//! Closed FHIR R4 enumerations, timing grammars, and fixed-prefix identifiers (Spec 03 §4.2, §4.3).
//!
//! Every enum cell is matched as a whole: the parsed cell is ASCII-lowercased,
//! internal runs of ASCII spaces collapse to one space, and exactly one table
//! entry MUST match. There is no substring, prefix, or fuzzy matching.

use keel_core::fhir::FhirRefuseReasonCode;

type Code = FhirRefuseReasonCode;

/// ASCII-lowercases `cell`, trims ASCII spaces, and collapses internal space runs.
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

/// Returns the single table entry whose alias equals the normalized cell.
fn lookup_unique<T: Copy>(table: &[(&str, T)], cell: &str) -> Option<T> {
    let normalized = normalize_enum_cell(cell);
    let mut hits = table.iter().filter(|(alias, _)| *alias == normalized);
    let first = hits.next()?;
    if hits.next().is_some() {
        return None;
    }
    Some(first.1)
}

macro_rules! closed_enum {
    (
        $(#[$meta:meta])*
        $name:ident, $table:ident {
            $($variant:ident => $canonical:literal [$($alias:literal),+]),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $($variant),+
        }

        const $table: &[(&str, $name)] = &[
            $($(($alias, $name::$variant)),+),+
        ];

        impl $name {
            /// Canonical FHIR code emitted in extractions and bundles.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $canonical),+
                }
            }

            /// Whole-cell match after normalization (exact count == 1).
            #[must_use]
            pub fn parse_cell(cell: &str) -> Option<Self> {
                lookup_unique($table, cell)
            }

            /// Exact canonical spelling only.
            #[must_use]
            pub fn parse_canonical(value: &str) -> Option<Self> {
                [$(Self::$variant),+].into_iter().find(|v| v.as_str() == value)
            }
        }
    };
}

closed_enum! {
    /// `Observation.status` (`cancelled`, `entered-in-error`, `unknown` are refused).
    ObservationStatus, OBSERVATION_STATUS_TABLE {
        Final => "final" ["final"],
        Preliminary => "preliminary" ["preliminary", "prelim"],
        Amended => "amended" ["amended"],
        Corrected => "corrected" ["corrected"],
    }
}

closed_enum! {
    /// HL7 `v3-ObservationInterpretation` subset.
    InterpretationFlag, INTERPRETATION_FLAG_TABLE {
        Normal => "N" ["n", "normal"],
        High => "H" ["h", "high"],
        Low => "L" ["l", "low"],
    }
}

closed_enum! {
    /// `MedicationRequest.status` (`cancelled`, `entered-in-error`, `stopped`, `unknown` refused).
    OrderStatus, ORDER_STATUS_TABLE {
        Active => "active" ["active"],
        OnHold => "on-hold" ["on-hold", "on hold"],
        Completed => "completed" ["completed", "complete"],
        Draft => "draft" ["draft"],
    }
}

closed_enum! {
    /// `MedicationRequest.intent` subset.
    OrderIntent, ORDER_INTENT_TABLE {
        Order => "order" ["order"],
        Plan => "plan" ["plan"],
        Proposal => "proposal" ["proposal"],
    }
}

closed_enum! {
    /// HL7 CC0 `v3-RouteOfAdministration` subset.
    ///
    /// Generic `inh`, `inhalation`, and `inhaled` are deliberately absent so an
    /// ambiguous nasal or nebulized route cannot map to `IPINHL`.
    Route, ROUTE_TABLE {
        Oral => "PO" ["po", "oral", "by mouth"],
        Intravenous => "IV" ["iv", "intravenous", "iv infusion"],
        Subcutaneous => "SQ" ["sq", "sc", "subcutaneous"],
        Intramuscular => "IM" ["im", "intramuscular"],
        OralInhalation => "IPINHL" ["ipinhl", "oral inhalation"],
        Topical => "TOPICAL" ["topical", "top"],
    }
}

closed_enum! {
    /// HL7 `condition-clinical`.
    ClinicalStatus, CLINICAL_STATUS_TABLE {
        Active => "active" ["active"],
        Recurrence => "recurrence" ["recurrence"],
        Relapse => "relapse" ["relapse"],
        Inactive => "inactive" ["inactive"],
        Remission => "remission" ["remission"],
        Resolved => "resolved" ["resolved"],
    }
}

closed_enum! {
    /// HL7 `condition-ver-status` without `entered-in-error`.
    VerificationStatus, VERIFICATION_STATUS_TABLE {
        Unconfirmed => "unconfirmed" ["unconfirmed"],
        Provisional => "provisional" ["provisional"],
        Differential => "differential" ["differential"],
        Confirmed => "confirmed" ["confirmed"],
        Refuted => "refuted" ["refuted"],
    }
}

impl VerificationStatus {
    /// Parses a verification-status cell.
    ///
    /// # Errors
    ///
    /// Returns `entered_in_error_status` for `entered-in-error`, else
    /// `invalid_enum` for any non-member.
    pub fn parse_verification_cell(cell: &str) -> Result<Self, Code> {
        if normalize_enum_cell(cell) == "entered-in-error" {
            return Err(Code::EnteredInErrorStatus);
        }
        Self::parse_cell(cell).ok_or(Code::InvalidEnum)
    }
}

impl ClinicalStatus {
    /// Keel-local rule: `refuted` requires `inactive` or `resolved`.
    ///
    /// # Errors
    ///
    /// Returns `clinical_status_conflict` when the pair violates the rule.
    pub fn check_against(self, verification: VerificationStatus) -> Result<(), Code> {
        if verification == VerificationStatus::Refuted
            && !matches!(self, Self::Inactive | Self::Resolved)
        {
            return Err(Code::ClinicalStatusConflict);
        }
        Ok(())
    }
}

impl Route {
    /// Returns `true` when this route's canonical code is in `allowed`.
    #[must_use]
    pub fn is_allowed_in(self, allowed: &[&str]) -> bool {
        allowed.contains(&self.as_str())
    }
}

// ---------------------------------------------------------------------------
// Timing: frequency and period
// ---------------------------------------------------------------------------

/// Parses the exact frequency cell `^[1-6]$`.
#[must_use]
pub fn parse_frequency_cell(cell: &str) -> Option<u8> {
    match cell.as_bytes() {
        [b @ b'1'..=b'6'] => Some(b.wrapping_sub(b'0')),
        _ => None,
    }
}

/// Canonical `Timing.repeat.periodUnit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PeriodUnit {
    Hour,
    Day,
    Week,
}

impl PeriodUnit {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hour => "h",
            Self::Day => "d",
            Self::Week => "wk",
        }
    }

    /// Hours per unit (`1`, `24`, `168`).
    #[must_use]
    pub const fn hours(self) -> i128 {
        match self {
            Self::Hour => 1,
            Self::Day => 24,
            Self::Week => 168,
        }
    }

    fn parse_alias(token: &str) -> Option<Self> {
        Some(match token.to_ascii_lowercase().as_str() {
            "h" | "hr" | "hrs" | "hour" | "hours" => Self::Hour,
            "d" | "day" | "days" => Self::Day,
            "wk" | "week" | "weeks" => Self::Week,
            _ => return None,
        })
    }
}

/// A validated single-cell timing period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TimingPeriod {
    value: u8,
    unit: PeriodUnit,
}

impl TimingPeriod {
    /// Builds a period, enforcing `h ∈ {4, 6, 8, 12, 24}`, `d ∈ 1..=7`, `wk ∈ 1..=4`.
    #[must_use]
    pub const fn new(value: u8, unit: PeriodUnit) -> Option<Self> {
        let ok = match unit {
            PeriodUnit::Hour => matches!(value, 4 | 6 | 8 | 12 | 24),
            PeriodUnit::Day => value >= 1 && value <= 7,
            PeriodUnit::Week => value >= 1 && value <= 4,
        };
        if ok {
            Some(Self { value, unit })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn value(self) -> u8 {
        self.value
    }

    #[must_use]
    pub const fn unit(self) -> PeriodUnit {
        self.unit
    }

    /// Canonical extraction value `"{value} {unit}"`.
    #[must_use]
    pub fn canonical(self) -> String {
        format!("{} {}", self.value, self.unit.as_str())
    }
}

/// Parses `^([1-9][0-9]?) (h|hr|hrs|hour|hours|d|day|days|wk|week|weeks)$`
/// (case-insensitive unit) and enforces the allowed `(value, unit)` set.
#[must_use]
pub fn parse_period_cell(cell: &str) -> Option<TimingPeriod> {
    let (num, unit) = cell.split_once(' ')?;
    let value = match num.as_bytes() {
        [a @ b'1'..=b'9'] => a.wrapping_sub(b'0'),
        [a @ b'1'..=b'9', b @ b'0'..=b'9'] => a
            .wrapping_sub(b'0')
            .checked_mul(10)?
            .checked_add(b.wrapping_sub(b'0'))?,
        _ => return None,
    };
    TimingPeriod::new(value, PeriodUnit::parse_alias(unit)?)
}

/// Parses an exact canonical period value (`"8 h"`, `"1 d"`, `"2 wk"`).
#[must_use]
pub fn parse_canonical_period(value: &str) -> Option<TimingPeriod> {
    parse_period_cell(value).filter(|p| p.canonical() == value)
}

// ---------------------------------------------------------------------------
// Fixed-prefix digits-only identifiers
// ---------------------------------------------------------------------------

fn is_prefixed_digits(s: &str, prefix: &str) -> bool {
    s.strip_prefix(prefix)
        .is_some_and(|d| (6..=16).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit()))
}

/// Parses `^(Patient/)?PT-[0-9]{6,16}$` and returns canonical `Patient/PT-<digits>`.
#[must_use]
pub fn parse_patient_ref(cell: &str) -> Option<String> {
    let bare = cell.strip_prefix("Patient/").unwrap_or(cell);
    is_prefixed_digits(bare, "PT-").then(|| format!("Patient/{bare}"))
}

/// `^PNL-[0-9]{6,16}$`.
#[must_use]
pub fn is_valid_panel_id(s: &str) -> bool {
    is_prefixed_digits(s, "PNL-")
}

/// `^ORD-[0-9]{6,16}$`.
#[must_use]
pub fn is_valid_order_id(s: &str) -> bool {
    is_prefixed_digits(s, "ORD-")
}

/// `^LST-[0-9]{6,16}$`.
#[must_use]
pub fn is_valid_list_id(s: &str) -> bool {
    is_prefixed_digits(s, "LST-")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_cell_enum_matching() {
        assert_eq!(
            ObservationStatus::parse_cell("Prelim"),
            Some(ObservationStatus::Preliminary)
        );
        assert_eq!(ObservationStatus::parse_cell("cancelled"), None);
        assert_eq!(ObservationStatus::parse_cell("entered-in-error"), None);
        assert_eq!(ObservationStatus::parse_cell("unknown"), None);
        assert_eq!(ObservationStatus::parse_cell("finalized"), None);
        assert_eq!(
            InterpretationFlag::parse_cell("HIGH").map(InterpretationFlag::as_str),
            Some("H")
        );
        assert_eq!(InterpretationFlag::parse_cell("X"), None);
        assert_eq!(InterpretationFlag::parse_cell("HH"), None);
        assert_eq!(
            OrderStatus::parse_cell("On   Hold").map(OrderStatus::as_str),
            Some("on-hold")
        );
        for refused in ["cancelled", "entered-in-error", "stopped", "unknown"] {
            assert_eq!(OrderStatus::parse_cell(refused), None);
        }
        assert_eq!(OrderIntent::parse_cell("Plan"), Some(OrderIntent::Plan));
        assert_eq!(OrderIntent::parse_cell("original-order"), None);
    }

    #[test]
    fn route_codes_and_generic_inhalation_refused() {
        for (cell, want) in [
            ("SQ", "SQ"),
            ("sc", "SQ"),
            ("Subcutaneous", "SQ"),
            ("IPINHL", "IPINHL"),
            ("Oral Inhalation", "IPINHL"),
            ("topical", "TOPICAL"),
            ("Top", "TOPICAL"),
            ("By  Mouth", "PO"),
            ("IV Infusion", "IV"),
            ("IM", "IM"),
        ] {
            assert_eq!(Route::parse_cell(cell).map(Route::as_str), Some(want));
        }
        for bad in [
            "inh",
            "inhalation",
            "Inhaled",
            "nasal",
            "oral inhaled",
            "p.o.",
        ] {
            assert_eq!(Route::parse_cell(bad), None, "{bad}");
        }
    }

    #[test]
    fn verification_and_clinical_rules() {
        assert_eq!(
            VerificationStatus::parse_verification_cell("Entered-In-Error"),
            Err(Code::EnteredInErrorStatus)
        );
        assert_eq!(
            VerificationStatus::parse_verification_cell("entered in error"),
            Err(Code::InvalidEnum)
        );
        assert_eq!(
            VerificationStatus::parse_verification_cell("Refuted"),
            Ok(VerificationStatus::Refuted)
        );
        assert_eq!(
            ClinicalStatus::Active.check_against(VerificationStatus::Refuted),
            Err(Code::ClinicalStatusConflict)
        );
        assert_eq!(
            ClinicalStatus::Resolved.check_against(VerificationStatus::Refuted),
            Ok(())
        );
        assert_eq!(
            ClinicalStatus::Active.check_against(VerificationStatus::Confirmed),
            Ok(())
        );
    }

    #[test]
    fn frequency_and_period() {
        assert_eq!(parse_frequency_cell("1"), Some(1));
        assert_eq!(parse_frequency_cell("6"), Some(6));
        for bad in ["0", "7", "9", "01", "1.0", " 1", "", "two"] {
            assert_eq!(parse_frequency_cell(bad), None, "{bad}");
        }
        for (cell, want) in [
            ("8 h", "8 h"),
            ("24 Hours", "24 h"),
            ("4 hrs", "4 h"),
            ("1 d", "1 d"),
            ("7 days", "7 d"),
            ("1 Week", "1 wk"),
            ("4 wk", "4 wk"),
        ] {
            assert_eq!(
                parse_period_cell(cell)
                    .map(TimingPeriod::canonical)
                    .as_deref(),
                Some(want)
            );
        }
        for bad in [
            "5 h", "2 h", "48 h", "8 d", "0 d", "5 wk", "1  d", "1d", "01 d", "1 month", "1 dd",
            "100 h",
        ] {
            assert_eq!(parse_period_cell(bad), None, "{bad}");
        }
        assert!(parse_canonical_period("1 d").is_some());
        assert!(parse_canonical_period("1 day").is_none());
    }

    #[test]
    fn fixed_prefix_identifiers() {
        assert_eq!(
            parse_patient_ref("PT-123456").as_deref(),
            Some("Patient/PT-123456")
        );
        assert_eq!(
            parse_patient_ref("Patient/PT-1234567890123456").as_deref(),
            Some("Patient/PT-1234567890123456")
        );
        for bad in [
            "PT-12345",
            "PT-12345678901234567",
            "PT-JOHNSMITH",
            "SMITH-19580312",
            "patient/PT-123456",
            "Patient/Patient/PT-123456",
            "pt-123456",
            "PT-12345a",
            "Patient/ PT-123456",
        ] {
            assert_eq!(parse_patient_ref(bad), None, "{bad}");
        }
        assert!(is_valid_panel_id("PNL-7049182635"));
        assert!(!is_valid_panel_id("PNL-70491"));
        assert!(!is_valid_panel_id("SMITH-19580312"));
        assert!(is_valid_order_id("ORD-000001"));
        assert!(!is_valid_order_id("ORD-00000A"));
        assert!(is_valid_list_id("LST-123456"));
        assert!(!is_valid_list_id("LST123456"));
    }
}
