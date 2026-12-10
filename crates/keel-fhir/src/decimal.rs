//! Zero-float fixed-point decimal checks (Spec 03 §4.2, §4.4).
//!
//! [`FhirDecimal`] (re-exported from `keel_core::fhir`) stores a private
//! `{ scaled: i128, lexeme: String }`. Every comparison here runs on the
//! `scaled` value (`SCALE = 10_000`) with checked `i128` arithmetic. There is
//! no division and no floating-point conversion anywhere.

use keel_core::fhir::FhirRefuseReasonCode;
pub use keel_core::fhir::{FhirDecimal, FhirDecimalError, FHIR_DECIMAL_SCALE};

use crate::enums::{InterpretationFlag, TimingPeriod};
use crate::terminology_data::{LoincEntry, RxNormEntry};

type Code = FhirRefuseReasonCode;

/// Hours in the nominal daily window.
const HOURS_PER_DAY: i128 = 24;

/// Parses a decimal cell under `^(0|[1-9][0-9]{0,6})(\.[0-9]{1,4})?$`.
///
/// # Errors
///
/// Returns `invalid_decimal` on any grammar violation or overflow.
pub fn parse_decimal_cell(cell: &str) -> Result<FhirDecimal, Code> {
    FhirDecimal::parse_str(cell).map_err(|_| Code::InvalidDecimal)
}

/// Checks `min_plausible <= ref_low < ref_high <= max_plausible`.
///
/// # Errors
///
/// Returns `reference_range_invalid` when the interval is empty, reversed, or
/// outside the pinned physiological bounds.
pub fn check_reference_range(
    entry: &LoincEntry,
    low: &FhirDecimal,
    high: &FhirDecimal,
) -> Result<(), Code> {
    let (lo, hi) = (low.scaled(), high.scaled());
    if entry.min_scaled_10000 <= lo && lo < hi && hi <= entry.max_scaled_10000 {
        Ok(())
    } else {
        Err(Code::ReferenceRangeInvalid)
    }
}

/// Checks `min_plausible <= value <= max_plausible`.
///
/// # Errors
///
/// Returns `value_out_of_bounds` when the value is outside the pinned bounds.
pub fn check_lab_value_bounds(entry: &LoincEntry, value: &FhirDecimal) -> Result<(), Code> {
    let v = value.scaled();
    if entry.min_scaled_10000 <= v && v <= entry.max_scaled_10000 {
        Ok(())
    } else {
        Err(Code::ValueOutOfBounds)
    }
}

/// Source-interval interpretation: `L` below `ref_low`, `N` inside the closed
/// interval, `H` above `ref_high`.
#[must_use]
pub fn expected_interpretation(
    value: &FhirDecimal,
    low: &FhirDecimal,
    high: &FhirDecimal,
) -> InterpretationFlag {
    let v = value.scaled();
    if v < low.scaled() {
        InterpretationFlag::Low
    } else if v > high.scaled() {
        InterpretationFlag::High
    } else {
        InterpretationFlag::Normal
    }
}

/// Checks the source flag against [`expected_interpretation`].
///
/// # Errors
///
/// Returns `interpretation_mismatch` when the flag disagrees with the interval.
pub fn check_interpretation(
    flag: InterpretationFlag,
    value: &FhirDecimal,
    low: &FhirDecimal,
    high: &FhirDecimal,
) -> Result<(), Code> {
    if expected_interpretation(value, low, high) == flag {
        Ok(())
    } else {
        Err(Code::InterpretationMismatch)
    }
}

/// Checks `dose > 0` and `min_single <= dose <= max_single`.
///
/// # Errors
///
/// Returns `dose_out_of_bounds` when the single dose violates either bound.
pub fn check_single_dose(entry: &RxNormEntry, dose: &FhirDecimal) -> Result<(), Code> {
    let d = dose.scaled();
    if d > 0 && entry.min_single_10000 <= d && d <= entry.max_single_10000 {
        Ok(())
    } else {
        Err(Code::DoseOutOfBounds)
    }
}

/// Nominal daily and single-period dose cap:
/// `dose * frequency * 24 <= max_daily * min(period_hours, 24)`.
///
/// Any checked-arithmetic overflow fails closed as `daily_dose_exceeded`.
///
/// # Errors
///
/// Returns `daily_dose_exceeded` when the cap is violated or overflows.
pub fn check_nominal_daily_dose(
    entry: &RxNormEntry,
    dose: &FhirDecimal,
    frequency: u8,
    period: TimingPeriod,
) -> Result<(), Code> {
    let period_hours = i128::from(period.value())
        .checked_mul(period.unit().hours())
        .ok_or(Code::DailyDoseExceeded)?;
    let window_hours = period_hours.min(HOURS_PER_DAY);
    let lhs = dose
        .scaled()
        .checked_mul(i128::from(frequency))
        .and_then(|v| v.checked_mul(HOURS_PER_DAY))
        .ok_or(Code::DailyDoseExceeded)?;
    let rhs = entry
        .max_daily_10000
        .checked_mul(window_hours)
        .ok_or(Code::DailyDoseExceeded)?;
    if lhs <= rhs {
        Ok(())
    } else {
        Err(Code::DailyDoseExceeded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::{parse_period_cell, PeriodUnit};
    use crate::terminology_data::{lookup_loinc, lookup_rxnorm};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn dec(s: &str) -> Result<FhirDecimal, Box<dyn std::error::Error>> {
        parse_decimal_cell(s).map_err(|c| c.as_str().into())
    }

    #[test]
    fn decimal_grammar_and_lexeme_preservation() -> TestResult {
        assert_eq!(dec("12.0")?.lexeme(), "12.0");
        assert_eq!(dec("12.0")?.scaled(), 120_000);
        assert_eq!(dec("13.40")?.lexeme(), "13.40");
        assert_eq!(dec("9999999.9999")?.scaled(), 99_999_999_999);
        for bad in [
            "", "-1", "+1", "01", "1.", ".1", "1.23456", "1e3", "12345678", "1,0", " 1",
        ] {
            assert_eq!(
                parse_decimal_cell(bad),
                Err(Code::InvalidDecimal),
                "{bad:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn lab_range_value_and_flag_boundaries() -> TestResult {
        let hgb = lookup_loinc("718-7").ok_or("missing 718-7")?;
        let lo = dec("12.0")?;
        let hi = dec("17.5")?;
        assert_eq!(check_reference_range(hgb, &lo, &hi), Ok(()));
        assert_eq!(
            check_reference_range(hgb, &hi, &lo),
            Err(Code::ReferenceRangeInvalid)
        );
        assert_eq!(
            check_reference_range(hgb, &lo, &lo),
            Err(Code::ReferenceRangeInvalid)
        );
        assert_eq!(
            check_interpretation(InterpretationFlag::Normal, &lo, &lo, &hi),
            Ok(())
        );
        assert_eq!(
            check_interpretation(InterpretationFlag::Normal, &hi, &lo, &hi),
            Ok(())
        );
        assert_eq!(
            check_interpretation(InterpretationFlag::Low, &dec("11.9999")?, &lo, &hi),
            Ok(())
        );
        assert_eq!(
            check_interpretation(InterpretationFlag::Normal, &dec("11.9999")?, &lo, &hi),
            Err(Code::InterpretationMismatch)
        );
        assert_eq!(
            check_interpretation(InterpretationFlag::High, &dec("17.5001")?, &lo, &hi),
            Ok(())
        );
        let max = FhirDecimal::parse_str("0")?;
        assert_eq!(
            check_lab_value_bounds(hgb, &max),
            Err(Code::ValueOutOfBounds)
        );
        Ok(())
    }

    #[test]
    fn nominal_daily_and_weekly_single_period_cap() -> TestResult {
        // warfarin: max_single 15 mg, max_daily 15 mg.
        let warfarin = lookup_rxnorm("11289").ok_or("missing warfarin")?;
        let five = dec("5")?;
        let one_d = parse_period_cell("1 d").ok_or("period")?;
        let one_wk = parse_period_cell("1 wk").ok_or("period")?;
        let eight_h = parse_period_cell("8 h").ok_or("period")?;
        assert_eq!(check_single_dose(warfarin, &five), Ok(()));
        assert_eq!(check_nominal_daily_dose(warfarin, &five, 3, one_d), Ok(()));
        assert_eq!(
            check_nominal_daily_dose(warfarin, &five, 4, one_d),
            Err(Code::DailyDoseExceeded)
        );
        // Weekly trap: 6 doses of 5 mg per 1 wk -> single-period total 30 mg > 15 mg.
        assert_eq!(
            check_nominal_daily_dose(warfarin, &five, 6, one_wk),
            Err(Code::DailyDoseExceeded)
        );
        assert_eq!(check_nominal_daily_dose(warfarin, &five, 3, one_wk), Ok(()));
        // Sub-daily: 5 mg every 8 h -> 15 mg/day nominal.
        assert_eq!(
            check_nominal_daily_dose(warfarin, &five, 1, eight_h),
            Ok(())
        );
        assert_eq!(
            check_nominal_daily_dose(warfarin, &dec("5.0001")?, 1, eight_h),
            Err(Code::DailyDoseExceeded)
        );
        assert_eq!(
            check_single_dose(warfarin, &dec("15.0001")?),
            Err(Code::DoseOutOfBounds)
        );
        assert_eq!(
            check_single_dose(warfarin, &dec("0")?),
            Err(Code::DoseOutOfBounds)
        );
        assert_eq!(PeriodUnit::Week.hours(), 168);
        Ok(())
    }
}
