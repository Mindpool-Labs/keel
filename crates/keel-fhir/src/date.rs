//! Proleptic Gregorian date and strict UTC timestamp grammars (Spec 03 §4.2).
//!
//! `GroundedDate` source forms (canonical output `YYYY-MM-DD`):
//! 1. ISO `^\d{4}-\d{2}-\d{2}$`.
//! 2. `Month D, YYYY` (comma mandatory) and `D Month YYYY`, with case-sensitive
//!    English month names (`January`..`December`) or the abbreviations `Jan`,
//!    `Feb`, `Mar`, `Apr`, `Jun`, `Jul`, `Aug`, `Sep`, `Oct`, `Nov`, `Dec`. No
//!    `Sept`. The day matches `([1-9]|[12][0-9]|3[01])` (no leading zero).
//!
//! `GroundedUtcTimestamp` accepts ONLY `^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$`.
//!
//! Every date lies in `1900..=2100` with leap years
//! `year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)`.

use keel_core::fhir::FhirRefuseReasonCode;

type Code = FhirRefuseReasonCode;

/// Validated proleptic Gregorian calendar date in `1900..=2100`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GregorianDate {
    year: u16,
    month: u8,
    day: u8,
}

impl GregorianDate {
    /// Builds a validated date, rejecting years outside `1900..=2100` and invalid days.
    #[must_use]
    pub const fn new(year: u16, month: u8, day: u8) -> Option<Self> {
        if year < 1900 || year > 2100 || month < 1 || month > 12 {
            return None;
        }
        if day == 0 || day > days_in_month(year, month) {
            return None;
        }
        Some(Self { year, month, day })
    }

    #[must_use]
    pub const fn year(self) -> u16 {
        self.year
    }

    #[must_use]
    pub const fn month(self) -> u8 {
        self.month
    }

    #[must_use]
    pub const fn day(self) -> u8 {
        self.day
    }

    /// Formats as canonical `YYYY-MM-DD`.
    #[must_use]
    pub fn to_iso_string(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

/// Validated UTC timestamp with second precision and a literal `Z` designator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UtcTimestamp {
    date: GregorianDate,
    hour: u8,
    minute: u8,
    second: u8,
}

impl UtcTimestamp {
    #[must_use]
    pub const fn date(self) -> GregorianDate {
        self.date
    }

    /// Formats as canonical `YYYY-MM-DDTHH:MM:SSZ`.
    #[must_use]
    pub fn to_iso_string(self) -> String {
        format!(
            "{}T{:02}:{:02}:{:02}Z",
            self.date.to_iso_string(),
            self.hour,
            self.minute,
            self.second
        )
    }
}

/// Returns `true` for proleptic Gregorian leap years.
#[must_use]
pub const fn is_leap_year(year: u16) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// Returns the number of days in `month` of `year` (`0` for an invalid month).
#[must_use]
pub const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parses exactly `len` ASCII digits into a `u16` with checked arithmetic.
fn digits_exact(s: &str, len: usize) -> Option<u16> {
    if s.len() != len {
        return None;
    }
    let mut acc: u16 = 0;
    for b in s.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc
            .checked_mul(10)?
            .checked_add(u16::from(b.wrapping_sub(b'0')))?;
    }
    Some(acc)
}

fn u8_exact(s: &str, len: usize) -> Option<u8> {
    digits_exact(s, len).and_then(|v| u8::try_from(v).ok())
}

/// Day token `([1-9]|[12][0-9]|3[01])`.
fn parse_day_token(s: &str) -> Option<u8> {
    let first = *s.as_bytes().first()?;
    if first == b'0' || s.is_empty() || s.len() > 2 {
        return None;
    }
    let value = u8_exact(s, s.len())?;
    (1..=31).contains(&value).then_some(value)
}

/// Exact case-sensitive English month name or permitted abbreviation.
fn parse_month_token(s: &str) -> Option<u8> {
    Some(match s {
        "January" | "Jan" => 1,
        "February" | "Feb" => 2,
        "March" | "Mar" => 3,
        "April" | "Apr" => 4,
        "May" => 5,
        "June" | "Jun" => 6,
        "July" | "Jul" => 7,
        "August" | "Aug" => 8,
        "September" | "Sep" => 9,
        "October" | "Oct" => 10,
        "November" | "Nov" => 11,
        "December" | "Dec" => 12,
        _ => return None,
    })
}

/// Parses canonical ISO `YYYY-MM-DD` only.
#[must_use]
pub fn parse_canonical_date(s: &str) -> Option<GregorianDate> {
    if s.len() != 10 {
        return None;
    }
    let mut parts = s.split('-');
    let (y, m, d) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    GregorianDate::new(digits_exact(y, 4)?, u8_exact(m, 2)?, u8_exact(d, 2)?)
}

/// Parses `Month D, YYYY`.
fn parse_month_first(s: &str) -> Option<GregorianDate> {
    let (month, rest) = s.split_once(' ')?;
    let (day, year) = rest.split_once(", ")?;
    GregorianDate::new(
        digits_exact(year, 4)?,
        parse_month_token(month)?,
        parse_day_token(day)?,
    )
}

/// Parses `D Month YYYY`.
fn parse_day_first(s: &str) -> Option<GregorianDate> {
    let mut parts = s.split(' ');
    let (day, month, year) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    GregorianDate::new(
        digits_exact(year, 4)?,
        parse_month_token(month)?,
        parse_day_token(day)?,
    )
}

/// Parses a `GroundedDate` source cell in any permitted form.
#[must_use]
pub fn parse_grounded_date(cell: &str) -> Option<GregorianDate> {
    parse_canonical_date(cell)
        .or_else(|| parse_month_first(cell))
        .or_else(|| parse_day_first(cell))
}

/// Parses the strict `YYYY-MM-DDTHH:MM:SSZ` UTC timestamp form.
#[must_use]
pub fn parse_utc_timestamp(cell: &str) -> Option<UtcTimestamp> {
    if cell.len() != 20 {
        return None;
    }
    let date_part = cell.get(..10)?;
    let rest = cell.get(10..)?;
    let time = rest.strip_prefix('T')?.strip_suffix('Z')?;
    let mut parts = time.split(':');
    let (h, m, s) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let date = parse_canonical_date(date_part)?;
    let hour = u8_exact(h, 2)?;
    let minute = u8_exact(m, 2)?;
    let second = u8_exact(s, 2)?;
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some(UtcTimestamp {
        date,
        hour,
        minute,
        second,
    })
}

/// Checks `earlier <= later`.
///
/// # Errors
///
/// Returns `date_order_invalid` when `earlier > later`.
pub fn check_date_order(earlier: GregorianDate, later: GregorianDate) -> Result<(), Code> {
    if earlier > later {
        return Err(Code::DateOrderInvalid);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iso(s: &str) -> Option<String> {
        parse_grounded_date(s).map(GregorianDate::to_iso_string)
    }

    #[test]
    fn iso_and_english_forms() {
        assert_eq!(iso("2026-03-04").as_deref(), Some("2026-03-04"));
        assert_eq!(iso("March 4, 2026").as_deref(), Some("2026-03-04"));
        assert_eq!(iso("Mar 4, 2026").as_deref(), Some("2026-03-04"));
        assert_eq!(iso("4 March 2026").as_deref(), Some("2026-03-04"));
        assert_eq!(iso("31 Dec 2100").as_deref(), Some("2100-12-31"));
        assert_eq!(iso("May 31, 1900").as_deref(), Some("1900-05-31"));
        assert_eq!(iso("29 February 2000").as_deref(), Some("2000-02-29"));
        for bad in [
            "march 4, 2026",
            "MARCH 4, 2026",
            "Sept 4, 2026",
            "March 4 2026",
            "March 04, 2026",
            "04 March 2026",
            "March  4, 2026",
            "4 March, 2026",
            "March 4, 26",
            "03/04/2026",
            "04.03.2026",
            "2026/03/04",
            "2026-3-04",
            "2026-02-29",
            "1900-02-29",
            "29 Feb 2100",
            "1899-12-31",
            "2101-01-01",
            "March 32, 2026",
            "April 31, 2026",
            "0 March 2026",
            " 2026-03-04",
            "2026-03-04 ",
            "",
        ] {
            assert_eq!(iso(bad), None, "{bad:?}");
        }
        assert!(is_leap_year(2000) && is_leap_year(2024));
        assert!(!is_leap_year(1900) && !is_leap_year(2100) && !is_leap_year(2023));
    }

    #[test]
    fn strict_utc_timestamp() {
        let ok = parse_utc_timestamp("2026-01-15T08:30:00Z").map(UtcTimestamp::to_iso_string);
        assert_eq!(ok.as_deref(), Some("2026-01-15T08:30:00Z"));
        assert!(parse_utc_timestamp("2000-02-29T23:59:59Z").is_some());
        for bad in [
            "2026-01-15T24:00:00Z",
            "2026-01-15T08:60:00Z",
            "2026-01-15T08:30:60Z",
            "2026-01-15 08:30:00Z",
            "2026-01-15T08:30:00",
            "2026-01-15T08:30:00+00:00",
            "2026-01-15T08:30Z",
            "2026-01-15t08:30:00z",
            "2026-02-30T08:30:00Z",
            "2026-01-15T8:30:00Z",
            "2026-01-15T08:30:00.0Z",
        ] {
            assert!(parse_utc_timestamp(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn temporal_order() {
        let a = GregorianDate::new(2026, 1, 1);
        let b = GregorianDate::new(2026, 1, 2);
        assert!(a.is_some() && b.is_some());
        if let (Some(a), Some(b)) = (a, b) {
            assert_eq!(check_date_order(a, b), Ok(()));
            assert_eq!(check_date_order(a, a), Ok(()));
            assert_eq!(check_date_order(b, a), Err(Code::DateOrderInvalid));
        }
    }
}
