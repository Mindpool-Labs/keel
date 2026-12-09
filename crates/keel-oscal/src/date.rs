//! Strict Gregorian date and UTC timestamp grammars for `gov-oscal-v1` (Spec 02 §4.2).
//!
//! Accepted source date formats (`GroundedDate`):
//! 1. ISO `YYYY-MM-DD`
//! 2. English month-name forms (case-insensitive full name or 3-letter abbreviation):
//!    `March 4, 2026`, `Mar 4, 2026`, `4 March 2026`, `4 Mar 2026`.
//!
//! All slash/dot/2-digit numeric dates (`03/04/2026`, `04.03.26`) are rejected.
//!
//! `GroundedUtcTimestamp` accepts ONLY the exact canonical `YYYY-MM-DDTHH:MM:SSZ` form.

/// Validated Gregorian calendar date in `1900..=2100`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GregorianDate {
    pub year: u16,
    pub month: u8,
    pub day: u8,
}

impl GregorianDate {
    /// Builds a validated date, rejecting years outside `1900..=2100` and invalid days.
    #[must_use]
    pub fn new(year: u16, month: u8, day: u8) -> Option<Self> {
        if !(1900..=2100).contains(&year) || !(1..=12).contains(&month) {
            return None;
        }
        if day == 0 || day > days_in_month(year, month) {
            return None;
        }
        Some(Self { year, month, day })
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
    pub date: GregorianDate,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl UtcTimestamp {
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

/// Returns `true` for Gregorian leap years.
#[must_use]
pub const fn is_leap_year(year: u16) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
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

fn parse_ascii_digits_exact(s: &str, len: usize) -> Option<u16> {
    if s.len() != len || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u16>().ok()
}

fn parse_ascii_u8_exact(s: &str, len: usize) -> Option<u8> {
    if s.len() != len || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u8>().ok()
}

fn parse_day_1_or_2(s: &str) -> Option<u8> {
    if s.is_empty() || s.len() > 2 || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u8>().ok()
}

fn parse_english_month(token: &str) -> Option<u8> {
    if token.len() < 3 || token.len() > 9 || !token.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    match token.to_ascii_lowercase().as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

/// Parses a canonical wire date (`YYYY-MM-DD`).
#[must_use]
pub fn parse_canonical_date(input: &str) -> Option<GregorianDate> {
    if input.len() != 10 {
        return None;
    }
    let y_str = input.get(0..4)?;
    let dash1 = input.get(4..5)?;
    let m_str = input.get(5..7)?;
    let dash2 = input.get(7..8)?;
    let d_str = input.get(8..10)?;
    if dash1 != "-" || dash2 != "-" {
        return None;
    }
    let year = parse_ascii_digits_exact(y_str, 4)?;
    let month = parse_ascii_u8_exact(m_str, 2)?;
    let day = parse_ascii_u8_exact(d_str, 2)?;
    GregorianDate::new(year, month, day)
}

/// Parses a source-cell date in one of the accepted Spec 02 §4.2 formats.
#[must_use]
pub fn parse_source_date(input: &str) -> Option<GregorianDate> {
    if !input.is_ascii() {
        return None;
    }
    if let Some(iso) = parse_canonical_date(input) {
        return Some(iso);
    }

    // `March 4, 2026` / `Mar 4, 2026`
    if let Some((left, year_str)) = input.split_once(", ") {
        let (month_str, day_str) = left.split_once(' ')?;
        let month = parse_english_month(month_str)?;
        let day = parse_day_1_or_2(day_str)?;
        let year = parse_ascii_digits_exact(year_str, 4)?;
        return GregorianDate::new(year, month, day);
    }

    // `4 March 2026` / `4 Mar 2026`
    let mut parts = input.split(' ');
    let day_str = parts.next()?;
    let month_str = parts.next()?;
    let year_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let day = parse_day_1_or_2(day_str)?;
    let month = parse_english_month(month_str)?;
    let year = parse_ascii_digits_exact(year_str, 4)?;
    GregorianDate::new(year, month, day)
}

/// Parses the strict canonical UTC timestamp `YYYY-MM-DDTHH:MM:SSZ`.
///
/// This is both the only accepted source form and the canonical wire form.
#[must_use]
pub fn parse_utc_timestamp(input: &str) -> Option<UtcTimestamp> {
    if input.len() != 20 || !input.is_ascii() {
        return None;
    }
    let date = parse_canonical_date(input.get(0..10)?)?;
    if input.get(10..11)? != "T"
        || input.get(13..14)? != ":"
        || input.get(16..17)? != ":"
        || input.get(19..20)? != "Z"
    {
        return None;
    }
    let hour = parse_ascii_u8_exact(input.get(11..13)?, 2)?;
    let minute = parse_ascii_u8_exact(input.get(14..16)?, 2)?;
    let second = parse_ascii_u8_exact(input.get(17..19)?, 2)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn d(y: u16, m: u8, day: u8) -> Option<GregorianDate> {
        GregorianDate::new(y, m, day)
    }

    #[test]
    fn canonical_and_month_name_forms_agree() {
        let want = d(2026, 3, 4);
        assert!(want.is_some());
        for src in [
            "2026-03-04",
            "March 4, 2026",
            "Mar 4, 2026",
            "4 March 2026",
            "4 Mar 2026",
            "MARCH 04, 2026",
            "04 mar 2026",
        ] {
            assert_eq!(parse_source_date(src), want, "{src}");
        }
    }

    #[test]
    fn rejects_numeric_slash_dot_and_malformed_dates() {
        for src in [
            "03/04/2026",
            "2026/03/04",
            "04.03.2026",
            "04.03.26",
            "2026-3-4",
            "26-03-04",
            "March 4 2026",
            "March  4, 2026",
            "Marc 4, 2026",
            "4 March, 2026",
            "4 March 2026 extra",
            "2026-03-04 ",
            " 2026-03-04",
            "２０２６-03-04",
            "",
        ] {
            assert_eq!(parse_source_date(src), None, "{src}");
        }
    }

    #[test]
    fn leap_year_and_range_rules() {
        assert!(parse_canonical_date("2024-02-29").is_some());
        assert!(parse_canonical_date("2000-02-29").is_some());
        assert!(parse_canonical_date("1900-02-29").is_none());
        assert!(parse_canonical_date("2100-02-29").is_none());
        assert!(parse_canonical_date("2026-02-29").is_none());
        assert!(parse_canonical_date("2026-04-31").is_none());
        assert!(parse_canonical_date("1899-12-31").is_none());
        assert!(parse_canonical_date("2101-01-01").is_none());
        assert!(parse_canonical_date("1900-01-01").is_some());
        assert!(parse_canonical_date("2100-12-31").is_some());
        assert!(parse_canonical_date("2026-00-10").is_none());
        assert!(parse_canonical_date("2026-13-10").is_none());
        assert!(parse_canonical_date("2026-01-00").is_none());
        assert!(parse_canonical_date("2026-01-32").is_none());
    }

    #[test]
    fn date_ordering_is_chronological() {
        assert!(d(2026, 1, 31) < d(2026, 2, 1));
        assert!(d(2025, 12, 31) < d(2026, 1, 1));
    }

    #[test]
    fn utc_timestamp_strict_grammar() {
        let ts = parse_utc_timestamp("2026-03-04T23:59:59Z");
        assert_eq!(
            ts.map(UtcTimestamp::to_iso_string).as_deref(),
            Some("2026-03-04T23:59:59Z")
        );
        assert!(parse_utc_timestamp("2026-03-04T00:00:00Z").is_some());
        for src in [
            "2026-03-04T24:00:00Z",
            "2026-03-04T23:60:00Z",
            "2026-03-04T23:59:60Z",
            "2026-03-04T23:59:59z",
            "2026-03-04t23:59:59Z",
            "2026-03-04 23:59:59Z",
            "2026-03-04T23:59:59",
            "2026-03-04T23:59:59+00:00",
            "2026-03-04T23:59:59.000Z",
            "2026-02-30T10:00:00Z",
            "2026-3-04T10:00:00Z",
            "2026-03-04T1:00:00Z",
            "",
        ] {
            assert_eq!(parse_utc_timestamp(src), None, "{src}");
        }
    }
}
