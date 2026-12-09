//! Strict Gregorian date grammar for `finance-extract-v1`.
//!
//! Accepted source formats:
//! 1. ISO `YYYY-MM-DD`
//! 2. English month-name forms (case-insensitive full name or 3-letter abbreviation):
//!    `March 4, 2026`, `Mar 4, 2026`, `4 March 2026`, `4 Mar 2026`.
//!
//! All slash/dot/2-digit numeric dates (`03/04/2026`, `04.03.26`) are rejected.

/// Validated Gregorian calendar date in `1900..=2100`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GregorianDate {
    pub year: u16,
    pub month: u8,
    pub day: u8,
}

impl GregorianDate {
    /// Formats as canonical `YYYY-MM-DD`.
    #[must_use]
    pub fn to_iso_string(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

const fn is_leap_year(year: u16) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

const fn days_in_month(year: u16, month: u8) -> u8 {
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

fn build_date(year: u16, month: u8, day: u8) -> Option<GregorianDate> {
    if !(1900..=2100).contains(&year) {
        return None;
    }
    if !(1..=12).contains(&month) {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day == 0 || day > max_day {
        return None;
    }
    Some(GregorianDate { year, month, day })
}

fn parse_ascii_u16_exact(s: &str, len: usize) -> Option<u16> {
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
    let year = parse_ascii_u16_exact(y_str, 4)?;
    let month = parse_ascii_u8_exact(m_str, 2)?;
    let day = parse_ascii_u8_exact(d_str, 2)?;
    build_date(year, month, day)
}

/// Parses a source-span date in one of the accepted §3.4 formats.
#[must_use]
pub fn parse_source_date(input: &str) -> Option<GregorianDate> {
    if let Some(iso) = parse_canonical_date(input) {
        return Some(iso);
    }

    // Format 2a: `March 4, 2026` / `Mar 4, 2026`
    if let Some((left, year_str)) = input.split_once(", ") {
        let (month_str, day_str) = left.split_once(' ')?;
        let month = parse_english_month(month_str)?;
        let day = parse_day_1_or_2(day_str)?;
        let year = parse_ascii_u16_exact(year_str, 4)?;
        return build_date(year, month, day);
    }

    // Format 2b: `4 March 2026` / `4 Mar 2026`
    let mut parts = input.split(' ');
    let day_str = parts.next()?;
    let month_str = parts.next()?;
    let year_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let day = parse_day_1_or_2(day_str)?;
    let month = parse_english_month(month_str)?;
    let year = parse_ascii_u16_exact(year_str, 4)?;
    build_date(year, month, day)
}
