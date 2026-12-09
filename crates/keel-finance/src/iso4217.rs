//! Active ISO-4217 currency code table and whole-document currency scanner.
//!
//! All active uppercase 3-letter ISO-4217 codes are scanned BEFORE filtering
//! against `allowed_currencies`, so a document containing both `USD` and `MXN`
//! always fails closed with `ambiguous_currency` even when `MXN` is not in the
//! deployment allowlist.

use std::collections::BTreeSet;

/// Sorted table of active ISO-4217 3-letter uppercase alphabetic currency codes
/// (ISO 4217 Table A.1 including fund, precious-metal, and supranational codes).
pub const ACTIVE_ISO4217_CODES: &[&str] = &[
    "AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG", "AZN", "BAM", "BBD", "BDT",
    "BGN", "BHD", "BIF", "BMD", "BND", "BOB", "BOV", "BRL", "BSD", "BTN", "BWP", "BYN", "BZD",
    "CAD", "CDF", "CHE", "CHF", "CHW", "CLF", "CLP", "CNY", "COP", "COU", "CRC", "CUP", "CVE",
    "CZK", "DJF", "DKK", "DOP", "DZD", "EGP", "ERN", "ETB", "EUR", "FJD", "FKP", "GBP", "GEL",
    "GHS", "GIP", "GMD", "GNF", "GTQ", "GYD", "HKD", "HNL", "HTG", "HUF", "IDR", "ILS", "INR",
    "IQD", "IRR", "ISK", "JMD", "JOD", "JPY", "KES", "KGS", "KHR", "KMF", "KPW", "KRW", "KWD",
    "KYD", "KZT", "LAK", "LBP", "LKR", "LRD", "LSL", "LYD", "MAD", "MDL", "MGA", "MKD", "MMK",
    "MNT", "MOP", "MRU", "MUR", "MVR", "MWK", "MXN", "MXV", "MYR", "MZN", "NAD", "NGN", "NIO",
    "NOK", "NPR", "NZD", "OMR", "PAB", "PEN", "PGK", "PHP", "PKR", "PLN", "PYG", "QAR", "RON",
    "RSD", "RUB", "RWF", "SAR", "SBD", "SCR", "SDG", "SEK", "SGD", "SHP", "SLE", "SOS", "SRD",
    "SSP", "STN", "SVC", "SYP", "SZL", "THB", "TJS", "TMT", "TND", "TOP", "TRY", "TTD", "TWD",
    "TZS", "UAH", "UGX", "USD", "USN", "UYI", "UYU", "UYW", "UZS", "VED", "VES", "VND", "VUV",
    "WST", "XAF", "XAG", "XAU", "XBA", "XBB", "XBC", "XBD", "XCD", "XCG", "XDR", "XOF", "XPD",
    "XPF", "XPT", "XSU", "XTS", "XUA", "XXX", "YER", "ZAR", "ZMW", "ZWG",
];

/// Returns `true` when `code` is an active uppercase 3-letter ISO-4217 code.
#[must_use]
pub fn is_active_iso4217(code: &str) -> bool {
    ACTIVE_ISO4217_CODES.binary_search(&code).is_ok()
}

/// Returns the fixed minor-unit scale (`0` or `2`) for supported v1 currencies.
#[must_use]
pub fn supported_currency_scale(code: &str) -> Option<u8> {
    match code {
        "USD" | "EUR" | "GBP" | "CAD" | "AUD" | "CHF" => Some(2),
        "JPY" => Some(0),
        _ => None,
    }
}

/// Returns `true` when an attached currency symbol is valid for `code`.
#[must_use]
pub fn currency_symbol_matches(symbol: char, code: &str) -> bool {
    match symbol {
        '$' => matches!(code, "USD" | "CAD" | "AUD"),
        '€' => code == "EUR",
        '£' => code == "GBP",
        '¥' => code == "JPY",
        _ => false,
    }
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Scans `doc` for all Unicode-word-boundary-delimited uppercase 3-letter tokens
/// present in [`ACTIVE_ISO4217_CODES`].
#[must_use]
pub fn scan_document_iso_currencies(doc: &str) -> BTreeSet<&str> {
    let mut found = BTreeSet::new();
    let mut prev_word = false;
    let mut iter = doc.char_indices().peekable();

    while let Some((start, ch)) = iter.next() {
        if !prev_word && ch.is_ascii_uppercase() {
            // Check if this begins a maximal word run of exact 3 ASCII uppercase bytes,
            // OR 3 ASCII uppercase bytes immediately followed by an ASCII digit (e.g. `EUR100.00`).
            let mut end = start.saturating_add(ch.len_utf8());
            let mut count: usize = 1;
            let mut all_upper = true;
            let mut attached_digit = false;
            while let Some(&(_, next_ch)) = iter.peek() {
                if count == 3 && all_upper && next_ch.is_ascii_digit() {
                    attached_digit = true;
                    break;
                }
                if !is_word_char(next_ch) {
                    break;
                }
                let _ = iter.next();
                if !next_ch.is_ascii_uppercase() {
                    all_upper = false;
                }
                end = end.saturating_add(next_ch.len_utf8());
                count = count.saturating_add(1);
            }
            if all_upper && (count == 3 || attached_digit) {
                if let Some(tok) = doc.get(start..end) {
                    if is_active_iso4217(tok) {
                        found.insert(tok);
                    }
                }
            }
            prev_word = true;
        } else {
            prev_word = is_word_char(ch);
        }
    }

    found
}
