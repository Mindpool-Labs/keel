//! Zero-float, zero-panic deterministic validator for `finance-extract-v1`.
//!
//! Enforces exact `i128` fixed-point arithmetic, single-lexer source-span
//! grounding, section/row coverage, and zero-tolerance accounting identities.

#![forbid(unsafe_code)]
#![deny(
    clippy::float_arithmetic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

pub mod date;
pub mod decimal;
pub mod iso4217;
pub mod lexer;
pub mod span_resolve;
pub mod validate;

/// Crate version pinned by `FinanceReleaseManifestV1`.
pub const KEEL_FINANCE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub use date::{parse_canonical_date, parse_source_date, GregorianDate};
pub use decimal::{
    parse_canonical_money, parse_canonical_quantity, parse_source_decimal, DecimalError,
    ExactDecimal,
};
pub use iso4217::{
    currency_symbol_matches, is_active_iso4217, scan_document_iso_currencies,
    supported_currency_scale, ACTIVE_ISO4217_CODES,
};
pub use lexer::{
    check_date_span, check_maximal_numeric_span, check_text_span, has_forbidden_in_or_adjacent,
    is_forbidden_char, is_numeric_token_char, mask_dates_and_paren_notes, scan_line_numeric_tokens,
};
pub use span_resolve::{
    resolve_model_extraction, resolve_unique_span, ModelBalanceSheetExtraction,
    ModelFinanceExtraction, ModelFinanceOutput, ModelGroundedField, ModelIncomeStatementExtraction,
    ModelInvoiceExtraction, ModelInvoiceLineItem, ModelStatementLine, MAX_FIELDS_PER_REQUEST,
};
pub use validate::{
    validate_extraction, validate_finance_policy, validate_finance_request, MAX_DOCUMENT_BYTES,
    MAX_LINE_ITEMS, MAX_TOTAL_STATEMENT_LINES,
};
