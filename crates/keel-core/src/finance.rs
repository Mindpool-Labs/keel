//! Wire and policy contracts for the `finance-extract-v1` vertical pack.
//!
//! Every monetary and quantity value is represented as a canonical `String`
//! (never a JSON number / IEEE-754 float) so decimal precision is preserved
//! across serialization boundaries.

use serde::{Deserialize, Serialize};

use crate::span::ByteSpan;
use crate::wire::{PackKind, Provenance};

/// Supported financial document types in `finance-extract-v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinanceDocType {
    Invoice,
    BalanceSheet,
    IncomeStatement,
}

impl FinanceDocType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Invoice => "invoice",
            Self::BalanceSheet => "balance_sheet",
            Self::IncomeStatement => "income_statement",
        }
    }
}

/// Closed rounding-mode enum for fixed-point arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoundingMode {
    HalfEven,
}

impl RoundingMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HalfEven => "half_even",
        }
    }
}

/// Deployment-trusted policy for `finance-extract-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFinancePolicyV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub pack_kind: PackKind,
    pub allowed_doc_types: Vec<FinanceDocType>,
    pub allowed_currencies: Vec<String>,
    pub max_document_bytes: usize,
    pub max_line_items: usize,
    pub max_total_statement_lines: usize,
}

/// `POST /v1/keel/finance/extract` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFinanceExtractRequestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub doc_type: FinanceDocType,
    pub document_text: String,
}

/// `POST /v1/keel/finance/validate` request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeelFinanceValidateRequestV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub doc_type: FinanceDocType,
    pub document_text: String,
    pub extraction: FinanceExtraction,
}

/// A grounded text field whose `value` matches `&document_text[span]` verbatim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedText {
    pub value: String,
    pub span: ByteSpan,
}

/// A grounded fixed-point decimal field whose `value` is in canonical wire form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedDecimal {
    pub value: String,
    pub span: ByteSpan,
}

/// A grounded Gregorian date field whose `value` is in canonical `YYYY-MM-DD` form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundedDate {
    pub value: String,
    pub span: ByteSpan,
}

/// One tabular line item on an invoice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InvoiceLineItem {
    pub description: GroundedText,
    pub quantity: GroundedDecimal,
    pub unit_price: GroundedDecimal,
    pub line_total: GroundedDecimal,
}

/// One labeled monetary line inside a balance sheet or income statement section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatementLine {
    pub label: GroundedText,
    pub amount: GroundedDecimal,
}

/// Extracted payload for `doc_type == "invoice"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InvoiceExtraction {
    pub vendor: GroundedText,
    pub invoice_id: GroundedText,
    pub invoice_date: GroundedDate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub due_date: Option<GroundedDate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub customer: Option<GroundedText>,
    pub currency: GroundedText,
    pub line_items: Vec<InvoiceLineItem>,
    pub subtotal: GroundedDecimal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tax_amount: Option<GroundedDecimal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discount_amount: Option<GroundedDecimal>,
    pub total_amount: GroundedDecimal,
}

/// Extracted payload for `doc_type == "balance_sheet"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BalanceSheetExtraction {
    pub entity_name: GroundedText,
    pub as_of_date: GroundedDate,
    pub currency: GroundedText,
    pub assets: Vec<StatementLine>,
    pub total_assets: GroundedDecimal,
    pub liabilities: Vec<StatementLine>,
    pub total_liabilities: GroundedDecimal,
    pub equity: Vec<StatementLine>,
    pub total_equity: GroundedDecimal,
}

/// Extracted payload for `doc_type == "income_statement"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IncomeStatementExtraction {
    pub entity_name: GroundedText,
    pub period_start_date: GroundedDate,
    pub period_end_date: GroundedDate,
    pub currency: GroundedText,
    pub revenue: Vec<StatementLine>,
    pub total_revenue: GroundedDecimal,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cogs: Vec<StatementLine>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_cogs: Option<GroundedDecimal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gross_profit: Option<GroundedDecimal>,
    pub operating_expenses: Vec<StatementLine>,
    pub total_operating_expenses: GroundedDecimal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_income_expense: Option<GroundedDecimal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tax_expense: Option<GroundedDecimal>,
    pub net_income: GroundedDecimal,
}

/// Verified extraction payload, internally tagged by `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "doc_type", rename_all = "snake_case")]
pub enum FinanceExtraction {
    Invoice(InvoiceExtraction),
    BalanceSheet(BalanceSheetExtraction),
    IncomeStatement(IncomeStatementExtraction),
}

impl FinanceExtraction {
    #[must_use]
    pub const fn doc_type(&self) -> FinanceDocType {
        match self {
            Self::Invoice(_) => FinanceDocType::Invoice,
            Self::BalanceSheet(_) => FinanceDocType::BalanceSheet,
            Self::IncomeStatement(_) => FinanceDocType::IncomeStatement,
        }
    }
}

/// Deterministic verification summary attached to `extract` responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)] // Five flags are fixed by the finance-extract-v1 wire contract.
pub struct FinanceVerification {
    pub schema_valid: bool,
    pub spans_grounded: bool,
    pub rows_bound: bool,
    pub sections_bound: bool,
    pub identities_verified: bool,
    pub field_count: u32,
    pub line_item_count: u32,
    pub identity_checks_passed: u32,
}

/// Closed `FinanceAbstainReasonCode` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinanceAbstainReasonCode {
    IncompleteDocument,
    UnbalancedSource,
    AmbiguousCurrency,
    AmbiguousDate,
    AmbiguousSignConvention,
    MultiPeriodUnsupported,
    UnsupportedLayout,
    UnsupportedDocumentType,
    LowConfidence,
    ModelOutputMalformed,
}

impl FinanceAbstainReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IncompleteDocument => "incomplete_document",
            Self::UnbalancedSource => "unbalanced_source",
            Self::AmbiguousCurrency => "ambiguous_currency",
            Self::AmbiguousDate => "ambiguous_date",
            Self::AmbiguousSignConvention => "ambiguous_sign_convention",
            Self::MultiPeriodUnsupported => "multi_period_unsupported",
            Self::UnsupportedLayout => "unsupported_layout",
            Self::UnsupportedDocumentType => "unsupported_document_type",
            Self::LowConfidence => "low_confidence",
            Self::ModelOutputMalformed => "model_output_malformed",
        }
    }
}

/// Closed `FinanceRefuseReasonCode` enum. Emitted only by deterministic validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinanceRefuseReasonCode {
    ParseError,
    SchemaViolation,
    UnsupportedDocumentType,
    CurrencyNotAllowed,
    AmbiguousCurrency,
    InvalidDecimal,
    InvalidDate,
    DateOrderInvalid,
    SpanOutOfBounds,
    SpanMismatch,
    SpanAmbiguous,
    SpanReuse,
    RowBindingFailed,
    SectionBindingFailed,
    MultiPeriodUnsupported,
    AmbiguousSignConvention,
    LineItemMathMismatch,
    SubtotalMismatch,
    TotalMismatch,
    AccountingIdentityFailed,
    ResourceLimitExceeded,
}

impl FinanceRefuseReasonCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParseError => "parse_error",
            Self::SchemaViolation => "schema_violation",
            Self::UnsupportedDocumentType => "unsupported_document_type",
            Self::CurrencyNotAllowed => "currency_not_allowed",
            Self::AmbiguousCurrency => "ambiguous_currency",
            Self::InvalidDecimal => "invalid_decimal",
            Self::InvalidDate => "invalid_date",
            Self::DateOrderInvalid => "date_order_invalid",
            Self::SpanOutOfBounds => "span_out_of_bounds",
            Self::SpanMismatch => "span_mismatch",
            Self::SpanAmbiguous => "span_ambiguous",
            Self::SpanReuse => "span_reuse",
            Self::RowBindingFailed => "row_binding_failed",
            Self::SectionBindingFailed => "section_binding_failed",
            Self::MultiPeriodUnsupported => "multi_period_unsupported",
            Self::AmbiguousSignConvention => "ambiguous_sign_convention",
            Self::LineItemMathMismatch => "line_item_math_mismatch",
            Self::SubtotalMismatch => "subtotal_mismatch",
            Self::TotalMismatch => "total_mismatch",
            Self::AccountingIdentityFailed => "accounting_identity_failed",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
        }
    }
}

/// `KeelFinanceResponseV1`, tagged by `status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum KeelFinanceResponseV1 {
    Extract {
        schema_version: u32,
        doc_type: FinanceDocType,
        extraction: Box<FinanceExtraction>,
        verification: FinanceVerification,
        score_bp: u16,
        provenance: Provenance,
    },
    Abstain {
        schema_version: u32,
        doc_type: FinanceDocType,
        reason_code: FinanceAbstainReasonCode,
        score_bp: u16,
        provenance: Provenance,
    },
    Refuse {
        schema_version: u32,
        doc_type: FinanceDocType,
        reason_code: FinanceRefuseReasonCode,
        provenance: Provenance,
    },
}

impl KeelFinanceResponseV1 {
    /// Returns the value for the `x-keel-status` response header.
    #[must_use]
    pub const fn status_str(&self) -> &'static str {
        match self {
            Self::Extract { .. } => "extract",
            Self::Abstain { .. } => "abstain",
            Self::Refuse { .. } => "refuse",
        }
    }
}
