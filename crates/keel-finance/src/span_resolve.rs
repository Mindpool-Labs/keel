//! Deterministic `{value, anchor, quote}` -> `ByteSpan` resolver for model output.
//!
//! Enforces Spec 01 §5.1:
//! - Rejects empty or oversized `anchor` (`> 512` bytes) or `quote` (`> 256` bytes).
//! - Requires `anchor` to occur **exact count == 1** in `document_text`
//!   (including overlapping-substring checks).
//! - Requires `quote` to occur **exact count == 1** inside `anchor`.
//! - Caps total grounded fields per request at [`MAX_FIELDS_PER_REQUEST`] (`256`).

use keel_core::finance::{
    BalanceSheetExtraction, FinanceAbstainReasonCode, FinanceExtraction, FinanceRefuseReasonCode,
    GroundedDate, GroundedDecimal, GroundedText, IncomeStatementExtraction, InvoiceExtraction,
    InvoiceLineItem, StatementLine,
};
use keel_core::span::{ByteSpan, MAX_ANCHOR_BYTES, MAX_SPAN_BYTES};
use serde::{Deserialize, Serialize};

/// Per-request cap on total grounded fields resolved from model output.
pub const MAX_FIELDS_PER_REQUEST: usize = 256;

/// One raw grounded field emitted by the model under `keel-finance-json-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelGroundedField {
    pub value: String,
    pub anchor: String,
    pub quote: String,
}

/// Raw model invoice line item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelInvoiceLineItem {
    pub description: ModelGroundedField,
    pub quantity: ModelGroundedField,
    pub unit_price: ModelGroundedField,
    pub line_total: ModelGroundedField,
}

/// Raw model statement line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelStatementLine {
    pub label: ModelGroundedField,
    pub amount: ModelGroundedField,
}

/// Raw model invoice payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelInvoiceExtraction {
    pub vendor: ModelGroundedField,
    pub invoice_id: ModelGroundedField,
    pub invoice_date: ModelGroundedField,
    #[serde(default)]
    pub due_date: Option<ModelGroundedField>,
    #[serde(default)]
    pub customer: Option<ModelGroundedField>,
    pub currency: ModelGroundedField,
    pub line_items: Vec<ModelInvoiceLineItem>,
    pub subtotal: ModelGroundedField,
    #[serde(default)]
    pub tax_amount: Option<ModelGroundedField>,
    #[serde(default)]
    pub discount_amount: Option<ModelGroundedField>,
    pub total_amount: ModelGroundedField,
}

/// Raw model balance sheet payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelBalanceSheetExtraction {
    pub entity_name: ModelGroundedField,
    pub as_of_date: ModelGroundedField,
    pub currency: ModelGroundedField,
    pub assets: Vec<ModelStatementLine>,
    pub total_assets: ModelGroundedField,
    pub liabilities: Vec<ModelStatementLine>,
    pub total_liabilities: ModelGroundedField,
    pub equity: Vec<ModelStatementLine>,
    pub total_equity: ModelGroundedField,
}

/// Raw model income statement payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIncomeStatementExtraction {
    pub entity_name: ModelGroundedField,
    pub period_start_date: ModelGroundedField,
    pub period_end_date: ModelGroundedField,
    pub currency: ModelGroundedField,
    pub revenue: Vec<ModelStatementLine>,
    pub total_revenue: ModelGroundedField,
    #[serde(default)]
    pub cogs: Vec<ModelStatementLine>,
    #[serde(default)]
    pub total_cogs: Option<ModelGroundedField>,
    #[serde(default)]
    pub gross_profit: Option<ModelGroundedField>,
    pub operating_expenses: Vec<ModelStatementLine>,
    pub total_operating_expenses: ModelGroundedField,
    #[serde(default)]
    pub other_income_expense: Option<ModelGroundedField>,
    #[serde(default)]
    pub tax_expense: Option<ModelGroundedField>,
    pub net_income: ModelGroundedField,
}

/// Raw model extraction payload, internally tagged by `doc_type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "doc_type", rename_all = "snake_case")]
pub enum ModelFinanceExtraction {
    Invoice(ModelInvoiceExtraction),
    BalanceSheet(ModelBalanceSheetExtraction),
    IncomeStatement(ModelIncomeStatementExtraction),
}

/// Raw top-level JSON object emitted by the model under `keel-finance-json-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum ModelFinanceOutput {
    Extract {
        extraction: Box<ModelFinanceExtraction>,
    },
    Abstain {
        reason_code: FinanceAbstainReasonCode,
    },
}

/// Finds the unique byte offset of `needle` in `haystack`, rejecting both
/// 0 occurrences (`SpanMismatch`) and >= 2 occurrences including overlaps
/// (`SpanAmbiguous`).
fn find_unique_occurrence(haystack: &str, needle: &str) -> Result<usize, FinanceRefuseReasonCode> {
    let Some(first) = haystack.find(needle) else {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    };
    let next_start = haystack
        .get(first..)
        .and_then(|tail| {
            tail.chars()
                .next()
                .map(|ch| first.saturating_add(ch.len_utf8()))
        })
        .unwrap_or(haystack.len());
    if let Some(rest) = haystack.get(next_start..) {
        if rest.contains(needle) {
            return Err(FinanceRefuseReasonCode::SpanAmbiguous);
        }
    }
    Ok(first)
}

/// Resolves one `{anchor, quote}` pair into a unique [`ByteSpan`] inside `doc`.
///
/// # Errors
///
/// Returns `SpanMismatch`, `SpanAmbiguous`, `SpanOutOfBounds`, or `ResourceLimitExceeded`.
pub fn resolve_unique_span(
    doc: &str,
    anchor: &str,
    quote: &str,
) -> Result<ByteSpan, FinanceRefuseReasonCode> {
    if anchor.is_empty() || quote.is_empty() {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    if anchor.len() > MAX_ANCHOR_BYTES || quote.len() > MAX_SPAN_BYTES {
        return Err(FinanceRefuseReasonCode::ResourceLimitExceeded);
    }

    let anchor_pos = find_unique_occurrence(doc, anchor)?;
    let quote_rel = find_unique_occurrence(anchor, quote)?;
    let start = anchor_pos
        .checked_add(quote_rel)
        .ok_or(FinanceRefuseReasonCode::SpanOutOfBounds)?;
    let end = start
        .checked_add(quote.len())
        .ok_or(FinanceRefuseReasonCode::SpanOutOfBounds)?;

    let start_u32 = u32::try_from(start).map_err(|_| FinanceRefuseReasonCode::SpanOutOfBounds)?;
    let end_u32 = u32::try_from(end).map_err(|_| FinanceRefuseReasonCode::SpanOutOfBounds)?;
    Ok(ByteSpan {
        start: start_u32,
        end: end_u32,
    })
}

struct FieldBudget {
    count: usize,
}

impl FieldBudget {
    const fn new() -> Self {
        Self { count: 0 }
    }

    fn take(&mut self) -> Result<(), FinanceRefuseReasonCode> {
        self.count = self
            .count
            .checked_add(1)
            .ok_or(FinanceRefuseReasonCode::ResourceLimitExceeded)?;
        if self.count > MAX_FIELDS_PER_REQUEST {
            return Err(FinanceRefuseReasonCode::ResourceLimitExceeded);
        }
        Ok(())
    }

    fn text(
        &mut self,
        doc: &str,
        f: &ModelGroundedField,
    ) -> Result<GroundedText, FinanceRefuseReasonCode> {
        self.take()?;
        let span = resolve_unique_span(doc, &f.anchor, &f.quote)?;
        Ok(GroundedText {
            value: f.value.clone(),
            span,
        })
    }

    fn decimal(
        &mut self,
        doc: &str,
        f: &ModelGroundedField,
    ) -> Result<GroundedDecimal, FinanceRefuseReasonCode> {
        self.take()?;
        let span = resolve_unique_span(doc, &f.anchor, &f.quote)?;
        Ok(GroundedDecimal {
            value: f.value.clone(),
            span,
        })
    }

    fn date(
        &mut self,
        doc: &str,
        f: &ModelGroundedField,
    ) -> Result<GroundedDate, FinanceRefuseReasonCode> {
        self.take()?;
        let span = resolve_unique_span(doc, &f.anchor, &f.quote)?;
        Ok(GroundedDate {
            value: f.value.clone(),
            span,
        })
    }

    fn opt_text(
        &mut self,
        doc: &str,
        f: Option<&ModelGroundedField>,
    ) -> Result<Option<GroundedText>, FinanceRefuseReasonCode> {
        match f {
            Some(field) => self.text(doc, field).map(Some),
            None => Ok(None),
        }
    }

    fn opt_decimal(
        &mut self,
        doc: &str,
        f: Option<&ModelGroundedField>,
    ) -> Result<Option<GroundedDecimal>, FinanceRefuseReasonCode> {
        match f {
            Some(field) => self.decimal(doc, field).map(Some),
            None => Ok(None),
        }
    }

    fn opt_date(
        &mut self,
        doc: &str,
        f: Option<&ModelGroundedField>,
    ) -> Result<Option<GroundedDate>, FinanceRefuseReasonCode> {
        match f {
            Some(field) => self.date(doc, field).map(Some),
            None => Ok(None),
        }
    }

    fn statement_lines(
        &mut self,
        doc: &str,
        lines: &[ModelStatementLine],
    ) -> Result<Vec<StatementLine>, FinanceRefuseReasonCode> {
        let mut out = Vec::with_capacity(lines.len());
        for line in lines {
            out.push(StatementLine {
                label: self.text(doc, &line.label)?,
                amount: self.decimal(doc, &line.amount)?,
            });
        }
        Ok(out)
    }
}

/// Resolves a raw [`ModelFinanceExtraction`] into a [`FinanceExtraction`] with
/// exact UTF-8 [`ByteSpan`]s.
///
/// # Errors
///
/// Returns [`FinanceRefuseReasonCode`] on any missing, ambiguous, oversized, or
/// budget-exceeding anchor/quote pair.
pub fn resolve_model_extraction(
    doc: &str,
    raw: &ModelFinanceExtraction,
) -> Result<FinanceExtraction, FinanceRefuseReasonCode> {
    let mut budget = FieldBudget::new();
    match raw {
        ModelFinanceExtraction::Invoice(inv) => {
            let mut line_items = Vec::with_capacity(inv.line_items.len());
            for item in &inv.line_items {
                line_items.push(InvoiceLineItem {
                    description: budget.text(doc, &item.description)?,
                    quantity: budget.decimal(doc, &item.quantity)?,
                    unit_price: budget.decimal(doc, &item.unit_price)?,
                    line_total: budget.decimal(doc, &item.line_total)?,
                });
            }
            Ok(FinanceExtraction::Invoice(InvoiceExtraction {
                vendor: budget.text(doc, &inv.vendor)?,
                invoice_id: budget.text(doc, &inv.invoice_id)?,
                invoice_date: budget.date(doc, &inv.invoice_date)?,
                due_date: budget.opt_date(doc, inv.due_date.as_ref())?,
                customer: budget.opt_text(doc, inv.customer.as_ref())?,
                currency: budget.text(doc, &inv.currency)?,
                line_items,
                subtotal: budget.decimal(doc, &inv.subtotal)?,
                tax_amount: budget.opt_decimal(doc, inv.tax_amount.as_ref())?,
                discount_amount: budget.opt_decimal(doc, inv.discount_amount.as_ref())?,
                total_amount: budget.decimal(doc, &inv.total_amount)?,
            }))
        }
        ModelFinanceExtraction::BalanceSheet(bs) => {
            Ok(FinanceExtraction::BalanceSheet(BalanceSheetExtraction {
                entity_name: budget.text(doc, &bs.entity_name)?,
                as_of_date: budget.date(doc, &bs.as_of_date)?,
                currency: budget.text(doc, &bs.currency)?,
                assets: budget.statement_lines(doc, &bs.assets)?,
                total_assets: budget.decimal(doc, &bs.total_assets)?,
                liabilities: budget.statement_lines(doc, &bs.liabilities)?,
                total_liabilities: budget.decimal(doc, &bs.total_liabilities)?,
                equity: budget.statement_lines(doc, &bs.equity)?,
                total_equity: budget.decimal(doc, &bs.total_equity)?,
            }))
        }
        ModelFinanceExtraction::IncomeStatement(inc) => Ok(FinanceExtraction::IncomeStatement(
            IncomeStatementExtraction {
                entity_name: budget.text(doc, &inc.entity_name)?,
                period_start_date: budget.date(doc, &inc.period_start_date)?,
                period_end_date: budget.date(doc, &inc.period_end_date)?,
                currency: budget.text(doc, &inc.currency)?,
                revenue: budget.statement_lines(doc, &inc.revenue)?,
                total_revenue: budget.decimal(doc, &inc.total_revenue)?,
                cogs: budget.statement_lines(doc, &inc.cogs)?,
                total_cogs: budget.opt_decimal(doc, inc.total_cogs.as_ref())?,
                gross_profit: budget.opt_decimal(doc, inc.gross_profit.as_ref())?,
                operating_expenses: budget.statement_lines(doc, &inc.operating_expenses)?,
                total_operating_expenses: budget.decimal(doc, &inc.total_operating_expenses)?,
                other_income_expense: budget.opt_decimal(doc, inc.other_income_expense.as_ref())?,
                tax_expense: budget.opt_decimal(doc, inc.tax_expense.as_ref())?,
                net_income: budget.decimal(doc, &inc.net_income)?,
            },
        )),
    }
}
