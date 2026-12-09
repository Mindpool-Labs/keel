//! Deterministic validation for `finance-extract-v1`.
//!
//! Enforces every trust boundary from Spec 01 §2 and §4:
//! - Policy & resource bounds
//! - Whole-document single ISO-4217 currency scan (all ~160 active codes before allowlist)
//! - Shared maximal-token lexer, text/date boundaries, and no-span-reuse
//! - Whole-document multi-column guard on statements
//! - Exact section boundaries, designated totals, 1-to-1 row coverage, and closed summary labels
//! - Uniform expense sign convention on income statements
//! - Exact `0`-tolerance `i128` fixed-point accounting identities

use std::collections::BTreeSet;

use keel_core::error::CoreError;
use keel_core::finance::{
    BalanceSheetExtraction, FinanceDocType, FinanceExtraction, FinanceRefuseReasonCode,
    FinanceVerification, GroundedDate, GroundedDecimal, GroundedText, IncomeStatementExtraction,
    InvoiceExtraction, KeelFinancePolicyV1, KeelFinanceResponseV1, KeelFinanceValidateRequestV1,
    StatementLine,
};
use keel_core::limits::{FINANCE_PACK_ID, SCHEMA_VERSION};
use keel_core::span::ByteSpan;
use keel_core::wire::{PackKind, Provenance};

use crate::date::{parse_canonical_date, parse_source_date, GregorianDate};
use crate::decimal::{
    parse_canonical_money, parse_canonical_quantity, parse_source_decimal, DecimalError,
    ExactDecimal,
};
use crate::iso4217::{scan_document_iso_currencies, supported_currency_scale};
use crate::lexer::{
    check_date_span, check_maximal_numeric_span, check_text_span,
    scan_line_numeric_tokens_with_mode,
};
use crate::span_resolve::MAX_FIELDS_PER_REQUEST;

/// Hard ceilings mirrored from `finance-extract-v1` pack specification.
pub const MAX_DOCUMENT_BYTES: usize = 8192;
pub const MAX_LINE_ITEMS: usize = 10;
pub const MAX_TOTAL_STATEMENT_LINES: usize = 20;

/// Checks deployment policy invariants before serving requests.
///
/// # Errors
///
/// Returns [`CoreError`] when the policy violates any closed bound or allowlist rule.
pub fn validate_finance_policy(policy: &KeelFinancePolicyV1) -> Result<(), CoreError> {
    if policy.schema_version != SCHEMA_VERSION {
        return Err(CoreError::new("unsupported_schema_version"));
    }
    if policy.pack_id != FINANCE_PACK_ID {
        return Err(CoreError::new("unsupported_pack_id"));
    }
    if policy.pack_kind != PackKind::FinanceExtract {
        return Err(CoreError::new("pack_kind_mismatch"));
    }
    if policy.allowed_doc_types.is_empty() {
        return Err(CoreError::new("allowed_doc_types_empty"));
    }
    let mut seen_docs = BTreeSet::new();
    for doc_type in &policy.allowed_doc_types {
        if !seen_docs.insert(doc_type.as_str()) {
            return Err(CoreError::new("allowed_doc_types_duplicate"));
        }
    }
    if policy.allowed_currencies.is_empty() {
        return Err(CoreError::new("allowed_currencies_empty"));
    }
    let mut seen_curr = BTreeSet::new();
    for curr in &policy.allowed_currencies {
        if supported_currency_scale(curr).is_none() {
            return Err(CoreError::new("allowed_currency_unsupported"));
        }
        if !seen_curr.insert(curr.as_str()) {
            return Err(CoreError::new("allowed_currencies_duplicate"));
        }
    }
    if policy.max_document_bytes == 0 || policy.max_document_bytes > MAX_DOCUMENT_BYTES {
        return Err(CoreError::new("max_document_bytes_out_of_range"));
    }
    if policy.max_line_items == 0 || policy.max_line_items > MAX_LINE_ITEMS {
        return Err(CoreError::new("max_line_items_out_of_range"));
    }
    if policy.max_total_statement_lines == 0
        || policy.max_total_statement_lines > MAX_TOTAL_STATEMENT_LINES
    {
        return Err(CoreError::new("max_total_statement_lines_out_of_range"));
    }
    Ok(())
}

/// Validates a `POST /v1/keel/finance/validate` request without running any model.
///
/// # Errors
///
/// Returns [`CoreError`] when the policy or request envelope is malformed.
pub fn validate_finance_request(
    policy: &KeelFinancePolicyV1,
    request: &KeelFinanceValidateRequestV1,
) -> Result<KeelFinanceResponseV1, CoreError> {
    validate_finance_policy(policy)?;
    if request.schema_version != SCHEMA_VERSION {
        return Err(CoreError::new("unsupported_schema_version"));
    }
    if request.pack_id != FINANCE_PACK_ID {
        return Err(CoreError::new("unsupported_pack_id"));
    }
    if request.document_text.is_empty() {
        return Err(CoreError::new("document_text_empty"));
    }

    let provenance = Provenance {
        pack_id: FINANCE_PACK_ID.to_owned(),
        weights_sha256: None,
        acceptance_sha256: None,
    };

    match validate_extraction(
        policy,
        request.doc_type,
        &request.document_text,
        &request.extraction,
    ) {
        Ok(verification) => Ok(KeelFinanceResponseV1::Extract {
            schema_version: SCHEMA_VERSION,
            doc_type: request.doc_type,
            extraction: Box::new(request.extraction.clone()),
            verification,
            score_bp: 10_000,
            provenance,
        }),
        Err(reason_code) => Ok(KeelFinanceResponseV1::Refuse {
            schema_version: SCHEMA_VERSION,
            doc_type: request.doc_type,
            reason_code,
            provenance,
        }),
    }
}

/// Core deterministic validator shared by `/finance/validate` and `finance_pipeline`.
///
/// # Errors
///
/// Returns the exact [`FinanceRefuseReasonCode`] for the first violated invariant.
pub fn validate_extraction(
    policy: &KeelFinancePolicyV1,
    doc_type: FinanceDocType,
    doc: &str,
    extraction: &FinanceExtraction,
) -> Result<FinanceVerification, FinanceRefuseReasonCode> {
    if doc.is_empty() {
        return Err(FinanceRefuseReasonCode::SchemaViolation);
    }
    if doc.len() > policy.max_document_bytes {
        return Err(FinanceRefuseReasonCode::ResourceLimitExceeded);
    }
    if !policy.allowed_doc_types.contains(&doc_type) {
        return Err(FinanceRefuseReasonCode::UnsupportedDocumentType);
    }
    if extraction.doc_type() != doc_type {
        return Err(FinanceRefuseReasonCode::SchemaViolation);
    }

    // Whole-document single ISO-4217 currency scan (all active ISO-4217 codes before allowlist).
    let iso_codes = scan_document_iso_currencies(doc);
    let mut iso_iter = iso_codes.iter();
    let Some(&doc_currency) = iso_iter.next() else {
        return Err(FinanceRefuseReasonCode::AmbiguousCurrency);
    };
    if iso_iter.next().is_some() {
        return Err(FinanceRefuseReasonCode::AmbiguousCurrency);
    }
    if !policy.allowed_currencies.iter().any(|c| c == doc_currency) {
        return Err(FinanceRefuseReasonCode::CurrencyNotAllowed);
    }
    let currency_scale = supported_currency_scale(doc_currency)
        .ok_or(FinanceRefuseReasonCode::CurrencyNotAllowed)?;

    let mask_paren_notes = doc_type != FinanceDocType::Invoice;
    let lines = LineTable::new(doc, mask_paren_notes);
    let mut spans = SpanTracker::new();

    match extraction {
        FinanceExtraction::Invoice(inv) => validate_invoice(
            policy,
            doc,
            &lines,
            doc_currency,
            currency_scale,
            inv,
            &mut spans,
        ),
        FinanceExtraction::BalanceSheet(bs) => validate_balance_sheet(
            policy,
            doc,
            &lines,
            doc_currency,
            currency_scale,
            bs,
            &mut spans,
        ),
        FinanceExtraction::IncomeStatement(inc) => validate_income_statement(
            policy,
            doc,
            &lines,
            doc_currency,
            currency_scale,
            inc,
            &mut spans,
        ),
    }
}

struct SpanTracker {
    spans: Vec<ByteSpan>,
}

impl SpanTracker {
    const fn new() -> Self {
        Self { spans: Vec::new() }
    }

    fn record(&mut self, span: ByteSpan) -> Result<(), FinanceRefuseReasonCode> {
        if self.spans.len() >= MAX_FIELDS_PER_REQUEST {
            return Err(FinanceRefuseReasonCode::ResourceLimitExceeded);
        }
        if self.spans.iter().any(|existing| existing.overlaps(span)) {
            return Err(FinanceRefuseReasonCode::SpanReuse);
        }
        self.spans.push(span);
        Ok(())
    }

    fn count_u32(&self) -> u32 {
        u32::try_from(self.spans.len()).unwrap_or(u32::MAX)
    }
}

struct DocLine<'a> {
    start: usize,
    end: usize,
    text: &'a str,
    numeric_tokens: Vec<ByteSpan>,
}

struct LineTable<'a> {
    lines: Vec<DocLine<'a>>,
}

impl<'a> LineTable<'a> {
    fn new(doc: &'a str, mask_paren_notes: bool) -> Self {
        let mut lines = Vec::new();
        let mut offset: usize = 0;
        for raw_line in doc.split('\n') {
            let trimmed = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let start = offset;
            let end = start.saturating_add(trimmed.len());
            let numeric_tokens =
                scan_line_numeric_tokens_with_mode(trimmed, start, mask_paren_notes);
            lines.push(DocLine {
                start,
                end,
                text: trimmed,
                numeric_tokens,
            });
            offset = offset.saturating_add(raw_line.len()).saturating_add(1);
        }
        Self { lines }
    }

    /// Returns the line index containing `span` completely on one single line.
    fn line_for_span(&self, span: ByteSpan) -> Option<usize> {
        let start = span.start as usize;
        let end = span.end as usize;
        for (idx, line) in self.lines.iter().enumerate() {
            if start >= line.start && end <= line.end {
                return Some(idx);
            }
        }
        None
    }

    fn get(&self, idx: usize) -> Option<&DocLine<'a>> {
        self.lines.get(idx)
    }
}

fn normalize_label(raw: &str) -> String {
    let trimmed = raw.trim_matches(|c: char| {
        c.is_ascii_whitespace() || matches!(c, ':' | '|' | '-' | '=' | '*' | '#' | '.')
    });
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_ws = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_ws && !out.is_empty() {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_ws = false;
        }
    }
    out
}

fn leading_label_before_span(line: &DocLine<'_>, span: ByteSpan) -> Option<String> {
    let rel_start = (span.start as usize).checked_sub(line.start)?;
    let prefix = line.text.get(..rel_start)?;
    // Never silently swallow a detached minus sign immediately preceding a numeric span
    // (e.g. `Total Due: - $100.00`).
    if prefix.trim_end().ends_with('-') {
        return None;
    }
    Some(normalize_label(prefix))
}

fn verify_text(
    doc: &str,
    field: &GroundedText,
    spans: &mut SpanTracker,
) -> Result<(), FinanceRefuseReasonCode> {
    check_text_span(doc, field.span, &field.value)?;
    spans.record(field.span)
}

fn verify_currency(
    doc: &str,
    field: &GroundedText,
    doc_currency: &str,
    spans: &mut SpanTracker,
) -> Result<(), FinanceRefuseReasonCode> {
    verify_text(doc, field, spans)?;
    if field.value != doc_currency {
        return Err(FinanceRefuseReasonCode::AmbiguousCurrency);
    }
    Ok(())
}

fn verify_date(
    doc: &str,
    field: &GroundedDate,
    spans: &mut SpanTracker,
) -> Result<GregorianDate, FinanceRefuseReasonCode> {
    let canonical =
        parse_canonical_date(&field.value).ok_or(FinanceRefuseReasonCode::InvalidDate)?;
    let slice = check_date_span(doc, field.span)?;
    let source = parse_source_date(slice).ok_or(FinanceRefuseReasonCode::InvalidDate)?;
    if source != canonical {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    spans.record(field.span)?;
    Ok(canonical)
}

fn map_decimal_err(err: DecimalError) -> FinanceRefuseReasonCode {
    match err {
        DecimalError::CurrencySymbolMismatch => FinanceRefuseReasonCode::CurrencyNotAllowed,
        DecimalError::InvalidSyntax | DecimalError::InvalidScale | DecimalError::Overflow => {
            FinanceRefuseReasonCode::InvalidDecimal
        }
    }
}

fn verify_money(
    doc: &str,
    field: &GroundedDecimal,
    doc_currency: &str,
    currency_scale: u8,
    spans: &mut SpanTracker,
) -> Result<ExactDecimal, FinanceRefuseReasonCode> {
    let canonical = parse_canonical_money(&field.value, currency_scale).map_err(map_decimal_err)?;
    let slice = check_maximal_numeric_span(doc, field.span)?;
    let source = parse_source_decimal(slice, doc_currency, currency_scale, false)
        .map_err(map_decimal_err)?;
    if source != canonical {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    spans.record(field.span)?;
    Ok(canonical)
}

fn verify_quantity(
    doc: &str,
    field: &GroundedDecimal,
    doc_currency: &str,
    currency_scale: u8,
    spans: &mut SpanTracker,
) -> Result<ExactDecimal, FinanceRefuseReasonCode> {
    let canonical = parse_canonical_quantity(&field.value).map_err(map_decimal_err)?;
    let slice = check_maximal_numeric_span(doc, field.span)?;
    let source =
        parse_source_decimal(slice, doc_currency, currency_scale, true).map_err(map_decimal_err)?;
    if source != canonical {
        return Err(FinanceRefuseReasonCode::SpanMismatch);
    }
    spans.record(field.span)?;
    Ok(canonical)
}

fn check_invoice_summary_row(
    lines: &LineTable<'_>,
    span: ByteSpan,
    allowed_labels: &[&str],
    bound_summary_lines: &mut BTreeSet<usize>,
) -> Result<(), FinanceRefuseReasonCode> {
    let line_idx = lines
        .line_for_span(span)
        .ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
    let line = lines
        .get(line_idx)
        .ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
    if line.numeric_tokens.len() != 1 || line.numeric_tokens.first().copied() != Some(span) {
        return Err(FinanceRefuseReasonCode::RowBindingFailed);
    }
    let label =
        leading_label_before_span(line, span).ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
    if !allowed_labels.iter().any(|allowed| *allowed == label) {
        return Err(FinanceRefuseReasonCode::RowBindingFailed);
    }
    if !bound_summary_lines.insert(line_idx) {
        return Err(FinanceRefuseReasonCode::RowBindingFailed);
    }
    Ok(())
}

/// Summary-row labels that, if present on any monetary line in an invoice, MUST
/// bind 1-to-1 to an extracted summary field (prevents ignoring extra tax,
/// shipping, or conflicting total rows).
const INVOICE_INVENTORY_SUMMARY_LABELS: &[&str] = &[
    "subtotal",
    "tax",
    "sales tax",
    "vat",
    "state tax",
    "local tax",
    "city tax",
    "shipping",
    "freight",
    "handling",
    "discount",
    "total",
    "total due",
    "amount due",
    "balance due",
    "grand total",
    "deposit",
    "deposit paid",
    "credit",
];

fn contains_credit_memo_marker(doc: &str) -> bool {
    let mut normalized = String::with_capacity(doc.len());
    let mut prev_ws = false;
    for ch in doc.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_ws {
                normalized.push(' ');
                prev_ws = true;
            }
        } else {
            normalized.push(ch.to_ascii_lowercase());
            prev_ws = false;
        }
    }
    normalized.contains("credit memo") || normalized.contains("credit note")
}

#[allow(clippy::too_many_lines)]
fn validate_invoice(
    policy: &KeelFinancePolicyV1,
    doc: &str,
    lines: &LineTable<'_>,
    doc_currency: &str,
    currency_scale: u8,
    inv: &InvoiceExtraction,
    spans: &mut SpanTracker,
) -> Result<FinanceVerification, FinanceRefuseReasonCode> {
    if contains_credit_memo_marker(doc) {
        return Err(FinanceRefuseReasonCode::UnsupportedDocumentType);
    }
    if inv.line_items.is_empty() {
        return Err(FinanceRefuseReasonCode::SchemaViolation);
    }
    if inv.line_items.len() > policy.max_line_items {
        return Err(FinanceRefuseReasonCode::ResourceLimitExceeded);
    }

    verify_text(doc, &inv.vendor, spans)?;
    verify_text(doc, &inv.invoice_id, spans)?;
    let inv_date = verify_date(doc, &inv.invoice_date, spans)?;
    if let Some(due) = &inv.due_date {
        let due_date = verify_date(doc, due, spans)?;
        if due_date < inv_date {
            return Err(FinanceRefuseReasonCode::DateOrderInvalid);
        }
    }
    if let Some(cust) = &inv.customer {
        verify_text(doc, cust, spans)?;
    }
    verify_currency(doc, &inv.currency, doc_currency, spans)?;

    // Whole-document scan of invoice item rows (>= 3 numeric tokens).
    let mut table_row_lines = BTreeSet::new();
    for (idx, line) in lines.lines.iter().enumerate() {
        if line.numeric_tokens.len() > 3 {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }
        if line.numeric_tokens.len() == 3 {
            table_row_lines.insert(idx);
        }
    }

    let mut bound_item_lines = BTreeSet::new();
    let mut running_subtotal = ExactDecimal::zero(currency_scale);
    let mut identity_checks: u32 = 0;

    for item in &inv.line_items {
        verify_text(doc, &item.description, spans)?;
        let qty = verify_quantity(doc, &item.quantity, doc_currency, currency_scale, spans)?;
        let price = verify_money(doc, &item.unit_price, doc_currency, currency_scale, spans)?;
        let total = verify_money(doc, &item.line_total, doc_currency, currency_scale, spans)?;
        if price.is_negative() || total.is_negative() {
            return Err(FinanceRefuseReasonCode::InvalidDecimal);
        }

        // Single-line, strict left-to-right non-overlapping order & exact 3-token match.
        let desc_line = lines
            .line_for_span(item.description.span)
            .ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
        let qty_line = lines
            .line_for_span(item.quantity.span)
            .ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
        let price_line = lines
            .line_for_span(item.unit_price.span)
            .ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
        let total_line = lines
            .line_for_span(item.line_total.span)
            .ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
        if desc_line != qty_line || qty_line != price_line || price_line != total_line {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }
        if item.description.span.end > item.quantity.span.start
            || item.quantity.span.end > item.unit_price.span.start
            || item.unit_price.span.end > item.line_total.span.start
        {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }
        let line = lines
            .get(desc_line)
            .ok_or(FinanceRefuseReasonCode::RowBindingFailed)?;
        let expected_tokens = [
            item.quantity.span,
            item.unit_price.span,
            item.line_total.span,
        ];
        if line.numeric_tokens.as_slice() != expected_tokens.as_slice() {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }
        if !bound_item_lines.insert(desc_line) {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }

        // Line math identity: round_half_even(qty * unit_price, scale) == line_total
        let expected_total = qty
            .mul_round_half_even(price, currency_scale)
            .map_err(map_decimal_err)?;
        if expected_total != total {
            return Err(FinanceRefuseReasonCode::LineItemMathMismatch);
        }
        identity_checks = identity_checks.saturating_add(1);
        running_subtotal = running_subtotal
            .checked_add(total)
            .map_err(map_decimal_err)?;
    }

    // 1-to-1 coverage of all 3-numeric-token rows in the document.
    if bound_item_lines != table_row_lines {
        return Err(FinanceRefuseReasonCode::RowBindingFailed);
    }

    // Summary rows with closed label binding AND 1-to-1 inventory coverage.
    let mut bound_summary_lines = BTreeSet::new();
    let subtotal = verify_money(doc, &inv.subtotal, doc_currency, currency_scale, spans)?;
    check_invoice_summary_row(
        lines,
        inv.subtotal.span,
        &["subtotal"],
        &mut bound_summary_lines,
    )?;
    if running_subtotal != subtotal {
        return Err(FinanceRefuseReasonCode::SubtotalMismatch);
    }
    identity_checks = identity_checks.saturating_add(1);

    let tax = match &inv.tax_amount {
        Some(t) => {
            let val = verify_money(doc, t, doc_currency, currency_scale, spans)?;
            if val.is_negative() {
                return Err(FinanceRefuseReasonCode::InvalidDecimal);
            }
            check_invoice_summary_row(
                lines,
                t.span,
                &["tax", "sales tax", "vat"],
                &mut bound_summary_lines,
            )?;
            val
        }
        None => ExactDecimal::zero(currency_scale),
    };

    let effective_discount = match &inv.discount_amount {
        Some(d) => {
            let val = verify_money(doc, d, doc_currency, currency_scale, spans)?;
            check_invoice_summary_row(lines, d.span, &["discount"], &mut bound_summary_lines)?;
            val.checked_abs().map_err(map_decimal_err)?
        }
        None => ExactDecimal::zero(currency_scale),
    };

    let total_amount = verify_money(doc, &inv.total_amount, doc_currency, currency_scale, spans)?;
    if total_amount.is_negative() {
        return Err(FinanceRefuseReasonCode::InvalidDecimal);
    }
    check_invoice_summary_row(
        lines,
        inv.total_amount.span,
        &["total", "total due", "amount due"],
        &mut bound_summary_lines,
    )?;

    // Bidirectional summary-row inventory: no extra tax, shipping, or conflicting total rows.
    let curr_suffix = format!(" {}", doc_currency.to_ascii_lowercase());
    for (idx, line) in lines.lines.iter().enumerate() {
        if bound_item_lines.contains(&idx) || bound_summary_lines.contains(&idx) {
            continue;
        }
        if let Some(&tok) = line.numeric_tokens.first() {
            if let Some(label) = leading_label_before_span(line, tok) {
                let stripped = label.strip_suffix(&curr_suffix).unwrap_or(&label);
                if INVOICE_INVENTORY_SUMMARY_LABELS.contains(&stripped) {
                    return Err(FinanceRefuseReasonCode::RowBindingFailed);
                }
            }
        }
    }

    let expected_grand = subtotal
        .checked_add(tax)
        .and_then(|v| v.checked_sub(effective_discount))
        .map_err(map_decimal_err)?;
    if expected_grand != total_amount {
        return Err(FinanceRefuseReasonCode::TotalMismatch);
    }
    identity_checks = identity_checks.saturating_add(1);

    Ok(FinanceVerification {
        schema_valid: true,
        spans_grounded: true,
        rows_bound: true,
        sections_bound: true,
        identities_verified: true,
        field_count: spans.count_u32(),
        line_item_count: u32::try_from(inv.line_items.len()).unwrap_or(u32::MAX),
        identity_checks_passed: identity_checks,
    })
}

/// Whole-document multi-column guard for financial statements (Spec 01 §2.4).
fn check_single_period_statement(lines: &LineTable<'_>) -> Result<(), FinanceRefuseReasonCode> {
    for line in &lines.lines {
        if line.numeric_tokens.len() >= 2 {
            return Err(FinanceRefuseReasonCode::MultiPeriodUnsupported);
        }
    }
    Ok(())
}

struct SectionBounds {
    heading_line: usize,
    total_line: usize,
    detail_monetary_lines: BTreeSet<usize>,
}

fn locate_section(
    lines: &LineTable<'_>,
    heading_aliases: &[&str],
    total_aliases: &[&str],
) -> Result<SectionBounds, FinanceRefuseReasonCode> {
    let mut heading_idx: Option<usize> = None;
    for (idx, line) in lines.lines.iter().enumerate() {
        if !line.numeric_tokens.is_empty() {
            continue;
        }
        let norm = normalize_label(line.text);
        if heading_aliases.iter().any(|alias| *alias == norm) {
            if heading_idx.is_some() {
                return Err(FinanceRefuseReasonCode::SectionBindingFailed);
            }
            heading_idx = Some(idx);
        }
    }
    let heading_line = heading_idx.ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;

    let mut total_idx: Option<usize> = None;
    let mut detail_monetary_lines = BTreeSet::new();
    let start_scan = heading_line.saturating_add(1);

    for (idx, line) in lines.lines.iter().enumerate().skip(start_scan) {
        if let Some(&tok) = line.numeric_tokens.first() {
            let label = leading_label_before_span(line, tok)
                .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
            if total_aliases.iter().any(|alias| *alias == label) {
                total_idx = Some(idx);
                break;
            }
            // Reject intermediate subtotals inside a section (Spec 01 §2.4).
            if label.starts_with("total ") || label == "subtotal" {
                return Err(FinanceRefuseReasonCode::SectionBindingFailed);
            }
            detail_monetary_lines.insert(idx);
        }
    }

    let total_line = total_idx.ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
    Ok(SectionBounds {
        heading_line,
        total_line,
        detail_monetary_lines,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_section_lines(
    doc: &str,
    lines: &LineTable<'_>,
    section: &SectionBounds,
    extracted_lines: &[StatementLine],
    extracted_total: &GroundedDecimal,
    doc_currency: &str,
    currency_scale: u8,
    spans: &mut SpanTracker,
) -> Result<(Vec<ExactDecimal>, ExactDecimal), FinanceRefuseReasonCode> {
    let mut bound_lines = BTreeSet::new();
    let mut values = Vec::with_capacity(extracted_lines.len());

    for item in extracted_lines {
        verify_text(doc, &item.label, spans)?;
        let val = verify_money(doc, &item.amount, doc_currency, currency_scale, spans)?;
        let label_line = lines
            .line_for_span(item.label.span)
            .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
        let amount_line = lines
            .line_for_span(item.amount.span)
            .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
        if label_line != amount_line || item.label.span.end > item.amount.span.start {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }
        if !section.detail_monetary_lines.contains(&amount_line) {
            return Err(FinanceRefuseReasonCode::SectionBindingFailed);
        }
        let doc_line = lines
            .get(amount_line)
            .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
        if doc_line.numeric_tokens.first().copied() != Some(item.amount.span) {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }
        if !bound_lines.insert(amount_line) {
            return Err(FinanceRefuseReasonCode::RowBindingFailed);
        }
        values.push(val);
    }

    if bound_lines != section.detail_monetary_lines {
        return Err(FinanceRefuseReasonCode::SectionBindingFailed);
    }

    let total_val = verify_money(doc, extracted_total, doc_currency, currency_scale, spans)?;
    let total_line_idx = lines
        .line_for_span(extracted_total.span)
        .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
    if total_line_idx != section.total_line {
        return Err(FinanceRefuseReasonCode::SectionBindingFailed);
    }
    let total_doc_line = lines
        .get(total_line_idx)
        .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
    if total_doc_line.numeric_tokens.first().copied() != Some(extracted_total.span) {
        return Err(FinanceRefuseReasonCode::SectionBindingFailed);
    }

    Ok((values, total_val))
}

fn sum_decimals(vals: &[ExactDecimal], scale: u8) -> Result<ExactDecimal, FinanceRefuseReasonCode> {
    let mut acc = ExactDecimal::zero(scale);
    for &v in vals {
        acc = acc.checked_add(v).map_err(map_decimal_err)?;
    }
    Ok(acc)
}

const DERIVED_SUMMARY_LABELS: &[&str] = &[
    "total liabilities and equity",
    "operating income",
    "income before tax",
];

fn verify_remaining_monetary_lines(
    lines: &LineTable<'_>,
    covered_lines: &BTreeSet<usize>,
) -> Result<(), FinanceRefuseReasonCode> {
    for (idx, line) in lines.lines.iter().enumerate() {
        if line.numeric_tokens.is_empty() || covered_lines.contains(&idx) {
            continue;
        }
        let Some(&tok) = line.numeric_tokens.first() else {
            continue;
        };
        let label = leading_label_before_span(line, tok)
            .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
        if !DERIVED_SUMMARY_LABELS
            .iter()
            .any(|allowed| *allowed == label)
        {
            return Err(FinanceRefuseReasonCode::SectionBindingFailed);
        }
    }
    Ok(())
}

fn validate_balance_sheet(
    policy: &KeelFinancePolicyV1,
    doc: &str,
    lines: &LineTable<'_>,
    doc_currency: &str,
    currency_scale: u8,
    bs: &BalanceSheetExtraction,
    spans: &mut SpanTracker,
) -> Result<FinanceVerification, FinanceRefuseReasonCode> {
    check_single_period_statement(lines)?;

    if bs.assets.is_empty() || bs.liabilities.is_empty() || bs.equity.is_empty() {
        return Err(FinanceRefuseReasonCode::SchemaViolation);
    }
    let total_lines = bs
        .assets
        .len()
        .saturating_add(bs.liabilities.len())
        .saturating_add(bs.equity.len());
    if total_lines > policy.max_total_statement_lines {
        return Err(FinanceRefuseReasonCode::ResourceLimitExceeded);
    }

    verify_text(doc, &bs.entity_name, spans)?;
    let _as_of = verify_date(doc, &bs.as_of_date, spans)?;
    verify_currency(doc, &bs.currency, doc_currency, spans)?;

    let assets_sec = locate_section(lines, &["assets"], &["total assets"])?;
    let liab_sec = locate_section(lines, &["liabilities"], &["total liabilities"])?;
    let eq_sec = locate_section(lines, &["equity"], &["total equity"])?;

    if assets_sec.total_line >= liab_sec.heading_line || liab_sec.total_line >= eq_sec.heading_line
    {
        return Err(FinanceRefuseReasonCode::SectionBindingFailed);
    }

    let (asset_vals, total_assets) = verify_section_lines(
        doc,
        lines,
        &assets_sec,
        &bs.assets,
        &bs.total_assets,
        doc_currency,
        currency_scale,
        spans,
    )?;
    let (liab_vals, total_liabilities) = verify_section_lines(
        doc,
        lines,
        &liab_sec,
        &bs.liabilities,
        &bs.total_liabilities,
        doc_currency,
        currency_scale,
        spans,
    )?;
    let (eq_vals, total_equity) = verify_section_lines(
        doc,
        lines,
        &eq_sec,
        &bs.equity,
        &bs.total_equity,
        doc_currency,
        currency_scale,
        spans,
    )?;

    let mut covered = BTreeSet::new();
    for sec in [&assets_sec, &liab_sec, &eq_sec] {
        for &l in &sec.detail_monetary_lines {
            covered.insert(l);
        }
        covered.insert(sec.total_line);
    }
    verify_remaining_monetary_lines(lines, &covered)?;

    if sum_decimals(&asset_vals, currency_scale)? != total_assets
        || sum_decimals(&liab_vals, currency_scale)? != total_liabilities
        || sum_decimals(&eq_vals, currency_scale)? != total_equity
    {
        return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
    }
    let rhs = total_liabilities
        .checked_add(total_equity)
        .map_err(map_decimal_err)?;
    if total_assets != rhs {
        return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
    }

    Ok(FinanceVerification {
        schema_valid: true,
        spans_grounded: true,
        rows_bound: true,
        sections_bound: true,
        identities_verified: true,
        field_count: spans.count_u32(),
        line_item_count: u32::try_from(total_lines).unwrap_or(u32::MAX),
        identity_checks_passed: 4,
    })
}

fn check_uniform_expense_sign(values: &[ExactDecimal]) -> Result<(), FinanceRefuseReasonCode> {
    let mut saw_pos = false;
    let mut saw_neg = false;
    for &v in values {
        if v.is_positive() {
            saw_pos = true;
        } else if v.is_negative() {
            saw_neg = true;
        }
    }
    if saw_pos && saw_neg {
        return Err(FinanceRefuseReasonCode::AmbiguousSignConvention);
    }
    Ok(())
}

fn bind_summary_line(
    lines: &LineTable<'_>,
    span: ByteSpan,
    allowed_labels: &[&str],
    covered: &mut BTreeSet<usize>,
) -> Result<(), FinanceRefuseReasonCode> {
    let line_idx = lines
        .line_for_span(span)
        .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
    if !covered.insert(line_idx) {
        return Err(FinanceRefuseReasonCode::SectionBindingFailed);
    }
    let line = lines
        .get(line_idx)
        .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
    if line.numeric_tokens.first().copied() != Some(span) {
        return Err(FinanceRefuseReasonCode::SectionBindingFailed);
    }
    let label = leading_label_before_span(line, span)
        .ok_or(FinanceRefuseReasonCode::SectionBindingFailed)?;
    if !allowed_labels.iter().any(|allowed| *allowed == label) {
        return Err(FinanceRefuseReasonCode::SectionBindingFailed);
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn validate_income_statement(
    policy: &KeelFinancePolicyV1,
    doc: &str,
    lines: &LineTable<'_>,
    doc_currency: &str,
    currency_scale: u8,
    inc: &IncomeStatementExtraction,
    spans: &mut SpanTracker,
) -> Result<FinanceVerification, FinanceRefuseReasonCode> {
    check_single_period_statement(lines)?;

    if inc.revenue.is_empty() || inc.operating_expenses.is_empty() {
        return Err(FinanceRefuseReasonCode::SchemaViolation);
    }
    if inc.cogs.is_empty() != inc.total_cogs.is_none() {
        return Err(FinanceRefuseReasonCode::SchemaViolation);
    }
    if inc.gross_profit.is_some() && inc.total_cogs.is_none() {
        return Err(FinanceRefuseReasonCode::SchemaViolation);
    }
    let total_lines = inc
        .revenue
        .len()
        .saturating_add(inc.cogs.len())
        .saturating_add(inc.operating_expenses.len());
    if total_lines > policy.max_total_statement_lines {
        return Err(FinanceRefuseReasonCode::ResourceLimitExceeded);
    }

    verify_text(doc, &inc.entity_name, spans)?;
    let start_date = verify_date(doc, &inc.period_start_date, spans)?;
    let end_date = verify_date(doc, &inc.period_end_date, spans)?;
    if end_date < start_date {
        return Err(FinanceRefuseReasonCode::DateOrderInvalid);
    }
    verify_currency(doc, &inc.currency, doc_currency, spans)?;

    let rev_sec = locate_section(lines, &["revenue"], &["total revenue"])?;
    let opex_sec = locate_section(
        lines,
        &["operating expenses"],
        &["total operating expenses"],
    )?;

    let (rev_vals, total_rev) = verify_section_lines(
        doc,
        lines,
        &rev_sec,
        &inc.revenue,
        &inc.total_revenue,
        doc_currency,
        currency_scale,
        spans,
    )?;

    let mut covered = BTreeSet::new();
    for &l in &rev_sec.detail_monetary_lines {
        covered.insert(l);
    }
    covered.insert(rev_sec.total_line);

    let mut expense_values = Vec::new();
    let mut identity_checks: u32 = 0;

    let total_cogs_val = if let Some(total_cogs_field) = &inc.total_cogs {
        let cogs_sec = locate_section(
            lines,
            &["cost of goods sold", "cogs"],
            &["total cost of goods sold", "total cogs"],
        )?;
        if rev_sec.total_line >= cogs_sec.heading_line
            || cogs_sec.total_line >= opex_sec.heading_line
        {
            return Err(FinanceRefuseReasonCode::SectionBindingFailed);
        }
        let (cogs_vals, total_cogs) = verify_section_lines(
            doc,
            lines,
            &cogs_sec,
            &inc.cogs,
            total_cogs_field,
            doc_currency,
            currency_scale,
            spans,
        )?;
        for &l in &cogs_sec.detail_monetary_lines {
            covered.insert(l);
        }
        covered.insert(cogs_sec.total_line);

        if sum_decimals(&cogs_vals, currency_scale)? != total_cogs {
            return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
        }
        identity_checks = identity_checks.saturating_add(1);
        expense_values.extend(cogs_vals);
        expense_values.push(total_cogs);
        Some(total_cogs)
    } else {
        if rev_sec.total_line >= opex_sec.heading_line {
            return Err(FinanceRefuseReasonCode::SectionBindingFailed);
        }
        None
    };

    let (opex_vals, total_opex) = verify_section_lines(
        doc,
        lines,
        &opex_sec,
        &inc.operating_expenses,
        &inc.total_operating_expenses,
        doc_currency,
        currency_scale,
        spans,
    )?;
    for &l in &opex_sec.detail_monetary_lines {
        covered.insert(l);
    }
    covered.insert(opex_sec.total_line);
    expense_values.extend(&opex_vals);
    expense_values.push(total_opex);

    let gross_profit_val = match &inc.gross_profit {
        Some(gp) => {
            let val = verify_money(doc, gp, doc_currency, currency_scale, spans)?;
            bind_summary_line(lines, gp.span, &["gross profit"], &mut covered)?;
            Some(val)
        }
        None => None,
    };

    let other_val = match &inc.other_income_expense {
        Some(other) => {
            let val = verify_money(doc, other, doc_currency, currency_scale, spans)?;
            bind_summary_line(
                lines,
                other.span,
                &[
                    "other income",
                    "other expense",
                    "other income / expense",
                    "other income/expense",
                    "other income (expense)",
                    "other income and expense",
                ],
                &mut covered,
            )?;
            val
        }
        None => ExactDecimal::zero(currency_scale),
    };

    let tax_val = match &inc.tax_expense {
        Some(tax) => {
            let val = verify_money(doc, tax, doc_currency, currency_scale, spans)?;
            bind_summary_line(
                lines,
                tax.span,
                &[
                    "tax",
                    "tax expense",
                    "income tax",
                    "income tax expense",
                    "provision for income taxes",
                ],
                &mut covered,
            )?;
            expense_values.push(val);
            val
        }
        None => ExactDecimal::zero(currency_scale),
    };

    let net_income = verify_money(doc, &inc.net_income, doc_currency, currency_scale, spans)?;
    bind_summary_line(
        lines,
        inc.net_income.span,
        &["net income", "net profit", "net loss", "net income (loss)"],
        &mut covered,
    )?;
    if let Some(ni_line_idx) = lines.line_for_span(inc.net_income.span) {
        if let Some(ni_line) = lines.get(ni_line_idx) {
            if leading_label_before_span(ni_line, inc.net_income.span).as_deref()
                == Some("net loss")
                && net_income.is_positive()
            {
                return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
            }
        }
    }

    verify_remaining_monetary_lines(lines, &covered)?;
    check_uniform_expense_sign(&expense_values)?;

    // Identity 1: Σ(revenue) == total_revenue
    if sum_decimals(&rev_vals, currency_scale)? != total_rev {
        return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
    }
    identity_checks = identity_checks.saturating_add(1);

    // Identity 2 (optional): total_revenue - |total_cogs| == gross_profit
    let abs_cogs = match total_cogs_val {
        Some(c) => c.checked_abs().map_err(map_decimal_err)?,
        None => ExactDecimal::zero(currency_scale),
    };
    if let Some(gp) = gross_profit_val {
        let expected_gp = total_rev.checked_sub(abs_cogs).map_err(map_decimal_err)?;
        if expected_gp != gp {
            return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
        }
        identity_checks = identity_checks.saturating_add(1);
    }

    // Identity 3: Σ(operating_expenses) == total_operating_expenses
    if sum_decimals(&opex_vals, currency_scale)? != total_opex {
        return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
    }
    identity_checks = identity_checks.saturating_add(1);

    // Identity 4: total_revenue - |total_cogs| - |total_opex| + other - |tax| == net_income
    let abs_opex = total_opex.checked_abs().map_err(map_decimal_err)?;
    let abs_tax = tax_val.checked_abs().map_err(map_decimal_err)?;
    let expected_net = total_rev
        .checked_sub(abs_cogs)
        .and_then(|v| v.checked_sub(abs_opex))
        .and_then(|v| v.checked_add(other_val))
        .and_then(|v| v.checked_sub(abs_tax))
        .map_err(map_decimal_err)?;
    if expected_net != net_income {
        return Err(FinanceRefuseReasonCode::AccountingIdentityFailed);
    }
    identity_checks = identity_checks.saturating_add(1);

    Ok(FinanceVerification {
        schema_valid: true,
        spans_grounded: true,
        rows_bound: true,
        sections_bound: true,
        identities_verified: true,
        field_count: spans.count_u32(),
        line_item_count: u32::try_from(total_lines).unwrap_or(u32::MAX),
        identity_checks_passed: identity_checks,
    })
}
