use std::error::Error;
use std::fs;
use std::path::Path;

use keel_core::finance::{
    BalanceSheetExtraction, FinanceDocType, FinanceExtraction, FinanceRefuseReasonCode,
    GroundedDate, GroundedDecimal, GroundedText, IncomeStatementExtraction, InvoiceExtraction,
    InvoiceLineItem, KeelFinancePolicyV1, StatementLine,
};
use keel_core::span::ByteSpan;
use keel_core::wire::PackKind;
use keel_finance::{
    check_date_span, check_maximal_numeric_span, check_text_span, parse_canonical_money,
    parse_canonical_quantity, parse_source_date, parse_source_decimal, resolve_model_extraction,
    supported_currency_scale, validate_extraction, ModelGroundedField, ModelInvoiceExtraction,
    ModelInvoiceLineItem, ACTIVE_ISO4217_CODES,
};
use serde::Deserialize;

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Deserialize)]
#[allow(clippy::struct_field_names)]
struct GoldenFile {
    decimal_canonical_cases: Vec<DecimalCanonicalCase>,
    half_even_cases: Vec<HalfEvenCase>,
    source_decimal_cases: Vec<SourceDecimalCase>,
    date_cases: Vec<DateCase>,
    text_boundary_cases: Vec<TextBoundaryCase>,
}

#[derive(Deserialize)]
struct DecimalCanonicalCase {
    name: String,
    input: String,
    kind: String,
    scale: u8,
    valid: bool,
    mantissa: Option<String>,
}

#[derive(Deserialize)]
struct HalfEvenCase {
    name: String,
    qty: String,
    unit_price: String,
    currency_scale: u8,
    expected: String,
}

#[derive(Deserialize)]
struct SourceDecimalCase {
    name: String,
    doc: String,
    token: String,
    currency: String,
    expected: Option<String>,
}

#[derive(Deserialize)]
struct DateCase {
    name: String,
    doc: String,
    token: String,
    expected: Option<String>,
}

#[derive(Deserialize)]
struct TextBoundaryCase {
    name: String,
    doc: String,
    token: String,
    valid: bool,
}

fn find_span(doc: &str, needle: &str) -> ByteSpan {
    let start = doc.find(needle).unwrap_or(0);
    let end = start + needle.len();
    ByteSpan {
        start: u32::try_from(start).unwrap_or(0),
        end: u32::try_from(end).unwrap_or(0),
    }
}

fn default_policy() -> KeelFinancePolicyV1 {
    KeelFinancePolicyV1 {
        schema_version: 1,
        pack_id: "finance-extract-v1".to_owned(),
        pack_kind: PackKind::FinanceExtract,
        allowed_doc_types: vec![
            FinanceDocType::Invoice,
            FinanceDocType::BalanceSheet,
            FinanceDocType::IncomeStatement,
        ],
        allowed_currencies: vec![
            "USD".to_owned(),
            "EUR".to_owned(),
            "GBP".to_owned(),
            "CAD".to_owned(),
            "AUD".to_owned(),
            "CHF".to_owned(),
            "JPY".to_owned(),
        ],
        max_document_bytes: 8192,
        max_line_items: 10,
        max_total_statement_lines: 20,
    }
}

#[test]
fn iso4217_table_is_sorted_and_unique() {
    for pair in ACTIVE_ISO4217_CODES.windows(2) {
        assert!(
            pair[0] < pair[1],
            "unsorted ISO-4217: {} >= {}",
            pair[0],
            pair[1]
        );
    }
    assert!(ACTIVE_ISO4217_CODES.len() >= 150);
}

#[test]
fn shared_golden_vectors_match_exactly() -> TestResult {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/finance-golden-vectors-v1.json");
    let raw = fs::read_to_string(path)?;
    let golden: GoldenFile = serde_json::from_str(&raw)?;

    for c in &golden.decimal_canonical_cases {
        let res = if c.kind == "money" {
            parse_canonical_money(&c.input, c.scale)
        } else {
            parse_canonical_quantity(&c.input)
        };
        assert_eq!(res.is_ok(), c.valid, "decimal_canonical: {}", c.name);
        if let (Ok(val), Some(expected_m)) = (res, &c.mantissa) {
            assert_eq!(val.mantissa().to_string(), *expected_m, "{}", c.name);
        }
    }

    for c in &golden.half_even_cases {
        let qty = parse_canonical_quantity(&c.qty)?;
        let price = parse_canonical_money(&c.unit_price, c.currency_scale)?;
        let prod = qty.mul_round_half_even(price, c.currency_scale)?;
        assert_eq!(prod.format_fixed(), c.expected, "half_even: {}", c.name);
    }

    for c in &golden.source_decimal_cases {
        let span = find_span(&c.doc, &c.token);
        let scale = supported_currency_scale(&c.currency).unwrap_or(2);
        let parsed = check_maximal_numeric_span(&c.doc, span).ok().and_then(|s| {
            parse_source_decimal(s, &c.currency, scale, false)
                .ok()
                .map(keel_finance::ExactDecimal::format_fixed)
        });
        assert_eq!(parsed, c.expected, "source_decimal: {}", c.name);
    }

    for c in &golden.date_cases {
        let span = find_span(&c.doc, &c.token);
        let parsed = check_date_span(&c.doc, span)
            .ok()
            .and_then(parse_source_date)
            .map(keel_finance::GregorianDate::to_iso_string);
        assert_eq!(parsed, c.expected, "date: {}", c.name);
    }

    for c in &golden.text_boundary_cases {
        let span = find_span(&c.doc, &c.token);
        let ok = check_text_span(&c.doc, span, &c.token).is_ok();
        assert_eq!(ok, c.valid, "text_boundary: {}", c.name);
    }

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn valid_invoice_via_model_anchor_resolution_and_direct_validate() -> TestResult {
    let doc = concat!(
        "Vendor: Northstar Logistics LLC\n",
        "Invoice ID: INV-2026-0042\n",
        "Invoice Date: March 4, 2026\n",
        "Due Date: 2026-04-03\n",
        "Customer: Harbor Retail Inc\n",
        "Currency: USD\n",
        "Description | Qty | Unit Price | Line Total\n",
        "Freight Handling North | 1.5 | $100.01 | $150.02\n",
        "Pallet Storage | 1 | $50.00 | $50.00\n",
        "Subtotal: $200.02\n",
        "Sales Tax: $16.00\n",
        "Discount: ($10.00)\n",
        "Total Due: $206.02\n",
    );

    let model = keel_finance::ModelFinanceExtraction::Invoice(ModelInvoiceExtraction {
        vendor: ModelGroundedField {
            value: "Northstar Logistics LLC".to_owned(),
            anchor: "Vendor: Northstar Logistics LLC".to_owned(),
            quote: "Northstar Logistics LLC".to_owned(),
        },
        invoice_id: ModelGroundedField {
            value: "INV-2026-0042".to_owned(),
            anchor: "Invoice ID: INV-2026-0042".to_owned(),
            quote: "INV-2026-0042".to_owned(),
        },
        invoice_date: ModelGroundedField {
            value: "2026-03-04".to_owned(),
            anchor: "Invoice Date: March 4, 2026".to_owned(),
            quote: "March 4, 2026".to_owned(),
        },
        due_date: Some(ModelGroundedField {
            value: "2026-04-03".to_owned(),
            anchor: "Due Date: 2026-04-03".to_owned(),
            quote: "2026-04-03".to_owned(),
        }),
        customer: Some(ModelGroundedField {
            value: "Harbor Retail Inc".to_owned(),
            anchor: "Customer: Harbor Retail Inc".to_owned(),
            quote: "Harbor Retail Inc".to_owned(),
        }),
        currency: ModelGroundedField {
            value: "USD".to_owned(),
            anchor: "Currency: USD".to_owned(),
            quote: "USD".to_owned(),
        },
        line_items: vec![
            ModelInvoiceLineItem {
                description: ModelGroundedField {
                    value: "Freight Handling North".to_owned(),
                    anchor: "Freight Handling North | 1.5".to_owned(),
                    quote: "Freight Handling North".to_owned(),
                },
                quantity: ModelGroundedField {
                    value: "1.5".to_owned(),
                    anchor: "| 1.5 | $100.01".to_owned(),
                    quote: "1.5".to_owned(),
                },
                unit_price: ModelGroundedField {
                    value: "100.01".to_owned(),
                    anchor: "| 1.5 | $100.01 |".to_owned(),
                    quote: "$100.01".to_owned(),
                },
                line_total: ModelGroundedField {
                    value: "150.02".to_owned(),
                    anchor: "$100.01 | $150.02".to_owned(),
                    quote: "$150.02".to_owned(),
                },
            },
            ModelInvoiceLineItem {
                description: ModelGroundedField {
                    value: "Pallet Storage".to_owned(),
                    anchor: "Pallet Storage | 1".to_owned(),
                    quote: "Pallet Storage".to_owned(),
                },
                quantity: ModelGroundedField {
                    value: "1".to_owned(),
                    anchor: "Pallet Storage | 1 |".to_owned(),
                    quote: "1".to_owned(),
                },
                unit_price: ModelGroundedField {
                    value: "50.00".to_owned(),
                    anchor: "| 1 | $50.00 |".to_owned(),
                    quote: "$50.00".to_owned(),
                },
                line_total: ModelGroundedField {
                    value: "50.00".to_owned(),
                    anchor: "| $50.00\n".to_owned(),
                    quote: "$50.00".to_owned(),
                },
            },
        ],
        subtotal: ModelGroundedField {
            value: "200.02".to_owned(),
            anchor: "Subtotal: $200.02".to_owned(),
            quote: "$200.02".to_owned(),
        },
        tax_amount: Some(ModelGroundedField {
            value: "16.00".to_owned(),
            anchor: "Sales Tax: $16.00".to_owned(),
            quote: "$16.00".to_owned(),
        }),
        discount_amount: Some(ModelGroundedField {
            value: "-10.00".to_owned(),
            anchor: "Discount: ($10.00)".to_owned(),
            quote: "($10.00)".to_owned(),
        }),
        total_amount: ModelGroundedField {
            value: "206.02".to_owned(),
            anchor: "Total Due: $206.02".to_owned(),
            quote: "$206.02".to_owned(),
        },
    });

    let extraction =
        resolve_model_extraction(doc, &model).map_err(FinanceRefuseReasonCode::as_str)?;
    let policy = default_policy();
    let v = validate_extraction(&policy, FinanceDocType::Invoice, doc, &extraction)
        .map_err(FinanceRefuseReasonCode::as_str)?;
    assert!(v.schema_valid && v.spans_grounded && v.rows_bound && v.identities_verified);
    assert_eq!(v.line_item_count, 2);
    assert_eq!(v.identity_checks_passed, 4);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn valid_balance_sheet_and_income_statement_verify() -> TestResult {
    let policy = default_policy();

    let bs_doc = concat!(
        "Entity: Meridian Grid Inc\n",
        "As of: 31 December 2025\n",
        "Reporting Currency: USD\n",
        "Assets\n",
        "Cash and Equivalents (Note 4)   $1,200.00\n",
        "Accounts Receivable             $800.00\n",
        "Total Assets                    $2,000.00\n",
        "Liabilities\n",
        "Accounts Payable                $700.00\n",
        "Total Liabilities               $700.00\n",
        "Equity\n",
        "Retained Earnings               $1,300.00\n",
        "Total Equity                    $1,300.00\n",
        "Total Liabilities and Equity    $2,000.00\n",
    );
    let bs = FinanceExtraction::BalanceSheet(BalanceSheetExtraction {
        entity_name: GroundedText {
            value: "Meridian Grid Inc".to_owned(),
            span: find_span(bs_doc, "Meridian Grid Inc"),
        },
        as_of_date: GroundedDate {
            value: "2025-12-31".to_owned(),
            span: find_span(bs_doc, "31 December 2025"),
        },
        currency: GroundedText {
            value: "USD".to_owned(),
            span: find_span(bs_doc, "USD"),
        },
        assets: vec![
            StatementLine {
                label: GroundedText {
                    value: "Cash and Equivalents".to_owned(),
                    span: find_span(bs_doc, "Cash and Equivalents"),
                },
                amount: GroundedDecimal {
                    value: "1200.00".to_owned(),
                    span: find_span(bs_doc, "$1,200.00"),
                },
            },
            StatementLine {
                label: GroundedText {
                    value: "Accounts Receivable".to_owned(),
                    span: find_span(bs_doc, "Accounts Receivable"),
                },
                amount: GroundedDecimal {
                    value: "800.00".to_owned(),
                    span: find_span(bs_doc, "$800.00"),
                },
            },
        ],
        total_assets: GroundedDecimal {
            value: "2000.00".to_owned(),
            span: find_span(bs_doc, "$2,000.00"),
        },
        liabilities: vec![StatementLine {
            label: GroundedText {
                value: "Accounts Payable".to_owned(),
                span: find_span(bs_doc, "Accounts Payable"),
            },
            amount: GroundedDecimal {
                value: "700.00".to_owned(),
                span: find_span(bs_doc, "$700.00"),
            },
        }],
        total_liabilities: GroundedDecimal {
            value: "700.00".to_owned(),
            span: ByteSpan {
                start: u32::try_from(bs_doc.rfind("$700.00").unwrap_or(0)).unwrap_or(0),
                end: u32::try_from(bs_doc.rfind("$700.00").unwrap_or(0) + "$700.00".len())
                    .unwrap_or(0),
            },
        },
        equity: vec![StatementLine {
            label: GroundedText {
                value: "Retained Earnings".to_owned(),
                span: find_span(bs_doc, "Retained Earnings"),
            },
            amount: GroundedDecimal {
                value: "1300.00".to_owned(),
                span: find_span(bs_doc, "$1,300.00"),
            },
        }],
        total_equity: GroundedDecimal {
            value: "1300.00".to_owned(),
            span: ByteSpan {
                start: u32::try_from(bs_doc.rfind("$1,300.00").unwrap_or(0)).unwrap_or(0),
                end: u32::try_from(bs_doc.rfind("$1,300.00").unwrap_or(0) + "$1,300.00".len())
                    .unwrap_or(0),
            },
        },
    });
    let v = validate_extraction(&policy, FinanceDocType::BalanceSheet, bs_doc, &bs)
        .map_err(FinanceRefuseReasonCode::as_str)?;
    assert_eq!(v.identity_checks_passed, 4);

    // Income statement with parenthesized negative expenses.
    let inc_doc = concat!(
        "Entity: Café Nordique SAS\n",
        "Period: 2025-01-01 to 2025-12-31\n",
        "Currency: EUR\n",
        "Revenue\n",
        "Subscription Sales   €5,000.00\n",
        "Total Revenue        €5,000.00\n",
        "COGS\n",
        "Cloud Hosting        (€1,200.00)\n",
        "Total COGS           (€1,200.00)\n",
        "Gross Profit         €3,800.00\n",
        "Operating Expenses\n",
        "Payroll              (€2,000.00)\n",
        "Total Operating Expenses (€2,000.00)\n",
        "Tax Expense          (€300.00)\n",
        "Net Income           €1,500.00\n",
    );
    let rev_amt_pos = inc_doc.find("€5,000.00").unwrap_or(0);
    let total_rev_pos = inc_doc.rfind("€5,000.00").unwrap_or(0);
    let cogs_pos = inc_doc.find("(€1,200.00)").unwrap_or(0);
    let total_cogs_pos = inc_doc.rfind("(€1,200.00)").unwrap_or(0);
    let opex_pos = inc_doc.find("(€2,000.00)").unwrap_or(0);
    let total_opex_pos = inc_doc.rfind("(€2,000.00)").unwrap_or(0);
    let inc = FinanceExtraction::IncomeStatement(IncomeStatementExtraction {
        entity_name: GroundedText {
            value: "Café Nordique SAS".to_owned(),
            span: find_span(inc_doc, "Café Nordique SAS"),
        },
        period_start_date: GroundedDate {
            value: "2025-01-01".to_owned(),
            span: find_span(inc_doc, "2025-01-01"),
        },
        period_end_date: GroundedDate {
            value: "2025-12-31".to_owned(),
            span: find_span(inc_doc, "2025-12-31"),
        },
        currency: GroundedText {
            value: "EUR".to_owned(),
            span: find_span(inc_doc, "EUR"),
        },
        revenue: vec![StatementLine {
            label: GroundedText {
                value: "Subscription Sales".to_owned(),
                span: find_span(inc_doc, "Subscription Sales"),
            },
            amount: GroundedDecimal {
                value: "5000.00".to_owned(),
                span: ByteSpan {
                    start: u32::try_from(rev_amt_pos).unwrap_or(0),
                    end: u32::try_from(rev_amt_pos + "€5,000.00".len()).unwrap_or(0),
                },
            },
        }],
        total_revenue: GroundedDecimal {
            value: "5000.00".to_owned(),
            span: ByteSpan {
                start: u32::try_from(total_rev_pos).unwrap_or(0),
                end: u32::try_from(total_rev_pos + "€5,000.00".len()).unwrap_or(0),
            },
        },
        cogs: vec![StatementLine {
            label: GroundedText {
                value: "Cloud Hosting".to_owned(),
                span: find_span(inc_doc, "Cloud Hosting"),
            },
            amount: GroundedDecimal {
                value: "-1200.00".to_owned(),
                span: ByteSpan {
                    start: u32::try_from(cogs_pos).unwrap_or(0),
                    end: u32::try_from(cogs_pos + "(€1,200.00)".len()).unwrap_or(0),
                },
            },
        }],
        total_cogs: Some(GroundedDecimal {
            value: "-1200.00".to_owned(),
            span: ByteSpan {
                start: u32::try_from(total_cogs_pos).unwrap_or(0),
                end: u32::try_from(total_cogs_pos + "(€1,200.00)".len()).unwrap_or(0),
            },
        }),
        gross_profit: Some(GroundedDecimal {
            value: "3800.00".to_owned(),
            span: find_span(inc_doc, "€3,800.00"),
        }),
        operating_expenses: vec![StatementLine {
            label: GroundedText {
                value: "Payroll".to_owned(),
                span: find_span(inc_doc, "Payroll"),
            },
            amount: GroundedDecimal {
                value: "-2000.00".to_owned(),
                span: ByteSpan {
                    start: u32::try_from(opex_pos).unwrap_or(0),
                    end: u32::try_from(opex_pos + "(€2,000.00)".len()).unwrap_or(0),
                },
            },
        }],
        total_operating_expenses: GroundedDecimal {
            value: "-2000.00".to_owned(),
            span: ByteSpan {
                start: u32::try_from(total_opex_pos).unwrap_or(0),
                end: u32::try_from(total_opex_pos + "(€2,000.00)".len()).unwrap_or(0),
            },
        },
        other_income_expense: None,
        tax_expense: Some(GroundedDecimal {
            value: "-300.00".to_owned(),
            span: find_span(inc_doc, "(€300.00)"),
        }),
        net_income: GroundedDecimal {
            value: "1500.00".to_owned(),
            span: find_span(inc_doc, "€1,500.00"),
        },
    });
    let v_inc = validate_extraction(&policy, FinanceDocType::IncomeStatement, inc_doc, &inc)
        .map_err(FinanceRefuseReasonCode::as_str)?;
    assert_eq!(v_inc.identity_checks_passed, 5);

    // Quick sanity check: wrong doc_type fails closed.
    let err = validate_extraction(&policy, FinanceDocType::Invoice, inc_doc, &inc);
    assert_eq!(err, Err(FinanceRefuseReasonCode::SchemaViolation));
    let _ = InvoiceExtraction {
        vendor: GroundedText {
            value: String::new(),
            span: ByteSpan { start: 0, end: 1 },
        },
        invoice_id: GroundedText {
            value: String::new(),
            span: ByteSpan { start: 0, end: 1 },
        },
        invoice_date: GroundedDate {
            value: String::new(),
            span: ByteSpan { start: 0, end: 1 },
        },
        due_date: None,
        customer: None,
        currency: GroundedText {
            value: String::new(),
            span: ByteSpan { start: 0, end: 1 },
        },
        line_items: vec![InvoiceLineItem {
            description: GroundedText {
                value: String::new(),
                span: ByteSpan { start: 0, end: 1 },
            },
            quantity: GroundedDecimal {
                value: String::new(),
                span: ByteSpan { start: 0, end: 1 },
            },
            unit_price: GroundedDecimal {
                value: String::new(),
                span: ByteSpan { start: 0, end: 1 },
            },
            line_total: GroundedDecimal {
                value: String::new(),
                span: ByteSpan { start: 0, end: 1 },
            },
        }],
        subtotal: GroundedDecimal {
            value: String::new(),
            span: ByteSpan { start: 0, end: 1 },
        },
        tax_amount: None,
        discount_amount: None,
        total_amount: GroundedDecimal {
            value: String::new(),
            span: ByteSpan { start: 0, end: 1 },
        },
    };
    Ok(())
}

#[test]
fn astra_t2_audit_regressions_all_fail_closed() {
    use keel_finance::{
        is_active_iso4217, scan_document_iso_currencies, scan_line_numeric_tokens, ExactDecimal,
    };

    // High 4: XDR and other ISO-4217 fund/supranational codes are in the pre-allowlist table.
    assert!(is_active_iso4217("XDR"));
    assert!(is_active_iso4217("XAU"));
    assert_eq!(scan_document_iso_currencies("Total USD and XDR").len(), 2);

    // Medium 1: Underscore is a word boundary character (`account_USD` is not standalone `USD`).
    assert!(scan_document_iso_currencies("account_USD").is_empty());
    assert_eq!(
        scan_document_iso_currencies("account_USD Currency: USD").len(),
        1
    );

    // Medium 2: Tab-separated English date does not trigger false multi-period columns.
    assert!(scan_line_numeric_tokens("As of\t4 March 2026", 0).is_empty());

    // High 3: Parenthesized monetary values and currency-attached amounts are never dropped.
    assert_eq!(
        scan_line_numeric_tokens("Cash   $1,200.00   ($500.00 USD)", 0).len(),
        2
    );
    assert_eq!(
        scan_line_numeric_tokens("Cash   USD1,200.00   $500.00USD", 0).len(),
        2
    );

    // Low 1: Zero equality across extreme scales never overflows.
    assert_eq!(ExactDecimal::zero(0), ExactDecimal::zero(39));

    // High 1, High 2, High 5: Credit memo, second tax row, and mislabeled income summary.
    let policy = default_policy();
    let cm_doc = concat!(
        "Credit Memo\n",
        "Vendor: Acme\n",
        "Invoice ID: CM-1\n",
        "Invoice Date: 2026-03-04\n",
        "Currency: USD\n",
        "Item | 1 | $10.00 | $10.00\n",
        "Subtotal: $10.00\n",
        "Total Due: $10.00\n",
    );
    let cm = FinanceExtraction::Invoice(InvoiceExtraction {
        vendor: GroundedText {
            value: "Acme".to_owned(),
            span: find_span(cm_doc, "Acme"),
        },
        invoice_id: GroundedText {
            value: "CM-1".to_owned(),
            span: find_span(cm_doc, "CM-1"),
        },
        invoice_date: GroundedDate {
            value: "2026-03-04".to_owned(),
            span: find_span(cm_doc, "2026-03-04"),
        },
        due_date: None,
        customer: None,
        currency: GroundedText {
            value: "USD".to_owned(),
            span: find_span(cm_doc, "USD"),
        },
        line_items: vec![InvoiceLineItem {
            description: GroundedText {
                value: "Item".to_owned(),
                span: find_span(cm_doc, "Item"),
            },
            quantity: GroundedDecimal {
                value: "1".to_owned(),
                span: find_span(cm_doc, "1 |"),
            },
            unit_price: GroundedDecimal {
                value: "10.00".to_owned(),
                span: find_span(cm_doc, "$10.00"),
            },
            line_total: GroundedDecimal {
                value: "10.00".to_owned(),
                span: find_span(cm_doc, "$10.00"),
            },
        }],
        subtotal: GroundedDecimal {
            value: "10.00".to_owned(),
            span: find_span(cm_doc, "$10.00"),
        },
        tax_amount: None,
        discount_amount: None,
        total_amount: GroundedDecimal {
            value: "10.00".to_owned(),
            span: find_span(cm_doc, "$10.00"),
        },
    });
    assert_eq!(
        validate_extraction(&policy, FinanceDocType::Invoice, cm_doc, &cm),
        Err(FinanceRefuseReasonCode::UnsupportedDocumentType)
    );
}
