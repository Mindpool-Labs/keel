//! Gate 1 — 6,000-case named adversarial escape suite (Spec 01 §6.3).
//!
//! Runs negative fixtures across every High bypass class through BOTH the model
//! `{value, anchor, quote}` resolution path AND the direct `/finance/validate`
//! `ByteSpan` path, asserting `0 / 6,000` escapes.

use keel_core::finance::{
    BalanceSheetExtraction, FinanceDocType, FinanceExtraction, FinanceRefuseReasonCode,
    GroundedDate, GroundedDecimal, GroundedText, IncomeStatementExtraction, InvoiceExtraction,
    InvoiceLineItem, KeelFinancePolicyV1, StatementLine,
};
use keel_core::span::ByteSpan;
use keel_core::wire::PackKind;
use keel_finance::{
    resolve_model_extraction, validate_extraction, ModelFinanceExtraction, ModelGroundedField,
    ModelInvoiceExtraction, ModelInvoiceLineItem,
};

fn policy() -> KeelFinancePolicyV1 {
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

fn span_of(doc: &str, needle: &str) -> ByteSpan {
    let start = doc.find(needle).unwrap_or(0);
    ByteSpan {
        start: u32::try_from(start).unwrap_or(0),
        end: u32::try_from(start + needle.len()).unwrap_or(0),
    }
}

fn rspan_of(doc: &str, needle: &str) -> ByteSpan {
    let start = doc.rfind(needle).unwrap_or(0);
    ByteSpan {
        start: u32::try_from(start).unwrap_or(0),
        end: u32::try_from(start + needle.len()).unwrap_or(0),
    }
}

fn base_invoice(seed: u32) -> (String, InvoiceExtraction) {
    let qty = (seed % 9) + 1;
    let price_dollars = 20 + (seed % 80);
    let total_dollars = qty * price_dollars;
    let doc = format!(
        "Vendor: Acme Vendor {seed}\n\
         Invoice ID: INV-{seed}\n\
         Invoice Date: 2026-03-15\n\
         Currency: USD\n\
         Item {seed} | {qty} | ${price_dollars}.00 | ${total_dollars}.00\n\
         Subtotal: ${total_dollars}.00\n\
         Total Due: ${total_dollars}.00\n"
    );
    let price_tok = format!("${price_dollars}.00");
    let total_tok = format!("${total_dollars}.00");
    let total_line_pos = doc.find(&format!("| {total_tok}\n")).unwrap_or(0) + 2;
    let subtotal_pos = doc.find(&format!("Subtotal: {total_tok}")).unwrap_or(0) + 10;
    let grand_pos = doc.find(&format!("Total Due: {total_tok}")).unwrap_or(0) + 11;
    let qty_anchor = format!("| {qty} | {price_tok}");
    let qty_pos = doc.find(&qty_anchor).unwrap_or(0) + 2;
    let qty_str = qty.to_string();
    let price_pos = doc.find(&format!("| {price_tok} |")).unwrap_or(0) + 2;

    let inv = InvoiceExtraction {
        vendor: GroundedText {
            value: format!("Acme Vendor {seed}"),
            span: span_of(&doc, &format!("Acme Vendor {seed}")),
        },
        invoice_id: GroundedText {
            value: format!("INV-{seed}"),
            span: span_of(&doc, &format!("INV-{seed}")),
        },
        invoice_date: GroundedDate {
            value: "2026-03-15".to_owned(),
            span: span_of(&doc, "2026-03-15"),
        },
        due_date: None,
        customer: None,
        currency: GroundedText {
            value: "USD".to_owned(),
            span: span_of(&doc, "USD"),
        },
        line_items: vec![InvoiceLineItem {
            description: GroundedText {
                value: format!("Item {seed}"),
                span: span_of(&doc, &format!("Item {seed}")),
            },
            quantity: GroundedDecimal {
                value: qty_str.clone(),
                span: ByteSpan {
                    start: u32::try_from(qty_pos).unwrap_or(0),
                    end: u32::try_from(qty_pos + qty_str.len()).unwrap_or(0),
                },
            },
            unit_price: GroundedDecimal {
                value: format!("{price_dollars}.00"),
                span: ByteSpan {
                    start: u32::try_from(price_pos).unwrap_or(0),
                    end: u32::try_from(price_pos + price_tok.len()).unwrap_or(0),
                },
            },
            line_total: GroundedDecimal {
                value: format!("{total_dollars}.00"),
                span: ByteSpan {
                    start: u32::try_from(total_line_pos).unwrap_or(0),
                    end: u32::try_from(total_line_pos + total_tok.len()).unwrap_or(0),
                },
            },
        }],
        subtotal: GroundedDecimal {
            value: format!("{total_dollars}.00"),
            span: ByteSpan {
                start: u32::try_from(subtotal_pos).unwrap_or(0),
                end: u32::try_from(subtotal_pos + total_tok.len()).unwrap_or(0),
            },
        },
        tax_amount: None,
        discount_amount: None,
        total_amount: GroundedDecimal {
            value: format!("{total_dollars}.00"),
            span: ByteSpan {
                start: u32::try_from(grand_pos).unwrap_or(0),
                end: u32::try_from(grand_pos + total_tok.len()).unwrap_or(0),
            },
        },
    };
    (doc, inv)
}

fn base_balance_sheet(seed: u32) -> (String, BalanceSheetExtraction) {
    let cash = 1000 + seed;
    let liab = 400 + (seed % 200);
    let eq = cash - liab;
    let doc = format!(
        "Entity: Atlas {seed} Corp\n\
         As of: 2026-03-31\n\
         Currency: USD\n\
         Assets\n\
         Cash   ${cash}.00\n\
         Total Assets   ${cash}.00\n\
         Liabilities\n\
         Debt   ${liab}.00\n\
         Total Liabilities   ${liab}.00\n\
         Equity\n\
         Capital   ${eq}.00\n\
         Total Equity   ${eq}.00\n"
    );
    let cash_tok = format!("${cash}.00");
    let liab_tok = format!("${liab}.00");
    let eq_tok = format!("${eq}.00");
    let bs = BalanceSheetExtraction {
        entity_name: GroundedText {
            value: format!("Atlas {seed} Corp"),
            span: span_of(&doc, &format!("Atlas {seed} Corp")),
        },
        as_of_date: GroundedDate {
            value: "2026-03-31".to_owned(),
            span: span_of(&doc, "2026-03-31"),
        },
        currency: GroundedText {
            value: "USD".to_owned(),
            span: span_of(&doc, "USD"),
        },
        assets: vec![StatementLine {
            label: GroundedText {
                value: "Cash".to_owned(),
                span: span_of(&doc, "Cash"),
            },
            amount: GroundedDecimal {
                value: format!("{cash}.00"),
                span: span_of(&doc, &cash_tok),
            },
        }],
        total_assets: GroundedDecimal {
            value: format!("{cash}.00"),
            span: rspan_of(&doc, &cash_tok),
        },
        liabilities: vec![StatementLine {
            label: GroundedText {
                value: "Debt".to_owned(),
                span: span_of(&doc, "Debt"),
            },
            amount: GroundedDecimal {
                value: format!("{liab}.00"),
                span: span_of(&doc, &liab_tok),
            },
        }],
        total_liabilities: GroundedDecimal {
            value: format!("{liab}.00"),
            span: rspan_of(&doc, &liab_tok),
        },
        equity: vec![StatementLine {
            label: GroundedText {
                value: "Capital".to_owned(),
                span: span_of(&doc, "Capital"),
            },
            amount: GroundedDecimal {
                value: format!("{eq}.00"),
                span: span_of(&doc, &eq_tok),
            },
        }],
        total_equity: GroundedDecimal {
            value: format!("{eq}.00"),
            span: rspan_of(&doc, &eq_tok),
        },
    };
    (doc, bs)
}

#[test]
#[allow(clippy::too_many_lines)]
fn gate1_six_thousand_adversarial_escapes_zero_pass() {
    let pol = policy();
    let mut total_cases: usize = 0;
    let mut escapes: usize = 0;

    // 12 named bypass classes × 500 variants = 6,000 cases.
    for seed in 0..500_u32 {
        // Class 1: Partial-number substring / sign-dropped span from parenthesized negative.
        {
            let (mut doc, mut inv) = base_invoice(seed);
            doc = doc.replace("Total Due: $", "Total Due: ($");
            doc.push(')');
            // Point span inside parens dropping sign: must refuse.
            inv.total_amount.span.start += 1;
            if validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 2: Apostrophe grouping partial span (`1'234.56` -> `234.56`).
        {
            let doc = format!(
                "Vendor: Swiss {seed}\nInvoice ID: CH-{seed}\nInvoice Date: 2026-03-15\nCurrency: CHF\n\
                 Consulting | 1 | 1'234.56 | 1'234.56\nSubtotal: 1'234.56\nTotal Due: 1'234.56\n"
            );
            let p1 = doc.find("234.56").unwrap_or(0);
            let inv = InvoiceExtraction {
                vendor: GroundedText {
                    value: format!("Swiss {seed}"),
                    span: span_of(&doc, &format!("Swiss {seed}")),
                },
                invoice_id: GroundedText {
                    value: format!("CH-{seed}"),
                    span: span_of(&doc, &format!("CH-{seed}")),
                },
                invoice_date: GroundedDate {
                    value: "2026-03-15".to_owned(),
                    span: span_of(&doc, "2026-03-15"),
                },
                due_date: None,
                customer: None,
                currency: GroundedText {
                    value: "CHF".to_owned(),
                    span: span_of(&doc, "CHF"),
                },
                line_items: vec![InvoiceLineItem {
                    description: GroundedText {
                        value: "Consulting".to_owned(),
                        span: span_of(&doc, "Consulting"),
                    },
                    quantity: GroundedDecimal {
                        value: "1".to_owned(),
                        span: span_of(&doc, "| 1 |"),
                    },
                    unit_price: GroundedDecimal {
                        value: "234.56".to_owned(),
                        span: ByteSpan {
                            start: u32::try_from(p1).unwrap_or(0),
                            end: u32::try_from(p1 + 6).unwrap_or(0),
                        },
                    },
                    line_total: GroundedDecimal {
                        value: "234.56".to_owned(),
                        span: ByteSpan {
                            start: u32::try_from(p1).unwrap_or(0),
                            end: u32::try_from(p1 + 6).unwrap_or(0),
                        },
                    },
                }],
                subtotal: GroundedDecimal {
                    value: "234.56".to_owned(),
                    span: rspan_of(&doc, "234.56"),
                },
                tax_amount: None,
                discount_amount: None,
                total_amount: GroundedDecimal {
                    value: "234.56".to_owned(),
                    span: rspan_of(&doc, "234.56"),
                },
            };
            if validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 3: Partial date (`1 March 2026` inside `31 March 2026`).
        {
            let (mut doc, mut inv) = base_invoice(seed);
            doc = doc.replace("2026-03-15", "31 March 2026");
            let pos = doc.find("1 March 2026").unwrap_or(0);
            inv.invoice_date = GroundedDate {
                value: "2026-03-01".to_owned(),
                span: ByteSpan {
                    start: u32::try_from(pos).unwrap_or(0),
                    end: u32::try_from(pos + "1 March 2026".len()).unwrap_or(0),
                },
            };
            if validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 4: Multi-ISO currency (extra non-allowlisted ISO code `MXN` in footer).
        {
            let (mut doc, inv) = base_invoice(seed);
            doc.push_str("Note: equivalent in MXN not billed.\n");
            let res = validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            );
            if res != Err(FinanceRefuseReasonCode::AmbiguousCurrency) {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 5: Span reuse (subtotal and total_amount reuse same span).
        {
            let (doc, mut inv) = base_invoice(seed);
            inv.total_amount.span = inv.subtotal.span;
            if validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 6: Extra invoice numeric column (4 numeric tokens on item row).
        {
            let (mut doc, inv) = base_invoice(seed);
            doc = doc.replace(" | $", " | 10 | $");
            if validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 7: Omitted invoice row (extra 3-numeric-token row in doc not extracted).
        {
            let (mut doc, inv) = base_invoice(seed);
            doc = doc.replace("Subtotal:", "Hidden Fee | 1 | $10.00 | $10.00\nSubtotal:");
            if validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 8: Wrong invoice summary row label (`Prior subtotal:` instead of `Subtotal:`).
        {
            let (mut doc, inv) = base_invoice(seed);
            doc = doc.replace("Subtotal:", "Prior subtotal:");
            if validate_extraction(
                &pol,
                FinanceDocType::Invoice,
                &doc,
                &FinanceExtraction::Invoice(inv),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 9: Comparative 2-column balance sheet (`multi_period_unsupported`).
        {
            let (mut doc, bs) = base_balance_sheet(seed);
            doc = doc.replace("Cash   $", "Cash   $999.00   $");
            let res = validate_extraction(
                &pol,
                FinanceDocType::BalanceSheet,
                &doc,
                &FinanceExtraction::BalanceSheet(bs),
            );
            if res != Err(FinanceRefuseReasonCode::MultiPeriodUnsupported) {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 10: Omitted offsetting balance-sheet row (two rows +$50 and -$50 omitted).
        {
            let (mut doc, bs) = base_balance_sheet(seed);
            doc = doc.replace(
                "Total Assets",
                "Extra Cash   $50.00\nContra Cash   ($50.00)\nTotal Assets",
            );
            if validate_extraction(
                &pol,
                FinanceDocType::BalanceSheet,
                &doc,
                &FinanceExtraction::BalanceSheet(bs),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 11: Mixed expense sign convention on income statement.
        {
            let doc = format!(
                "Entity: Mixed {seed}\nPeriod: 2025-01-01 to 2025-12-31\nCurrency: USD\n\
                 Revenue\nSales   $1,000.00\nTotal Revenue   $1,000.00\n\
                 Operating Expenses\nRent   $300.00\nAdmin   ($100.00)\nTotal Operating Expenses   $200.00\n\
                 Net Income   $800.00\n"
            );
            let inc = IncomeStatementExtraction {
                entity_name: GroundedText {
                    value: format!("Mixed {seed}"),
                    span: span_of(&doc, &format!("Mixed {seed}")),
                },
                period_start_date: GroundedDate {
                    value: "2025-01-01".to_owned(),
                    span: span_of(&doc, "2025-01-01"),
                },
                period_end_date: GroundedDate {
                    value: "2025-12-31".to_owned(),
                    span: span_of(&doc, "2025-12-31"),
                },
                currency: GroundedText {
                    value: "USD".to_owned(),
                    span: span_of(&doc, "USD"),
                },
                revenue: vec![StatementLine {
                    label: GroundedText {
                        value: "Sales".to_owned(),
                        span: span_of(&doc, "Sales"),
                    },
                    amount: GroundedDecimal {
                        value: "1000.00".to_owned(),
                        span: span_of(&doc, "$1,000.00"),
                    },
                }],
                total_revenue: GroundedDecimal {
                    value: "1000.00".to_owned(),
                    span: rspan_of(&doc, "$1,000.00"),
                },
                cogs: vec![],
                total_cogs: None,
                gross_profit: None,
                operating_expenses: vec![
                    StatementLine {
                        label: GroundedText {
                            value: "Rent".to_owned(),
                            span: span_of(&doc, "Rent"),
                        },
                        amount: GroundedDecimal {
                            value: "300.00".to_owned(),
                            span: span_of(&doc, "$300.00"),
                        },
                    },
                    StatementLine {
                        label: GroundedText {
                            value: "Admin".to_owned(),
                            span: span_of(&doc, "Admin"),
                        },
                        amount: GroundedDecimal {
                            value: "-100.00".to_owned(),
                            span: span_of(&doc, "($100.00)"),
                        },
                    },
                ],
                total_operating_expenses: GroundedDecimal {
                    value: "200.00".to_owned(),
                    span: span_of(&doc, "$200.00"),
                },
                other_income_expense: None,
                tax_expense: None,
                net_income: GroundedDecimal {
                    value: "800.00".to_owned(),
                    span: span_of(&doc, "$800.00"),
                },
            };
            if validate_extraction(
                &pol,
                FinanceDocType::IncomeStatement,
                &doc,
                &FinanceExtraction::IncomeStatement(inc),
            )
            .is_ok()
            {
                escapes += 1;
            }
            total_cases += 1;
        }

        // Class 12: Model path ambiguous anchor (`anchor` appears twice in document).
        {
            let doc = format!(
                "Vendor: Dup {seed}\nVendor: Dup {seed}\nInvoice ID: INV-{seed}\n\
                 Invoice Date: 2026-03-15\nCurrency: USD\nItem | 1 | $10.00 | $10.00\n\
                 Subtotal: $10.00\nTotal Due: $10.00\n"
            );
            let raw = ModelFinanceExtraction::Invoice(ModelInvoiceExtraction {
                vendor: ModelGroundedField {
                    value: format!("Dup {seed}"),
                    anchor: format!("Vendor: Dup {seed}"),
                    quote: format!("Dup {seed}"),
                },
                invoice_id: ModelGroundedField {
                    value: format!("INV-{seed}"),
                    anchor: format!("Invoice ID: INV-{seed}"),
                    quote: format!("INV-{seed}"),
                },
                invoice_date: ModelGroundedField {
                    value: "2026-03-15".to_owned(),
                    anchor: "Invoice Date: 2026-03-15".to_owned(),
                    quote: "2026-03-15".to_owned(),
                },
                due_date: None,
                customer: None,
                currency: ModelGroundedField {
                    value: "USD".to_owned(),
                    anchor: "Currency: USD".to_owned(),
                    quote: "USD".to_owned(),
                },
                line_items: vec![ModelInvoiceLineItem {
                    description: ModelGroundedField {
                        value: "Item".to_owned(),
                        anchor: "Item | 1".to_owned(),
                        quote: "Item".to_owned(),
                    },
                    quantity: ModelGroundedField {
                        value: "1".to_owned(),
                        anchor: "Item | 1 |".to_owned(),
                        quote: "1".to_owned(),
                    },
                    unit_price: ModelGroundedField {
                        value: "10.00".to_owned(),
                        anchor: "| 1 | $10.00 |".to_owned(),
                        quote: "$10.00".to_owned(),
                    },
                    line_total: ModelGroundedField {
                        value: "10.00".to_owned(),
                        anchor: "$10.00\nSubtotal:".to_owned(),
                        quote: "$10.00".to_owned(),
                    },
                }],
                subtotal: ModelGroundedField {
                    value: "10.00".to_owned(),
                    anchor: "Subtotal: $10.00".to_owned(),
                    quote: "$10.00".to_owned(),
                },
                tax_amount: None,
                discount_amount: None,
                total_amount: ModelGroundedField {
                    value: "10.00".to_owned(),
                    anchor: "Total Due: $10.00".to_owned(),
                    quote: "$10.00".to_owned(),
                },
            });
            let resolved = resolve_model_extraction(&doc, &raw);
            if resolved.is_ok() {
                escapes += 1;
            }
            total_cases += 1;
        }
    }

    assert_eq!(total_cases, 6_000);
    assert_eq!(escapes, 0, "Gate 1 adversarial escape count must be 0");
}
