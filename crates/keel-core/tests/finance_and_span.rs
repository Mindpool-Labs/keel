use keel_core::{
    extract_span, pack_kind_for_id, ByteSpan, FinanceAbstainReasonCode, FinanceDocType,
    FinanceExtraction, FinanceRefuseReasonCode, FinanceVerification, GroundedDate, GroundedDecimal,
    GroundedText, InvoiceExtraction, InvoiceLineItem, KeelFinanceExtractRequestV1,
    KeelFinancePolicyV1, KeelFinanceResponseV1, KeelFinanceValidateRequestV1, PackKind, Provenance,
    SpanError, MAX_SPAN_BYTES,
};

#[test]
fn pack_kind_lookup_is_closed() {
    assert_eq!(
        pack_kind_for_id("sql-warehouse-v1"),
        Some(PackKind::SqlWarehouse)
    );
    assert_eq!(
        pack_kind_for_id("finance-extract-v1"),
        Some(PackKind::FinanceExtract)
    );
    assert_eq!(pack_kind_for_id("unknown-pack-v1"), None);
    assert_eq!(pack_kind_for_id(""), None);
    assert_eq!(PackKind::SqlWarehouse.as_str(), "sql_warehouse");
    assert_eq!(PackKind::FinanceExtract.as_str(), "finance_extract");
}

#[test]
fn extract_span_enforces_bounds_utf8_and_max_len() {
    let doc = "Café €1,200.00";
    // "Café" is 5 bytes ('é' is 2 bytes: 3..5).
    assert_eq!(extract_span(doc, ByteSpan { start: 0, end: 5 }), Ok("Café"));
    assert_eq!(
        extract_span(doc, ByteSpan { start: 0, end: 4 }),
        Err(SpanError::InvalidUtf8Boundary)
    );
    assert_eq!(
        extract_span(doc, ByteSpan { start: 4, end: 5 }),
        Err(SpanError::InvalidUtf8Boundary)
    );
    assert_eq!(
        extract_span(doc, ByteSpan { start: 3, end: 3 }),
        Err(SpanError::EmptySpan)
    );
    assert_eq!(
        extract_span(doc, ByteSpan { start: 5, end: 2 }),
        Err(SpanError::EmptySpan)
    );
    assert_eq!(
        extract_span(
            doc,
            ByteSpan {
                start: 0,
                end: u32::try_from(doc.len()).unwrap_or(u32::MAX) + 1,
            }
        ),
        Err(SpanError::OutOfBounds)
    );

    let big = "a".repeat(MAX_SPAN_BYTES + 1);
    assert_eq!(
        extract_span(
            &big,
            ByteSpan {
                start: 0,
                end: u32::try_from(MAX_SPAN_BYTES).unwrap_or(0),
            }
        )
        .map(str::len),
        Ok(MAX_SPAN_BYTES)
    );
    assert_eq!(
        extract_span(
            &big,
            ByteSpan {
                start: 0,
                end: u32::try_from(MAX_SPAN_BYTES + 1).unwrap_or(0),
            }
        ),
        Err(SpanError::TooLarge)
    );
}

#[test]
fn grounded_decimal_rejects_json_numbers() {
    let float_json = r#"{"value": 1200.00, "span": {"start": 0, "end": 7}}"#;
    assert!(serde_json::from_str::<GroundedDecimal>(float_json).is_err());

    let int_json = r#"{"value": 1200, "span": {"start": 0, "end": 4}}"#;
    assert!(serde_json::from_str::<GroundedDecimal>(int_json).is_err());

    let str_json = r#"{"value": "1200.00", "span": {"start": 0, "end": 7}}"#;
    assert!(serde_json::from_str::<GroundedDecimal>(str_json).is_ok());
}

fn sample_invoice() -> FinanceExtraction {
    FinanceExtraction::Invoice(InvoiceExtraction {
        vendor: GroundedText {
            value: "Acme Corp".to_owned(),
            span: ByteSpan { start: 0, end: 9 },
        },
        invoice_id: GroundedText {
            value: "INV-1".to_owned(),
            span: ByteSpan { start: 10, end: 15 },
        },
        invoice_date: GroundedDate {
            value: "2026-03-04".to_owned(),
            span: ByteSpan { start: 16, end: 26 },
        },
        due_date: None,
        customer: None,
        currency: GroundedText {
            value: "USD".to_owned(),
            span: ByteSpan { start: 27, end: 30 },
        },
        line_items: vec![InvoiceLineItem {
            description: GroundedText {
                value: "Widget".to_owned(),
                span: ByteSpan { start: 31, end: 37 },
            },
            quantity: GroundedDecimal {
                value: "2".to_owned(),
                span: ByteSpan { start: 38, end: 39 },
            },
            unit_price: GroundedDecimal {
                value: "50.00".to_owned(),
                span: ByteSpan { start: 40, end: 46 },
            },
            line_total: GroundedDecimal {
                value: "100.00".to_owned(),
                span: ByteSpan { start: 47, end: 54 },
            },
        }],
        subtotal: GroundedDecimal {
            value: "100.00".to_owned(),
            span: ByteSpan { start: 55, end: 62 },
        },
        tax_amount: None,
        discount_amount: None,
        total_amount: GroundedDecimal {
            value: "100.00".to_owned(),
            span: ByteSpan { start: 63, end: 70 },
        },
    })
}

#[test]
fn finance_wire_types_round_trip_and_reject_unknown_fields() -> Result<(), serde_json::Error> {
    let policy_json = r#"{
        "schema_version": 1,
        "pack_id": "finance-extract-v1",
        "pack_kind": "finance_extract",
        "allowed_doc_types": ["invoice", "balance_sheet", "income_statement"],
        "allowed_currencies": ["USD", "EUR", "GBP", "CAD", "AUD", "CHF", "JPY"],
        "max_document_bytes": 8192,
        "max_line_items": 10,
        "max_total_statement_lines": 20
    }"#;
    let policy: KeelFinancePolicyV1 = serde_json::from_str(policy_json)?;
    assert_eq!(policy.pack_kind, PackKind::FinanceExtract);

    let policy_extra = r#"{
        "schema_version": 1,
        "pack_id": "finance-extract-v1",
        "pack_kind": "finance_extract",
        "allowed_doc_types": ["invoice"],
        "allowed_currencies": ["USD"],
        "max_document_bytes": 8192,
        "max_line_items": 10,
        "max_total_statement_lines": 20,
        "extra": true
    }"#;
    assert!(serde_json::from_str::<KeelFinancePolicyV1>(policy_extra).is_err());

    let extract_req: KeelFinanceExtractRequestV1 = serde_json::from_str(
        r#"{
            "schema_version": 1,
            "pack_id": "finance-extract-v1",
            "doc_type": "invoice",
            "document_text": "Invoice #1"
        }"#,
    )?;
    assert_eq!(extract_req.doc_type, FinanceDocType::Invoice);

    let invoice = sample_invoice();
    let validate_req = KeelFinanceValidateRequestV1 {
        schema_version: 1,
        pack_id: "finance-extract-v1".to_owned(),
        doc_type: FinanceDocType::Invoice,
        document_text: "doc".to_owned(),
        extraction: invoice.clone(),
    };
    let encoded = serde_json::to_string(&validate_req)?;
    let decoded: KeelFinanceValidateRequestV1 = serde_json::from_str(&encoded)?;
    assert_eq!(decoded, validate_req);

    // Unknown field inside tagged FinanceExtraction must fail.
    let mut bad_val: serde_json::Value = serde_json::to_value(&invoice)?;
    if let Some(obj) = bad_val.as_object_mut() {
        obj.insert("rogue".to_owned(), serde_json::json!(1));
    }
    assert!(serde_json::from_value::<FinanceExtraction>(bad_val).is_err());

    let response = KeelFinanceResponseV1::Extract {
        schema_version: 1,
        doc_type: FinanceDocType::Invoice,
        extraction: Box::new(invoice),
        verification: FinanceVerification {
            schema_valid: true,
            spans_grounded: true,
            rows_bound: true,
            sections_bound: true,
            identities_verified: true,
            field_count: 10,
            line_item_count: 1,
            identity_checks_passed: 3,
        },
        score_bp: 9800,
        provenance: Provenance {
            pack_id: "finance-extract-v1".to_owned(),
            weights_sha256: None,
            acceptance_sha256: None,
        },
    };
    assert_eq!(response.status_str(), "extract");
    let round_trip: KeelFinanceResponseV1 =
        serde_json::from_str(&serde_json::to_string(&response)?)?;
    assert_eq!(round_trip, response);

    assert_eq!(
        FinanceAbstainReasonCode::MultiPeriodUnsupported.as_str(),
        "multi_period_unsupported"
    );
    assert_eq!(
        FinanceRefuseReasonCode::AccountingIdentityFailed.as_str(),
        "accounting_identity_failed"
    );
    Ok(())
}
