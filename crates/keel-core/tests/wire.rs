#![allow(clippy::unwrap_used, clippy::expect_used)]

use keel_core::wire::{
    AbstainReasonCode, ColumnRef, Dialect, KeelPolicyV1, KeelSqlRequestV1, KeelSqlResponseV1,
    Provenance, RefuseReasonCode, Verification,
};
use serde_json::json;

fn provenance() -> Provenance {
    Provenance {
        pack_id: "sql-warehouse-v1".to_owned(),
        weights_sha256: None,
        acceptance_sha256: None,
    }
}

fn valid_request_json() -> serde_json::Value {
    json!({
        "schema_version": 1,
        "pack_id": "sql-warehouse-v1",
        "dialect": "duckdb",
        "question": "Count orders.",
        "as_of": "2026-10-15T00:00:00Z",
        "timezone": "UTC",
        "schema": {
            "tables": [{
                "parts": ["analytics", "orders"],
                "columns": [{ "name": "order_id", "type": "bigint" }]
            }]
        },
        "rbac_allowlist": {
            "allowed_tables": [["analytics", "orders"]],
            "denied_columns": []
        }
    })
}

#[test]
fn dialect_accepts_each_closed_wire_value() {
    for (wire, expected) in [
        ("duckdb", Dialect::DuckDb),
        ("postgres", Dialect::Postgres),
        ("snowflake", Dialect::Snowflake),
        ("bigquery", Dialect::Bigquery),
        ("databricks", Dialect::Databricks),
    ] {
        let parsed: Dialect = serde_json::from_value(json!(wire)).unwrap();
        assert_eq!(parsed, expected);
        assert_eq!(parsed.as_str(), wire);
    }
}

#[test]
fn dialect_rejects_unknown_and_non_canonical_strings() {
    for bad in ["oracle", "DuckDB", "DUCKDB", "duckdb ", "", "mysql"] {
        assert!(
            serde_json::from_value::<Dialect>(json!(bad)).is_err(),
            "dialect {bad:?} must be rejected"
        );
    }
}

#[test]
fn valid_request_parses() {
    let parsed: KeelSqlRequestV1 = serde_json::from_value(valid_request_json()).unwrap();
    assert_eq!(parsed.dialect, Dialect::DuckDb);
    assert_eq!(parsed.schema.tables[0].parts.len(), 2);
}

#[test]
fn request_rejects_unknown_top_level_field() {
    let mut value = valid_request_json();
    value["tenant_label"] = json!("acme");
    assert!(serde_json::from_value::<KeelSqlRequestV1>(value).is_err());
}

#[test]
fn request_rejects_unknown_column_field() {
    let mut value = valid_request_json();
    value["schema"]["tables"][0]["columns"][0]["comment"] = json!("x");
    assert!(serde_json::from_value::<KeelSqlRequestV1>(value).is_err());
}

#[test]
fn request_rejects_missing_schema_version() {
    let mut value = valid_request_json();
    value.as_object_mut().unwrap().remove("schema_version");
    assert!(serde_json::from_value::<KeelSqlRequestV1>(value).is_err());
}

#[test]
fn request_rejects_unknown_dialect() {
    let mut value = valid_request_json();
    value["dialect"] = json!("oracle");
    assert!(serde_json::from_value::<KeelSqlRequestV1>(value).is_err());
}

#[test]
fn policy_rejects_unknown_field() {
    let value = json!({
        "schema_version": 1,
        "allowed_columns": [],
        "wildcard": true
    });
    assert!(serde_json::from_value::<KeelPolicyV1>(value).is_err());
}

#[test]
fn policy_rejects_unknown_grant_field() {
    let value = json!({
        "schema_version": 1,
        "allowed_columns": [{ "table": ["a", "b"], "column": "c", "mask": "x" }]
    });
    assert!(serde_json::from_value::<KeelPolicyV1>(value).is_err());
}

#[test]
fn policy_requires_schema_version() {
    let value = json!({ "allowed_columns": [] });
    assert!(serde_json::from_value::<KeelPolicyV1>(value).is_err());
}

#[test]
fn column_ref_rejects_unknown_field() {
    let value = json!({ "table": ["a", "b"], "column": "c", "extra": 1 });
    assert!(serde_json::from_value::<ColumnRef>(value).is_err());
}

#[test]
fn refuse_reason_codes_match_spec_strings() {
    let expected = [
        (RefuseReasonCode::DialectUnsupported, "dialect_unsupported"),
        (RefuseReasonCode::ParseError, "parse_error"),
        (RefuseReasonCode::MultiStatement, "multi_statement"),
        (RefuseReasonCode::NonQueryStatement, "non_query_statement"),
        (
            RefuseReasonCode::UnsupportedConstruct,
            "unsupported_construct",
        ),
        (
            RefuseReasonCode::RecursiveCteForbidden,
            "recursive_cte_forbidden",
        ),
        (RefuseReasonCode::WildcardForbidden, "wildcard_forbidden"),
        (
            RefuseReasonCode::NaturalJoinForbidden,
            "natural_join_forbidden",
        ),
        (RefuseReasonCode::UnauthorizedTable, "unauthorized_table"),
        (RefuseReasonCode::UnauthorizedColumn, "unauthorized_column"),
        (RefuseReasonCode::UnresolvedColumn, "unresolved_column"),
        (RefuseReasonCode::AmbiguousColumn, "ambiguous_column"),
        (RefuseReasonCode::DisallowedFunction, "disallowed_function"),
        (
            RefuseReasonCode::ResourceLimitExceeded,
            "resource_limit_exceeded",
        ),
        (
            RefuseReasonCode::CanonicalizationFailed,
            "canonicalization_failed",
        ),
    ];
    assert_eq!(expected.len(), 15);
    for (code, text) in expected {
        assert_eq!(code.as_str(), text);
        assert_eq!(serde_json::to_value(code).unwrap(), json!(text));
    }
}

#[test]
fn abstain_reason_codes_match_spec_strings() {
    let expected = [
        (AbstainReasonCode::AmbiguousQuestion, "ambiguous_question"),
        (AbstainReasonCode::MissingColumn, "missing_column"),
        (AbstainReasonCode::MissingTable, "missing_table"),
        (AbstainReasonCode::LowConfidence, "low_confidence"),
        (
            AbstainReasonCode::ModelOutputMalformed,
            "model_output_malformed",
        ),
    ];
    for (code, text) in expected {
        assert_eq!(code.as_str(), text);
        assert_eq!(serde_json::to_value(code).unwrap(), json!(text));
    }
}

#[test]
fn refuse_response_has_no_score_field() {
    let response = KeelSqlResponseV1::Refuse {
        schema_version: 1,
        dialect: Dialect::DuckDb,
        reason_code: RefuseReasonCode::WildcardForbidden,
        provenance: provenance(),
    };
    let value = serde_json::to_value(&response).unwrap();
    assert_eq!(value["status"], "refuse");
    assert_eq!(value["reason_code"], "wildcard_forbidden");
    assert!(value.get("score_bp").is_none());
    assert_eq!(value["provenance"]["weights_sha256"], json!(null));
    assert_eq!(response.status_str(), "refuse");
}

#[test]
fn abstain_response_carries_score_and_status() {
    let response = KeelSqlResponseV1::Abstain {
        schema_version: 1,
        dialect: Dialect::DuckDb,
        reason_code: AbstainReasonCode::ModelOutputMalformed,
        score_bp: 0,
        provenance: provenance(),
    };
    let value = serde_json::to_value(&response).unwrap();
    assert_eq!(value["status"], "abstain");
    assert_eq!(value["score_bp"], 0);
    assert_eq!(response.status_str(), "abstain");
}

#[test]
fn sql_response_round_trips() {
    let response = KeelSqlResponseV1::Sql {
        schema_version: 1,
        dialect: Dialect::DuckDb,
        sql: "SELECT order_id FROM analytics.orders".to_owned(),
        verification: Verification {
            ast_valid: true,
            read_only_verified: true,
            rbac_verified: true,
            canonical_round_trip: true,
            referenced_tables: vec![vec!["analytics".to_owned(), "orders".to_owned()]],
            referenced_columns: vec![ColumnRef {
                table: vec!["analytics".to_owned(), "orders".to_owned()],
                column: "order_id".to_owned(),
            }],
        },
        score_bp: 9600,
        provenance: provenance(),
    };
    let text = serde_json::to_string(&response).unwrap();
    let back: KeelSqlResponseV1 = serde_json::from_str(&text).unwrap();
    assert_eq!(back, response);
    assert_eq!(response.status_str(), "sql");
}

#[test]
fn response_rejects_unknown_status() {
    let value = json!({
        "status": "stream",
        "schema_version": 1,
        "dialect": "duckdb",
        "provenance": { "pack_id": "sql-warehouse-v1", "weights_sha256": null, "acceptance_sha256": null }
    });
    assert!(serde_json::from_value::<KeelSqlResponseV1>(value).is_err());
}
