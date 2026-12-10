//! Strict Stage 0 JSON envelope gate (Spec 03 §1 Goal 4, §2.3, §3.2).
//!
//! Every JSON ingress (`/extract` and `/validate` request bodies and raw model
//! output) runs one bounded pass in this fixed order:
//!
//! 1. byte cap (`<= 65,536`) -> `payload_too_large`;
//! 2. strict UTF-8 -> `parse_error`;
//! 3. nesting depth `<= 32` (string-aware byte scan, before any recursive
//!    parse) -> `parse_error`;
//! 4. duplicate decoded keys at any depth (`keel_core::json_guard`) ->
//!    `duplicate_json_key`; syntax errors and trailing non-whitespace ->
//!    `parse_error`;
//! 5. object-only shape: arrays only under `results`, `medications`, and
//!    `conditions`, and only of objects -> `schema_violation`;
//! 6. string-only tags: `doc_type`, `extraction.doc_type`, `status`, and
//!    `reason_code` must be JSON strings when present, so serde cannot accept
//!    the `{"variant":null}` or integer-index forms of a unit enum ->
//!    `schema_violation`;
//! 7. typed decode with `deny_unknown_fields` (unknown keys, missing keys,
//!    non-string `value`, invalid `doc_type`) -> `schema_violation`;
//! 8. envelope invariants: `schema_version == 1` and, on `/validate`,
//!    `extraction.doc_type == doc_type` -> `schema_violation`.
//!
//! A [`Stage0Error`] is content-free: it carries no input bytes. A request
//! that passes every step is returned as an opaque [`Stage0ExtractRequest`]
//! or [`Stage0ValidateRequest`]; no other code can construct one.

use keel_core::fhir::{KeelFhirExtractRequestV1, KeelFhirValidateRequestV1};
use keel_core::json_guard::{check_no_duplicate_keys, JsonGuardError};
use keel_core::limits::{MAX_REQUEST_BYTES, SCHEMA_VERSION};
use serde::de::DeserializeOwned;
use serde_json::Value;
use thiserror::Error;

use crate::span_resolve::ModelFhirOutput;

/// Maximum JSON nesting depth (objects and arrays) on every ingress.
pub const MAX_JSON_DEPTH: usize = 32;

/// The only object keys whose value may be a JSON array.
pub const LIST_FIELDS: [&str; 3] = ["results", "medications", "conditions"];

/// Content-free Stage 0 transport error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Error)]
pub enum Stage0Error {
    #[error("payload_too_large")]
    PayloadTooLarge,
    #[error("parse_error")]
    ParseError,
    #[error("duplicate_json_key")]
    DuplicateJsonKey,
    #[error("schema_violation")]
    SchemaViolation,
}

impl Stage0Error {
    /// Fixed content-free transport error code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::PayloadTooLarge => "payload_too_large",
            Self::ParseError => "parse_error",
            Self::DuplicateJsonKey => "duplicate_json_key",
            Self::SchemaViolation => "schema_violation",
        }
    }

    /// MCP JSON-RPC error code: `-32600` (invalid request) for transport and
    /// JSON faults, `-32602` (invalid params) for a schema violation.
    #[must_use]
    pub const fn mcp_code(self) -> i64 {
        match self {
            Self::PayloadTooLarge | Self::ParseError | Self::DuplicateJsonKey => -32600,
            Self::SchemaViolation => -32602,
        }
    }

    /// HTTP status for the content-free transport error (`413` or `400`).
    #[must_use]
    pub const fn http_status(self) -> u16 {
        match self {
            Self::PayloadTooLarge => 413,
            Self::ParseError | Self::DuplicateJsonKey | Self::SchemaViolation => 400,
        }
    }
}

/// Returns the maximum `{`/`[` nesting depth outside JSON strings.
///
/// Malformed input still yields a deterministic depth; syntax is checked later.
#[must_use]
pub fn json_nesting_depth(bytes: &[u8]) -> usize {
    let mut depth: usize = 0;
    let mut max_depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    for &b in bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth = depth.saturating_add(1);
                max_depth = max_depth.max(depth);
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    max_depth
}

/// Returns `true` when `root` is an object, every array is a list field of
/// objects, and the nesting depth is at most [`MAX_JSON_DEPTH`].
///
/// The depth bound holds for any `Value`, including one built in Rust, so the
/// recursion stays bounded.
#[must_use]
pub fn is_object_only_shape(root: &Value) -> bool {
    object_ok(root, 1)
}

/// `depth` counts this object as one level, like [`json_nesting_depth`].
fn object_ok(value: &Value, depth: usize) -> bool {
    if depth > MAX_JSON_DEPTH {
        return false;
    }
    match value {
        Value::Object(map) => map.iter().all(|(key, v)| field_ok(key, v, depth)),
        _ => false,
    }
}

fn field_ok(key: &str, value: &Value, depth: usize) -> bool {
    let child = depth.saturating_add(1);
    match value {
        Value::Array(items) => {
            child <= MAX_JSON_DEPTH
                && LIST_FIELDS.contains(&key)
                && items
                    .iter()
                    .all(|item| object_ok(item, child.saturating_add(1)))
        }
        Value::Object(_) => object_ok(value, child),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => true,
    }
}

/// Returns `true` when the value at `path` is absent or a JSON string.
fn string_or_absent(root: &Value, path: &[&str]) -> bool {
    let mut cur = root;
    for key in path {
        match cur.get(key) {
            Some(next) => cur = next,
            None => return true,
        }
    }
    cur.is_string()
}

/// Runs steps 1-7 of the Stage 0 gate and decodes `T`.
///
/// Every path in `string_tags` must be absent or a JSON string (step 6).
fn strict_decode<T: DeserializeOwned>(
    bytes: &[u8],
    string_tags: &[&[&str]],
) -> Result<T, Stage0Error> {
    if bytes.len() > MAX_REQUEST_BYTES {
        return Err(Stage0Error::PayloadTooLarge);
    }
    std::str::from_utf8(bytes).map_err(|_| Stage0Error::ParseError)?;
    if json_nesting_depth(bytes) > MAX_JSON_DEPTH {
        return Err(Stage0Error::ParseError);
    }
    check_no_duplicate_keys(bytes).map_err(|e| match e {
        JsonGuardError::DuplicateKey => Stage0Error::DuplicateJsonKey,
        JsonGuardError::MalformedJson => Stage0Error::ParseError,
    })?;
    let value: Value = serde_json::from_slice(bytes).map_err(|_| Stage0Error::ParseError)?;
    if !is_object_only_shape(&value) || !string_tags.iter().all(|p| string_or_absent(&value, p)) {
        return Err(Stage0Error::SchemaViolation);
    }
    serde_json::from_value(value).map_err(|_| Stage0Error::SchemaViolation)
}

/// An `/extract` request that passed every Stage 0 step.
///
/// Only [`parse_fhir_extract_request`] constructs it, so `schema_version == 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage0ExtractRequest(KeelFhirExtractRequestV1);

impl Stage0ExtractRequest {
    #[must_use]
    pub fn into_inner(self) -> KeelFhirExtractRequestV1 {
        self.0
    }
}

impl AsRef<KeelFhirExtractRequestV1> for Stage0ExtractRequest {
    fn as_ref(&self) -> &KeelFhirExtractRequestV1 {
        &self.0
    }
}

/// A `/validate` request that passed every Stage 0 step.
///
/// Only [`parse_fhir_validate_request`] constructs it, so `schema_version == 1`
/// and `extraction.doc_type == doc_type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage0ValidateRequest(KeelFhirValidateRequestV1);

impl Stage0ValidateRequest {
    #[must_use]
    pub fn into_inner(self) -> KeelFhirValidateRequestV1 {
        self.0
    }
}

impl AsRef<KeelFhirValidateRequestV1> for Stage0ValidateRequest {
    fn as_ref(&self) -> &KeelFhirValidateRequestV1 {
        &self.0
    }
}

/// Strictly parses a `POST /v1/keel/fhir/extract` body.
///
/// # Errors
///
/// Returns the content-free [`Stage0Error`] of the first failed step.
pub fn parse_fhir_extract_request(bytes: &[u8]) -> Result<Stage0ExtractRequest, Stage0Error> {
    let request: KeelFhirExtractRequestV1 = strict_decode(bytes, &[&["doc_type"]])?;
    if request.schema_version != SCHEMA_VERSION {
        return Err(Stage0Error::SchemaViolation);
    }
    Ok(Stage0ExtractRequest(request))
}

/// Strictly parses a `POST /v1/keel/fhir/validate` body.
///
/// # Errors
///
/// Returns the content-free [`Stage0Error`] of the first failed step.
pub fn parse_fhir_validate_request(bytes: &[u8]) -> Result<Stage0ValidateRequest, Stage0Error> {
    let request: KeelFhirValidateRequestV1 =
        strict_decode(bytes, &[&["doc_type"], &["extraction", "doc_type"]])?;
    if request.schema_version != SCHEMA_VERSION || request.extraction.doc_type() != request.doc_type
    {
        return Err(Stage0Error::SchemaViolation);
    }
    Ok(Stage0ValidateRequest(request))
}

/// Strictly parses raw model output bytes.
///
/// The Stage B2 caller maps every error to `abstain(model_output_malformed)`.
///
/// # Errors
///
/// Returns the [`Stage0Error`] of the first failed step.
pub fn parse_model_fhir_output(bytes: &[u8]) -> Result<ModelFhirOutput, Stage0Error> {
    strict_decode(
        bytes,
        &[&["status"], &["reason_code"], &["extraction", "doc_type"]],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const F: &str = r#"{"value":"v","span":{"start":0,"end":1}}"#;

    fn validate_body(field: &str, rows: &str) -> String {
        format!(
            r#"{{"schema_version":1,"doc_type":"problem_list","document_text":"x","extraction":{{"doc_type":"problem_list","patient_ref":{field},"list_id":{F},"recorded_date":{F},"conditions":{rows}}}}}"#
        )
    }

    fn row(field: &str) -> String {
        format!(
            r#"[{{"icd10_code":{field},"clinical_status":{F},"verification_status":{F},"onset_date":{F}}}]"#
        )
    }

    #[test]
    fn object_shape_guard() {
        assert!(is_object_only_shape(&json!({"results": [{"a": 1}]})));
        assert!(!is_object_only_shape(&json!([1])));
        assert!(!is_object_only_shape(&json!({"span": [0, 1]})));
        assert!(!is_object_only_shape(&json!({"results": [[1]]})));
        assert!(!is_object_only_shape(&json!({"allowed": ["x"]})));
    }

    fn nested_objects(levels: usize) -> Value {
        let mut v = json!({});
        for _ in 1..levels {
            v = json!({ "a": v });
        }
        v
    }

    #[test]
    fn object_shape_enforces_depth_on_constructed_values() {
        assert!(is_object_only_shape(&nested_objects(MAX_JSON_DEPTH)));
        assert!(!is_object_only_shape(&nested_objects(MAX_JSON_DEPTH + 1)));
        assert!(!is_object_only_shape(&nested_objects(1_000)));
        // A list field adds two levels: the array and its object items.
        let mut inner = nested_objects(MAX_JSON_DEPTH - 2);
        assert!(is_object_only_shape(&json!({ "results": [inner.clone()] })));
        inner = json!({ "a": inner });
        assert!(!is_object_only_shape(&json!({ "results": [inner] })));
        let mut arr_at_limit = json!({ "results": [] });
        for _ in 1..MAX_JSON_DEPTH {
            arr_at_limit = json!({ "a": arr_at_limit });
        }
        assert!(!is_object_only_shape(&arr_at_limit));
        let mut arr_ok = json!({ "results": [] });
        for _ in 2..MAX_JSON_DEPTH {
            arr_ok = json!({ "a": arr_ok });
        }
        assert!(is_object_only_shape(&arr_ok));
    }

    #[test]
    fn object_valued_unit_enums_are_rejected() {
        let extract =
            br#"{"schema_version":1,"doc_type":{"problem_list":null},"document_text":"x"}"#;
        assert_eq!(
            parse_fhir_extract_request(extract).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let extract_index = br#"{"schema_version":1,"doc_type":2,"document_text":"x"}"#;
        assert_eq!(
            parse_fhir_extract_request(extract_index).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let ok = validate_body(F, &row(F));
        let outer = ok.replacen(
            r#""doc_type":"problem_list""#,
            r#""doc_type":{"problem_list":null}"#,
            1,
        );
        assert_eq!(
            parse_fhir_validate_request(outer.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let inner = ok.replacen(
            r#""extraction":{"doc_type":"problem_list""#,
            r#""extraction":{"doc_type":2"#,
            1,
        );
        assert_ne!(inner, ok);
        assert_eq!(
            parse_fhir_validate_request(inner.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let inner_obj = ok.replacen(
            r#""extraction":{"doc_type":"problem_list""#,
            r#""extraction":{"doc_type":{"problem_list":null}"#,
            1,
        );
        assert_eq!(
            parse_fhir_validate_request(inner_obj.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        for bad in [
            &br#"{"status":"abstain","reason_code":{"model_abstained":null}}"#[..],
            br#"{"status":"abstain","reason_code":0}"#,
            br#"{"status":{"abstain":null},"reason_code":"model_abstained"}"#,
            br#"{"status":1,"reason_code":"model_abstained"}"#,
        ] {
            assert_eq!(
                parse_model_fhir_output(bad).err(),
                Some(Stage0Error::SchemaViolation)
            );
        }
    }

    #[test]
    fn stage0_wrappers_and_mcp_codes() {
        let ok = validate_body(F, &row(F));
        let parsed = parse_fhir_validate_request(ok.as_bytes());
        assert!(parsed.is_ok());
        let Ok(parsed) = parsed else { return };
        assert_eq!(parsed.as_ref().schema_version, SCHEMA_VERSION);
        assert_eq!(
            parsed.as_ref().extraction.doc_type(),
            parsed.as_ref().doc_type
        );
        assert_eq!(parsed.into_inner().document_text, "x");
        let extract = parse_fhir_extract_request(
            br#"{"schema_version":1,"doc_type":"problem_list","document_text":"x"}"#,
        );
        assert_eq!(
            extract.map(|r| (r.as_ref().schema_version, r.into_inner().document_text)),
            Ok((SCHEMA_VERSION, "x".to_owned()))
        );
        assert_eq!(Stage0Error::PayloadTooLarge.mcp_code(), -32600);
        assert_eq!(Stage0Error::ParseError.mcp_code(), -32600);
        assert_eq!(Stage0Error::DuplicateJsonKey.mcp_code(), -32600);
        assert_eq!(Stage0Error::SchemaViolation.mcp_code(), -32602);
    }

    #[test]
    fn validate_request_stage0_codes() {
        let ok = validate_body(F, &row(F));
        assert!(parse_fhir_validate_request(ok.as_bytes()).is_ok());

        let number_value = validate_body(r#"{"value":5,"span":{"start":0,"end":1}}"#, &row(F));
        assert_eq!(
            parse_fhir_validate_request(number_value.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let number_in_row = validate_body(F, &row(r#"{"value":1.5,"span":{"start":0,"end":1}}"#));
        assert_eq!(
            parse_fhir_validate_request(number_in_row.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let dup = ok.replacen(
            r#""schema_version":1,"#,
            r#""schema_version":1,"schema_version":1,"#,
            1,
        );
        assert_eq!(
            parse_fhir_validate_request(dup.as_bytes()).err(),
            Some(Stage0Error::DuplicateJsonKey)
        );
        let dup_deep = validate_body(
            r#"{"value":"v","span":{"start":0,"end":1,"end":1}}"#,
            &row(F),
        );
        assert_eq!(
            parse_fhir_validate_request(dup_deep.as_bytes()).err(),
            Some(Stage0Error::DuplicateJsonKey)
        );
        let positional = validate_body(r#"{"value":"v","span":[0,1]}"#, &row(F));
        assert_eq!(
            parse_fhir_validate_request(positional.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let unknown = ok.replacen(
            r#""document_text":"x","#,
            r#""document_text":"x","extra":"y","#,
            1,
        );
        assert_eq!(
            parse_fhir_validate_request(unknown.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let unknown_inner = validate_body(
            r#"{"value":"v","span":{"start":0,"end":1},"x":"y"}"#,
            &row(F),
        );
        assert_eq!(
            parse_fhir_validate_request(unknown_inner.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let version = ok.replacen(r#""schema_version":1"#, r#""schema_version":2"#, 1);
        assert_eq!(
            parse_fhir_validate_request(version.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let bad_type = ok.replacen(
            r#""doc_type":"problem_list""#,
            r#""doc_type":"radiology""#,
            1,
        );
        assert_eq!(
            parse_fhir_validate_request(bad_type.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let mismatched = ok.replacen(
            r#""doc_type":"problem_list""#,
            r#""doc_type":"lab_result_panel""#,
            1,
        );
        assert_eq!(
            parse_fhir_validate_request(mismatched.as_bytes()).err(),
            Some(Stage0Error::SchemaViolation)
        );
        assert_eq!(
            parse_fhir_validate_request(format!("{ok} x").as_bytes()).err(),
            Some(Stage0Error::ParseError)
        );
        assert_eq!(
            parse_fhir_validate_request(b"{\"a\":\"\xff\"}").err(),
            Some(Stage0Error::ParseError)
        );
        let deep = format!("{}{}", "[".repeat(33), "]".repeat(33));
        assert_eq!(
            parse_fhir_validate_request(deep.as_bytes()).err(),
            Some(Stage0Error::ParseError)
        );
        let huge = format!(r#"{{"document_text":"{}"}}"#, "a".repeat(MAX_REQUEST_BYTES));
        assert_eq!(
            parse_fhir_validate_request(huge.as_bytes()).err(),
            Some(Stage0Error::PayloadTooLarge)
        );
        assert_eq!(Stage0Error::PayloadTooLarge.http_status(), 413);
        assert_eq!(Stage0Error::DuplicateJsonKey.code(), "duplicate_json_key");
    }

    #[test]
    fn extract_request_and_depth_scan() {
        let ok = br#"{"schema_version":1,"doc_type":"lab_result_panel","document_text":"x"}"#;
        assert!(parse_fhir_extract_request(ok).is_ok());
        let missing = br#"{"schema_version":1,"document_text":"x"}"#;
        assert_eq!(
            parse_fhir_extract_request(missing).err(),
            Some(Stage0Error::SchemaViolation)
        );
        assert_eq!(json_nesting_depth(br#"{"a":"[[[[{{{{"}"#), 1);
        assert_eq!(json_nesting_depth(br#"{"a":"\"[","b":[{}]}"#), 3);
    }

    #[test]
    fn model_output_shape() {
        assert!(matches!(
            parse_model_fhir_output(br#"{"status":"abstain","reason_code":"model_abstained"}"#),
            Ok(ModelFhirOutput::Abstain { .. })
        ));
        for bad in [
            &br#"{"status":"abstain","reason_code":"low_confidence"}"#[..],
            br#"{"status":"abstain","reason_code":"model_abstained","note":"x"}"#,
            br#"{"status":"abstain"}"#,
            br#"["abstain","model_abstained"]"#,
            br#"{"status":"extract","extraction":["lab_result_panel"]}"#,
        ] {
            assert_eq!(
                parse_model_fhir_output(bad).err(),
                Some(Stage0Error::SchemaViolation)
            );
        }
    }
}
