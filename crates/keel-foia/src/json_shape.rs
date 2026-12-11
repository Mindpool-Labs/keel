//! Strict Stage 0 JSON envelope gate (Spec 04 §1 Goal 4, §2.3, §3.2).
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
//! 5. object-only shape: arrays only under `redactions`, `markings`, and
//!    `boundaries`, and only of objects (so no positional struct decoding) ->
//!    `schema_violation`;
//! 6. string-only tags: `doc_type`, `status`, and `reason_code` must be JSON
//!    strings when present, so serde cannot accept the `{"variant":null}` or
//!    integer-index forms of a unit enum -> `schema_violation`;
//! 7. typed decode with `deny_unknown_fields` (unknown keys, missing keys,
//!    non-string `value`, non-`u32` `span.{start,end}`, invalid `doc_type`) ->
//!    `schema_violation`;
//! 8. envelope invariants: `schema_version == 1` and, on `/validate`, the
//!    untagged `extraction` variant equals the one `doc_type` selects ->
//!    `schema_violation`.
//!
//! A [`Stage0Error`] is content-free: it carries no input bytes. A request
//! that passes every step is returned as an opaque [`Stage0ExtractRequest`]
//! or [`Stage0ValidateRequest`]; no other code can construct one.

use std::fmt;

use keel_core::foia::{KeelFoiaExtractRequestV1, KeelFoiaValidateRequestV1};
use keel_core::json_guard::{check_no_duplicate_keys, JsonGuardError};
use keel_core::limits::{MAX_REQUEST_BYTES, SCHEMA_VERSION};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::span_resolve::ModelFoiaOutput;

/// Maximum JSON nesting depth (objects and arrays) on every ingress.
pub const MAX_JSON_DEPTH: usize = 32;

/// The only object keys whose value may be a JSON array.
pub const LIST_FIELDS: [&str; 3] = ["redactions", "markings", "boundaries"];

/// Content-free Stage 0 transport error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage0Error {
    PayloadTooLarge,
    ParseError,
    DuplicateJsonKey,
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

impl fmt::Display for Stage0Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl std::error::Error for Stage0Error {}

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
#[must_use]
pub fn is_object_only_shape(root: &Value) -> bool {
    object_ok(root, 1)
}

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage0ExtractRequest(KeelFoiaExtractRequestV1);

impl Stage0ExtractRequest {
    #[must_use]
    pub fn into_inner(self) -> KeelFoiaExtractRequestV1 {
        self.0
    }
}

impl AsRef<KeelFoiaExtractRequestV1> for Stage0ExtractRequest {
    fn as_ref(&self) -> &KeelFoiaExtractRequestV1 {
        &self.0
    }
}

/// A `/validate` request that passed every Stage 0 step (so
/// `schema_version == 1` and `extraction.doc_type() == doc_type`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage0ValidateRequest(KeelFoiaValidateRequestV1);

impl Stage0ValidateRequest {
    #[must_use]
    pub fn into_inner(self) -> KeelFoiaValidateRequestV1 {
        self.0
    }
}

impl AsRef<KeelFoiaValidateRequestV1> for Stage0ValidateRequest {
    fn as_ref(&self) -> &KeelFoiaValidateRequestV1 {
        &self.0
    }
}

/// Strictly parses a `POST /v1/keel/foia/extract` body.
///
/// # Errors
///
/// Returns the content-free [`Stage0Error`] of the first failed step.
pub fn parse_foia_extract_request(bytes: &[u8]) -> Result<Stage0ExtractRequest, Stage0Error> {
    let request: KeelFoiaExtractRequestV1 = strict_decode(bytes, &[&["doc_type"]])?;
    if request.schema_version != SCHEMA_VERSION {
        return Err(Stage0Error::SchemaViolation);
    }
    Ok(Stage0ExtractRequest(request))
}

/// Strictly parses a `POST /v1/keel/foia/validate` body.
///
/// # Errors
///
/// Returns the content-free [`Stage0Error`] of the first failed step.
pub fn parse_foia_validate_request(bytes: &[u8]) -> Result<Stage0ValidateRequest, Stage0Error> {
    let request: KeelFoiaValidateRequestV1 = strict_decode(bytes, &[&["doc_type"]])?;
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
pub fn parse_model_foia_output(bytes: &[u8]) -> Result<ModelFoiaOutput, Stage0Error> {
    strict_decode(bytes, &[&["status"], &["reason_code"]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage0_codes() {
        let ok = br#"{"schema_version":1,"doc_type":"cui_marking_triage","document_text":"x"}"#;
        assert!(parse_foia_extract_request(ok).is_ok());
        let dup = br#"{"schema_version":1,"schema_version":1,"doc_type":"cui_marking_triage","document_text":"x"}"#;
        assert_eq!(
            parse_foia_extract_request(dup).err(),
            Some(Stage0Error::DuplicateJsonKey)
        );
        let v2 = br#"{"schema_version":2,"doc_type":"cui_marking_triage","document_text":"x"}"#;
        assert_eq!(
            parse_foia_extract_request(v2).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let obj_tag =
            br#"{"schema_version":1,"doc_type":{"cui_marking_triage":null},"document_text":"x"}"#;
        assert_eq!(
            parse_foia_extract_request(obj_tag).err(),
            Some(Stage0Error::SchemaViolation)
        );
        let trailing =
            br#"{"schema_version":1,"doc_type":"cui_marking_triage","document_text":"x"} x"#;
        assert_eq!(
            parse_foia_extract_request(trailing).err(),
            Some(Stage0Error::ParseError)
        );
        assert_eq!(Stage0Error::SchemaViolation.mcp_code(), -32602);
        assert_eq!(Stage0Error::DuplicateJsonKey.mcp_code(), -32600);
        assert_eq!(Stage0Error::PayloadTooLarge.http_status(), 413);
    }
}
