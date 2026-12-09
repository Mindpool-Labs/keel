//! Positional-array guard for both JSON entry paths (Spec 02 §2.3).
//!
//! `serde` derives accept a JSON array as a positional encoding of a named
//! struct (for example `["v", {"start":0,"end":3}]` or a span `[0, 3]`). The
//! wire contract is object-only, so this guard runs on the parsed
//! [`serde_json::Value`] before any typed decode:
//!
//! - every JSON object position stays a `Value::Object`;
//! - a `Value::Array` is legal only as the value of a declared list field
//!   ([`LIST_FIELDS`]), and every element of it is a `Value::Object`.

use serde_json::Value;

/// The only object keys whose value may be a JSON array.
pub const LIST_FIELDS: [&str; 4] = ["statements", "evidence_refs", "milestones", "observations"];

/// Returns `true` when `root` is an object and contains no positional array.
#[must_use]
pub fn is_object_only_shape(root: &Value) -> bool {
    match root {
        Value::Object(map) => map.iter().all(|(key, value)| field_ok(key, value)),
        _ => false,
    }
}

fn field_ok(key: &str, value: &Value) -> bool {
    match value {
        Value::Array(items) => LIST_FIELDS.contains(&key) && items.iter().all(is_object_only_shape),
        Value::Object(_) => is_object_only_shape(value),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn object_positions_only() {
        assert!(is_object_only_shape(
            &json!({"a": {"b": 1}, "statements": []})
        ));
        assert!(is_object_only_shape(
            &json!({"statements": [{"x": {"y": "z"}}]})
        ));
        assert!(!is_object_only_shape(&json!([1, 2])));
        assert!(!is_object_only_shape(&json!({"span": [0, 3]})));
        assert!(!is_object_only_shape(
            &json!({"system_name": ["v", [0, 3]]})
        ));
        assert!(!is_object_only_shape(&json!({"statements": [["a", "b"]]})));
        assert!(!is_object_only_shape(
            &json!({"statements": [{"d": {"span": [0, 3]}}]})
        ));
    }
}
