//! Strict JSON deserialization guards rejecting duplicate object keys and trailing bytes.
//!
//! `serde_json` normally allows duplicate keys in JSON objects (last key wins)
//! when deserializing into `serde_json::Value` or maps. Security-critical
//! manifests, policies, and wire requests MUST reject duplicate object keys at
//! every nesting depth (including `\uXXXX`-escaped equivalents) and MUST consume
//! 100% of the input bytes.

use std::collections::HashSet;
use std::fmt;

use serde::de::{self, DeserializeOwned, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use thiserror::Error;

/// Deterministic failure returned by [`check_no_duplicate_keys`] and [`from_slice_strict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum JsonGuardError {
    /// A JSON object contained two keys that decode to the same string.
    #[error("duplicate JSON object key")]
    DuplicateKey,
    /// Input was not a single valid JSON value or had trailing tokens.
    #[error("malformed JSON")]
    MalformedJson,
}

struct DuplicateKeySeed<'a> {
    found_duplicate: &'a mut bool,
}

impl<'de> DeserializeSeed<'de> for DuplicateKeySeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(DuplicateKeyVisitor {
            found_duplicate: self.found_duplicate,
        })
    }
}

struct DuplicateKeyVisitor<'a> {
    found_duplicate: &'a mut bool,
}

impl<'de> Visitor<'de> for DuplicateKeyVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_string<E>(self, _v: String) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq
            .next_element_seed(DuplicateKeySeed {
                found_duplicate: self.found_duplicate,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut seen = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key) {
                *self.found_duplicate = true;
                return Err(de::Error::custom("duplicate_json_key"));
            }
            map.next_value_seed(DuplicateKeySeed {
                found_duplicate: self.found_duplicate,
            })?;
        }
        Ok(())
    }
}

/// Validates that `bytes` is a single well-formed JSON value with no trailing
/// non-whitespace bytes and no duplicate keys in any JSON object at any depth.
///
/// # Errors
///
/// Returns [`JsonGuardError::DuplicateKey`] if any JSON object contains a
/// repeated key, or [`JsonGuardError::MalformedJson`] on syntax errors or
/// trailing tokens.
pub fn check_no_duplicate_keys(bytes: &[u8]) -> Result<(), JsonGuardError> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let mut found_duplicate = false;
    let visit_res = DuplicateKeySeed {
        found_duplicate: &mut found_duplicate,
    }
    .deserialize(&mut de);

    if found_duplicate {
        return Err(JsonGuardError::DuplicateKey);
    }
    if visit_res.is_err() {
        return Err(JsonGuardError::MalformedJson);
    }
    de.end().map_err(|_| JsonGuardError::MalformedJson)
}

/// Checks for duplicate JSON keys and trailing bytes, then deserializes `T`.
///
/// # Errors
///
/// Returns [`JsonGuardError::DuplicateKey`] if any object has duplicate keys,
/// or [`JsonGuardError::MalformedJson`] if JSON parsing or target schema
/// deserialization fails.
pub fn from_slice_strict<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, JsonGuardError> {
    check_no_duplicate_keys(bytes)?;
    serde_json::from_slice(bytes).map_err(|_| JsonGuardError::MalformedJson)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_clean_nested_json() {
        let raw = br#"{"a":1,"b":[{"c":"ok","d":true},{"c":"ok2"}]}"#;
        assert_eq!(check_no_duplicate_keys(raw), Ok(()));
    }

    #[test]
    fn rejects_top_level_duplicate_key() {
        let raw = br#"{"pack_id":"gov-oscal-v1","pack_id":"sql-warehouse-v1"}"#;
        assert_eq!(
            check_no_duplicate_keys(raw),
            Err(JsonGuardError::DuplicateKey)
        );
    }

    #[test]
    fn rejects_nested_and_escaped_duplicate_keys() {
        let nested = br#"{"outer":{"x":1,"y":2,"x":3}}"#;
        assert_eq!(
            check_no_duplicate_keys(nested),
            Err(JsonGuardError::DuplicateKey)
        );
        let escaped = br#"{"a":1,"\u0061":2}"#;
        assert_eq!(
            check_no_duplicate_keys(escaped),
            Err(JsonGuardError::DuplicateKey)
        );
        let in_array = br#"{"items":[{"k":1,"k":2}]}"#;
        assert_eq!(
            check_no_duplicate_keys(in_array),
            Err(JsonGuardError::DuplicateKey)
        );
    }

    #[test]
    fn rejects_trailing_bytes() {
        let raw = br#"{"a":1}{"b":2}"#;
        assert_eq!(
            check_no_duplicate_keys(raw),
            Err(JsonGuardError::MalformedJson)
        );
    }
}
