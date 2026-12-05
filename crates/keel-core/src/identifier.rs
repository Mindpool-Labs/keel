//! Identifier folding for `DuckDB`.
//!
//! `DuckDB` matches identifiers without regard to ASCII case, for both
//! quoted and unquoted forms. This module folds only ASCII letters. It
//! rejects non-ASCII and control characters, so no Unicode case rule can
//! create a collision that the fold does not see.

use crate::error::CoreError;

/// A fully qualified table name, folded. Always has at least two parts.
pub type TableKey = Vec<String>;

/// Folds one identifier with ASCII-only lowercasing.
///
/// # Errors
///
/// Returns an error when the identifier is empty, contains a non-ASCII
/// byte, or contains a control character.
pub fn fold_ident(raw: &str) -> Result<String, CoreError> {
    if raw.is_empty() {
        return Err(CoreError::new("empty_identifier"));
    }
    if !raw.is_ascii() {
        return Err(CoreError::new("non_ascii_identifier"));
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(CoreError::new("control_character_identifier"));
    }
    Ok(raw.to_ascii_lowercase())
}

/// Folds the parts of a base table name.
///
/// # Errors
///
/// Returns an error when the name has fewer than two parts, or when any
/// part fails [`fold_ident`].
pub fn fold_table(parts: &[String]) -> Result<TableKey, CoreError> {
    if parts.len() < 2 {
        return Err(CoreError::new("table_not_fully_qualified"));
    }
    parts.iter().map(|part| fold_ident(part)).collect()
}
