//! Zero-float, zero-panic deterministic NIST OSCAL 1.1.2 validator for `gov-oscal-v1`.
//!
//! Enforces pinned NIST SP 800-53 Rev. 5.1.1+u4 catalog lookups, whole-document
//! closed structural grammar parsing, exact cell `ByteSpan` grounding,
//! temporal/status invariants, and deterministic RFC 4122/9562 `UUIDv5`
//! OSCAL 1.1.2 fragment synthesis.

#![forbid(unsafe_code)]
#![deny(
    clippy::float_arithmetic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

pub mod catalog_data;
pub mod date;
pub mod doc_parse;
pub mod enums;
pub mod json_shape;
pub mod oscal_fragment;
pub mod span_resolve;
pub mod validate;

use sha2::{Digest, Sha256};

pub use date::{
    parse_canonical_date, parse_source_date, parse_utc_timestamp, GregorianDate, UtcTimestamp,
};
pub use doc_parse::{
    check_document_characters, is_forbidden_char, is_safe_artifact_ref, is_valid_record_id,
    normalize_objective_id, normalize_statement_id, parse_oscal_document, parse_source_control_id,
    split_document_lines, DocLine, ParseLimits, ParsedOscalDocument, MAX_CELL_BYTES,
};
pub use enums::{normalize_enum_cell, ClosedOscalEnum};
pub use oscal_fragment::{
    keel_uuid_v5, sha1, synthesize_oscal_fragment, uuid_v5_bytes, verify_oscal_fragment,
    KEEL_OSCAL_PROP_NS, KEEL_OSCAL_UUIDV5_NAMESPACE, KEEL_OSCAL_UUIDV5_NAMESPACE_STR,
};
pub use span_resolve::{
    parse_model_output, resolve_model_extraction, resolve_unique_span, ModelAssessmentFinding,
    ModelAssessmentObservation, ModelGroundedField, ModelOscalExtraction, ModelOscalOutput,
    ModelPoamItem, ModelPoamMilestone, ModelSspControlImplementation, ModelSspEvidenceRef,
    ModelSspStatement, MAX_FIELDS_PER_REQUEST,
};
pub use validate::{
    parse_oscal_validate_request, validate_oscal_extraction, validate_oscal_policy,
    validate_oscal_request, OscalPolicyError, MAX_DOCUMENT_BYTES, MAX_ITEMS_PER_SECTION,
};

/// Crate version pinned by `OscalReleaseManifestV1`.
pub const KEEL_OSCAL_VERSION: &str = env!("CARGO_PKG_VERSION");

/// OSCAL version synthesized and verified by `keel-oscal`.
pub const OSCAL_VERSION: &str = "1.1.2";

pub use catalog_data::{
    ACTIVE_CONTROLS, ACTIVE_CONTROL_FAMILIES, ACTIVE_OBJECTIVES, ACTIVE_STATEMENTS, CATALOG_SHA256,
    UPSTREAM_CATALOG_SHA256, WITHDRAWN_CONTROLS,
};

/// Returns `true` when `family` (lowercase ASCII) is one of the 20 NIST SP 800-53 Rev. 5 families.
#[must_use]
pub fn is_active_control_family(family: &str) -> bool {
    ACTIVE_CONTROL_FAMILIES.binary_search(&family).is_ok()
}

/// Returns `true` when canonical `control_id` (lowercase ASCII, e.g. `ac-2.1`) is active.
#[must_use]
pub fn is_active_control(control_id: &str) -> bool {
    ACTIVE_CONTROLS.binary_search(&control_id).is_ok()
}

/// Returns `true` when canonical `control_id` is withdrawn in NIST SP 800-53 Rev. 5.1.1+u4.
#[must_use]
pub fn is_withdrawn_control(control_id: &str) -> bool {
    WITHDRAWN_CONTROLS.binary_search(&control_id).is_ok()
}

/// Returns `true` when canonical `statement_id` (e.g. `ac-2_smt.a`) is an active NIST statement ID.
#[must_use]
pub fn is_active_statement(statement_id: &str) -> bool {
    ACTIVE_STATEMENTS.binary_search(&statement_id).is_ok()
}

/// Returns `true` when canonical `objective_id` (e.g. `ac-2_obj.a`) is an active NIST objective ID.
#[must_use]
pub fn is_active_objective(objective_id: &str) -> bool {
    ACTIVE_OBJECTIVES.binary_search(&objective_id).is_ok()
}

/// Recomputes `CATALOG_SHA256` directly over the compiled runtime tables.
#[must_use]
pub fn compute_catalog_sha256() -> String {
    let mut hasher = Sha256::new();
    for (section, items) in [
        ("ACTIVE_CONTROLS", ACTIVE_CONTROLS),
        ("WITHDRAWN_CONTROLS", WITHDRAWN_CONTROLS),
        ("ACTIVE_STATEMENTS", ACTIVE_STATEMENTS),
        ("ACTIVE_OBJECTIVES", ACTIVE_OBJECTIVES),
    ] {
        hasher.update(section.as_bytes());
        hasher.update(b"\n");
        for item in items {
            hasher.update(item.as_bytes());
            hasher.update(b"\n");
        }
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in &digest {
        out.push(hex_nibble(byte >> 4));
        out.push(hex_nibble(byte & 0x0f));
    }
    out
}

const fn hex_nibble(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0'.wrapping_add(nibble)) as char,
        _ => (b'a'.wrapping_add(nibble.wrapping_sub(10))) as char,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_tables_sorted_disjoint_and_digest_matches() {
        assert_eq!(ACTIVE_CONTROL_FAMILIES.len(), 20);
        assert_eq!(ACTIVE_CONTROLS.len(), 1011);
        assert_eq!(WITHDRAWN_CONTROLS.len(), 182);
        assert_eq!(ACTIVE_STATEMENTS.len(), 2123);
        assert_eq!(ACTIVE_OBJECTIVES.len(), 3695);

        for table in [
            ACTIVE_CONTROL_FAMILIES,
            ACTIVE_CONTROLS,
            WITHDRAWN_CONTROLS,
            ACTIVE_STATEMENTS,
            ACTIVE_OBJECTIVES,
        ] {
            for pair in table.windows(2) {
                if let [left, right] = pair {
                    assert!(left < right, "table must be strictly sorted and unique");
                }
            }
        }
        for withdrawn in WITHDRAWN_CONTROLS {
            assert!(!is_active_control(withdrawn));
        }
        assert_eq!(compute_catalog_sha256(), CATALOG_SHA256);
    }
}
