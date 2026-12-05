#![allow(clippy::unwrap_used, clippy::expect_used)]

use keel_core::identifier::{fold_ident, fold_table};

fn parts(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn fold_lowercases_ascii_letters() {
    assert_eq!(fold_ident("Orders").unwrap(), "orders");
    assert_eq!(fold_ident("ANALYTICS").unwrap(), "analytics");
    assert_eq!(fold_ident("MiXeD_case_2").unwrap(), "mixed_case_2");
}

#[test]
fn fold_keeps_already_lowercase_and_symbols() {
    assert_eq!(fold_ident("order_id").unwrap(), "order_id");
    assert_eq!(fold_ident("col 1").unwrap(), "col 1");
}

#[test]
fn fold_rejects_empty_identifier() {
    assert_eq!(fold_ident("").unwrap_err().reason, "empty_identifier");
}

#[test]
fn fold_rejects_non_ascii_identifiers() {
    for bad in ["órders", "ORDERS\u{0130}", "naïve", "\u{212a}ey"] {
        assert_eq!(
            fold_ident(bad).unwrap_err().reason,
            "non_ascii_identifier",
            "identifier {bad:?} must be rejected"
        );
    }
}

#[test]
fn fold_rejects_control_characters() {
    for bad in ["a\tb", "a\u{0}b", "a\nb", "a\u{7f}b"] {
        assert_eq!(
            fold_ident(bad).unwrap_err().reason,
            "control_character_identifier",
            "identifier {bad:?} must be rejected"
        );
    }
}

#[test]
fn fold_table_folds_every_part() {
    let key = fold_table(&parts(&["Prod", "Analytics", "ORDERS"])).unwrap();
    assert_eq!(key, parts(&["prod", "analytics", "orders"]));
}

#[test]
fn fold_table_rejects_single_part_name() {
    assert_eq!(
        fold_table(&parts(&["orders"])).unwrap_err().reason,
        "table_not_fully_qualified"
    );
}

#[test]
fn fold_table_rejects_empty_list() {
    assert_eq!(
        fold_table(&[]).unwrap_err().reason,
        "table_not_fully_qualified"
    );
}

#[test]
fn fold_table_rejects_empty_part() {
    assert_eq!(
        fold_table(&parts(&["analytics", ""])).unwrap_err().reason,
        "empty_identifier"
    );
}

#[test]
fn fold_table_rejects_non_ascii_part() {
    assert_eq!(
        fold_table(&parts(&["analytics", "ordérs"]))
            .unwrap_err()
            .reason,
        "non_ascii_identifier"
    );
}

#[test]
fn fold_is_idempotent() {
    let once = fold_ident("MixEd").unwrap();
    assert_eq!(fold_ident(&once).unwrap(), once);
}
