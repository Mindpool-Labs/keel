#![allow(clippy::unwrap_used, clippy::expect_used)]

use keel_core::hash::sha256_hex;

#[test]
fn sha256_of_empty_input_matches_standard_vector() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn sha256_of_abc_matches_standard_vector() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn sha256_output_is_64_lowercase_hex_chars() {
    let digest = sha256_hex(&[0xffu8; 1024]);
    assert_eq!(digest.len(), 64);
    assert!(digest
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
}

#[test]
fn sha256_changes_with_one_bit_flip() {
    let a = sha256_hex(b"policy-v1");
    let b = sha256_hex(b"policy-v0");
    assert_ne!(a, b);
}
