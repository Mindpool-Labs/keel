#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod pool_support;

use std::io::BufReader;
use std::time::Duration;

use keel_core::hash::sha256_hex;
use keel_eval::equiv::Limits;
use keel_eval::pool::{verify_pool, verify_pool_reader, verify_pool_with, PoolError, PoolLimits};
use pool_support::{abstain_value, answerable_value};
use serde_json::{json, Value};

fn jsonl(items: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for item in items {
        out.extend(serde_json::to_vec(item).expect("encode"));
        out.push(b'\n');
    }
    out
}

fn with_limits(edit: impl FnOnce(&mut PoolLimits)) -> PoolLimits {
    let mut limits = PoolLimits::default();
    edit(&mut limits);
    limits
}

#[test]
fn an_over_long_line_fails_without_being_parsed() {
    let good = jsonl(&[abstain_value()]);
    let line_limit = good.len();
    let mut bytes = good;
    bytes.extend(format!("{{\"id\":\"{}\"}}\n", "x".repeat(4 * line_limit)).into_bytes());

    let report = verify_pool_with(
        &bytes,
        Limits::default(),
        with_limits(|limits| limits.max_line_bytes = line_limit),
    );
    assert_eq!(report.failure_count, 1);
    assert_eq!(report.failures[0].line, 2);
    assert_eq!(report.failures[0].id, None);
    assert_eq!(
        report.failures[0].reason,
        format!("line exceeds {line_limit} bytes")
    );
    assert_eq!(report.manifest.items, 2);
    // The digest still covers every byte, including the discarded line.
    assert_eq!(report.manifest.pool_sha256, sha256_hex(&bytes));
}

#[test]
fn a_small_buffer_reads_the_same_pool_as_a_large_one() {
    let mut second = abstain_value();
    second["id"] = json!("orders-abstain-002");
    let bytes = jsonl(&[abstain_value(), second]);
    let whole = verify_pool(&bytes, Limits::default());
    let chunked = verify_pool_reader(
        BufReader::with_capacity(3, &bytes[..]),
        Limits::default(),
        PoolLimits::default(),
    );
    assert!(whole.passed() && chunked.passed());
    assert_eq!(whole.manifest, chunked.manifest);
}

#[test]
fn a_small_buffer_skips_an_over_long_line_correctly() {
    let good = jsonl(&[abstain_value()]);
    let line_limit = good.len();
    let mut bytes = good;
    bytes.extend(format!("{}\n", "y".repeat(3 * line_limit)).into_bytes());
    let mut tail = abstain_value();
    tail["id"] = json!("orders-abstain-tail");
    bytes.extend(jsonl(&[tail]));

    let report = verify_pool_reader(
        BufReader::with_capacity(7, &bytes[..]),
        Limits::default(),
        with_limits(|limits| limits.max_line_bytes = line_limit),
    );
    assert_eq!(report.failure_count, 1);
    assert_eq!(report.failures[0].line, 2);
    assert_eq!(report.manifest.items, 3);
    assert_eq!(report.manifest.pool_sha256, sha256_hex(&bytes));
}

#[test]
fn a_pool_over_the_byte_limit_is_a_pool_fault() {
    let bytes = jsonl(&[abstain_value()]);
    let report = verify_pool_with(
        &bytes,
        Limits::default(),
        with_limits(|limits| limits.max_total_bytes = 100),
    );
    assert_eq!(report.pool_error, Some(PoolError::TooLarge { limit: 100 }));
    assert!(!report.passed());
}

#[test]
fn the_item_count_is_capped() {
    let mut second = abstain_value();
    second["id"] = json!("orders-abstain-002");
    let bytes = jsonl(&[abstain_value(), second]);
    let report = verify_pool_with(
        &bytes,
        Limits::default(),
        with_limits(|limits| limits.max_items = 1),
    );
    assert_eq!(
        report.pool_error,
        Some(PoolError::TooManyItems { limit: 1 })
    );
    assert!(!report.passed());
}

#[test]
fn retained_failures_are_capped_but_still_counted() {
    let bytes = b"{not json}\n{not json}\n{not json}\n".to_vec();
    let report = verify_pool_with(
        &bytes,
        Limits::default(),
        with_limits(|limits| limits.max_retained_failures = 1),
    );
    assert_eq!(report.failure_count, 3);
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.manifest.failures, 3);
    assert!(!report.passed());
}

#[test]
fn an_item_with_an_over_long_header_is_not_retained() {
    let mut value = abstain_value();
    value["id"] = json!("i".repeat(300));
    let report = verify_pool(&jsonl(&[value]), Limits::default());
    assert_eq!(report.failure_count, 1);
    assert_eq!(report.failures[0].id, None);
    assert!(report.failures[0].reason.contains("longer than 256 bytes"));
}

#[test]
fn a_pool_over_its_time_budget_stops_before_the_next_item() {
    let bytes = jsonl(&[abstain_value()]);
    let report = verify_pool_with(
        &bytes,
        Limits::default(),
        with_limits(|limits| limits.max_pool_time = Duration::ZERO),
    );
    assert_eq!(report.pool_error, Some(PoolError::OutOfTime));
    assert!(!report.passed());
}

#[test]
fn a_valid_answerable_item_passes_through_the_pool_reader() {
    let bytes = jsonl(&[answerable_value()]);
    let report = verify_pool_with(&bytes, Limits::default(), PoolLimits::default());
    assert!(report.passed(), "{:?}", report.failures);
}
