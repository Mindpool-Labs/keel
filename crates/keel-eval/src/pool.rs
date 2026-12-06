//! Whole-pool verification and the pool manifest.
//!
//! The pool is JSON Lines: one [`PoolItemV1`] per line. Empty lines are
//! skipped. The manifest records the SHA-256 of the raw pool bytes, so any
//! change to the file, including whitespace, changes the manifest.
//!
//! The reader consumes the input as a stream. It holds at most one line, and
//! it hashes each byte as the byte arrives. [`PoolLimits`] bounds the total
//! bytes, the line length, the item count, the retained failures, and the
//! time. A line over its limit is a failure of that line, and it is not
//! parsed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{self, BufRead, Read};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::equiv::Limits;
use crate::gate3::{
    verify_pool_item_within, PoolItemKind, PoolItemV1, MAX_HEADER_BYTES, MAX_ITEM_TIME,
};

/// The only manifest version this crate writes.
pub const MANIFEST_VERSION: u32 = 1;

/// Largest number of characters kept from one failure reason.
const MAX_REASON_CHARS: usize = 512;

/// Resource limits for reading and verifying one pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolLimits {
    /// Largest total size of the pool in bytes.
    pub max_total_bytes: usize,
    /// Largest size of one line in bytes, without its line break.
    pub max_line_bytes: usize,
    /// Largest number of non-empty lines.
    pub max_items: usize,
    /// Largest number of failures kept for the report. The count stays exact.
    pub max_retained_failures: usize,
    /// Wall-clock budget for the whole pool.
    pub max_pool_time: Duration,
}

impl Default for PoolLimits {
    fn default() -> Self {
        Self {
            max_total_bytes: 512 * 1024 * 1024,
            max_line_bytes: 1024 * 1024,
            max_items: 100_000,
            max_retained_failures: 1_000,
            max_pool_time: Duration::from_secs(4 * 60 * 60),
        }
    }
}

/// Item counts and the pool digest. Written only for a pool with no failures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolManifestV1 {
    pub manifest_version: u32,
    /// SHA-256 of the bytes read. It covers the whole pool only when the
    /// report has no pool-level fault.
    pub pool_sha256: String,
    pub items: usize,
    pub answerable: usize,
    pub abstain: usize,
    pub refuse: usize,
    pub splits: BTreeMap<String, usize>,
    pub domains: BTreeMap<String, usize>,
    pub failures: usize,
}

/// One item that failed verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolFailure {
    /// One-based line number in the pool file.
    pub line: usize,
    /// The item id, when the line parsed far enough to have one and the id is
    /// within [`MAX_HEADER_BYTES`].
    pub id: Option<String>,
    pub reason: String,
}

/// A fault that stops the whole pool. It is not a failure of one item.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PoolError {
    #[error("pool has no items")]
    NoItems,
    #[error("pool is larger than {limit} bytes")]
    TooLarge { limit: usize },
    #[error("pool has more than {limit} items")]
    TooManyItems { limit: usize },
    #[error("pool exceeded its time budget")]
    OutOfTime,
    #[error("pool could not be read")]
    Unreadable,
}

/// The outcome of verifying a whole pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolReport {
    pub manifest: PoolManifestV1,
    /// The first failures, up to [`PoolLimits::max_retained_failures`].
    pub failures: Vec<PoolFailure>,
    /// Every failure, including those not retained.
    pub failure_count: usize,
    /// A pool-level fault. When set, the pool does not pass.
    pub pool_error: Option<PoolError>,
}

impl PoolReport {
    /// Returns true when every item passes and the pool has no fault.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.pool_error.is_none() && self.failure_count == 0 && self.manifest.items > 0
    }
}

/// Verifies every line of a JSONL pool under the default [`PoolLimits`].
///
/// Every line is checked, so the report lists all failures, not only the
/// first. A pool with no items fails.
#[must_use]
pub fn verify_pool(bytes: &[u8], limits: Limits) -> PoolReport {
    verify_pool_with(bytes, limits, PoolLimits::default())
}

/// Verifies a JSONL pool held in memory under `pool_limits`.
#[must_use]
pub fn verify_pool_with(bytes: &[u8], limits: Limits, pool_limits: PoolLimits) -> PoolReport {
    verify_pool_reader(bytes, limits, pool_limits)
}

/// Verifies a JSONL pool read from `reader` under `pool_limits`.
///
/// The reader is consumed once. Read errors become [`PoolError::Unreadable`].
#[must_use]
pub fn verify_pool_reader<R: BufRead>(
    reader: R,
    limits: Limits,
    pool_limits: PoolLimits,
) -> PoolReport {
    let started = Instant::now();
    let mut lines = Lines::new(reader, pool_limits);
    let mut findings = Findings::new(pool_limits.max_retained_failures);
    let mut manifest = empty_manifest();
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let mut pool_error = None;
    let mut line_no = 0usize;
    let mut line = Vec::new();

    loop {
        let Ok(chunk) = lines.next_line(&mut line) else {
            pool_error = Some(PoolError::Unreadable);
            break;
        };
        match chunk {
            Chunk::End => break,
            Chunk::Oversized => {
                pool_error = Some(PoolError::TooLarge {
                    limit: pool_limits.max_total_bytes,
                });
                break;
            }
            Chunk::Line | Chunk::TooLong => {}
        }
        line_no += 1;
        let raw: &[u8] = line.strip_suffix(b"\r").unwrap_or(&line);
        if chunk == Chunk::Line && raw.is_empty() {
            continue;
        }
        if manifest.items == pool_limits.max_items {
            pool_error = Some(PoolError::TooManyItems {
                limit: pool_limits.max_items,
            });
            break;
        }
        manifest.items += 1;
        if chunk == Chunk::TooLong {
            let reason = format!("line exceeds {} bytes", pool_limits.max_line_bytes);
            findings.add(line_no, None, reason);
            continue;
        }
        let Some(remaining) = pool_limits
            .max_pool_time
            .checked_sub(started.elapsed())
            .filter(|left| !left.is_zero())
        else {
            pool_error = Some(PoolError::OutOfTime);
            break;
        };
        verify_line(
            raw,
            line_no,
            limits,
            remaining.min(MAX_ITEM_TIME),
            &mut manifest,
            &mut ids,
            &mut findings,
        );
    }

    if pool_error.is_none() && manifest.items == 0 {
        pool_error = Some(PoolError::NoItems);
    }
    manifest.pool_sha256 = lines.digest();
    manifest.failures = findings.count;
    PoolReport {
        manifest,
        failures: findings.retained,
        failure_count: findings.count,
        pool_error,
    }
}

fn empty_manifest() -> PoolManifestV1 {
    PoolManifestV1 {
        manifest_version: MANIFEST_VERSION,
        pool_sha256: String::new(),
        items: 0,
        answerable: 0,
        abstain: 0,
        refuse: 0,
        splits: BTreeMap::new(),
        domains: BTreeMap::new(),
        failures: 0,
    }
}

/// Parses and verifies one non-empty line, and updates the counts.
fn verify_line(
    raw: &[u8],
    line: usize,
    limits: Limits,
    budget: Duration,
    manifest: &mut PoolManifestV1,
    ids: &mut BTreeSet<String>,
    findings: &mut Findings,
) {
    let item: PoolItemV1 = match serde_json::from_slice(raw) {
        Ok(item) => item,
        Err(error) => {
            findings.add(line, None, format!("invalid pool item JSON: {error}"));
            return;
        }
    };
    if item.id.len() > MAX_HEADER_BYTES
        || item.split.len() > MAX_HEADER_BYTES
        || item.domain.len() > MAX_HEADER_BYTES
    {
        findings.add(
            line,
            None,
            format!("item header field is longer than {MAX_HEADER_BYTES} bytes"),
        );
        return;
    }
    match item.kind {
        PoolItemKind::Answerable => manifest.answerable += 1,
        PoolItemKind::Abstain => manifest.abstain += 1,
        PoolItemKind::Refuse => manifest.refuse += 1,
    }
    *manifest.splits.entry(item.split.clone()).or_default() += 1;
    *manifest.domains.entry(item.domain.clone()).or_default() += 1;

    if !ids.insert(item.id.clone()) {
        findings.add(line, Some(item.id), "duplicate item id".to_owned());
        return;
    }
    if let Err(error) = verify_pool_item_within(&item, limits, budget) {
        findings.add(line, Some(item.id), error.to_string());
    }
}

/// Failures seen so far. Only the first `cap` keep their text.
struct Findings {
    retained: Vec<PoolFailure>,
    count: usize,
    cap: usize,
}

impl Findings {
    fn new(cap: usize) -> Self {
        Self {
            retained: Vec::new(),
            count: 0,
            cap,
        }
    }

    fn add(&mut self, line: usize, id: Option<String>, reason: String) {
        self.count += 1;
        if self.retained.len() < self.cap {
            self.retained.push(PoolFailure {
                line,
                id,
                reason: truncate_chars(reason, MAX_REASON_CHARS),
            });
        }
    }
}

fn truncate_chars(text: String, max: usize) -> String {
    if text.chars().count() <= max {
        return text;
    }
    text.chars().take(max).collect()
}

/// What `Lines::next_line` read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Chunk {
    /// No more input.
    End,
    /// One line that fits, in the buffer, without its line break.
    Line,
    /// A line longer than the line limit. Its bytes were read and hashed, not kept.
    TooLong,
    /// The input is larger than the total limit.
    Oversized,
}

/// Streams lines from a reader, hashing and counting every byte.
struct Lines<R> {
    reader: R,
    hasher: Sha256,
    total: usize,
    limits: PoolLimits,
}

impl<R: BufRead> Lines<R> {
    fn new(reader: R, limits: PoolLimits) -> Self {
        Self {
            reader,
            hasher: Sha256::new(),
            total: 0,
            limits,
        }
    }

    /// Reads one line into `line`, without its `\n`. Memory use is bounded by
    /// the line limit, whatever the input holds.
    fn next_line(&mut self, line: &mut Vec<u8>) -> io::Result<Chunk> {
        line.clear();
        let cap = u64::try_from(self.limits.max_line_bytes)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let read = (&mut self.reader).take(cap).read_until(b'\n', line)?;
        if read == 0 {
            return Ok(Chunk::End);
        }
        self.hasher.update(&line[..]);
        self.total = self.total.saturating_add(read);
        if self.total > self.limits.max_total_bytes {
            return Ok(Chunk::Oversized);
        }
        if line.last() == Some(&b'\n') {
            line.pop();
            return Ok(Chunk::Line);
        }
        if read <= self.limits.max_line_bytes {
            return Ok(Chunk::Line);
        }
        line.clear();
        self.skip_rest_of_line()
    }

    /// Hashes and drops the rest of an over-long line.
    fn skip_rest_of_line(&mut self) -> io::Result<Chunk> {
        loop {
            let chunk = self.reader.fill_buf()?;
            if chunk.is_empty() {
                break;
            }
            let (used, done) = match chunk.iter().position(|&byte| byte == b'\n') {
                Some(index) => (index + 1, true),
                None => (chunk.len(), false),
            };
            self.hasher.update(&chunk[..used]);
            self.reader.consume(used);
            self.total = self.total.saturating_add(used);
            if self.total > self.limits.max_total_bytes {
                return Ok(Chunk::Oversized);
            }
            if done {
                break;
            }
        }
        Ok(Chunk::TooLong)
    }

    /// Returns the lowercase hex SHA-256 of every byte read so far.
    fn digest(self) -> String {
        let mut hex = String::with_capacity(64);
        for byte in self.hasher.finalize() {
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::truncate_chars;

    #[test]
    fn truncation_counts_characters_not_bytes() {
        assert_eq!(truncate_chars("ééé".to_owned(), 2), "éé");
        assert_eq!(truncate_chars("abc".to_owned(), 5), "abc");
    }
}
