//! Bounded public-prefix cache with deterministic least-recently-used eviction.
//!
//! Keys hold the pack, the exact weights digest, and the public-prefix digest.
//! Tenant data never reaches this cache. Eviction order depends only on the
//! order of calls, so two runs with the same calls evict the same entries.

use std::collections::BTreeMap;

use crate::error::RuntimeError;

/// Default maximum number of retained prefix snapshots.
pub const DEFAULT_MAX_ENTRIES: usize = 4;
/// Largest allowed `max_entries`.
pub const MAX_ENTRIES: usize = 16;
/// Default byte cap for all retained snapshots together (512 MiB).
pub const DEFAULT_MAX_BYTES: u64 = 512 * 1024 * 1024;
/// Largest allowed `max_bytes` (4 GiB).
pub const MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// The exact identity of one public prefix snapshot.
///
/// A backend derives every field from the pack it serves, the weights it loaded,
/// and the token IDs it prefilled. A caller cannot supply a key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PublicPrefixKey {
    pub pack_id: String,
    pub weights_sha256: String,
    /// Lowercase hex SHA-256 of the prefix token IDs, as little-endian `u32` values.
    pub prefix_token_sha256: String,
}

/// Explicit cache bounds. Zero entries disables retention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublicPrefixCacheLimits {
    pub max_entries: usize,
    pub max_bytes: u64,
}

impl Default for PublicPrefixCacheLimits {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_ENTRIES,
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }
}

impl PublicPrefixCacheLimits {
    /// Checks the bounds.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::InvalidCacheLimits`] when `max_entries` exceeds
    /// 16, `max_bytes` exceeds 4 GiB, or retention is on with a zero byte cap.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if self.max_entries > MAX_ENTRIES
            || self.max_bytes > MAX_BYTES
            || (self.max_entries > 0 && self.max_bytes == 0)
        {
            return Err(RuntimeError::InvalidCacheLimits);
        }
        Ok(())
    }
}

/// Counters for one cache. `entries` and `bytes` describe the current state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
    pub evictions: u64,
    /// Snapshots larger than the byte cap, or offered while retention is off.
    pub rejected: u64,
    pub entries: usize,
    pub bytes: u64,
}

#[derive(Debug)]
struct Entry<V> {
    value: V,
    bytes: u64,
    last_used: u64,
}

/// A bounded map from [`PublicPrefixKey`] to snapshot values.
#[derive(Debug)]
pub struct PublicPrefixCache<V> {
    limits: PublicPrefixCacheLimits,
    entries: BTreeMap<PublicPrefixKey, Entry<V>>,
    clock: u64,
    stats: PrefixCacheStats,
}

impl<V> PublicPrefixCache<V> {
    /// Creates an empty cache.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::InvalidCacheLimits`] for invalid bounds.
    pub fn new(limits: PublicPrefixCacheLimits) -> Result<Self, RuntimeError> {
        limits.validate()?;
        Ok(Self {
            limits,
            entries: BTreeMap::new(),
            clock: 0,
            stats: PrefixCacheStats::default(),
        })
    }

    #[must_use]
    pub const fn limits(&self) -> PublicPrefixCacheLimits {
        self.limits
    }

    #[must_use]
    pub const fn stats(&self) -> PrefixCacheStats {
        self.stats
    }

    /// Looks up a snapshot and marks it most recently used.
    pub fn get(&mut self, key: &PublicPrefixKey) -> Option<&V> {
        self.clock += 1;
        let now = self.clock;
        if let Some(entry) = self.entries.get_mut(key) {
            self.stats.hits += 1;
            entry.last_used = now;
            return Some(&entry.value);
        }
        self.stats.misses += 1;
        None
    }

    /// Returns true when a snapshot of `bytes` fits the current limits.
    #[must_use]
    pub const fn can_admit(&self, bytes: u64) -> bool {
        self.limits.max_entries > 0 && bytes <= self.limits.max_bytes
    }

    /// Inserts or replaces one snapshot, evicting least-recently-used entries
    /// until it fits. Returns false when the snapshot can never fit.
    pub fn insert(&mut self, key: PublicPrefixKey, value: V, bytes: u64) -> bool {
        if !self.can_admit(bytes) {
            self.stats.rejected += 1;
            return false;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.stats.bytes -= old.bytes;
        }
        while self.entries.len() >= self.limits.max_entries
            || self.stats.bytes + bytes > self.limits.max_bytes
        {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.stats.bytes -= evicted.bytes;
                self.stats.evictions += 1;
            }
        }
        self.clock += 1;
        self.entries.insert(
            key,
            Entry {
                value,
                bytes,
                last_used: self.clock,
            },
        );
        self.stats.bytes += bytes;
        self.stats.insertions += 1;
        self.stats.entries = self.entries.len();
        true
    }

    /// Removes every snapshot and resets the current-state counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.stats.entries = 0;
        self.stats.bytes = 0;
    }
}
