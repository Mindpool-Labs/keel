//! Shared UTF-8 byte-span grounding primitives.
//!
//! Spans are half-open `[start, end)` byte offsets into a UTF-8 document string.
//! Every span is bounds-checked, non-empty, capped at [`MAX_SPAN_BYTES`], and
//! required to land on valid UTF-8 character boundaries.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum length in bytes of one grounded value span.
pub const MAX_SPAN_BYTES: usize = 256;
/// Maximum length in bytes of one unique anchor window emitted by a model.
pub const MAX_ANCHOR_BYTES: usize = 512;

/// A half-open `[start, end)` UTF-8 byte span into `document_text`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByteSpan {
    pub start: u32,
    pub end: u32,
}

impl ByteSpan {
    /// Returns the length of the span in bytes, or `0` if `end <= start`.
    #[must_use]
    pub const fn len_bytes(self) -> usize {
        self.end.saturating_sub(self.start) as usize
    }

    /// True when `self` and `other` share at least one byte offset.
    ///
    /// Assumes both spans are non-empty (`start < end`).
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Deterministic failure returned by [`extract_span`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SpanError {
    /// `start >= end`.
    #[error("span is empty or reversed")]
    EmptySpan,
    /// `end` exceeds `doc.len()`.
    #[error("span is out of document bounds")]
    OutOfBounds,
    /// `end - start` exceeds [`MAX_SPAN_BYTES`].
    #[error("span exceeds maximum byte length")]
    TooLarge,
    /// `start` or `end` does not lie on a UTF-8 character boundary.
    #[error("span does not lie on UTF-8 character boundaries")]
    InvalidUtf8Boundary,
}

/// Extracts `&doc[span.start..span.end]` after enforcing all span invariants.
///
/// # Errors
///
/// Returns [`SpanError`] when the span is empty/reversed, out of bounds,
/// larger than [`MAX_SPAN_BYTES`], or splits a multi-byte UTF-8 codepoint.
pub fn extract_span(doc: &str, span: ByteSpan) -> Result<&str, SpanError> {
    let start = span.start as usize;
    let end = span.end as usize;
    if start >= end {
        return Err(SpanError::EmptySpan);
    }
    if end > doc.len() {
        return Err(SpanError::OutOfBounds);
    }
    if end - start > MAX_SPAN_BYTES {
        return Err(SpanError::TooLarge);
    }
    if !doc.is_char_boundary(start) || !doc.is_char_boundary(end) {
        return Err(SpanError::InvalidUtf8Boundary);
    }
    doc.get(start..end).ok_or(SpanError::OutOfBounds)
}
