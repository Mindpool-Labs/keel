use thiserror::Error;

/// A caller or deployment fault that maps to HTTP `400`.
///
/// The `reason` is a fixed string. It never contains identifiers, so the
/// error can be logged without leaking schema content.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid request: {reason}")]
pub struct CoreError {
    pub reason: &'static str,
}

impl CoreError {
    #[must_use]
    pub const fn new(reason: &'static str) -> Self {
        Self { reason }
    }
}
