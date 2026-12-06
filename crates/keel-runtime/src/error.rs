//! Runtime error type.
//!
//! Messages use fixed reasons. They never include tenant schema, question,
//! or SQL text, so they can be logged.

use keel_core::CoreError;
use thiserror::Error;

/// Errors from pack loading, prompt rendering, and generation.
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// The pack manifest breaks a frozen rule.
    #[error("invalid pack manifest: {0}")]
    InvalidPack(&'static str),
    /// The pack manifest is not valid JSON for `PackManifestV1`.
    #[error("pack manifest is not valid JSON for PackManifestV1")]
    PackJson(#[source] serde_json::Error),
    /// The pack manifest file could not be read.
    #[error("pack manifest could not be read")]
    PackIo(#[source] std::io::Error),
    /// The request names a pack other than the loaded one.
    #[error("request pack_id does not match the loaded pack")]
    PackMismatch,
    /// The request breaks a wire or policy rule.
    #[error(transparent)]
    InvalidRequest(#[from] CoreError),
    /// The generation config breaks a rule.
    #[error("invalid generation config: {0}")]
    InvalidConfig(&'static str),
    /// The prompt could not be rendered.
    #[error("prompt rendering failed: {0}")]
    Prompt(&'static str),
    /// The rendered prompt is longer than the pack allows.
    #[error("rendered prompt exceeds the {limit} input token limit")]
    InputTooLong {
        /// The pack `max_input_tokens` bound.
        limit: usize,
    },
    /// The public-prefix cache limits break a rule.
    #[error("invalid public-prefix cache limits")]
    InvalidCacheLimits,
    /// The model checkpoint failed validation. The message names the rule.
    #[error("model checkpoint rejected: {0}")]
    Checkpoint(String),
    /// The model backend failed. The message names the step, not the content.
    #[error("model backend failed: {0}")]
    Backend(String),
    /// The release bundle failed verification. The code names the first rule
    /// that failed. It never names a path, a digest, or a value.
    #[error("release verification failed: {0}")]
    Verify(&'static str),
}

impl RuntimeError {
    /// A fixed, content-free code for the error. The CLI prints this code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Verify(code) => code,
            _ => "runtime_error",
        }
    }
}
