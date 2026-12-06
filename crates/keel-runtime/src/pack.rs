//! Frozen vertical pack manifest and loader.
//!
//! A pack fixes the system prompt, the output bounds, and the accepted
//! dialects. Every manifest passes the frozen rules before it exists as a
//! value. The fields are private, so a loaded pack cannot change after
//! validation.

use std::path::Path;

use keel_core::hash::sha256_hex;
use keel_core::limits::{PACK_ID, SCHEMA_VERSION};
use keel_core::reduce::ACCEPTED_DIALECTS;
use keel_core::wire::Dialect;
use keel_grammar::is_allowed_function;
use serde::{Deserialize, Serialize};

use crate::artifact::read_artifact;
use crate::error::RuntimeError;
use crate::prompt::PROMPT_FORMAT_V1;

/// The only score method this runtime computes.
pub const SCORE_BP_METHOD_V1: &str = "mean_token_logprob_exp_v1";
/// Upper bound for a pack `max_input_tokens` value.
pub const MAX_INPUT_TOKENS_LIMIT: usize = 8192;
/// Upper bound for a pack `max_output_tokens` value.
pub const MAX_OUTPUT_TOKENS_LIMIT: usize = 2048;
/// Largest pack manifest file the loader reads (1 MiB).
pub const MAX_PACK_BYTES: u64 = 1024 * 1024;

/// A validated `pack.json` manifest. Every field is read-only.
///
/// The only ways to obtain a value are [`load_pack`], [`load_pack_json`], and
/// `serde_json::from_*`. Each path runs every frozen rule first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "PackManifestWire")]
pub struct PackManifestV1 {
    schema_version: u32,
    pack_id: String,
    accepted_dialects: Vec<Dialect>,
    prompt_format: String,
    score_bp_method: String,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
    allowed_functions: Vec<String>,
}

/// The raw manifest fields. Unknown fields fail to parse.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackManifestWire {
    schema_version: u32,
    pack_id: String,
    accepted_dialects: Vec<Dialect>,
    prompt_format: String,
    score_bp_method: String,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
    allowed_functions: Vec<String>,
}

impl TryFrom<PackManifestWire> for PackManifestV1 {
    type Error = RuntimeError;

    fn try_from(wire: PackManifestWire) -> Result<Self, RuntimeError> {
        let pack = Self {
            schema_version: wire.schema_version,
            pack_id: wire.pack_id,
            accepted_dialects: wire.accepted_dialects,
            prompt_format: wire.prompt_format,
            score_bp_method: wire.score_bp_method,
            max_input_tokens: wire.max_input_tokens,
            max_output_tokens: wire.max_output_tokens,
            temperature: wire.temperature,
            system_prompt: wire.system_prompt,
            system_prompt_sha256: wire.system_prompt_sha256,
            allowed_functions: wire.allowed_functions,
        };
        pack.validate()?;
        Ok(pack)
    }
}

impl PackManifestV1 {
    /// The manifest schema version.
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// The vertical pack identifier.
    #[must_use]
    pub fn pack_id(&self) -> &str {
        &self.pack_id
    }

    /// The dialects this pack accepts.
    #[must_use]
    pub fn accepted_dialects(&self) -> &[Dialect] {
        &self.accepted_dialects
    }

    /// The prompt format identifier.
    #[must_use]
    pub fn prompt_format(&self) -> &str {
        &self.prompt_format
    }

    /// The score method identifier.
    #[must_use]
    pub fn score_bp_method(&self) -> &str {
        &self.score_bp_method
    }

    /// The largest rendered input, in tokens.
    #[must_use]
    pub fn max_input_tokens(&self) -> usize {
        self.max_input_tokens
    }

    /// The largest generated output, in tokens.
    #[must_use]
    pub fn max_output_tokens(&self) -> usize {
        self.max_output_tokens
    }

    /// The sampling temperature. Always zero.
    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    /// The static system prompt. It is the only text in the public prefix.
    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// The pinned SHA-256 of the system prompt.
    #[must_use]
    pub fn system_prompt_sha256(&self) -> &str {
        &self.system_prompt_sha256
    }

    /// The functions the SQL may call.
    #[must_use]
    pub fn allowed_functions(&self) -> &[String] {
        &self.allowed_functions
    }

    /// Checks every frozen rule of the manifest.
    fn validate(&self) -> Result<(), RuntimeError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(RuntimeError::InvalidPack("unsupported_schema_version"));
        }
        if self.pack_id != PACK_ID {
            return Err(RuntimeError::InvalidPack("unsupported_pack_id"));
        }
        if self.prompt_format != PROMPT_FORMAT_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_prompt_format"));
        }
        if self.score_bp_method != SCORE_BP_METHOD_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_score_bp_method"));
        }
        if self.accepted_dialects.is_empty()
            || self
                .accepted_dialects
                .iter()
                .any(|dialect| !ACCEPTED_DIALECTS.contains(dialect))
        {
            return Err(RuntimeError::InvalidPack("accepted_dialects_not_supported"));
        }
        if self.max_input_tokens == 0 || self.max_input_tokens > MAX_INPUT_TOKENS_LIMIT {
            return Err(RuntimeError::InvalidPack("max_input_tokens_out_of_range"));
        }
        if self.max_output_tokens == 0 || self.max_output_tokens > MAX_OUTPUT_TOKENS_LIMIT {
            return Err(RuntimeError::InvalidPack("max_output_tokens_out_of_range"));
        }
        if !self.temperature.is_finite() || self.temperature.abs() > 0.0 {
            return Err(RuntimeError::InvalidPack("temperature_must_be_zero"));
        }
        if self.system_prompt.trim().is_empty() {
            return Err(RuntimeError::InvalidPack("system_prompt_empty"));
        }
        if sha256_hex(self.system_prompt.as_bytes()) != self.system_prompt_sha256 {
            return Err(RuntimeError::InvalidPack("system_prompt_sha256_mismatch"));
        }
        if self
            .allowed_functions
            .iter()
            .any(|name| !is_allowed_function(name))
        {
            return Err(RuntimeError::InvalidPack(
                "allowed_functions_outside_grammar_allowlist",
            ));
        }
        Ok(())
    }
}

/// Parses and validates a pack manifest from JSON bytes.
///
/// # Errors
///
/// Returns [`RuntimeError::PackJson`] when the bytes do not parse, or the
/// first failed frozen rule.
pub fn load_pack_json(bytes: &[u8]) -> Result<PackManifestV1, RuntimeError> {
    let wire: PackManifestWire = serde_json::from_slice(bytes).map_err(RuntimeError::PackJson)?;
    PackManifestV1::try_from(wire)
}

/// Reads, parses, and validates a pack manifest file.
///
/// The directory must be canonical. The file is read through one handle and
/// capped at [`MAX_PACK_BYTES`].
///
/// # Errors
///
/// Returns [`RuntimeError::PackIo`] when the file is unsafe or unreadable, or
/// any error from [`load_pack_json`].
pub fn load_pack(path: &Path) -> Result<PackManifestV1, RuntimeError> {
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            RuntimeError::PackIo(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "pack path has no file name",
            ))
        })?;
    let bytes = read_artifact(dir, name, MAX_PACK_BYTES).map_err(RuntimeError::PackIo)?;
    load_pack_json(&bytes)
}
