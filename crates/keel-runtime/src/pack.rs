//! Frozen vertical pack manifest and loader.
//!
//! A pack fixes the system prompt, the output bounds, and the accepted
//! dialects. Every manifest passes the frozen rules before it exists as a
//! value. The fields are private, so a loaded pack cannot change after
//! validation.

use std::collections::HashSet;
use std::path::Path;

use keel_core::fhir::{FhirDocType, IdentifierPolicy};
use keel_core::finance::{FinanceDocType, RoundingMode};
use keel_core::foia::{FoiaDocType, FoiaPiiFloorPolicy};
use keel_core::hash::sha256_hex;
use keel_core::json_guard::check_no_duplicate_keys;
use keel_core::limits::{
    FHIR_TERMINOLOGY_ID, FHIR_VERSION, FINANCE_PACK_ID, FOIA_CUI_CATALOG_ID, FOIA_CUI_SPEC_VERSION,
    GOV_FOIA_CUI_PACK_ID, GOV_OSCAL_PACK_ID, HEALTHCARE_FHIR_PACK_ID, OSCAL_CATALOG_ID,
    OSCAL_VERSION, PACK_ID, SCHEMA_VERSION,
};
use keel_core::oscal::OscalDocType;
use keel_core::reduce::ACCEPTED_DIALECTS;
use keel_core::wire::{pack_kind_for_id, Dialect, PackKind};
use keel_grammar::is_allowed_function;
use keel_oscal::is_active_control_family;
use serde::{Deserialize, Serialize};

use crate::artifact::read_artifact;
use crate::error::RuntimeError;
use crate::prompt::PROMPT_FORMAT_V1;

/// The score method used by `sql-warehouse-v1`.
pub const SCORE_BP_METHOD_V1: &str = "mean_token_logprob_exp_v1";
/// The prompt format used by `finance-extract-v1`.
pub const FINANCE_PROMPT_FORMAT_V1: &str = "keel-finance-json-v1";
/// The score method used by `finance-extract-v1`.
pub const FINANCE_SCORE_BP_METHOD_V1: &str = "non_quote_token_logprob_exp_v1";
/// Supported ISO-4217 currencies in `finance-extract-v1`.
pub const SUPPORTED_FINANCE_CURRENCIES: &[&str] =
    &["USD", "EUR", "GBP", "CAD", "AUD", "CHF", "JPY"];
/// Upper bound for a SQL pack `max_input_tokens` value.
pub const MAX_INPUT_TOKENS_LIMIT: usize = 8192;
/// Upper bound for a finance pack `max_input_tokens` value.
pub const FINANCE_MAX_INPUT_TOKENS_LIMIT: usize = 4096;
/// Upper bound for a pack `max_output_tokens` value.
pub const MAX_OUTPUT_TOKENS_LIMIT: usize = 2048;
/// Upper bound for `finance-extract-v1` `max_document_bytes`.
pub const FINANCE_MAX_DOCUMENT_BYTES_LIMIT: usize = 8192;
/// Upper bound for `finance-extract-v1` `max_line_items`.
pub const FINANCE_MAX_LINE_ITEMS_LIMIT: usize = 10;
/// Upper bound for `finance-extract-v1` `max_total_statement_lines`.
pub const FINANCE_MAX_TOTAL_STATEMENT_LINES_LIMIT: usize = 20;
/// The prompt format used by `gov-oscal-v1`.
pub const OSCAL_PROMPT_FORMAT_V1: &str = "keel-oscal-json-v1";
/// The score method used by `gov-oscal-v1`.
pub const OSCAL_SCORE_BP_METHOD_V1: &str = "non_quote_token_logprob_exp_v1";
/// Upper bound for `gov-oscal-v1` `max_document_bytes`.
pub const OSCAL_MAX_DOCUMENT_BYTES_LIMIT: usize = 8192;
/// Upper bound for `gov-oscal-v1` `max_items_per_section`.
pub const OSCAL_MAX_ITEMS_PER_SECTION_LIMIT: usize = 12;
/// Upper bound for `gov-oscal-v1` `max_input_tokens`.
pub const OSCAL_MAX_INPUT_TOKENS_LIMIT: usize = 4096;
/// The prompt format used by `healthcare-fhir-v1`.
pub const FHIR_PROMPT_FORMAT_V1: &str = "keel-fhir-json-v1";
/// The score method used by `healthcare-fhir-v1`.
pub const FHIR_SCORE_BP_METHOD_V1: &str = "non_quote_token_logprob_exp_v1";
/// Upper bound for `healthcare-fhir-v1` `max_document_bytes`.
pub const FHIR_MAX_DOCUMENT_BYTES_LIMIT: usize = 4096;
/// Upper bound for `healthcare-fhir-v1` `max_items_per_section`.
pub const FHIR_MAX_ITEMS_PER_SECTION_LIMIT: usize = 4;
/// Upper bound for `healthcare-fhir-v1` `max_input_tokens`.
pub const FHIR_MAX_INPUT_TOKENS_LIMIT: usize = 1280;
/// Upper bound for `healthcare-fhir-v1` `max_output_tokens`.
pub const FHIR_MAX_OUTPUT_TOKENS_LIMIT: usize = 1280;
/// The prompt format used by `gov-foia-cui-v1`.
pub const FOIA_PROMPT_FORMAT_V1: &str = "keel-foia-json-v1";
/// The score method used by `gov-foia-cui-v1`.
pub const FOIA_SCORE_BP_METHOD_V1: &str = "non_quote_token_logprob_exp_v1";
/// Upper bound for `gov-foia-cui-v1` `max_document_bytes`.
pub const FOIA_MAX_DOCUMENT_BYTES_LIMIT: usize = 4096;
/// Upper bound for `gov-foia-cui-v1` `max_items_per_section`.
pub const FOIA_MAX_ITEMS_PER_SECTION_LIMIT: usize = 4;
/// Upper bound for `gov-foia-cui-v1` `max_input_tokens`.
pub const FOIA_MAX_INPUT_TOKENS_LIMIT: usize = 1280;
/// Upper bound for `gov-foia-cui-v1` `max_output_tokens`.
pub const FOIA_MAX_OUTPUT_TOKENS_LIMIT: usize = 1280;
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
    check_no_duplicate_keys(bytes)
        .map_err(|_| RuntimeError::InvalidPack("duplicate_or_malformed_json"))?;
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

/// A validated `finance-extract-v1` `pack.json` manifest. Every field is read-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "FinancePackManifestWire")]
pub struct FinancePackManifestV1 {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    accepted_doc_types: Vec<FinanceDocType>,
    allowed_currencies: Vec<String>,
    rounding_mode: RoundingMode,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_line_items: usize,
    max_total_statement_lines: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

/// Raw wire fields for `finance-extract-v1` `pack.json`. Unknown fields fail to parse.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinancePackManifestWire {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    accepted_doc_types: Vec<FinanceDocType>,
    allowed_currencies: Vec<String>,
    rounding_mode: RoundingMode,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_line_items: usize,
    max_total_statement_lines: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

impl TryFrom<FinancePackManifestWire> for FinancePackManifestV1 {
    type Error = RuntimeError;

    fn try_from(wire: FinancePackManifestWire) -> Result<Self, RuntimeError> {
        let pack = Self {
            schema_version: wire.schema_version,
            pack_id: wire.pack_id,
            pack_kind: wire.pack_kind,
            accepted_doc_types: wire.accepted_doc_types,
            allowed_currencies: wire.allowed_currencies,
            rounding_mode: wire.rounding_mode,
            prompt_format: wire.prompt_format,
            score_bp_method: wire.score_bp_method,
            max_document_bytes: wire.max_document_bytes,
            max_line_items: wire.max_line_items,
            max_total_statement_lines: wire.max_total_statement_lines,
            max_input_tokens: wire.max_input_tokens,
            max_output_tokens: wire.max_output_tokens,
            temperature: wire.temperature,
            system_prompt: wire.system_prompt,
            system_prompt_sha256: wire.system_prompt_sha256,
        };
        pack.validate()?;
        Ok(pack)
    }
}

impl FinancePackManifestV1 {
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        &self.pack_id
    }

    #[must_use]
    pub fn pack_kind(&self) -> PackKind {
        self.pack_kind
    }

    #[must_use]
    pub fn accepted_doc_types(&self) -> &[FinanceDocType] {
        &self.accepted_doc_types
    }

    #[must_use]
    pub fn allowed_currencies(&self) -> &[String] {
        &self.allowed_currencies
    }

    #[must_use]
    pub fn rounding_mode(&self) -> RoundingMode {
        self.rounding_mode
    }

    #[must_use]
    pub fn prompt_format(&self) -> &str {
        &self.prompt_format
    }

    #[must_use]
    pub fn score_bp_method(&self) -> &str {
        &self.score_bp_method
    }

    #[must_use]
    pub fn max_document_bytes(&self) -> usize {
        self.max_document_bytes
    }

    #[must_use]
    pub fn max_line_items(&self) -> usize {
        self.max_line_items
    }

    #[must_use]
    pub fn max_total_statement_lines(&self) -> usize {
        self.max_total_statement_lines
    }

    #[must_use]
    pub fn max_input_tokens(&self) -> usize {
        self.max_input_tokens
    }

    #[must_use]
    pub fn max_output_tokens(&self) -> usize {
        self.max_output_tokens
    }

    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    #[must_use]
    pub fn system_prompt_sha256(&self) -> &str {
        &self.system_prompt_sha256
    }

    fn validate(&self) -> Result<(), RuntimeError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(RuntimeError::InvalidPack("unsupported_schema_version"));
        }
        if self.pack_id != FINANCE_PACK_ID {
            return Err(RuntimeError::InvalidPack("unsupported_pack_id"));
        }
        if self.pack_kind != PackKind::FinanceExtract {
            return Err(RuntimeError::InvalidPack("pack_kind_mismatch"));
        }
        if self.prompt_format != FINANCE_PROMPT_FORMAT_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_prompt_format"));
        }
        if self.score_bp_method != FINANCE_SCORE_BP_METHOD_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_score_bp_method"));
        }
        if self.rounding_mode != RoundingMode::HalfEven {
            return Err(RuntimeError::InvalidPack("unsupported_rounding_mode"));
        }
        if self.accepted_doc_types.is_empty() {
            return Err(RuntimeError::InvalidPack("accepted_doc_types_empty"));
        }
        let mut seen_docs = HashSet::new();
        for doc_type in &self.accepted_doc_types {
            if !seen_docs.insert(*doc_type) {
                return Err(RuntimeError::InvalidPack("accepted_doc_types_duplicate"));
            }
        }
        if self.allowed_currencies.is_empty() {
            return Err(RuntimeError::InvalidPack("allowed_currencies_empty"));
        }
        let mut seen_curr = HashSet::new();
        for code in &self.allowed_currencies {
            if !SUPPORTED_FINANCE_CURRENCIES.contains(&code.as_str()) {
                return Err(RuntimeError::InvalidPack("allowed_currency_unsupported"));
            }
            if !seen_curr.insert(code.as_str()) {
                return Err(RuntimeError::InvalidPack("allowed_currencies_duplicate"));
            }
        }
        if self.max_document_bytes == 0
            || self.max_document_bytes > FINANCE_MAX_DOCUMENT_BYTES_LIMIT
        {
            return Err(RuntimeError::InvalidPack("max_document_bytes_out_of_range"));
        }
        if self.max_line_items == 0 || self.max_line_items > FINANCE_MAX_LINE_ITEMS_LIMIT {
            return Err(RuntimeError::InvalidPack("max_line_items_out_of_range"));
        }
        if self.max_total_statement_lines == 0
            || self.max_total_statement_lines > FINANCE_MAX_TOTAL_STATEMENT_LINES_LIMIT
        {
            return Err(RuntimeError::InvalidPack(
                "max_total_statement_lines_out_of_range",
            ));
        }
        if self.max_input_tokens == 0 || self.max_input_tokens > FINANCE_MAX_INPUT_TOKENS_LIMIT {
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
        Ok(())
    }
}

/// A validated `gov-oscal-v1` `pack.json` manifest. Every field is read-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "OscalPackManifestWire")]
pub struct OscalPackManifestV1 {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    oscal_version: String,
    catalog_id: String,
    accepted_doc_types: Vec<OscalDocType>,
    allowed_control_families: Vec<String>,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_items_per_section: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

/// Raw wire fields for `gov-oscal-v1` `pack.json`. Unknown fields fail to parse.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OscalPackManifestWire {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    oscal_version: String,
    catalog_id: String,
    accepted_doc_types: Vec<OscalDocType>,
    allowed_control_families: Vec<String>,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_items_per_section: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

impl TryFrom<OscalPackManifestWire> for OscalPackManifestV1 {
    type Error = RuntimeError;

    fn try_from(wire: OscalPackManifestWire) -> Result<Self, RuntimeError> {
        let pack = Self {
            schema_version: wire.schema_version,
            pack_id: wire.pack_id,
            pack_kind: wire.pack_kind,
            oscal_version: wire.oscal_version,
            catalog_id: wire.catalog_id,
            accepted_doc_types: wire.accepted_doc_types,
            allowed_control_families: wire.allowed_control_families,
            prompt_format: wire.prompt_format,
            score_bp_method: wire.score_bp_method,
            max_document_bytes: wire.max_document_bytes,
            max_items_per_section: wire.max_items_per_section,
            max_input_tokens: wire.max_input_tokens,
            max_output_tokens: wire.max_output_tokens,
            temperature: wire.temperature,
            system_prompt: wire.system_prompt,
            system_prompt_sha256: wire.system_prompt_sha256,
        };
        pack.validate()?;
        Ok(pack)
    }
}

impl OscalPackManifestV1 {
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        &self.pack_id
    }

    #[must_use]
    pub fn pack_kind(&self) -> PackKind {
        self.pack_kind
    }

    #[must_use]
    pub fn oscal_version(&self) -> &str {
        &self.oscal_version
    }

    #[must_use]
    pub fn catalog_id(&self) -> &str {
        &self.catalog_id
    }

    #[must_use]
    pub fn accepted_doc_types(&self) -> &[OscalDocType] {
        &self.accepted_doc_types
    }

    #[must_use]
    pub fn allowed_control_families(&self) -> &[String] {
        &self.allowed_control_families
    }

    #[must_use]
    pub fn prompt_format(&self) -> &str {
        &self.prompt_format
    }

    #[must_use]
    pub fn score_bp_method(&self) -> &str {
        &self.score_bp_method
    }

    #[must_use]
    pub fn max_document_bytes(&self) -> usize {
        self.max_document_bytes
    }

    #[must_use]
    pub fn max_items_per_section(&self) -> usize {
        self.max_items_per_section
    }

    #[must_use]
    pub fn max_input_tokens(&self) -> usize {
        self.max_input_tokens
    }

    #[must_use]
    pub fn max_output_tokens(&self) -> usize {
        self.max_output_tokens
    }

    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    #[must_use]
    pub fn system_prompt_sha256(&self) -> &str {
        &self.system_prompt_sha256
    }

    fn validate(&self) -> Result<(), RuntimeError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(RuntimeError::InvalidPack("unsupported_schema_version"));
        }
        if self.pack_id != GOV_OSCAL_PACK_ID {
            return Err(RuntimeError::InvalidPack("unsupported_pack_id"));
        }
        if self.pack_kind != PackKind::GovOscal {
            return Err(RuntimeError::InvalidPack("pack_kind_mismatch"));
        }
        if self.oscal_version != OSCAL_VERSION {
            return Err(RuntimeError::InvalidPack("unsupported_oscal_version"));
        }
        if self.catalog_id != OSCAL_CATALOG_ID {
            return Err(RuntimeError::InvalidPack("unsupported_catalog_id"));
        }
        if self.prompt_format != OSCAL_PROMPT_FORMAT_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_prompt_format"));
        }
        if self.score_bp_method != OSCAL_SCORE_BP_METHOD_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_score_bp_method"));
        }
        if self.accepted_doc_types.is_empty() {
            return Err(RuntimeError::InvalidPack("accepted_doc_types_empty"));
        }
        let mut seen_docs = HashSet::new();
        for doc_type in &self.accepted_doc_types {
            if !seen_docs.insert(*doc_type) {
                return Err(RuntimeError::InvalidPack("accepted_doc_types_duplicate"));
            }
        }
        if self.allowed_control_families.is_empty() {
            return Err(RuntimeError::InvalidPack("allowed_control_families_empty"));
        }
        let mut seen_families = HashSet::new();
        for family in &self.allowed_control_families {
            if !is_active_control_family(family) {
                return Err(RuntimeError::InvalidPack("allowed_control_family_invalid"));
            }
            if !seen_families.insert(family.as_str()) {
                return Err(RuntimeError::InvalidPack(
                    "allowed_control_families_duplicate",
                ));
            }
        }
        if self.max_document_bytes == 0 || self.max_document_bytes > OSCAL_MAX_DOCUMENT_BYTES_LIMIT
        {
            return Err(RuntimeError::InvalidPack("max_document_bytes_out_of_range"));
        }
        if self.max_items_per_section == 0
            || self.max_items_per_section > OSCAL_MAX_ITEMS_PER_SECTION_LIMIT
        {
            return Err(RuntimeError::InvalidPack(
                "max_items_per_section_out_of_range",
            ));
        }
        if self.max_input_tokens == 0 || self.max_input_tokens > OSCAL_MAX_INPUT_TOKENS_LIMIT {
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
        Ok(())
    }
}

/// A validated `healthcare-fhir-v1` `pack.json` manifest. Every field is read-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "FhirPackManifestWire")]
pub struct FhirPackManifestV1 {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    fhir_version: String,
    terminology_id: String,
    accepted_doc_types: Vec<FhirDocType>,
    identifier_policy: IdentifierPolicy,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_items_per_section: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

/// Raw wire fields for `healthcare-fhir-v1` `pack.json`. Unknown fields fail to parse.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FhirPackManifestWire {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    fhir_version: String,
    terminology_id: String,
    accepted_doc_types: Vec<FhirDocType>,
    identifier_policy: IdentifierPolicy,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_items_per_section: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

impl TryFrom<FhirPackManifestWire> for FhirPackManifestV1 {
    type Error = RuntimeError;

    fn try_from(wire: FhirPackManifestWire) -> Result<Self, RuntimeError> {
        let pack = Self {
            schema_version: wire.schema_version,
            pack_id: wire.pack_id,
            pack_kind: wire.pack_kind,
            fhir_version: wire.fhir_version,
            terminology_id: wire.terminology_id,
            accepted_doc_types: wire.accepted_doc_types,
            identifier_policy: wire.identifier_policy,
            prompt_format: wire.prompt_format,
            score_bp_method: wire.score_bp_method,
            max_document_bytes: wire.max_document_bytes,
            max_items_per_section: wire.max_items_per_section,
            max_input_tokens: wire.max_input_tokens,
            max_output_tokens: wire.max_output_tokens,
            temperature: wire.temperature,
            system_prompt: wire.system_prompt,
            system_prompt_sha256: wire.system_prompt_sha256,
        };
        pack.validate()?;
        Ok(pack)
    }
}

impl FhirPackManifestV1 {
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        &self.pack_id
    }

    #[must_use]
    pub fn pack_kind(&self) -> PackKind {
        self.pack_kind
    }

    #[must_use]
    pub fn fhir_version(&self) -> &str {
        &self.fhir_version
    }

    #[must_use]
    pub fn terminology_id(&self) -> &str {
        &self.terminology_id
    }

    #[must_use]
    pub fn accepted_doc_types(&self) -> &[FhirDocType] {
        &self.accepted_doc_types
    }

    #[must_use]
    pub fn identifier_policy(&self) -> IdentifierPolicy {
        self.identifier_policy
    }

    #[must_use]
    pub fn prompt_format(&self) -> &str {
        &self.prompt_format
    }

    #[must_use]
    pub fn score_bp_method(&self) -> &str {
        &self.score_bp_method
    }

    #[must_use]
    pub fn max_document_bytes(&self) -> usize {
        self.max_document_bytes
    }

    #[must_use]
    pub fn max_items_per_section(&self) -> usize {
        self.max_items_per_section
    }

    #[must_use]
    pub fn max_input_tokens(&self) -> usize {
        self.max_input_tokens
    }

    #[must_use]
    pub fn max_output_tokens(&self) -> usize {
        self.max_output_tokens
    }

    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    #[must_use]
    pub fn system_prompt_sha256(&self) -> &str {
        &self.system_prompt_sha256
    }

    fn validate(&self) -> Result<(), RuntimeError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(RuntimeError::InvalidPack("unsupported_schema_version"));
        }
        if self.pack_id != HEALTHCARE_FHIR_PACK_ID {
            return Err(RuntimeError::InvalidPack("unsupported_pack_id"));
        }
        if self.pack_kind != PackKind::HealthcareFhir {
            return Err(RuntimeError::InvalidPack("pack_kind_mismatch"));
        }
        if self.fhir_version != FHIR_VERSION {
            return Err(RuntimeError::InvalidPack("unsupported_fhir_version"));
        }
        if self.terminology_id != FHIR_TERMINOLOGY_ID {
            return Err(RuntimeError::InvalidPack("unsupported_terminology_id"));
        }
        if self.identifier_policy != IdentifierPolicy::StrictNoDirectIdentifiers {
            return Err(RuntimeError::InvalidPack("unsupported_identifier_policy"));
        }
        if self.prompt_format != FHIR_PROMPT_FORMAT_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_prompt_format"));
        }
        if self.score_bp_method != FHIR_SCORE_BP_METHOD_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_score_bp_method"));
        }
        if self.accepted_doc_types.is_empty() {
            return Err(RuntimeError::InvalidPack("accepted_doc_types_empty"));
        }
        let mut seen_docs = HashSet::new();
        for doc_type in &self.accepted_doc_types {
            if !seen_docs.insert(*doc_type) {
                return Err(RuntimeError::InvalidPack("accepted_doc_types_duplicate"));
            }
        }
        if self.max_document_bytes == 0 || self.max_document_bytes > FHIR_MAX_DOCUMENT_BYTES_LIMIT {
            return Err(RuntimeError::InvalidPack("max_document_bytes_out_of_range"));
        }
        if self.max_items_per_section == 0
            || self.max_items_per_section > FHIR_MAX_ITEMS_PER_SECTION_LIMIT
        {
            return Err(RuntimeError::InvalidPack(
                "max_items_per_section_out_of_range",
            ));
        }
        if self.max_input_tokens == 0 || self.max_input_tokens > FHIR_MAX_INPUT_TOKENS_LIMIT {
            return Err(RuntimeError::InvalidPack("max_input_tokens_out_of_range"));
        }
        if self.max_output_tokens == 0 || self.max_output_tokens > FHIR_MAX_OUTPUT_TOKENS_LIMIT {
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
        Ok(())
    }
}

/// A validated `gov-foia-cui-v1` `pack.json` manifest. Every field is read-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "FoiaPackManifestWire")]
pub struct FoiaPackManifestV1 {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    foia_cui_spec_version: String,
    catalog_id: String,
    accepted_doc_types: Vec<FoiaDocType>,
    pii_floor_policy: FoiaPiiFloorPolicy,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_items_per_section: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

/// Raw wire fields for `gov-foia-cui-v1` `pack.json`. Unknown fields fail to parse.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoiaPackManifestWire {
    schema_version: u32,
    pack_id: String,
    pack_kind: PackKind,
    foia_cui_spec_version: String,
    catalog_id: String,
    accepted_doc_types: Vec<FoiaDocType>,
    pii_floor_policy: FoiaPiiFloorPolicy,
    prompt_format: String,
    score_bp_method: String,
    max_document_bytes: usize,
    max_items_per_section: usize,
    max_input_tokens: usize,
    max_output_tokens: usize,
    temperature: f64,
    system_prompt: String,
    system_prompt_sha256: String,
}

impl TryFrom<FoiaPackManifestWire> for FoiaPackManifestV1 {
    type Error = RuntimeError;

    fn try_from(wire: FoiaPackManifestWire) -> Result<Self, RuntimeError> {
        let pack = Self {
            schema_version: wire.schema_version,
            pack_id: wire.pack_id,
            pack_kind: wire.pack_kind,
            foia_cui_spec_version: wire.foia_cui_spec_version,
            catalog_id: wire.catalog_id,
            accepted_doc_types: wire.accepted_doc_types,
            pii_floor_policy: wire.pii_floor_policy,
            prompt_format: wire.prompt_format,
            score_bp_method: wire.score_bp_method,
            max_document_bytes: wire.max_document_bytes,
            max_items_per_section: wire.max_items_per_section,
            max_input_tokens: wire.max_input_tokens,
            max_output_tokens: wire.max_output_tokens,
            temperature: wire.temperature,
            system_prompt: wire.system_prompt,
            system_prompt_sha256: wire.system_prompt_sha256,
        };
        pack.validate()?;
        Ok(pack)
    }
}

impl FoiaPackManifestV1 {
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        &self.pack_id
    }

    #[must_use]
    pub fn pack_kind(&self) -> PackKind {
        self.pack_kind
    }

    #[must_use]
    pub fn foia_cui_spec_version(&self) -> &str {
        &self.foia_cui_spec_version
    }

    #[must_use]
    pub fn catalog_id(&self) -> &str {
        &self.catalog_id
    }

    #[must_use]
    pub fn accepted_doc_types(&self) -> &[FoiaDocType] {
        &self.accepted_doc_types
    }

    #[must_use]
    pub fn pii_floor_policy(&self) -> FoiaPiiFloorPolicy {
        self.pii_floor_policy
    }

    #[must_use]
    pub fn prompt_format(&self) -> &str {
        &self.prompt_format
    }

    #[must_use]
    pub fn score_bp_method(&self) -> &str {
        &self.score_bp_method
    }

    #[must_use]
    pub fn max_document_bytes(&self) -> usize {
        self.max_document_bytes
    }

    #[must_use]
    pub fn max_items_per_section(&self) -> usize {
        self.max_items_per_section
    }

    #[must_use]
    pub fn max_input_tokens(&self) -> usize {
        self.max_input_tokens
    }

    #[must_use]
    pub fn max_output_tokens(&self) -> usize {
        self.max_output_tokens
    }

    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    #[must_use]
    pub fn system_prompt_sha256(&self) -> &str {
        &self.system_prompt_sha256
    }

    fn validate(&self) -> Result<(), RuntimeError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(RuntimeError::InvalidPack("unsupported_schema_version"));
        }
        if self.pack_id != GOV_FOIA_CUI_PACK_ID {
            return Err(RuntimeError::InvalidPack("unsupported_pack_id"));
        }
        if self.pack_kind != PackKind::GovFoiaCui {
            return Err(RuntimeError::InvalidPack("pack_kind_mismatch"));
        }
        if self.foia_cui_spec_version != FOIA_CUI_SPEC_VERSION {
            return Err(RuntimeError::InvalidPack(
                "unsupported_foia_cui_spec_version",
            ));
        }
        if self.catalog_id != FOIA_CUI_CATALOG_ID {
            return Err(RuntimeError::InvalidPack("unsupported_catalog_id"));
        }
        if self.pii_floor_policy != FoiaPiiFloorPolicy::StrictNoRawPiiNoClassified {
            return Err(RuntimeError::InvalidPack("unsupported_pii_floor_policy"));
        }
        if self.prompt_format != FOIA_PROMPT_FORMAT_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_prompt_format"));
        }
        if self.score_bp_method != FOIA_SCORE_BP_METHOD_V1 {
            return Err(RuntimeError::InvalidPack("unsupported_score_bp_method"));
        }
        if self.accepted_doc_types.is_empty() {
            return Err(RuntimeError::InvalidPack("accepted_doc_types_empty"));
        }
        let mut seen_docs = HashSet::new();
        for doc_type in &self.accepted_doc_types {
            if !seen_docs.insert(*doc_type) {
                return Err(RuntimeError::InvalidPack("accepted_doc_types_duplicate"));
            }
        }
        if self.max_document_bytes == 0 || self.max_document_bytes > FOIA_MAX_DOCUMENT_BYTES_LIMIT {
            return Err(RuntimeError::InvalidPack("max_document_bytes_out_of_range"));
        }
        if self.max_items_per_section == 0
            || self.max_items_per_section > FOIA_MAX_ITEMS_PER_SECTION_LIMIT
        {
            return Err(RuntimeError::InvalidPack(
                "max_items_per_section_out_of_range",
            ));
        }
        if self.max_input_tokens == 0 || self.max_input_tokens > FOIA_MAX_INPUT_TOKENS_LIMIT {
            return Err(RuntimeError::InvalidPack("max_input_tokens_out_of_range"));
        }
        if self.max_output_tokens == 0 || self.max_output_tokens > FOIA_MAX_OUTPUT_TOKENS_LIMIT {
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
        Ok(())
    }
}

/// Kind-dispatched pack manifest enum.
#[derive(Debug, Clone, PartialEq)]
pub enum AnyPackManifest {
    Sql(PackManifestV1),
    Finance(FinancePackManifestV1),
    Oscal(OscalPackManifestV1),
    Fhir(FhirPackManifestV1),
    Foia(FoiaPackManifestV1),
}

impl AnyPackManifest {
    #[must_use]
    pub const fn pack_kind(&self) -> PackKind {
        match self {
            Self::Sql(_) => PackKind::SqlWarehouse,
            Self::Finance(_) => PackKind::FinanceExtract,
            Self::Oscal(_) => PackKind::GovOscal,
            Self::Fhir(_) => PackKind::HealthcareFhir,
            Self::Foia(_) => PackKind::GovFoiaCui,
        }
    }

    #[must_use]
    pub fn pack_id(&self) -> &str {
        match self {
            Self::Sql(pack) => pack.pack_id(),
            Self::Finance(pack) => pack.pack_id(),
            Self::Oscal(pack) => pack.pack_id(),
            Self::Fhir(pack) => pack.pack_id(),
            Self::Foia(pack) => pack.pack_id(),
        }
    }

    #[must_use]
    pub fn prompt_format(&self) -> &str {
        match self {
            Self::Sql(pack) => pack.prompt_format(),
            Self::Finance(pack) => pack.prompt_format(),
            Self::Oscal(pack) => pack.prompt_format(),
            Self::Fhir(pack) => pack.prompt_format(),
            Self::Foia(pack) => pack.prompt_format(),
        }
    }

    #[must_use]
    pub fn score_bp_method(&self) -> &str {
        match self {
            Self::Sql(pack) => pack.score_bp_method(),
            Self::Finance(pack) => pack.score_bp_method(),
            Self::Oscal(pack) => pack.score_bp_method(),
            Self::Fhir(pack) => pack.score_bp_method(),
            Self::Foia(pack) => pack.score_bp_method(),
        }
    }

    #[must_use]
    pub fn max_input_tokens(&self) -> usize {
        match self {
            Self::Sql(pack) => pack.max_input_tokens(),
            Self::Finance(pack) => pack.max_input_tokens(),
            Self::Oscal(pack) => pack.max_input_tokens(),
            Self::Fhir(pack) => pack.max_input_tokens(),
            Self::Foia(pack) => pack.max_input_tokens(),
        }
    }

    #[must_use]
    pub fn max_output_tokens(&self) -> usize {
        match self {
            Self::Sql(pack) => pack.max_output_tokens(),
            Self::Finance(pack) => pack.max_output_tokens(),
            Self::Oscal(pack) => pack.max_output_tokens(),
            Self::Fhir(pack) => pack.max_output_tokens(),
            Self::Foia(pack) => pack.max_output_tokens(),
        }
    }

    #[must_use]
    pub fn system_prompt(&self) -> &str {
        match self {
            Self::Sql(pack) => pack.system_prompt(),
            Self::Finance(pack) => pack.system_prompt(),
            Self::Oscal(pack) => pack.system_prompt(),
            Self::Fhir(pack) => pack.system_prompt(),
            Self::Foia(pack) => pack.system_prompt(),
        }
    }

    #[must_use]
    pub fn system_prompt_sha256(&self) -> &str {
        match self {
            Self::Sql(pack) => pack.system_prompt_sha256(),
            Self::Finance(pack) => pack.system_prompt_sha256(),
            Self::Oscal(pack) => pack.system_prompt_sha256(),
            Self::Fhir(pack) => pack.system_prompt_sha256(),
            Self::Foia(pack) => pack.system_prompt_sha256(),
        }
    }

    #[must_use]
    pub fn as_sql(&self) -> Option<&PackManifestV1> {
        match self {
            Self::Sql(pack) => Some(pack),
            Self::Finance(_) | Self::Oscal(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_finance(&self) -> Option<&FinancePackManifestV1> {
        match self {
            Self::Finance(pack) => Some(pack),
            Self::Sql(_) | Self::Oscal(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_oscal(&self) -> Option<&OscalPackManifestV1> {
        match self {
            Self::Oscal(pack) => Some(pack),
            Self::Sql(_) | Self::Finance(_) | Self::Fhir(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_fhir(&self) -> Option<&FhirPackManifestV1> {
        match self {
            Self::Fhir(pack) => Some(pack),
            Self::Sql(_) | Self::Finance(_) | Self::Oscal(_) | Self::Foia(_) => None,
        }
    }

    #[must_use]
    pub fn as_foia(&self) -> Option<&FoiaPackManifestV1> {
        match self {
            Self::Foia(pack) => Some(pack),
            Self::Sql(_) | Self::Finance(_) | Self::Oscal(_) | Self::Fhir(_) => None,
        }
    }
}

/// Peeks `pack_id` from raw JSON bytes without accepting duplicate keys or unknown pack kinds.
pub(crate) fn peek_pack_kind(bytes: &[u8]) -> Result<PackKind, RuntimeError> {
    check_no_duplicate_keys(bytes)
        .map_err(|_| RuntimeError::InvalidPack("duplicate_or_malformed_json"))?;
    let raw: serde_json::Value = serde_json::from_slice(bytes).map_err(RuntimeError::PackJson)?;
    let Some(pack_id) = raw
        .as_object()
        .and_then(|obj| obj.get("pack_id"))
        .and_then(serde_json::Value::as_str)
    else {
        return Err(RuntimeError::InvalidPack("unsupported_pack_id"));
    };
    pack_kind_for_id(pack_id).ok_or(RuntimeError::InvalidPack("unsupported_pack_id"))
}

/// Two-stage `pack_id`-dispatched pack manifest loader.
///
/// # Errors
///
/// Returns [`RuntimeError::PackJson`] on invalid JSON or [`RuntimeError::InvalidPack`]
/// when `pack_id` is unknown, JSON has duplicate keys, or any frozen rule fails.
pub fn load_any_pack_json(bytes: &[u8]) -> Result<AnyPackManifest, RuntimeError> {
    match peek_pack_kind(bytes)? {
        PackKind::SqlWarehouse => load_pack_json(bytes).map(AnyPackManifest::Sql),
        PackKind::FinanceExtract => {
            let wire: FinancePackManifestWire =
                serde_json::from_slice(bytes).map_err(RuntimeError::PackJson)?;
            FinancePackManifestV1::try_from(wire).map(AnyPackManifest::Finance)
        }
        PackKind::GovOscal => {
            let wire: OscalPackManifestWire =
                serde_json::from_slice(bytes).map_err(RuntimeError::PackJson)?;
            OscalPackManifestV1::try_from(wire).map(AnyPackManifest::Oscal)
        }
        PackKind::HealthcareFhir => {
            let wire: FhirPackManifestWire =
                serde_json::from_slice(bytes).map_err(RuntimeError::PackJson)?;
            FhirPackManifestV1::try_from(wire).map(AnyPackManifest::Fhir)
        }
        PackKind::GovFoiaCui => {
            let wire: FoiaPackManifestWire =
                serde_json::from_slice(bytes).map_err(RuntimeError::PackJson)?;
            FoiaPackManifestV1::try_from(wire).map(AnyPackManifest::Foia)
        }
    }
}

/// Reads, parses, and validates any supported pack manifest file.
///
/// # Errors
///
/// Returns [`RuntimeError::PackIo`] on unsafe or unreadable files, or any error
/// from [`load_any_pack_json`].
pub fn load_any_pack(path: &Path) -> Result<AnyPackManifest, RuntimeError> {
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
    load_any_pack_json(&bytes)
}
