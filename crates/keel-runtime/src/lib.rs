//! Local inference runtime, frozen prompt contract, and public-prefix KV cache for Keel.
//!
//! The always-compiled modules hold the frozen pack, the prompt contract, strict
//! output parsing, the `score_bp` derivation, the bounded public-prefix cache, and
//! the `generate()` pipeline. The `checkpoint` feature adds the Candle Gemma-4 GGUF
//! backend.

mod artifact;
pub mod error;
pub mod fhir_pipeline;
pub mod finance_pipeline;
pub mod foia_pipeline;
pub mod oscal_pipeline;
pub mod output;
pub mod pack;
pub mod pipeline;
pub mod prefix_cache;
pub mod prompt;
mod verify;

#[cfg(feature = "checkpoint")]
pub mod gemma4;

pub use artifact::read_checked_file;
pub use error::RuntimeError;
pub use fhir_pipeline::{
    effective_fhir_policy, generate_fhir, render_fhir_prompt, FhirGenerateConfig,
};
pub use finance_pipeline::{
    build_non_quote_byte_mask, effective_finance_policy, generate_finance, render_finance_prompt,
    score_bp_non_quote,
};
pub use foia_pipeline::{
    effective_foia_policy, generate_foia, render_foia_prompt, FoiaGenerateConfig,
};
pub use oscal_pipeline::{effective_oscal_policy, generate_oscal, render_oscal_prompt};
pub use output::{parse_model_output, score_bp_from_logprobs, ModelRawOutput, ParsedModelOutput};
pub use pack::{
    load_any_pack, load_any_pack_json, load_pack, load_pack_json, AnyPackManifest,
    FhirPackManifestV1, FinancePackManifestV1, FoiaPackManifestV1, OscalPackManifestV1,
    PackManifestV1, FHIR_MAX_DOCUMENT_BYTES_LIMIT, FHIR_MAX_INPUT_TOKENS_LIMIT,
    FHIR_MAX_ITEMS_PER_SECTION_LIMIT, FHIR_MAX_OUTPUT_TOKENS_LIMIT, FHIR_PROMPT_FORMAT_V1,
    FHIR_SCORE_BP_METHOD_V1, FINANCE_MAX_DOCUMENT_BYTES_LIMIT, FINANCE_MAX_INPUT_TOKENS_LIMIT,
    FINANCE_MAX_LINE_ITEMS_LIMIT, FINANCE_MAX_TOTAL_STATEMENT_LINES_LIMIT,
    FINANCE_PROMPT_FORMAT_V1, FINANCE_SCORE_BP_METHOD_V1, FOIA_MAX_DOCUMENT_BYTES_LIMIT,
    FOIA_MAX_INPUT_TOKENS_LIMIT, FOIA_MAX_ITEMS_PER_SECTION_LIMIT, FOIA_MAX_OUTPUT_TOKENS_LIMIT,
    FOIA_PROMPT_FORMAT_V1, FOIA_SCORE_BP_METHOD_V1, MAX_PACK_BYTES, OSCAL_MAX_DOCUMENT_BYTES_LIMIT,
    OSCAL_MAX_INPUT_TOKENS_LIMIT, OSCAL_MAX_ITEMS_PER_SECTION_LIMIT, OSCAL_PROMPT_FORMAT_V1,
    OSCAL_SCORE_BP_METHOD_V1, SUPPORTED_FINANCE_CURRENCIES,
};
pub use pipeline::{
    generate, generate_prepared, prepare_request, GenerateConfig, GenerationBounds,
    GeneratorBackend, PreparedOrRefused, PreparedRequest,
};
pub use prefix_cache::{
    PrefixCacheStats, PublicPrefixCache, PublicPrefixCacheLimits, PublicPrefixKey,
};
pub use prompt::{render_prompt, RenderedPrompt, PROMPT_FORMAT_V1};
pub use verify::{
    verify_release, verify_release_snapshot, wilson_lower_bound_bp, AcceptanceGatesV1,
    AcceptanceManifestV1, AnyAcceptanceManifest, AnyReleaseManifest, FhirAcceptanceGatesV1,
    FhirAcceptanceManifestV1, FhirPerDocTypeMetricsV1, FhirReleaseManifestV1,
    FinanceAcceptanceGatesV1, FinanceAcceptanceManifestV1, FinanceReleaseManifestV1, FitManifestV1,
    FoiaAcceptanceGatesV1, FoiaAcceptanceManifestV1, FoiaPerDocTypeMetricsV1,
    FoiaReleaseManifestV1, OscalAcceptanceGatesV1, OscalAcceptanceManifestV1,
    OscalPerDocTypeMetricsV1, OscalReleaseManifestV1, OscalSchemaSha256sV1, Quantization,
    ReleaseManifestV1, VerifiedRelease, FHIR_ORACLE_VERSION, FHIR_SCHEMA_SHA256,
    FHIR_TERMINOLOGY_SHA256, FHIR_V3_CODESYSTEMS_SHA256, FOIA_CATALOG_SHA256, FOIA_ORACLE_VERSION,
    FOIA_PACKAGE_SCHEMA_SHA256, KEEL_FHIR_VERSION, KEEL_FINANCE_VERSION, KEEL_FOIA_VERSION,
    KEEL_OSCAL_VERSION, MAX_CONFIG_BYTES, MAX_MANIFEST_BYTES, MAX_TOKENIZER_BYTES,
    MAX_WEIGHTS_BYTES, OSCAL_AR_SCHEMA_SHA256, OSCAL_CATALOG_SHA256, OSCAL_POAM_SCHEMA_SHA256,
    OSCAL_SSP_SCHEMA_SHA256,
};
