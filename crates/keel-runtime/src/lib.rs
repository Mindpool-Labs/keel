//! Local inference runtime, frozen prompt contract, and public-prefix KV cache for Keel.
//!
//! The always-compiled modules hold the frozen pack, the prompt contract, strict
//! output parsing, the `score_bp` derivation, the bounded public-prefix cache, and
//! the `generate()` pipeline. The `checkpoint` feature adds the Candle Gemma-4 GGUF
//! backend.

mod artifact;
pub mod error;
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
pub use output::{parse_model_output, score_bp_from_logprobs, ModelRawOutput, ParsedModelOutput};
pub use pack::{load_pack, load_pack_json, PackManifestV1, MAX_PACK_BYTES};
pub use pipeline::{
    generate, generate_prepared, prepare_request, GenerateConfig, GenerationBounds,
    GeneratorBackend, PreparedOrRefused, PreparedRequest,
};
pub use prefix_cache::{
    PrefixCacheStats, PublicPrefixCache, PublicPrefixCacheLimits, PublicPrefixKey,
};
pub use prompt::{render_prompt, RenderedPrompt, PROMPT_FORMAT_V1};
pub use verify::{
    verify_release, AcceptanceGatesV1, AcceptanceManifestV1, FitManifestV1, Quantization,
    ReleaseManifestV1, VerifiedRelease, MAX_CONFIG_BYTES, MAX_MANIFEST_BYTES, MAX_TOKENIZER_BYTES,
    MAX_WEIGHTS_BYTES,
};
