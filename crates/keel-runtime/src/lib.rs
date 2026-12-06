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

#[cfg(feature = "checkpoint")]
pub mod gemma4;

pub use error::RuntimeError;
pub use output::{parse_model_output, score_bp_from_logprobs, ModelRawOutput, ParsedModelOutput};
pub use pack::{load_pack, load_pack_json, PackManifestV1, MAX_PACK_BYTES};
pub use pipeline::{generate, GenerateConfig, GenerationBounds, GeneratorBackend};
pub use prefix_cache::{
    PrefixCacheStats, PublicPrefixCache, PublicPrefixCacheLimits, PublicPrefixKey,
};
pub use prompt::{render_prompt, RenderedPrompt, PROMPT_FORMAT_V1};
