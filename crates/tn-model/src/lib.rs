//! tn-model: SmolLM2-135M config + safetensors loading, the integer numerics
//! reference (`ints`), deterministic table generation (`detmath`, `tables`) and
//! load-time quantization of the BF16 checkpoint to the integer format (`quant`).
//!
//! Everything in `ints` is the *definition* of the provisional integer numerics:
//! the CPU backend calls these functions directly and the WGSL kernels mirror
//! them line by line (see crates/tn-gpu/src/shaders/common.wgsl).

pub mod api;
pub mod config;
pub mod detmath;
pub mod ints;
pub mod quant;
pub mod safetensors;
pub mod tables;

pub use config::ModelConfig;
pub use ints::Dy;
pub use quant::QModel;

/// The frozen integer numerics (docs/NUMERICS.md): 8-bit attention, window
/// [`NUMERICS_1_WINDOW`], [`NUMERICS_1_SINKS`] sinks, sink rule A. Files of `.tnc` format
/// version 1 name it in their NUMERICS section. Any change to an output bit of this
/// configuration needs a new numerics name.
pub const NUMERICS_VERSION: &str = "numerics-1";
/// The draft name of the same code, written by draft files (format version 0): the same
/// arithmetic for att8 / 2048 / 4, plus the draft-only options (16-bit attention, other
/// windows up to 2048, the adaptive head). No compatibility promise.
pub const NUMERICS_DRAFT: &str = "numerics-1-draft";
/// Attention window of `numerics-1` (keys per query).
pub const NUMERICS_1_WINDOW: usize = 2048;
/// Attention sinks of `numerics-1`.
pub const NUMERICS_1_SINKS: usize = 4;

pub fn hash_bytes(b: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(b)
}
pub use api::{key_range, Backend, BackendOpts, Row};
