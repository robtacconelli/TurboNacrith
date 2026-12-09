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
pub mod format;
pub mod ints;
pub mod quant;
pub mod safetensors;
pub mod tables;

pub use config::ModelConfig;
pub use ints::Dy;
pub use quant::QModel;

/// Version of the (provisional) integer numerics. Must be bumped whenever any
/// bit of the output can change. Goes into the file header later.
pub const NUMERICS_VERSION: &str = "numerics-1-draft";

pub fn hash_bytes(b: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(b)
}
pub use api::{key_range, Backend, BackendOpts, Row};
