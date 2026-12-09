//! tn-codec: the compression pipeline of TurboNacrith on top of the integer SmolLM2 engine.
//!
//! - `rc`: range coder over the 2^24 CDF (normative: docs/CODER.md)
//! - `container`: `.tnc` header / block metadata / end record (docs/FORMAT.md)
//! - `segment`, `tokens`: text / binary segmentation and exact tokenization
//! - `blob`: general-purpose compressor for binary segments
//! - `head`: optional integer adaptive head
//! - `pipeline`: compress / scan / decompress with streaming I/O
//! - `mock`: a fake model for tests of everything around the model

pub mod archive;
pub mod blob;
pub mod container;
pub mod files;
pub mod head;
pub mod mock;
pub mod pipeline;
pub mod progress;
pub mod rc;
pub mod segment;
pub mod tokens;

pub use container::{FormatError, Header, Trailer};
pub use pipeline::{compress, decompress, scan, CompressStats, DecodeOptions, DecompressStats, Engine, EngineReq, FileIndex, ModelInfo, ModelProvider, Params};
pub use files::{compress_file, compress_paths, decompress_file, extract_archive, inspect_file};
pub use progress::{is_cancelled, Bucket, Cancelled, Phase, Progress, Snapshot};
