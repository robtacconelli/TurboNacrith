//! tn-codec: the compression pipeline of TurboNacrith on top of the integer SmolLM2 engine.
//!
//! - `rc`: range coder over the 2^24 CDF (normative: docs/CODER.md)
//! - `container`: `.tnc` header / block metadata / end record (docs/FORMAT.md)
//! - `segment`, `tokens`: text / binary segmentation and exact tokenization
//! - `blob`: general-purpose compressor for binary segments
//! - `head`: optional integer adaptive head
//! - `pipeline`: compress / scan / decompress with streaming I/O
//! - `archive`, `files`: archives and the path-to-path entry points
//! - `error`, `progress`: typed errors; progress, timing and cancellation for front ends
//! - `mock`: a fake model for tests of everything around the model

pub mod archive;
pub mod blob;
pub mod container;
pub mod error;
pub mod files;
pub mod head;
pub mod mock;
pub mod pipeline;
pub mod progress;
pub mod rc;
pub mod segment;
pub mod tokens;

pub use container::{FormatError, Header, Trailer};
pub use error::CodecError;
pub use files::{compress_file, compress_file_with, compress_paths, compress_paths_with, decompress_file, extract_archive, extract_archive_selected, inspect_file, probe, test_file, Probe, WriteOptions};
pub use pipeline::{compress, decompress, decompress_blocks, scan, CompressStats, DecodeOptions, DecompressStats, Engine, EngineReq, FileIndex, ModelInfo, ModelProvider, Params, CREATOR, RECOMMENDED_STREAMS};
pub use progress::{is_cancelled, Bucket, Cancelled, Phase, Progress, Snapshot};
