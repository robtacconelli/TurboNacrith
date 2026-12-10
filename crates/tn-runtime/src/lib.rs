//! What an application (the `tn` CLI, a GUI) needs around `tn-codec`:
//!
//! - [`devices`]: the devices a run can use, and [`LocalProvider`], which runs on the one
//!   you pick (or on `auto`);
//! - [`model_store`]: the registry of pinned models, where they live, download and
//!   verification;
//! - re-exports of the `tn-codec` entry points, so that a front end needs this crate only.
//!
//! A complete compression from a GUI thread:
//!
//! ```no_run
//! use std::sync::Arc;
//! use tn_runtime::{codec, Hooks, LocalProvider};
//!
//! let progress = Arc::new(codec::Progress::new());
//! // UI side: poll `progress.snapshot()` (phase, bytes, tokens, time split) or register
//! // `progress.set_callback(..)`; call `progress.cancel()` to stop.
//! let hooks = Hooks { print: false, log: None, progress: Some(progress.clone()) };
//! let device = tn_runtime::devices()[0].id.clone();
//! let mut provider = LocalProvider::with_hooks(None, &device, hooks);
//! let stats = codec::compress_file(
//!     "book.txt".as_ref(),
//!     "book.txt.tnc".as_ref(),
//!     false,
//!     &codec::Params::default(),
//!     &mut provider,
//!     &progress,
//! );
//! match stats {
//!     Ok(st) => println!("{} -> {} bytes", st.original, st.compressed),
//!     Err(e) if codec::is_cancelled(&e) => println!("cancelled, nothing was written"),
//!     Err(e) => println!("error: {e:#}"),
//! }
//! ```
//!
//! Keep one `LocalProvider` for the life of the application: it keeps the quantized model
//! and the last engines, so a second run starts at once.

/// The release this program was built as, e.g. `0.1.0-preview.1` (`<package version>-dev` for
/// a local build); see build.rs. Shown to people only: files record `tn <package version>`.
pub const BUILD_VERSION: &str = env!("TN_BUILD_VERSION");
/// The commit it was built from (10 hex digits, or "unknown").
pub const BUILD_COMMIT: &str = env!("TN_BUILD_COMMIT");
/// `BUILD_VERSION (commit BUILD_COMMIT)`, for `--version` and About boxes.
pub const VERSION_LINE: &str = concat!(env!("TN_BUILD_VERSION"), " (commit ", env!("TN_BUILD_COMMIT"), ")");

/// `VERSION_LINE` plus what the files written by this build are: format versions, numerics,
/// model. For `tn --version`.
pub fn long_version() -> &'static str {
    static S: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        use tn_codec::container::{FORMAT_DRAFT, FORMAT_V1, NUMERICS_DRAFT, NUMERICS_V1, SUPPORTED_FORMATS};
        let m = model_store::by_name(model_store::DEFAULT_MODEL).expect("default model");
        format!(
            "{VERSION_LINE}\nwrites .tnc format version {FORMAT_V1} (frozen, numerics {NUMERICS_V1}); with --att16 or --adaptive-head: draft version {FORMAT_DRAFT} (numerics {NUMERICS_DRAFT}, no compatibility promise)\nreads format versions {SUPPORTED_FORMATS:?}; model {} @ {}",
            m.repo,
            &m.revision[..8]
        )
    })
}

pub mod model_store;
pub mod provider;
pub mod selftest;
pub mod speed;

pub use model_store::{Hooks, ModelError};
pub use provider::{EngineInfo, Fallback, LocalProvider};
pub use selftest::SelfTest;
pub use speed::{benchmark, Speed};
pub use tn_gpu::GpuError;
/// The codec library (pipeline, container, progress).
pub use tn_codec as codec;

/// What kind of device an entry of [`devices`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// let the runtime choose: the first real GPU, else the CPU
    Auto,
    /// the CPU backend (SIMD kernels, all cores)
    Cpu,
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    /// a software implementation of a GPU API (lavapipe, WARP): works, slower than `Cpu`
    Software,
    Other,
}

/// One selectable device.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Pass this to `LocalProvider::new` / `--device`: `auto`, `cpu`, `gpu:<adapter name>`, or
    /// `gpu#<n>` (the n-th adapter of this list) when the name alone would be ambiguous.
    /// A `gpu#<n>` id is only valid while the machine's adapter list does not change.
    pub id: String,
    /// name to show
    pub name: String,
    /// "CPU", "Vulkan", "Metal", "Dx12", ...
    pub backend: String,
    pub kind: DeviceKind,
    /// driver name and version, or the CPU kernel and thread count
    pub detail: String,
}

/// `auto`, then the CPU, then every wgpu adapter. Files are identical whichever device
/// writes them, so the choice only affects speed.
pub fn devices() -> Vec<DeviceInfo> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let kernel = if tn_cpu::gemm::have_avx2() { "AVX2" } else { "portable" };
    let mut out = vec![
        DeviceInfo { id: "auto".into(), name: "Automatic".into(), backend: String::new(), kind: DeviceKind::Auto, detail: "first GPU, else CPU".into() },
        DeviceInfo { id: "cpu".into(), name: "CPU".into(), backend: "CPU".into(), kind: DeviceKind::Cpu, detail: format!("{kernel} kernels, {threads} threads") },
    ];
    let adapters = tn_gpu::adapter_infos();
    for (i, a) in adapters.iter().enumerate() {
        let kind = match a.device_type {
            wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu => DeviceKind::VirtualGpu,
            wgpu::DeviceType::Cpu => DeviceKind::Software,
            wgpu::DeviceType::Other => DeviceKind::Other,
        };
        // `gpu:<name>` survives a change of the adapter list; it cannot tell apart one card
        // listed under two APIs, two equal cards, or a name with ':' in it: those get `gpu#<n>`
        let unique = !a.name.contains(':') && !a.name.is_empty() && adapters.iter().filter(|b| b.name.to_lowercase().contains(&a.name.to_lowercase())).count() == 1;
        let id = if unique { format!("gpu:{}", a.name) } else { format!("gpu#{i}") };
        out.push(DeviceInfo { id, name: a.name.clone(), backend: format!("{:?}", a.backend), kind, detail: format!("{} {}", a.driver, a.driver_info).trim().to_string() });
    }
    out
}

/// What an error of a run is, for a front end that explains it. Every variant that carries
/// a reference gives access to the details (paths, entry names, the driver's reason).
#[derive(Clone, Copy, Debug)]
pub enum ErrorKind<'a> {
    /// `Progress::cancel` was called; nothing was left behind
    Cancelled,
    /// output exists, unsafe archive entry, duplicate input, archive / single-file mix-up, ...
    Codec(&'a codec::CodecError),
    /// not a `.tnc` file, unsupported version, truncated or damaged file
    Format(&'a codec::FormatError),
    /// model unknown to this build, missing, altered, or its download failed
    Model(&'a ModelError),
    /// out of device memory, device lost, or another device error
    Gpu(&'a GpuError),
    /// an operating-system error on a file or folder (not found, permission, disk full)
    Io(&'a std::io::Error),
    /// anything else: show the text
    Other,
}

/// Classify an error returned by `tn-codec` / `tn-runtime`, looking through added context.
/// This replaces matching on message text.
pub fn error_kind(e: &anyhow::Error) -> ErrorKind<'_> {
    for c in e.chain() {
        if c.downcast_ref::<codec::Cancelled>().is_some() {
            return ErrorKind::Cancelled;
        }
        if let Some(x) = c.downcast_ref::<codec::CodecError>() {
            return ErrorKind::Codec(x);
        }
        if let Some(x) = c.downcast_ref::<codec::FormatError>() {
            return ErrorKind::Format(x);
        }
        if let Some(x) = c.downcast_ref::<ModelError>() {
            return ErrorKind::Model(x);
        }
        if let Some(x) = c.downcast_ref::<GpuError>() {
            return ErrorKind::Gpu(x);
        }
    }
    match e.chain().find_map(|c| c.downcast_ref::<std::io::Error>()) {
        Some(io) => ErrorKind::Io(io),
        None => ErrorKind::Other,
    }
}
