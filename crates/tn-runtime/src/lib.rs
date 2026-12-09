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

pub mod model_store;
pub mod provider;

pub use model_store::Hooks;
pub use provider::LocalProvider;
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
    /// pass this to `LocalProvider::new` / `--device`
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
    for a in tn_gpu::adapter_infos() {
        let kind = match a.device_type {
            wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu => DeviceKind::VirtualGpu,
            wgpu::DeviceType::Cpu => DeviceKind::Software,
            wgpu::DeviceType::Other => DeviceKind::Other,
        };
        out.push(DeviceInfo { id: format!("gpu:{}", a.name), name: a.name.clone(), backend: format!("{:?}", a.backend), kind, detail: format!("{} {}", a.driver, a.driver_info).trim().to_string() });
    }
    out
}
