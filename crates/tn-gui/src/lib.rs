//! tn-gui: the TurboNacrith desktop app.
//!
//! Layers, from the bottom:
//! - [`backend`]: the adapter trait to the compressor, with a simulated and a real implementation;
//! - [`worker`]: the thread that owns the backend;
//! - [`jobs`], [`files`], [`estimate`], [`config`], [`errors`], [`device`], [`fmt`]: the app's logic,
//!   free of any UI type and tested without a window;
//! - [`app`]: the application state and what every button does;
//! - [`ui`]: drawing with egui (the only module that needs a renderer);
//! - [`window`], [`gfx`], [`start`], [`diag`], [`rescue`]: the window in its two drawing modes
//!   (wgpu or the CPU), the choice between them, the crash marker, the log, the panic hook, and
//!   the restart in `software` mode when the `gpu` window fails or hangs.

pub mod app;
pub mod backend;
pub mod browse;
pub mod config;
pub mod device;
pub mod diag;
pub mod errors;
pub mod estimate;
pub mod explorer;
pub mod files;
pub mod fmt;
pub mod gfx;
pub mod jobs;
pub mod location;
pub mod picker;
pub mod rescue;
pub mod shell;
pub mod start;
pub mod testutil;
pub mod ui;
pub mod window;
pub mod worker;

pub const APP_NAME: &str = "TurboNacrith";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
/// The release and commit this build was made from (shown in About and `--help`; see tn-runtime/build.rs).
pub const APP_BUILD: &str = tn_runtime::VERSION_LINE;
