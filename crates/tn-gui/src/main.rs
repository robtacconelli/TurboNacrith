//! `turbonacrith-gui`: the desktop app.
//!
//! `turbonacrith-gui [--demo] [--renderer gpu|software] [PATH]`
//! - `--demo`: simulated compression (no model, no GPU work), to look at the interface;
//! - `--renderer`: how the window is drawn (default: chosen at start, see `start.rs`);
//! - `PATH`: start in this folder, inside this `.tnc` file, or in the folder of this file
//!   (with it selected).
//!
//! Hidden test option: `--exit-after <seconds>` closes the window after that long.
//!
//! The start sequence: open the log, choose the drawing mode (forced, crash marker, adapter
//! check), write the crash marker, open the window. If the `gpu` window fails, panics or hangs
//! before its start is confirmed (or fails in the graphics stack later), the app starts itself
//! again in `software` mode, says why, and the failed process ends at once (`rescue.rs`).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::time::Instant;
use tn_gui::app::App;
use tn_gui::backend::mock::{MockBackend, MockOptions};
use tn_gui::backend::real::RealBackend;
use tn_gui::backend::CodecBackend;
use tn_gui::config::ConfigStore;
use tn_gui::diag;
use tn_gui::picker::NativePicker;
use tn_gui::rescue::{self, TestFail};
use tn_gui::start::{self, FrameWatch, Mode};
use tn_gui::ui::Gui;
use tn_gui::window::Window;

const USAGE: &str = "Usage: turbonacrith-gui [--demo] [--renderer gpu|software] [PATH]

  --demo        simulated compression, to try the interface without the language model
  --renderer    how the window is drawn: gpu (graphics card) or software (the processor);
                default: chosen at start (also TURBONACRITH_RENDERER)
  PATH          start in this folder, inside this .tnc file, or next to this file";

struct Args {
    demo: bool,
    path: Option<PathBuf>,
    renderer: Vec<String>,
    exit_after: Option<f64>,
    /// the arguments to pass on when the app starts itself again
    passthrough: Vec<std::ffi::OsString>,
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut a = Args { demo: false, path: None, renderer: Vec::new(), exit_after: None, passthrough: Vec::new() };
    let mut it = std::env::args_os().skip(1);
    while let Some(x) = it.next() {
        let s = x.to_string_lossy().to_string();
        if s == "--demo" {
            a.demo = true;
            a.passthrough.push(x);
        } else if s == "--help" || s == "-h" {
            println!("TurboNacrith {}\n\n{USAGE}", tn_gui::APP_BUILD);
            return Ok(None);
        } else if s == "--renderer" {
            let v = it.next().ok_or("--renderer needs a value: gpu or software")?;
            a.renderer = vec!["--renderer".into(), v.to_string_lossy().to_string()];
        } else if s.starts_with("--renderer=") {
            a.renderer = vec![s];
        } else if s == "--exit-after" {
            let v = it.next().ok_or("--exit-after needs a number of seconds")?;
            a.exit_after = Some(v.to_string_lossy().parse::<f64>().map_err(|_| "--exit-after needs a number of seconds")?);
            a.passthrough.extend(["--exit-after".into(), v]);
        } else {
            a.path = Some(PathBuf::from(&x));
            a.passthrough.push(x);
        }
    }
    Ok(Some(a))
}

/// Facts about the machine for the log.
fn system_line() -> String {
    let mut s = format!("system: {} {}, {} threads", std::env::consts::OS, std::env::consts::ARCH, std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0));
    #[cfg(target_arch = "x86_64")]
    {
        let f = [
            ("sse4.1", std::arch::is_x86_feature_detected!("sse4.1")),
            ("sse4.2", std::arch::is_x86_feature_detected!("sse4.2")),
            ("avx", std::arch::is_x86_feature_detected!("avx")),
            ("avx2", std::arch::is_x86_feature_detected!("avx2")),
            ("fma", std::arch::is_x86_feature_detected!("fma")),
        ];
        s += &format!(", cpu features: {}", f.iter().map(|(n, on)| format!("{n}{}", if *on { "+" } else { "-" })).collect::<Vec<_>>().join(" "));
    }
    if let Some(p) = std::env::var_os("PROCESSOR_IDENTIFIER") {
        s += &format!(", processor: {}", p.to_string_lossy());
    }
    s
}

fn make_gui(demo: bool, path: Option<PathBuf>) -> Gui {
    let mut app = App::new(
        move || -> Box<dyn CodecBackend> {
            if demo {
                Box::new(MockBackend::new(MockOptions::default()).0)
            } else {
                Box::new(RealBackend::new())
            }
        },
        ConfigStore::standard(),
    );
    app.picker = Some(Box::new(NativePicker));
    match &path {
        Some(p) => app.start_at(p),
        None => app.open_start_folder(),
    }
    Gui::new(app)
}

fn viewport() -> egui::ViewportBuilder {
    egui::ViewportBuilder::default().with_title(tn_gui::APP_NAME).with_app_id("turbonacrith").with_inner_size([1180.0, 760.0]).with_min_inner_size([760.0, 480.0]).with_drag_and_drop(true)
}

/// Open the window in `mode` and run until it closes. `Err`: it could not be opened or ended
/// by a panic (the text says which).
fn run(mode: Mode, forced: bool, args: &Args, dir: Option<PathBuf>, notice: Option<String>, started: Instant) -> Result<(), String> {
    let (demo, path, exit_after) = (args.demo, args.path.clone(), args.exit_after);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || -> Result<(), String> {
        let watch = FrameWatch::new(dir, mode, exit_after);
        match mode {
            Mode::Gpu => {
                let options = eframe::NativeOptions { viewport: viewport(), wgpu_options: tn_gui::gfx::wgpu_options(forced), ..Default::default() };
                diag::line("window: opening (gpu mode: eframe with wgpu)");
                rescue::arm_start_watchdog();
                eframe::run_native(
                    tn_gui::APP_NAME,
                    options,
                    Box::new(move |_cc| {
                        diag::line("window: created, renderer ready");
                        Ok(Box::new(Window::new(make_gui(demo, path), watch, started, notice)))
                    }),
                )
                .map_err(|e| e.to_string())
            }
            Mode::Software => {
                let cfg = egui_software_backend::SoftwareBackendAppConfiguration::new().viewport_builder(viewport());
                diag::line("window: opening (software mode: the CPU draws, softbuffer presents)");
                let mut slot = Some((make_gui(demo, path), watch, notice));
                egui_software_backend::run_app_with_software_backend(cfg, move |_ctx| {
                    diag::line("window: created");
                    let (gui, watch, notice) = slot.take().expect("the window is created once");
                    Window::new(gui, watch, started, notice)
                })
                .map_err(|e| {
                    let source = std::error::Error::source(&e).map(|s| format!(": {s}")).unwrap_or_default();
                    format!("{e}{source} ({e:?})")
                })
            }
        }
    }));
    rescue::disarm_start_watchdog();
    match result {
        Ok(r) => r,
        Err(payload) => Err(format!("panic: {}", diag::last_panic().unwrap_or_else(|| diag::panic_text(&*payload)))),
    }
}

fn main() {
    let started = Instant::now();
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => return,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let dir = tn_gui::config::config_dir();
    let log = diag::init(dir.as_deref());
    diag::install_panic_hook();
    diag::install_crash_note();
    diag::line(&format!("args: demo={} path={:?} renderer={:?} exit_after={:?}", args.demo, args.path, args.renderer, args.exit_after));
    diag::line(&system_line());
    for v in ["WGPU_BACKEND", "WGPU_DX12_COMPILER", "WGPU_ADAPTER_NAME", "WGPU_POWER_PREF", "TN_BACKENDS", start::RENDERER_ENV] {
        if let Some(x) = std::env::var_os(v) {
            diag::line(&format!("environment: {v}={}", x.to_string_lossy()));
        }
    }
    let where_log = log.as_ref().map(|p| format!("\n\nDetails are in the log file:\n{}", p.display())).unwrap_or_default();
    let build = tn_gui::APP_BUILD;

    // the drawing mode
    let forced = match start::forced_mode(&args.renderer, std::env::var(start::RENDERER_ENV).ok()) {
        Ok(f) => f,
        Err(bad) => {
            diag::line(&format!("unknown drawing mode \"{bad}\" (gpu or software): chosen automatically"));
            None
        }
    };
    let failed = dir.as_deref().and_then(start::read_marker);
    if let (Some(f), Some(d)) = (&failed, dir.as_deref()) {
        diag::line(&format!("the previous start (mode {:?}, started {} UTC) ended before its window was confirmed: see {}", f.mode.map(|m| m.name()), f.started, diag::PREVIOUS_LOG_FILE));
        if let Some(m) = f.mode {
            start::add_avoid(d, build, m);
        }
    }
    let avoid = dir.as_deref().map(|d| start::read_avoid(d, build)).unwrap_or_default();
    let mut choice = start::choose(forced, &avoid, failed.as_ref());
    if choice.mode == Mode::Gpu && forced.is_none() {
        let adapters = tn_gui::gfx::probe();
        match TestFail::from_env() {
            // tests of the restart: gpu whatever the adapters are
            Some(t) => choice.reason = format!("{} ({}={t:?}: the adapter check is ignored)", choice.reason, rescue::TEST_FAIL_ENV),
            None => choice = start::with_adapters(choice, false, &adapters),
        }
    }
    diag::line(&format!("drawing mode: {} ({})", choice.mode.name(), choice.reason));
    let notice = std::env::var(start::NOTICE_ENV).ok().filter(|n| !n.is_empty()).or(choice.notice.clone());
    if let Some(d) = dir.as_deref() {
        if let Err(e) = start::write_marker(d, choice.mode, build) {
            diag::line(&format!("could not write the crash marker: {e}"));
        }
    }

    rescue::init(rescue::Plan { mode: choice.mode, forced: forced.is_some(), dir: dir.clone(), build: build.to_string(), passthrough: args.passthrough.clone() }, started);

    match run(choice.mode, forced.is_some(), &args, dir.clone(), notice, started) {
        Ok(()) => diag::line("ended normally"),
        Err(e) => {
            // a panic of the graphics stack has already been handled by the panic hook (restart
            // or not); here: eframe's errors (no adapter, no surface) and the other panics
            if rescue::restart_wanted(rescue::is_confirmed() && e.starts_with("panic: ") && rescue::graphics_panic(&e)) {
                // the same start once more, drawn by the CPU, in a new process (an event loop
                // cannot be created twice in one); this process ends there
                let err = rescue::restart_in_software(&e, &e);
                diag::line_always(&format!("could not start again: {err}"));
            } else {
                diag::line_always(&format!("the window failed ({} mode; {}): {e}", choice.mode.name(), rescue::progress()));
            }
            if let Some(d) = dir.as_deref() {
                start::clear_marker(d);
            }
            // the message waits for the user; nothing else may keep the process
            rescue::cancel_deadline();
            let code = if rescue::presented() {
                diag::message_box("TurboNacrith stopped", &format!("TurboNacrith stopped because of an error:\n{e}{where_log}"));
                101
            } else {
                diag::message_box("TurboNacrith could not start", &format!("The window could not be opened ({} mode): {e}{where_log}", choice.mode.name()));
                1
            };
            rescue::hard_exit(code);
        }
    }
}
