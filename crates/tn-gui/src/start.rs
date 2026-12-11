//! Start-up safety: the choice of the drawing mode, and the crash marker.
//!
//! Drawing modes ([`Mode`]): `gpu` (eframe with wgpu) and `software` (the CPU draws into the
//! window; no graphics API and no driver involved). The choice ([`choose`], [`with_adapters`]):
//! - `--renderer <gpu|software>` or `TURBONACRITH_RENDERER` forces one;
//! - `gpu` only when a hardware adapter on Vulkan, Metal or DirectX 12 exists. The window is
//!   never drawn through OpenGL unless `gpu` is forced: wgpu's OpenGL backend on an old driver
//!   (an Intel HD Graphics 2500 with an OpenGL 4.0 driver from 2013, Windows 11) hung in the
//!   first frame and then panicked. A machine whose only hardware path is OpenGL, or whose
//!   adapters are all software rasterisers (WARP, llvmpipe), gets `software`: the CPU draws
//!   the window without any driver;
//! - and not `gpu` if it crashed at start before (below).
//!
//! A crash inside a graphics driver (an access violation) cannot be caught by the app. So:
//! - at start the app writes a marker file naming the drawing mode it tries
//!   ([`write_marker`]);
//! - once a frame has been presented and the window has been up for [`CONFIRM_SECS`], or when
//!   the app ends normally, the marker is removed ([`clear_marker`]);
//! - a marker found at the next start means that start died before it was confirmed. That mode
//!   is added to the modes to avoid ([`AVOID_FILE`], kept per app build), the safest mode is
//!   used, and the user is told so.

use std::path::{Path, PathBuf};

pub const MARKER_FILE: &str = "turbonacrith-gui.starting";
pub const AVOID_FILE: &str = "turbonacrith-gui.avoid";
pub const RENDERER_ENV: &str = "TURBONACRITH_RENDERER";
/// How long the window must have been up, after its first frame was presented, before the
/// start counts as good (the crash on the PC that led to this happened a few seconds in).
pub const CONFIRM_SECS: f64 = 10.0;
/// Set by a start whose `gpu` window failed before drawing, for the `software` start it runs.
pub const NOTICE_ENV: &str = "TURBONACRITH_START_NOTICE";

/// Until the start is confirmed the window draws at least this often (seconds), so that the
/// start-up watchdog (`rescue.rs`) can tell a hung window from an idle one.
pub const START_TICK_SECS: f64 = 1.0;

/// How the window is drawn, best first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// eframe with wgpu: Vulkan, Metal or DirectX 12 (OpenGL only when forced), on the adapter
    /// `gfx::pick` takes
    Gpu,
    /// drawn by the CPU into the window (softbuffer; no graphics API, no driver)
    Software,
}

impl Mode {
    pub const CHAIN: [Mode; 2] = [Mode::Gpu, Mode::Software];

    pub fn name(self) -> &'static str {
        match self {
            Mode::Gpu => "gpu",
            Mode::Software => "software",
        }
    }

    pub fn parse(s: &str) -> Option<Mode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gpu" | "wgpu" => Some(Mode::Gpu),
            "software" | "cpu" => Some(Mode::Software),
            _ => None,
        }
    }

    /// The safest mode (what a crash at the previous start leads to).
    pub fn safest() -> Mode {
        Self::CHAIN[Self::CHAIN.len() - 1]
    }
}

/// What the marker of a start that did not get to its first frame says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedStart {
    /// the mode it tried (`None`: unreadable marker)
    pub mode: Option<Mode>,
    /// when it started (UTC), as written
    pub started: String,
}

pub fn marker_path(dir: &Path) -> PathBuf {
    dir.join(MARKER_FILE)
}

/// The marker left by a start that never drew, if any.
pub fn read_marker(dir: &Path) -> Option<FailedStart> {
    let text = std::fs::read_to_string(marker_path(dir)).ok()?;
    let field = |k: &str| text.lines().find_map(|l| l.strip_prefix(k).map(|v| v.trim().to_string()));
    Some(FailedStart { mode: field("mode=").and_then(|m| Mode::parse(&m)), started: field("started=").unwrap_or_default() })
}

pub fn write_marker(dir: &Path, mode: Mode, build: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(marker_path(dir), format!("mode={}\nstarted={}\npid={}\nbuild={build}\n", mode.name(), crate::diag::utc_now(), std::process::id()))
}

pub fn clear_marker(dir: &Path) {
    let _ = std::fs::remove_file(marker_path(dir));
}

/// The modes that crashed at start with this build of the app.
pub fn read_avoid(dir: &Path, build: &str) -> Vec<Mode> {
    let Ok(text) = std::fs::read_to_string(dir.join(AVOID_FILE)) else { return Vec::new() };
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some(&format!("build={build}")) {
        return Vec::new(); // another build: try everything again
    }
    lines.filter_map(Mode::parse).collect()
}

pub fn add_avoid(dir: &Path, build: &str, mode: Mode) {
    let mut modes = read_avoid(dir, build);
    if !modes.contains(&mode) {
        modes.push(mode);
    }
    let text = std::iter::once(format!("build={build}")).chain(modes.iter().map(|m| m.name().to_string())).collect::<Vec<_>>().join("\n") + "\n";
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(AVOID_FILE), text);
}

/// The decision for this start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub mode: Mode,
    /// why, for the log
    pub reason: String,
    /// for the user (shown in the window once it is up): the previous start crashed
    pub notice: Option<String>,
}

/// Pick the drawing mode.
/// - `forced` (`--renderer` / the environment variable) wins;
/// - else the first mode of the chain that is not in `avoid`;
/// - `failed`: the previous start died before its first frame with that mode; it is added to
///   `avoid` by the caller, and here it makes the choice skip it and everything before it.
pub fn choose(forced: Option<Mode>, avoid: &[Mode], failed: Option<&FailedStart>) -> Choice {
    if let Some(m) = forced {
        return Choice { mode: m, reason: format!("forced: {}", m.name()), notice: None };
    }
    let mut skip: Vec<Mode> = avoid.to_vec();
    if let Some(f) = failed {
        match f.mode {
            // everything up to and including the mode that crashed
            Some(m) => skip.extend(Mode::CHAIN.iter().take_while(|x| **x != m).copied().chain([m])),
            // unreadable marker: be safe
            None => skip.extend(Mode::CHAIN.iter().copied().filter(|x| *x != Mode::safest())),
        }
    }
    let mode = Mode::CHAIN.iter().copied().find(|m| !skip.contains(m)).unwrap_or(Mode::safest());
    let skipped: Vec<&str> = Mode::CHAIN.iter().filter(|m| skip.contains(m)).map(|m| m.name()).collect();
    let reason = if skipped.is_empty() { "the best mode".to_string() } else { format!("avoiding {} after a crash at start", skipped.join(", ")) };
    let notice = failed.map(|f| match f.mode {
        Some(m) if m == mode => format!("The last start of TurboNacrith ended unexpectedly before its window was ready (drawing mode \"{}\"). If this happens again, please send the log file.", m.name()),
        Some(m) => format!("The last start of TurboNacrith ended before its window was ready (drawing mode \"{}\"), probably in the graphics driver. The window is now drawn in the \"{}\" mode.", m.name(), mode.name()),
        None => format!("The last start of TurboNacrith ended before its window was ready. The window is now drawn in the \"{}\" mode.", mode.name()),
    });
    Choice { mode, reason, notice }
}

/// What the adapter check before the window found (see `gfx::probe`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Adapters {
    /// at least one hardware adapter on Vulkan, Metal or DirectX 12 (their descriptions)
    Hardware(String),
    /// hardware only through OpenGL (the OpenGL adapters' descriptions)
    OpenGlOnly(String),
    /// only software rasterisers (their descriptions)
    SoftwareOnly(String),
    /// none at all
    None,
}

/// Apply the adapter check: without a hardware adapter on Vulkan, Metal or DirectX 12, `gpu`
/// becomes `software` (unless forced).
pub fn with_adapters(c: Choice, forced: bool, a: &Adapters) -> Choice {
    if forced || c.mode != Mode::Gpu {
        return c;
    }
    let software = |reason: String| Choice { mode: Mode::Software, reason, notice: c.notice.clone() };
    match a {
        Adapters::Hardware(_) => c.clone(),
        Adapters::OpenGlOnly(names) => software(format!("only an OpenGL device can draw: {names}; the window is not drawn through OpenGL unless --renderer gpu is given, so the CPU draws it")),
        Adapters::SoftwareOnly(names) => software(format!("only software graphics adapters ({names}): the CPU draws the window")),
        Adapters::None => software("no graphics adapter found: the CPU draws the window".to_string()),
    }
}

/// Follows the first frames of the window: logs them, removes the crash marker once the start
/// is confirmed, and asks for the window to close at `exit_after` (a test option).
#[derive(Debug)]
pub struct FrameWatch {
    /// the folder of the marker (`None`: no marker)
    pub dir: Option<PathBuf>,
    pub mode: Mode,
    pub frames: u64,
    /// seconds since start at which frame 2 began (so frame 1 had been presented)
    pub presented_at: Option<f64>,
    pub confirmed: bool,
    pub exit_after: Option<f64>,
    pub close_sent: bool,
}

/// What the window should do after [`FrameWatch::frame`].
#[derive(Debug, Default, PartialEq)]
pub struct FrameActions {
    /// draw again after this many seconds (even without input)
    pub repaint_after: Option<f64>,
    /// ask the window to close (the `--exit-after` test option)
    pub close: bool,
    /// the first frame: write what draws it to the log
    pub first: bool,
}

impl FrameWatch {
    pub fn new(dir: Option<PathBuf>, mode: Mode, exit_after: Option<f64>) -> FrameWatch {
        FrameWatch { dir, mode, frames: 0, presented_at: None, confirmed: false, exit_after, close_sent: false }
    }

    /// Called at the start of every frame with the seconds since the app started.
    pub fn frame(&mut self, t: f64) -> FrameActions {
        self.frames += 1;
        crate::rescue::frame_started(self.frames, t);
        let mut a = FrameActions { first: self.frames == 1, ..FrameActions::default() };
        if self.frames <= 2 {
            a.repaint_after = Some(0.0);
        }
        if self.frames == 2 {
            self.presented_at = Some(t);
            crate::diag::line(&format!("first frame presented ({} mode; the second frame has started)", self.mode.name()));
        }
        if !self.confirmed {
            match self.presented_at {
                Some(p) if t - p >= CONFIRM_SECS => self.confirm("the window has been up for a while"),
                // a frame every second until then (the start-up watchdog), and one at the time
                Some(p) => a.repaint_after = Some(a.repaint_after.unwrap_or(f64::MAX).min(CONFIRM_SECS - (t - p)).min(START_TICK_SECS)),
                None => a.repaint_after = Some(a.repaint_after.unwrap_or(f64::MAX).min(START_TICK_SECS)),
            }
        }
        if let Some(e) = self.exit_after {
            if t >= e && !self.close_sent {
                self.close_sent = true;
                crate::diag::line(&format!("--exit-after {e}: asking the window to close"));
                a.close = true;
            } else if !self.close_sent {
                a.repaint_after = Some(a.repaint_after.unwrap_or(f64::MAX).min(e - t));
            }
        }
        a
    }

    fn confirm(&mut self, why: &str) {
        self.confirmed = true;
        crate::rescue::confirmed();
        if let Some(d) = &self.dir {
            clear_marker(d);
        }
        crate::diag::line(&format!("start confirmed ({why}): crash marker removed"));
    }

    /// The app ends normally.
    pub fn exit(&mut self) {
        if !self.confirmed {
            self.confirm("normal exit");
        }
        crate::diag::line(&format!("window closing after {} frames", self.frames));
    }
}

/// `--renderer <name>` or `--renderer=<name>` from the arguments, else the environment variable.
/// An unknown name is returned as the error.
pub fn forced_mode(args: &[String], env: Option<String>) -> Result<Option<Mode>, String> {
    let mut val: Option<String> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--renderer" {
            val = it.next().cloned();
        } else if let Some(v) = a.strip_prefix("--renderer=") {
            val = Some(v.to_string());
        }
    }
    let val = val.or(env.filter(|v| !v.trim().is_empty()));
    match val {
        None => Ok(None),
        Some(v) => Mode::parse(&v).map(Some).ok_or(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui_wgpu::wgpu;

    #[test]
    fn names_round_trip_and_chain_order() {
        for m in Mode::CHAIN {
            assert_eq!(Mode::parse(m.name()), Some(m));
        }
        assert_eq!(Mode::parse(" Software "), Some(Mode::Software));
        assert_eq!(Mode::parse("cpu"), Some(Mode::Software));
        assert_eq!(Mode::parse("vulkan9"), None);
        assert_eq!(Mode::safest(), Mode::Software);
    }

    #[test]
    fn a_clean_start_takes_the_best_mode() {
        let c = choose(None, &[], None);
        assert_eq!(c.mode, Mode::Gpu);
        assert!(c.notice.is_none());
    }

    #[test]
    fn a_crash_moves_down_the_chain_and_tells_the_user() {
        let f = FailedStart { mode: Some(Mode::Gpu), started: "x".into() };
        let c = choose(None, &[], Some(&f));
        assert_eq!(c.mode, Mode::Software);
        assert!(c.notice.unwrap().contains("\"software\""));
        // the safest crashed too: it stays the safest (nothing better is known to work)
        let f = FailedStart { mode: Some(Mode::Software), started: "x".into() };
        let c = choose(None, &[Mode::Gpu, Mode::Software], Some(&f));
        assert_eq!(c.mode, Mode::Software);
        assert!(c.notice.unwrap().contains("send the log"));
        assert_eq!(c.reason, "avoiding gpu, software after a crash at start");
        // an unreadable marker: the safest
        let f = FailedStart { mode: None, started: String::new() };
        assert_eq!(choose(None, &[], Some(&f)).mode, Mode::Software);
    }

    #[test]
    fn remembered_failures_are_skipped_without_a_notice() {
        let c = choose(None, &[Mode::Gpu], None);
        assert_eq!(c.mode, Mode::Software);
        assert!(c.notice.is_none());
        assert!(c.reason.contains("gpu"));
    }

    #[test]
    fn software_adapters_only_means_the_cpu_draws() {
        let hw = Adapters::Hardware("Dx12 Intel".into());
        let sw = Adapters::SoftwareOnly("Dx12 Microsoft Basic Render Driver".into());
        let best = choose(None, &[], None);
        assert_eq!(with_adapters(best.clone(), false, &hw).mode, Mode::Gpu);
        let c = with_adapters(best.clone(), false, &sw);
        assert_eq!(c.mode, Mode::Software);
        assert!(c.reason.contains("Basic Render Driver"));
        assert_eq!(with_adapters(best.clone(), false, &Adapters::None).mode, Mode::Software);
        // forced gpu stays gpu (WARP then draws)
        let forced = choose(Some(Mode::Gpu), &[], None);
        assert_eq!(with_adapters(forced, true, &sw).mode, Mode::Gpu);
        // a remembered crash is not undone by a hardware adapter
        let c = choose(None, &[Mode::Gpu], None);
        assert_eq!(with_adapters(c, false, &hw).mode, Mode::Software);
    }

    fn info(name: &str, t: wgpu::DeviceType, b: wgpu::Backend) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo { name: name.into(), ..wgpu::AdapterInfo::new(t, b) }
    }

    #[test]
    fn opengl_alone_does_not_draw_the_window() {
        use crate::gfx::summarize;
        use wgpu::{Backend as B, DeviceType as T};
        let best = || choose(None, &[], None);
        // the PC of the field report: WARP on DirectX 12, the Intel HD Graphics 2500 on OpenGL 4.0
        let warp = info("Microsoft Basic Render Driver", T::Cpu, B::Dx12);
        let hd2500 = info("Intel(R) HD Graphics 2500", T::IntegratedGpu, B::Gl);
        let a = summarize(&[warp.clone(), hd2500.clone()]);
        assert!(matches!(&a, Adapters::OpenGlOnly(s) if s.contains("HD Graphics 2500") && !s.contains("Basic")), "{a:?}");
        let c = with_adapters(best(), false, &a);
        assert_eq!(c.mode, Mode::Software);
        assert!(c.reason.starts_with("only an OpenGL device can draw: Gl \"Intel(R) HD Graphics 2500\""), "{}", c.reason);
        // OpenGL alone
        let c = with_adapters(best(), false, &summarize(&[hd2500.clone()]));
        assert_eq!(c.mode, Mode::Software);
        // a Vulkan hardware adapter draws
        let vk = info("NVIDIA GeForce RTX 5060", T::DiscreteGpu, B::Vulkan);
        assert_eq!(with_adapters(best(), false, &summarize(&[vk.clone()])).mode, Mode::Gpu);
        // DirectX 12 and Metal hardware too, also next to OpenGL
        let dx = info("Intel(R) Iris(R) Plus Graphics", T::IntegratedGpu, B::Dx12);
        let mtl = info("Apple M2", T::IntegratedGpu, B::Metal);
        let a = summarize(&[warp.clone(), hd2500.clone(), dx.clone()]);
        assert!(matches!(&a, Adapters::Hardware(s) if s.contains("Iris") && !s.contains("2500")), "{a:?}");
        assert_eq!(with_adapters(best(), false, &a).mode, Mode::Gpu);
        assert_eq!(with_adapters(best(), false, &summarize(&[mtl])).mode, Mode::Gpu);
        // llvmpipe on OpenGL and lavapipe on Vulkan are software
        let llvm_gl = info("llvmpipe (LLVM 20.1.2, 256 bits)", T::Cpu, B::Gl);
        let lvp = info("llvmpipe (LLVM 20.1.2, 256 bits)", T::Cpu, B::Vulkan);
        assert!(matches!(summarize(&[llvm_gl, lvp]), Adapters::SoftwareOnly(_)));
        // forced gpu keeps gpu (OpenGL then draws)
        let forced = choose(Some(Mode::Gpu), &[], None);
        assert_eq!(with_adapters(forced, true, &summarize(&[warp, hd2500])).mode, Mode::Gpu);
    }

    #[test]
    fn the_marker_goes_once_the_window_has_been_up() {
        let dir = crate::testutil::temp_dir("start-watch");
        write_marker(&dir, Mode::Gpu, "b").unwrap();
        let mut w = FrameWatch::new(Some(dir.clone()), Mode::Gpu, None);
        let a = w.frame(0.1);
        assert!(a.first);
        assert_eq!(a.repaint_after, Some(0.0));
        let a = w.frame(0.2); // frame 1 was presented
        assert!(!a.first);
        assert_eq!(w.presented_at, Some(0.2));
        assert_eq!(a.repaint_after, Some(0.0));
        let a = w.frame(3.2);
        assert_eq!(a.repaint_after, Some(START_TICK_SECS), "a frame every second until confirmed");
        let a = w.frame(CONFIRM_SECS - 0.3);
        assert!((a.repaint_after.unwrap() - 0.5).abs() < 1e-9, "{a:?}");
        assert!(read_marker(&dir).is_some(), "not yet");
        let a = w.frame(0.2 + CONFIRM_SECS);
        assert!(w.confirmed);
        assert!(read_marker(&dir).is_none());
        assert_eq!(a.repaint_after, None);
        // a crash after this leaves no marker; a normal exit keeps it that way
        w.exit();
        assert!(read_marker(&dir).is_none());
    }

    #[test]
    fn a_normal_exit_removes_the_marker_and_exit_after_closes() {
        let dir = crate::testutil::temp_dir("start-watch-exit");
        write_marker(&dir, Mode::Software, "b").unwrap();
        let mut w = FrameWatch::new(Some(dir.clone()), Mode::Software, Some(5.0));
        assert!(!w.frame(0.0).close);
        let a = w.frame(1.0);
        assert!(!a.close);
        let a = w.frame(2.0);
        assert_eq!(a.repaint_after, Some(START_TICK_SECS));
        assert!(w.frame(5.0).close);
        assert!(!w.frame(5.1).close, "only once");
        assert!(read_marker(&dir).is_some());
        w.exit();
        assert!(read_marker(&dir).is_none());
    }

    #[test]
    fn forcing_wins_over_everything() {
        let f = FailedStart { mode: Some(Mode::Gpu), started: "x".into() };
        assert_eq!(choose(Some(Mode::Gpu), &[Mode::Gpu], Some(&f)).mode, Mode::Gpu);
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(forced_mode(&args(&["--demo", "--renderer", "software"]), None), Ok(Some(Mode::Software)));
        assert_eq!(forced_mode(&args(&["--renderer=gpu"]), Some("software".into())), Ok(Some(Mode::Gpu)));
        assert_eq!(forced_mode(&args(&[]), Some("cpu".into())), Ok(Some(Mode::Software)));
        assert_eq!(forced_mode(&args(&[]), Some(" ".into())), Ok(None));
        assert_eq!(forced_mode(&args(&["--renderer", "dx9"]), None), Err("dx9".to_string()));
    }

    #[test]
    fn marker_and_avoid_files() {
        let dir = crate::testutil::temp_dir("start-marker");
        assert!(read_marker(&dir).is_none());
        write_marker(&dir, Mode::Gpu, "b1").unwrap();
        let m = read_marker(&dir).unwrap();
        assert_eq!(m.mode, Some(Mode::Gpu));
        assert!(!m.started.is_empty());
        clear_marker(&dir);
        assert!(read_marker(&dir).is_none());
        std::fs::write(marker_path(&dir), "garbage").unwrap();
        assert_eq!(read_marker(&dir).unwrap().mode, None);
        clear_marker(&dir);

        assert!(read_avoid(&dir, "b1").is_empty());
        add_avoid(&dir, "b1", Mode::Gpu);
        add_avoid(&dir, "b1", Mode::Gpu);
        add_avoid(&dir, "b1", Mode::Software);
        assert_eq!(read_avoid(&dir, "b1"), vec![Mode::Gpu, Mode::Software]);
        // a new build tries everything again
        assert!(read_avoid(&dir, "b2").is_empty());
        add_avoid(&dir, "b2", Mode::Gpu);
        assert_eq!(read_avoid(&dir, "b2"), vec![Mode::Gpu]);
    }
}
