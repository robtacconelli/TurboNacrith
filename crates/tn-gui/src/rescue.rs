//! When the window fails: the restart in `software` mode, a prompt end of the failed process,
//! and the start-up watchdog of the `gpu` window.
//!
//! - [`restart_in_software`]: starts the app again with `--renderer software` and ends this
//!   process at once ([`hard_exit`]: no destructors, no `atexit` handlers of graphics drivers),
//!   so the failed window disappears with it. The app used to wait for the new process and to
//!   tear down its wgpu objects first; with a dead OpenGL device that left a white "Not
//!   responding" window on the screen next to the new one.
//! - [`end_within`]: once a fatal failure has been logged, a watchdog thread ends the process
//!   if the teardown that follows has not finished after a few seconds.
//! - The start-up watchdog: from the moment the `gpu` window opens until its start is confirmed
//!   (`start::CONFIRM_SECS` after its first presented frame), the UI thread must begin a frame
//!   at least every [`HANG_SECS`] (the window asks for one every second during that time).
//!   If it does not, while no native dialog is open, the window is taken as hung: the app
//!   starts again in `software` mode and this process ends. Only in automatic mode (no restart
//!   when `gpu` was forced); `TURBONACRITH_GUI_WATCHDOG=0` turns it off.
//! - [`TestFail`]: the hidden test switch `TURBONACRITH_GUI_TEST_GPU_FAIL` that makes the `gpu`
//!   window fail in the ways seen or feared (no adapter, a panic, a hang, a lost device).

use crate::diag;
use crate::start::{self, Mode};
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Seconds without a new frame, during the start of the `gpu` window, after which it is taken
/// as hung.
pub const HANG_SECS: f64 = 10.0;
/// Seconds the teardown after a fatal failure (a panic of the UI thread) may take.
pub const TEARDOWN_SECS: f64 = 8.0;
/// Seconds the process may take to end after its window closed normally.
pub const CLOSE_SECS: f64 = 10.0;
pub const WATCHDOG_ENV: &str = "TURBONACRITH_GUI_WATCHDOG";
/// `TURBONACRITH_GUI_TEST_GPU_FAIL` (tests only), see [`TestFail`].
pub const TEST_FAIL_ENV: &str = "TURBONACRITH_GUI_TEST_GPU_FAIL";

/// What a restart needs to know about this start.
#[derive(Clone, Debug)]
pub struct Plan {
    pub mode: Mode,
    /// `--renderer` or the environment variable chose the mode (then there is no restart)
    pub forced: bool,
    /// the settings folder (crash marker, modes to avoid)
    pub dir: Option<PathBuf>,
    pub build: String,
    /// the arguments to pass on (without `--renderer`)
    pub passthrough: Vec<OsString>,
}

static PLAN: OnceLock<Plan> = OnceLock::new();
static STARTED: OnceLock<Instant> = OnceLock::new();
/// frames begun by the window
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// seconds since start (as f64 bits) when frame 2 began, so frame 1 had been presented; 0: not yet
static PRESENTED_AT: AtomicU64 = AtomicU64::new(0);
static CONFIRMED: AtomicBool = AtomicBool::new(false);
/// bumped by every sign of life of the UI thread (frames, start-up stages)
static HEARTBEAT: AtomicU64 = AtomicU64::new(0);
/// the start-up watchdog is on (the `gpu` window is starting)
static WATCH_ARMED: AtomicBool = AtomicBool::new(false);
/// native dialogs open (the UI thread waits in them; that is not a hang)
static DIALOGS: AtomicU32 = AtomicU32::new(0);
/// milliseconds since start at which the process is ended; 0: no deadline
static DEADLINE_MS: AtomicU64 = AtomicU64::new(0);
static DEADLINE_CODE: AtomicI32 = AtomicI32::new(1);
/// a restart or a forced end is under way (only the first one acts)
static ENDING: AtomicBool = AtomicBool::new(false);
/// the test switch made the panic (it counts as a graphics failure)
static SIMULATED_GPU_PANIC: AtomicBool = AtomicBool::new(false);

fn now_ms() -> u64 {
    STARTED.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Remember how this process was started and start the watchdog thread.
pub fn init(plan: Plan, started: Instant) {
    let _ = STARTED.set(started);
    if PLAN.set(plan).is_ok() {
        let _ = std::thread::Builder::new().name("watchdog".into()).spawn(watchdog);
    }
}

fn plan() -> Option<&'static Plan> {
    PLAN.get()
}

// ---- progress of the window ------------------------------------------------------------------

/// A frame begins (`n`: its number, from 1).
pub fn frame_started(n: u64, t: f64) {
    FRAMES.store(n, SeqCst);
    if n == 2 {
        PRESENTED_AT.store(t.max(1e-9).to_bits(), SeqCst);
    }
    heartbeat();
}

/// A sign of life of the UI thread (a start-up stage, a pass of the app's logic).
pub fn heartbeat() {
    HEARTBEAT.fetch_add(1, SeqCst);
}

/// The start counts as good: the start-up watchdog stops.
pub fn confirmed() {
    CONFIRMED.store(true, SeqCst);
    WATCH_ARMED.store(false, SeqCst);
}

pub fn is_confirmed() -> bool {
    CONFIRMED.load(SeqCst)
}

pub fn presented() -> bool {
    PRESENTED_AT.load(SeqCst) != 0
}

/// How far the window got, for the log: "3 frames begun, the first presented at 0.71 s, start
/// not yet confirmed".
pub fn progress() -> String {
    let n = FRAMES.load(SeqCst);
    let frames = match n {
        0 => "no frame begun".to_string(),
        1 => "1 frame begun".to_string(),
        n => format!("{n} frames begun"),
    };
    let presented = match PRESENTED_AT.load(SeqCst) {
        0 => "none presented".to_string(),
        b => format!("the first presented at {:.2} s", f64::from_bits(b)),
    };
    let confirmed = if is_confirmed() { "start confirmed" } else { "start not yet confirmed" };
    format!("{frames}, {presented}, {confirmed}")
}

/// Turn the start-up watchdog on (the `gpu` window is about to open). Not when `gpu` mode was
/// forced: then there is no restart, and a debugger may hold the UI thread.
pub fn arm_start_watchdog() {
    if !restart_wanted(false) {
        return;
    }
    if std::env::var(WATCHDOG_ENV).is_ok_and(|v| v.trim() == "0") {
        diag::line(&format!("{WATCHDOG_ENV}=0: no start-up watchdog"));
        return;
    }
    heartbeat();
    if !is_confirmed() {
        WATCH_ARMED.store(true, SeqCst);
    }
}

pub fn disarm_start_watchdog() {
    WATCH_ARMED.store(false, SeqCst);
}

/// Held while a native dialog is open: the UI thread waits in it, which is not a hang.
pub struct DialogOpen(());

impl DialogOpen {
    pub fn new() -> DialogOpen {
        DIALOGS.fetch_add(1, SeqCst);
        DialogOpen(())
    }
}

impl Default for DialogOpen {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DialogOpen {
    fn drop(&mut self) {
        DIALOGS.fetch_sub(1, SeqCst);
        heartbeat();
    }
}

// ---- ending the process ----------------------------------------------------------------------

/// End the process now with `code`: no destructors, no `atexit` handlers (a graphics driver's
/// can block on a dead device). The log needs no flushing: every line is written at once.
pub fn hard_exit(code: i32) -> ! {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        TerminateProcess(GetCurrentProcess(), code as u32);
    }
    #[cfg(unix)]
    unsafe {
        libc::_exit(code);
    }
    #[allow(unreachable_code)]
    {
        std::process::exit(code)
    }
}

/// End the process with `code` if it is still running `secs` from now (a teardown that hangs).
pub fn end_within(secs: f64, code: i32) {
    DEADLINE_CODE.store(code, SeqCst);
    DEADLINE_MS.store(now_ms() + (secs * 1000.0) as u64, SeqCst);
}

/// No deadline any more (a message box waits for the user next).
pub fn cancel_deadline() {
    DEADLINE_MS.store(0, SeqCst);
}

/// Whether a failure of the window should lead to a restart in `software` mode: only a `gpu`
/// window whose mode was chosen automatically; before its start was confirmed whatever the
/// failure was, afterwards only a failure in the graphics stack (`graphics`).
pub fn restart_wanted(graphics: bool) -> bool {
    plan().is_some_and(|p| p.mode == Mode::Gpu && !p.forced) && (!is_confirmed() || graphics)
}

/// Whether a panic at `location` (`file:line`) is one of the graphics stack.
pub fn graphics_panic(location: &str) -> bool {
    let l = location.replace('\\', "/");
    SIMULATED_GPU_PANIC.load(SeqCst) || ["/wgpu", "/egui-wgpu", "/egui_wgpu", "/naga-", "/glow-", "/ash-", "/metal-", "/gpu-alloc", "/gpu-descriptor"].iter().any(|k| l.contains(k))
}

/// The panic hook calls this for a panic of the UI thread (after logging it). It may start the
/// app again in `software` mode and end this process; otherwise it returns and the panic goes
/// on (with a deadline for the teardown).
pub fn after_ui_panic(text: &str, location: &str) {
    end_within(TEARDOWN_SECS, 101);
    if restart_wanted(graphics_panic(location)) {
        let why = format!("{text} ({location})");
        let e = restart_in_software(&format!("a panic: {why}"), &why);
        diag::line_always(&format!("could not start again: {e}"));
        end_within(TEARDOWN_SECS, 101);
    }
}

/// Start the app again with `--renderer software` and end this process at once (exit code 0:
/// the new process took over). `what` goes to the log, `why` to the user. Returns only when the
/// new process could not be started, with the reason.
pub fn restart_in_software(what: &str, why: &str) -> String {
    if ENDING.swap(true, SeqCst) {
        // another thread is already doing this; it ends the process
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    // the spawn below must not hang either
    end_within(5.0, 1);
    let err = match spawn_software(what, why) {
        Ok(id) => {
            diag::line_always(&format!("started again in software mode (process {id}); this process ends now"));
            hard_exit(0)
        }
        Err(e) => e,
    };
    cancel_deadline();
    ENDING.store(false, SeqCst);
    err
}

fn spawn_software(what: &str, why: &str) -> Result<u32, String> {
    let Some(p) = plan() else { return Err("no start plan".into()) };
    let early = !is_confirmed();
    diag::line_always(&format!("the window failed ({} mode; {}): {what}", p.mode.name(), progress()));
    if let Some(d) = p.dir.as_deref() {
        if early {
            // this build draws in software mode from now on (as after a crash at start)
            start::add_avoid(d, &p.build, Mode::Gpu);
        }
        start::clear_marker(d);
    }
    let text = if early {
        format!("The graphics card could not draw the window ({why}). The processor draws it instead.")
    } else {
        format!("The graphics card stopped drawing the window ({why}). The processor draws it now. A job that was running then was stopped.")
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let child = std::process::Command::new(exe).args(&p.passthrough).args(["--renderer", "software"]).env(start::NOTICE_ENV, &text).spawn().map_err(|e| e.to_string())?;
    Ok(child.id())
}

// ---- the watchdog thread ---------------------------------------------------------------------

fn watchdog() {
    let tick = Duration::from_millis(100);
    let mut last_beat = HEARTBEAT.load(SeqCst);
    // ticks without a heartbeat (counted, not timed: a machine that sleeps does not count)
    let mut stale: u32 = 0;
    loop {
        std::thread::sleep(tick);
        let deadline = DEADLINE_MS.load(SeqCst);
        if deadline != 0 && now_ms() >= deadline {
            let code = DEADLINE_CODE.load(SeqCst);
            diag::line_always(&format!("the process did not end in time after a failure or a close: it is ended now (exit code {code})"));
            hard_exit(code);
        }
        let beat = HEARTBEAT.load(SeqCst);
        if !WATCH_ARMED.load(SeqCst) || DIALOGS.load(SeqCst) > 0 || beat != last_beat {
            last_beat = beat;
            stale = 0;
            continue;
        }
        stale += 1;
        if f64::from(stale) * tick.as_secs_f64() >= HANG_SECS && !ENDING.load(SeqCst) {
            WATCH_ARMED.store(false, SeqCst);
            let why = format!("it stopped responding while starting: no new frame for {HANG_SECS} s");
            let e = restart_in_software(&format!("the window has not begun a frame for {HANG_SECS} s while starting: taken as hung"), &why);
            diag::line_always(&format!("could not start again: {e}"));
            diag::message_box("TurboNacrith could not start", &format!("The window stopped responding while starting, and the app could not start again in software mode ({e}).\n\nTry: turbonacrith-gui --renderer software"));
            hard_exit(1);
        }
    }
}

// ---- the test switch -------------------------------------------------------------------------

/// `TURBONACRITH_GUI_TEST_GPU_FAIL` (tests only). With any of these, a start without
/// `--renderer` takes the `gpu` mode whatever adapters there are (software ones included), so
/// that the restart can be tested on machines without a graphics card.
/// - `1` or `adapter`: the window gets no adapter (it fails before drawing);
/// - `panic:<s>`: a panic in the UI thread at the first frame begun at or after `s` seconds
///   (as on the PC with the old OpenGL driver: first frame at 0.7 s, panic at 3.1 s);
/// - `hang:<s>`: the UI thread stops there (for the start-up watchdog);
/// - `lost:<s>`: the window's wgpu device is destroyed there (a device lost during a session).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TestFail {
    NoAdapter,
    Panic(f64),
    Hang(f64),
    Lost(f64),
}

impl TestFail {
    pub fn parse(s: &str) -> Option<TestFail> {
        let s = s.trim();
        if s == "1" || s == "adapter" {
            return Some(TestFail::NoAdapter);
        }
        let (kind, secs) = s.split_once(':')?;
        let secs: f64 = secs.trim().parse().ok().filter(|x: &f64| x.is_finite() && *x >= 0.0)?;
        match kind.trim() {
            "panic" => Some(TestFail::Panic(secs)),
            "hang" => Some(TestFail::Hang(secs)),
            "lost" => Some(TestFail::Lost(secs)),
            _ => None,
        }
    }

    pub fn from_env() -> Option<TestFail> {
        std::env::var(TEST_FAIL_ENV).ok().and_then(|v| TestFail::parse(&v))
    }

    /// When it strikes (seconds since start); `None` for [`TestFail::NoAdapter`].
    pub fn at(self) -> Option<f64> {
        match self {
            TestFail::NoAdapter => None,
            TestFail::Panic(s) | TestFail::Hang(s) | TestFail::Lost(s) => Some(s),
        }
    }
}

/// The UI thread panics on purpose (`panic:<s>`): counted as a failure of the graphics stack.
pub fn simulated_gpu_panic(text: &str) -> ! {
    SIMULATED_GPU_PANIC.store(true, SeqCst);
    panic!("{text}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_switch_values() {
        assert_eq!(TestFail::parse("1"), Some(TestFail::NoAdapter));
        assert_eq!(TestFail::parse("adapter"), Some(TestFail::NoAdapter));
        assert_eq!(TestFail::parse("panic:3"), Some(TestFail::Panic(3.0)));
        assert_eq!(TestFail::parse(" hang: 2.5 "), Some(TestFail::Hang(2.5)));
        assert_eq!(TestFail::parse("lost:15"), Some(TestFail::Lost(15.0)));
        assert_eq!(TestFail::parse("lost:-1"), None);
        assert_eq!(TestFail::parse("panic"), None);
        assert_eq!(TestFail::parse("0"), None);
        assert_eq!(TestFail::Panic(3.0).at(), Some(3.0));
        assert_eq!(TestFail::NoAdapter.at(), None);
    }

    #[test]
    fn graphics_panics_by_location() {
        assert!(graphics_panic(r"C:\Users\x\.cargo\registry\src\index.crates.io-1949cf8c6b5b557f\wgpu-core-31.0.1\src\instance.rs:904"));
        assert!(graphics_panic("/home/x/.cargo/registry/src/i/wgpu-31.0.1/src/backend/wgpu_core.rs:1234"));
        assert!(graphics_panic("vendor/egui-wgpu/src/winit.rs:700"));
        assert!(!graphics_panic("crates/tn-gui/src/app.rs:120"));
        assert!(!graphics_panic("/rustc/abc/library/core/src/option.rs:1"));
    }
}
