//! The app's own log, the panic hook and (on Windows) a note on hard crashes, so that the app
//! never ends without a trace.
//!
//! - The log is `turbonacrith-gui.log` in the settings folder ([`crate::config::config_dir`]).
//!   At each start the previous log becomes `turbonacrith-gui.previous.log`, so the log of a
//!   start that crashed is still there after the next start. The log stops growing at
//!   [`MAX_LOG_BYTES`] (a panic or crash is still written).
//! - Every line is written straight to the file (no buffer), so a crash loses nothing.
//! - The panic hook writes the panic and a backtrace to the log and keeps the text for the
//!   message box that `main` shows.
//! - On Windows an unhandled exception (an access violation inside a driver, say) is written to
//!   the log with the module it happened in; then Windows ends the process as usual.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const LOG_FILE: &str = "turbonacrith-gui.log";
pub const PREVIOUS_LOG_FILE: &str = "turbonacrith-gui.previous.log";
/// The log stops taking ordinary lines beyond this size.
pub const MAX_LOG_BYTES: u64 = 1 << 20;
/// `TURBONACRITH_GUI_LOG=debug` (or `trace`) writes more of the libraries' messages.
pub const LOG_LEVEL_ENV: &str = "TURBONACRITH_GUI_LOG";

struct FileLog {
    path: PathBuf,
    file: Mutex<File>,
    written: AtomicU64,
    start: Instant,
    level: log::LevelFilter,
}

static LOG: OnceLock<FileLog> = OnceLock::new();
static LAST_PANIC: Mutex<Option<String>> = Mutex::new(None);
static TEE_STDERR: AtomicBool = AtomicBool::new(false);

/// Move the old log aside and open a new one in `dir`. Returns the path of the new log, or
/// `None` when no log can be written there (the app then runs without one).
pub fn rotate_and_open(dir: &Path) -> Option<(PathBuf, File)> {
    std::fs::create_dir_all(dir).ok()?;
    let path = dir.join(LOG_FILE);
    if path.exists() {
        let _ = std::fs::rename(&path, dir.join(PREVIOUS_LOG_FILE));
    }
    let file = OpenOptions::new().create(true).write(true).truncate(true).open(&path).ok()?;
    Some((path, file))
}

/// Start the log in `dir` and install it as the `log` crate's logger (once per process).
/// Returns the log's path.
pub fn init(dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(l) = LOG.get() {
        return Some(l.path.clone());
    }
    let (path, file) = rotate_and_open(dir?)?;
    let level = match std::env::var(LOG_LEVEL_ENV).unwrap_or_default().to_ascii_lowercase().as_str() {
        "trace" => log::LevelFilter::Trace,
        "debug" => log::LevelFilter::Debug,
        _ => log::LevelFilter::Info,
    };
    TEE_STDERR.store(std::env::var_os("TURBONACRITH_GUI_LOG_STDERR").is_some(), Ordering::Relaxed);
    let fl = FileLog { path: path.clone(), file: Mutex::new(file), written: AtomicU64::new(0), start: Instant::now(), level };
    if LOG.set(fl).is_err() {
        return LOG.get().map(|l| l.path.clone());
    }
    if log::set_logger(&Logger).is_ok() {
        log::set_max_level(level);
    }
    line(&format!("{} {} log started {} (UTC), pid {}", crate::APP_NAME, crate::APP_BUILD, utc_now(), std::process::id()));
    Some(path)
}

/// The log's path, once [`init`] has run.
pub fn log_path() -> Option<PathBuf> {
    LOG.get().map(|l| l.path.clone())
}

/// The libraries' messages that go to the log: warnings and errors from everything; ordinary
/// messages from the app and the graphics stack (adapter, backend, surface).
pub fn wanted(target: &str, level: log::Level, max: log::LevelFilter) -> bool {
    if level > max {
        return false;
    }
    if level <= log::Level::Warn {
        return true;
    }
    if max > log::LevelFilter::Info {
        return true;
    }
    const INFO: [&str; 6] = ["tn_gui", "turbonacrith_gui", "eframe", "egui_wgpu", "wgpu_hal", "wgpu_core"];
    INFO.iter().any(|t| target == *t || target.starts_with(&format!("{t}::")))
}

fn write_raw(text: &str, force: bool) {
    if TEE_STDERR.load(Ordering::Relaxed) {
        eprint!("{text}");
    }
    let Some(l) = LOG.get() else { return };
    let n = text.len() as u64;
    let before = l.written.fetch_add(n, Ordering::Relaxed);
    if !force && before > MAX_LOG_BYTES {
        return;
    }
    // try_lock: a crash on a thread that holds the lock must not hang the crash note
    let guard = if force { l.file.try_lock().ok() } else { l.file.lock().ok() };
    if let Some(mut f) = guard {
        let _ = f.write_all(text.as_bytes());
        if !force && before <= MAX_LOG_BYTES && before + n > MAX_LOG_BYTES {
            let _ = f.write_all(b"(log full: further ordinary lines are dropped)\n");
        }
        let _ = f.flush();
    }
}

fn elapsed() -> f64 {
    LOG.get().map(|l| l.start.elapsed().as_secs_f64()).unwrap_or(0.0)
}

/// One line from the app (a start-up stage, the renderer chosen, ...).
pub fn line(text: &str) {
    write_raw(&format!("[{:8.3}s] {text}\n", elapsed()), false);
}

/// A line that is written even when the log is full (panics, crashes).
pub fn line_always(text: &str) {
    write_raw(&format!("[{:8.3}s] {text}\n", elapsed()), true);
}

struct Logger;

impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        LOG.get().is_some_and(|l| wanted(m.target(), m.level(), l.level))
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            line(&format!("{} {}: {}", r.level(), r.target(), r.args()));
        }
    }
    fn flush(&self) {}
}

/// Now as `YYYY-MM-DD HH:MM:SS`, UTC (no time zone database needed).
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    utc_string(secs)
}

pub fn utc_string(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", rem / 3600, rem % 3600 / 60, rem % 60)
}

// ---- panics ---------------------------------------------------------------------------------

/// The text of a panic payload.
pub fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "(no message)".to_string()
    }
}

/// Write every panic, with a backtrace, to the log (and to stderr as before).
pub fn install_panic_hook() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed").to_string();
        let msg = panic_text(info.payload());
        let at = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        let bt = std::backtrace::Backtrace::force_capture();
        line_always(&format!("PANIC in thread '{name}' at {at}: {msg}\nbacktrace:\n{bt}"));
        if name == "main" {
            if let Ok(mut p) = LAST_PANIC.lock() {
                *p = Some(format!("{msg} ({at})"));
            }
        }
        default(info);
    }));
}

/// The last panic of the main thread (for the message box).
pub fn last_panic() -> Option<String> {
    LAST_PANIC.lock().ok().and_then(|p| p.clone())
}

// ---- message box ----------------------------------------------------------------------------

/// Tell the user something went wrong, in a native message box (blocks until closed). Also
/// written to stderr, for a start from a terminal.
pub fn message_box(title: &str, text: &str) {
    eprintln!("{title}: {text}");
    if std::env::var_os("TURBONACRITH_GUI_NO_DIALOGS").is_some() {
        line("(message box suppressed by TURBONACRITH_GUI_NO_DIALOGS)");
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK, MB_SETFOREGROUND};
        let w = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let (t, c) = (w(text), w(title));
        unsafe {
            MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title(title).set_description(text).set_buttons(rfd::MessageButtons::Ok).show();
    }
}

// ---- hard crashes (Windows) -----------------------------------------------------------------

/// Write unhandled exceptions (access violations and the like) to the log before Windows ends
/// the process. Nothing else is done: the process still ends with the exception's code.
#[cfg(windows)]
pub fn install_crash_note() {
    use windows_sys::Win32::System::Diagnostics::Debug::{SetUnhandledExceptionFilter, EXCEPTION_POINTERS};
    static ONCE: AtomicBool = AtomicBool::new(false);
    static IN_FILTER: AtomicBool = AtomicBool::new(false);

    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
        if IN_FILTER.swap(true, Ordering::SeqCst) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (code, addr, access) = unsafe {
            match info.as_ref().and_then(|i| i.ExceptionRecord.as_ref()) {
                Some(r) => (r.ExceptionCode as u32, r.ExceptionAddress as usize, if r.NumberParameters >= 2 { Some((r.ExceptionInformation[0], r.ExceptionInformation[1])) } else { None }),
                None => (0, 0, None),
            }
        };
        let module = module_of(addr);
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        let what = match (code, access) {
            (0xC000_0005, Some((kind, at))) => format!(" ({} address 0x{at:x})", match kind {
                0 => "reading",
                1 => "writing",
                8 => "executing",
                _ => "accessing",
            }),
            _ => String::new(),
        };
        line_always(&format!("CRASH: exception 0x{code:08X}{what} at 0x{addr:x} in {module}, thread '{thread}'; the process ends now"));
        let bt = std::backtrace::Backtrace::force_capture();
        line_always(&format!("crash backtrace:\n{bt}"));
        EXCEPTION_CONTINUE_SEARCH
    }

    if !ONCE.swap(true, Ordering::SeqCst) {
        unsafe {
            SetUnhandledExceptionFilter(Some(filter));
        }
    }
}

#[cfg(not(windows))]
pub fn install_crash_note() {}

/// `name.dll+0x1234` for a code address.
#[cfg(windows)]
fn module_of(addr: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT};
    let mut h = std::ptr::null_mut();
    let ok = unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, addr as *const u16, &mut h) };
    if ok == 0 || h.is_null() {
        return "an unknown module".to_string();
    }
    let mut buf = [0u16; 520];
    let n = unsafe { GetModuleFileNameW(h, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    let full = String::from_utf16_lossy(&buf[..n.min(buf.len())]);
    let name = full.rsplit(['\\', '/']).next().unwrap_or(&full).to_string();
    format!("{name}+0x{:x}", addr.wrapping_sub(h as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_strings() {
        assert_eq!(utc_string(0), "1970-01-01 00:00:00");
        assert_eq!(utc_string(951_782_400), "2000-02-29 00:00:00");
        assert_eq!(utc_string(1_796_904_000), "2026-12-10 12:00:00");
    }

    #[test]
    fn filter_keeps_warnings_and_the_graphics_stack() {
        let info = log::LevelFilter::Info;
        assert!(wanted("naga::front", log::Level::Warn, info));
        assert!(!wanted("naga::front", log::Level::Info, info));
        assert!(wanted("wgpu_hal::dx12::adapter", log::Level::Info, info));
        assert!(wanted("egui_wgpu", log::Level::Info, info));
        assert!(!wanted("wgpu_halx", log::Level::Info, info));
        assert!(!wanted("wgpu_hal", log::Level::Debug, info));
        assert!(wanted("winit::anything", log::Level::Debug, log::LevelFilter::Debug));
    }

    #[test]
    fn rotation_keeps_the_previous_log() {
        let dir = crate::testutil::temp_dir("diag-rotate");
        let (p, mut f) = rotate_and_open(&dir).unwrap();
        f.write_all(b"first start\n").unwrap();
        drop(f);
        let (p2, f2) = rotate_and_open(&dir).unwrap();
        assert_eq!(p, p2);
        assert_eq!(f2.metadata().unwrap().len(), 0);
        assert_eq!(std::fs::read_to_string(dir.join(PREVIOUS_LOG_FILE)).unwrap(), "first start\n");
    }

    #[test]
    fn panic_payloads() {
        assert_eq!(panic_text(&"static"), "static");
        assert_eq!(panic_text(&String::from("owned")), "owned");
        assert_eq!(panic_text(&42u8), "(no message)");
    }
}
