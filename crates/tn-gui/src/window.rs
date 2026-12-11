//! The window around [`Gui`], for both drawing modes: eframe with wgpu ([`eframe::App`]) and
//! the CPU ([`egui_software_backend::App`]). Besides drawing it follows the first frames
//! ([`FrameWatch`]), writes to the log what draws the window, and can look at the pixels of a
//! presented frame to tell a drawn window from a blank one (the start test does that).

use crate::diag;
use crate::rescue::{self, TestFail};
use crate::start::{FrameWatch, Mode};
use crate::ui::Gui;
use egui::Context;
use std::time::{Duration, Instant};

/// `TURBONACRITH_GUI_CHECK=1`: after the first frames, read back a presented frame and write
/// how many colours it has to the log (`drawn-frame check: ...`). Always done in software mode.
pub const CHECK_ENV: &str = "TURBONACRITH_GUI_CHECK";
/// `TURBONACRITH_GUI_TEST_CRASH=1` (tests only): an access violation at the first frame, as a
/// driver crash would be, to test the crash note, the marker and the next start.
pub const TEST_CRASH_ENV: &str = "TURBONACRITH_GUI_TEST_CRASH";

#[derive(Debug, PartialEq, Eq)]
enum Check {
    Off,
    Pending,
    Requested,
    Done,
}

pub struct Window {
    pub gui: Gui,
    pub watch: FrameWatch,
    started: Instant,
    /// told to the user once the window is up (the previous start crashed)
    notice: Option<String>,
    check: Check,
    /// the test switch `TURBONACRITH_GUI_TEST_GPU_FAIL` (gpu mode only), until it has struck
    test_fail: Option<TestFail>,
}

/// The line that says a frame was drawn: `distinct` colours among the sampled pixels. A window
/// that stays white or black has one or two.
pub fn check_line(w: usize, h: usize, distinct: usize) -> String {
    let verdict = if distinct >= 8 { "drawn" } else { "BLANK (nothing drawn?)" };
    format!("drawn-frame check: {w}x{h} pixels, {distinct} distinct colours sampled: {verdict}")
}

/// Distinct colours among every 13th pixel.
pub fn distinct_colours(pixels: &[egui::Color32]) -> usize {
    pixels.iter().step_by(13).collect::<std::collections::HashSet<_>>().len()
}

impl Window {
    pub fn new(gui: Gui, watch: FrameWatch, started: Instant, notice: Option<String>) -> Window {
        let check = if watch.mode == Mode::Software || std::env::var_os(CHECK_ENV).is_some_and(|v| v == "1") { Check::Pending } else { Check::Off };
        let test_fail = if watch.mode == Mode::Gpu { TestFail::from_env().filter(|t| t.at().is_some()) } else { None };
        Window { gui, watch, started, notice, check, test_fail }
    }

    /// The test switch strikes at its time (gpu mode): a panic, a hang or a lost device.
    fn test_failure(&mut self, ctx: &Context, frame: &eframe::Frame) {
        let Some(t) = self.test_fail else { return };
        let now = self.started.elapsed().as_secs_f64();
        let at = t.at().unwrap_or(f64::MAX);
        if now < at {
            // an idle window draws nothing: a frame at that time
            ctx.request_repaint_after(Duration::from_secs_f64(at - now));
            return;
        }
        self.test_fail = None;
        let what = format!("{} at {now:.2} s, frame {}", rescue::TEST_FAIL_ENV, self.watch.frames);
        match t {
            TestFail::Panic(_) => {
                diag::line(&format!("{what}: a panic on purpose"));
                rescue::simulated_gpu_panic(&format!("simulated graphics failure ({what})"));
            }
            TestFail::Hang(_) => {
                diag::line(&format!("{what}: the UI thread stops on purpose"));
                loop {
                    std::thread::sleep(Duration::from_secs(3600));
                }
            }
            TestFail::Lost(_) => match frame.wgpu_render_state() {
                Some(rs) => {
                    diag::line(&format!("{what}: destroying the window's wgpu device on purpose"));
                    rs.device.destroy();
                }
                None => diag::line(&format!("{what}: no wgpu device to destroy")),
            },
            TestFail::NoAdapter => {}
        }
    }

    /// Before drawing: the frame bookkeeping. `what` describes the renderer (first frame only).
    fn before(&mut self, ctx: &Context, what: impl FnOnce() -> String) {
        let a = self.watch.frame(self.started.elapsed().as_secs_f64());
        if a.first {
            let (monitor, ppp, inner) = ctx.input(|i| (i.viewport().monitor_size, i.pixels_per_point, i.viewport().inner_rect));
            diag::line(&format!("first frame: {}; window {inner:?} points, {ppp} pixels per point, monitor {monitor:?}", what()));
            if std::env::var_os(TEST_CRASH_ENV).is_some_and(|v| v == "1") {
                diag::line("TURBONACRITH_GUI_TEST_CRASH=1: crashing on purpose (a write to address 0)");
                // SAFETY: none; this is the point (a test of what a driver crash leaves behind)
                unsafe { std::ptr::write_volatile(std::ptr::null_mut::<u64>(), 1) };
            }
            if let Some(n) = self.notice.take() {
                diag::line(&format!("told the user: {n}"));
                self.gui.app.say(&n, 40.0);
            }
        }
        if let Some(s) = a.repaint_after {
            ctx.request_repaint_after(Duration::from_secs_f64(s.max(0.0)));
        }
        if a.close {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn after_exit(&mut self) {
        self.watch.exit();
        self.gui.app.shutdown();
        // the window is closing: what is left is the teardown of the renderer, which must not
        // keep the process (and maybe its window) alive on a sick driver
        rescue::end_within(rescue::CLOSE_SECS, 0);
    }
}

impl eframe::App for Window {
    fn logic(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // eframe runs this also for a hidden or minimized window: the UI thread is alive
        rescue::heartbeat();
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.before(&ctx, || match frame.wgpu_render_state() {
            Some(rs) => format!("gpu mode, wgpu {} , surface format {:?}", crate::gfx::describe(&rs.adapter.get_info()), rs.target_format),
            None => "gpu mode, no wgpu render state".to_string(),
        });
        self.test_failure(&ctx, frame);
        // the pixel check: egui-wgpu reads a rendered frame back and calls us with it
        if self.check == Check::Pending && self.watch.frames >= 3 {
            ctx.request_screenshot(|img| diag::line(&check_line(img.width(), img.height(), distinct_colours(img.pixels()))));
            self.check = Check::Done;
            ctx.request_repaint();
        }
        self.gui.draw(ui);
    }

    fn on_exit(&mut self) {
        self.after_exit();
    }
}

impl egui_software_backend::App for Window {
    fn ui(&mut self, ui: &mut egui::Ui, backend: &mut egui_software_backend::SoftwareBackend) {
        let ctx = ui.ctx().clone();
        self.before(&ctx, || "software mode, the CPU draws into the window (softbuffer)".to_string());
        // how long the CPU takes for a frame, for the log (frames 2 to 4)
        match self.watch.frames {
            2 => backend.set_capture_frame_time(true),
            3..=5 => {
                if let Some(t) = backend.last_frame_time() {
                    diag::line(&format!("software mode: frame {} took {:.1} ms to draw", self.watch.frames - 1, t.as_secs_f64() * 1000.0));
                }
                if self.watch.frames == 5 {
                    backend.set_capture_frame_time(false);
                }
            }
            _ => {}
        }
        match self.check {
            Check::Pending if self.watch.frames >= 2 => {
                backend.request_pixel_check();
                self.check = Check::Requested;
                ctx.request_repaint();
            }
            Check::Requested => match backend.take_pixel_check() {
                Some((w, h, n)) => {
                    diag::line(&check_line(w, h, n));
                    self.check = Check::Done;
                }
                None => ctx.request_repaint_after(Duration::from_millis(50)),
            },
            _ => {}
        }
        self.gui.draw(ui);
    }

    fn on_exit(&mut self, _ctx: &Context) {
        self.after_exit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_and_drawn_frames() {
        let white = vec![egui::Color32::WHITE; 10_000];
        assert_eq!(distinct_colours(&white), 1);
        assert!(check_line(100, 100, 1).contains("BLANK"));
        let mixed: Vec<egui::Color32> = (0..10_000u32).map(|i| egui::Color32::from_gray((i % 251) as u8)).collect();
        assert!(distinct_colours(&mixed) > 100);
        assert!(check_line(100, 100, 200).ends_with(": drawn"));
    }
}
