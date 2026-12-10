//! `turbonacrith-gui`: the desktop app.
//!
//! `turbonacrith-gui [--demo] [PATH]`
//! - `--demo`: simulated compression (no model, no GPU work), to look at the interface;
//! - `PATH`: start in this folder, inside this `.tnc` file, or in the folder of this file
//!   (with it selected).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tn_gui::app::App;
use tn_gui::backend::mock::{MockBackend, MockOptions};
use tn_gui::backend::real::RealBackend;
use tn_gui::backend::CodecBackend;
use tn_gui::config::ConfigStore;
use tn_gui::diag;
use tn_gui::picker::NativePicker;
use tn_gui::ui::Gui;

/// The app inside eframe, plus a note in the log for the first frames.
struct Watched {
    gui: Gui,
    frames: u64,
}

impl eframe::App for Watched {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.frames += 1;
        if self.frames == 1 {
            match frame.wgpu_render_state() {
                Some(rs) => {
                    let i = rs.adapter.get_info();
                    diag::line(&format!("first frame: drawing with wgpu {:?} on \"{}\" ({:?}, driver \"{}\" {}), format {:?}", i.backend, i.name, i.device_type, i.driver, i.driver_info, rs.target_format));
                }
                None => diag::line("first frame: no wgpu render state"),
            }
        }
        if self.frames == 2 {
            diag::line("first frame presented (the second frame has started)");
        }
        self.gui.draw(ui);
        if self.frames <= 3 {
            diag::line(&format!("frame {} laid out", self.frames));
            ui.ctx().request_repaint();
        }
    }

    fn on_exit(&mut self) {
        diag::line(&format!("window closing after {} frames", self.frames));
        self.gui.app.shutdown();
    }
}

fn main() {
    let mut demo = false;
    let mut path: Option<std::path::PathBuf> = None;
    for a in std::env::args_os().skip(1) {
        if a == "--demo" {
            demo = true;
        } else if a == "--help" || a == "-h" {
            println!("TurboNacrith {}\n\nUsage: turbonacrith-gui [--demo] [PATH]\n\n  --demo   simulated compression, to try the interface without the language model\n  PATH     start in this folder, inside this .tnc file, or next to this file", tn_gui::APP_BUILD);
            return;
        } else {
            path = Some(std::path::PathBuf::from(a));
        }
    }
    let log = diag::init(tn_gui::config::config_dir().as_deref());
    diag::install_panic_hook();
    diag::install_crash_note();
    diag::line(&format!("args: demo={demo} path={path:?}; os {} {}", std::env::consts::OS, std::env::consts::ARCH));
    for v in ["WGPU_BACKEND", "WGPU_DX12_COMPILER", "WGPU_ADAPTER_NAME", "WGPU_POWER_PREF", "TN_BACKENDS"] {
        if let Some(x) = std::env::var_os(v) {
            diag::line(&format!("environment: {v}={}", x.to_string_lossy()));
        }
    }
    let where_log = log.as_ref().map(|p| format!("\n\nDetails are in the log file:\n{}", p.display())).unwrap_or_default();

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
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
        diag::line("app state ready; opening the window (eframe, wgpu renderer)");
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default().with_title(tn_gui::APP_NAME).with_app_id("turbonacrith").with_inner_size([1180.0, 760.0]).with_min_inner_size([760.0, 480.0]).with_drag_and_drop(true),
            ..Default::default()
        };
        eframe::run_native(
            tn_gui::APP_NAME,
            options,
            Box::new(move |_cc| {
                diag::line("renderer ready; creating the window contents");
                Ok(Box::new(Watched { gui: Gui::new(app), frames: 0 }))
            }),
        )
    }));
    match result {
        Ok(Ok(())) => diag::line("ended normally"),
        Ok(Err(e)) => {
            diag::line_always(&format!("could not start: {e}"));
            diag::message_box("TurboNacrith could not start", &format!("The window could not be opened: {e}{where_log}"));
            std::process::exit(1);
        }
        Err(payload) => {
            let msg = diag::last_panic().unwrap_or_else(|| diag::panic_text(&*payload));
            diag::line_always("ended by a panic (see above)");
            diag::message_box("TurboNacrith stopped", &format!("TurboNacrith stopped because of an internal error:\n{msg}{where_log}"));
            std::process::exit(101);
        }
    }
}
