//! `turbonacrith-gui`: the desktop app.
//!
//! `turbonacrith-gui [--demo] [FILES...]`
//! - `--demo`: simulated compression (no model, no GPU work), to look at the interface;
//! - `FILES`: put these files and folders in the list at start.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tn_gui::app::App;
use tn_gui::backend::mock::{MockBackend, MockOptions};
use tn_gui::backend::real::RealBackend;
use tn_gui::backend::CodecBackend;
use tn_gui::config::ConfigStore;
use tn_gui::picker::NativePicker;
use tn_gui::ui::Gui;

fn main() -> eframe::Result<()> {
    let mut demo = false;
    let mut paths = Vec::new();
    for a in std::env::args_os().skip(1) {
        if a == "--demo" {
            demo = true;
        } else if a == "--help" || a == "-h" {
            println!("TurboNacrith {}\n\nUsage: turbonacrith-gui [--demo] [FILES...]\n\n  --demo   simulated compression, to try the interface without the language model\n  FILES    files and folders to put in the list", tn_gui::APP_VERSION);
            return Ok(());
        } else {
            paths.push(std::path::PathBuf::from(a));
        }
    }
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
    if !paths.is_empty() {
        app.add_paths(&paths);
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title(tn_gui::APP_NAME).with_app_id("turbonacrith").with_inner_size([1100.0, 720.0]).with_min_inner_size([860.0, 540.0]).with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(tn_gui::APP_NAME, options, Box::new(move |_cc| Ok(Box::new(Gui::new(app)))))
}
