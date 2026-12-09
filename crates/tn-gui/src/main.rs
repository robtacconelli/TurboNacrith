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
use tn_gui::picker::NativePicker;
use tn_gui::ui::Gui;

fn main() -> eframe::Result<()> {
    let mut demo = false;
    let mut path: Option<std::path::PathBuf> = None;
    for a in std::env::args_os().skip(1) {
        if a == "--demo" {
            demo = true;
        } else if a == "--help" || a == "-h" {
            println!("TurboNacrith {}\n\nUsage: turbonacrith-gui [--demo] [PATH]\n\n  --demo   simulated compression, to try the interface without the language model\n  PATH     start in this folder, inside this .tnc file, or next to this file", tn_gui::APP_VERSION);
            return Ok(());
        } else {
            path = Some(std::path::PathBuf::from(a));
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
    match &path {
        Some(p) => app.start_at(p),
        None => app.open_start_folder(),
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title(tn_gui::APP_NAME).with_app_id("turbonacrith").with_inner_size([1180.0, 760.0]).with_min_inner_size([760.0, 480.0]).with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(tn_gui::APP_NAME, options, Box::new(move |_cc| Ok(Box::new(Gui::new(app)))))
}
