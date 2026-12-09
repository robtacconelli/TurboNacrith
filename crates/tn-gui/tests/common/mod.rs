//! Shared by the window tests: the app on the simulated backend inside a test harness that
//! renders through wgpu (lavapipe on a machine without a display).
#![allow(dead_code)]

use egui_kittest::Harness;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tn_gui::app::App;
use tn_gui::backend::mock::{MockBackend, MockHandle, MockOptions, MOCK_MAGIC};
use tn_gui::backend::{Calibration, CodecBackend};
use tn_gui::config::{ConfigStore, ThemeChoice};
use tn_gui::testutil::{sample_text, temp_dir};
use tn_gui::ui::Gui;

pub const SIZE: [f32; 2] = [1100.0, 720.0];

pub struct Rig {
    pub harness: Harness<'static, Gui>,
    pub mock: MockHandle,
    pub dir: PathBuf,
    /// the app's clock, seconds
    pub t: f64,
}

impl Rig {
    pub fn new(name: &str, dark: bool, opts: MockOptions) -> Rig {
        // the files live in ".../Documents", shown in the window as a home folder
        let base = temp_dir(name);
        let dir = base.join("Documents");
        std::fs::create_dir_all(&dir).unwrap();
        let (backend, mock) = MockBackend::new(opts);
        let mut app = App::new(move || -> Box<dyn CodecBackend> { Box::new(backend) }, ConfigStore::in_memory());
        app.path_alias.push((base, "/home/anna".to_string()));
        if let Some(model) = std::env::var_os("TURBONACRITH_MODEL_DIR") {
            app.path_alias.push((PathBuf::from(model), "/home/anna/.cache/turbonacrith/smollm2-135m".to_string()));
        }
        app.config.theme = if dark { ThemeChoice::Dark } else { ThemeChoice::Light };
        let mut gui = Gui::new(app);
        gui.manual_clock = true;
        let harness = Harness::builder().with_size(SIZE).with_pixels_per_point(1.0).with_theme(if dark { egui::Theme::Dark } else { egui::Theme::Light }).wgpu().build_eframe(move |_cc| gui);
        let mut rig = Rig { harness, mock, dir, t: 100.0 };
        rig.until("devices", |app| app.devices_known);
        rig
    }

    pub fn app(&mut self) -> &mut App {
        &mut self.harness.state_mut().app
    }

    /// The device's speed is already known (as after the first run): 6 KB/s.
    pub fn with_known_speed(mut self) -> Rig {
        let dev = self.app().current_device().cloned().expect("a device");
        self.app().config.set_speed(Calibration { device_key: dev.key(), device_label: dev.label(), compress_bps: 6000.0, compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0, tokens_per_sec: 1654.0, setup_secs: 3.0, measured_unix: tn_gui::config::unix_now(), app_version: tn_gui::APP_VERSION.to_string() });
        self
    }

    /// Move the app's clock by `secs` and let it look at the worker.
    pub fn tick(&mut self, secs: f64) {
        self.t += secs;
        let t = self.t;
        self.app().tick(t);
    }

    /// Tick (real time passes for the worker thread) until `done`, at most 20 s.
    pub fn until(&mut self, what: &str, done: impl Fn(&App) -> bool) {
        let start = std::time::Instant::now();
        loop {
            self.tick(0.01);
            if done(self.app()) {
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "timed out waiting for: {what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Draw a few frames (layouts settle over two) without letting animations run on.
    pub fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.harness.step();
        }
    }

    /// Render the window and save it as `docs/screenshots/<name>.png`.
    pub fn shot(&mut self, name: &str) -> PathBuf {
        self.frames(3);
        let image = self.harness.render().expect("render");
        let dir = shots_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.png"));
        image.save(&path).expect("save the screenshot");
        path
    }

    pub fn text_file(&self, name: &str, bytes: usize) -> PathBuf {
        let p = self.dir.join(name);
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(&p, sample_text(bytes)).unwrap();
        p
    }

    pub fn binary_file(&self, name: &str, bytes: usize) -> PathBuf {
        let p = self.dir.join(name);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let data: Vec<u8> = (0..bytes)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect();
        std::fs::write(&p, data).unwrap();
        p
    }

    /// A stand-in `.tnc` file as the simulated backend writes them.
    pub fn mock_tnc(&self, name: &str, original: u64, stored: usize, entries: &[(&str, u64)]) -> PathBuf {
        let p = self.dir.join(name);
        let list: Vec<serde_json::Value> = entries.iter().map(|(path, size)| serde_json::json!([if path.ends_with('/') { "d" } else { "f" }, path.trim_end_matches('/'), size, 1_796_000_000i64])).collect();
        let mut data = MOCK_MAGIC.to_vec();
        data.extend_from_slice(format!("{}\n", serde_json::json!({"original": original, "text_fraction": 1.0, "streams": 32, "entries": list})).as_bytes());
        data.resize(stored.max(data.len()), b'.');
        std::fs::write(&p, data).unwrap();
        p
    }

    pub fn id_of(&mut self, path: &Path) -> u64 {
        self.app().files.iter().find(|f| f.path == path).expect("in the list").id
    }
}

pub fn shots_dir() -> PathBuf {
    std::env::var_os("TURBONACRITH_SHOTS_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/screenshots"))
}
