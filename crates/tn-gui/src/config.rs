//! Settings and the speed cache, stored as JSON in the per-user configuration folder
//! (`~/.config/turbonacrith` on Linux, `~/Library/Application Support/turbonacrith` on macOS,
//! `%APPDATA%\turbonacrith\config` on Windows), or in `$TURBONACRITH_CONFIG_DIR` if set.

use crate::backend::Calibration;
use crate::device::DeviceChoice;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const CONFIG_DIR_ENV: &str = "TURBONACRITH_CONFIG_DIR";
pub const MODEL_DIR_ENV: &str = "TURBONACRITH_MODEL_DIR";
pub const FILE_NAME: &str = "gui.json";
pub const DEFAULT_STREAMS: usize = tn_codec::RECOMMENDED_STREAMS;
pub const MAX_STREAMS: usize = 256;
/// Choices offered in Settings.
pub const STREAM_CHOICES: [usize; 6] = [1, 4, 8, 16, 32, 64];
/// A cached speed older than this is measured again (drivers and app versions change).
pub const CALIBRATION_MAX_AGE_SECS: u64 = 90 * 24 * 3600;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ThemeChoice {
    /// follow the system setting
    #[default]
    System,
    Light,
    Dark,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OutputChoice {
    /// next to each input file
    #[default]
    SameFolder,
    Folder(PathBuf),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// streams per block for new files
    pub streams: usize,
    pub device: DeviceChoice,
    /// folder with the language model; `None` = environment variable, else the app's own cache
    pub model_dir: Option<PathBuf>,
    pub theme: ThemeChoice,
    pub output: OutputChoice,
    /// after compressing, extract the result again and compare before keeping it
    pub verify_after_compress: bool,
    /// show technical details (tokens per second, engine name) in the progress and device panels
    pub show_details: bool,
    /// compressing several things at once: one `.tnc` with everything (true) or one each
    pub pack_together: bool,
    /// measured speed per device
    pub speeds: Vec<Calibration>,
    /// the file list shows hidden files (dot-files; Windows: hidden and system files)
    pub show_hidden: bool,
    /// the device list shows graphics APIs that are not verified yet (DirectX 12 next to Vulkan)
    pub show_experimental_backends: bool,
    /// the folder the window showed last (where it opens next time)
    pub last_folder: Option<PathBuf>,
    /// recent extraction destinations, newest first
    pub recent_destinations: Vec<PathBuf>,
    /// order of the file list
    pub sort: crate::browse::SortKey,
    pub sort_ascending: bool,
    /// the device panel at the right is shown
    pub show_device_panel: bool,
    /// archives keep modification times and permissions
    pub store_metadata: bool,
}

/// Most destinations remembered.
pub const MAX_RECENT: usize = 10;

impl Default for Config {
    fn default() -> Self {
        Config {
            streams: DEFAULT_STREAMS,
            device: DeviceChoice::Auto,
            model_dir: None,
            theme: ThemeChoice::System,
            output: OutputChoice::SameFolder,
            verify_after_compress: false,
            show_details: false,
            pack_together: true,
            speeds: Vec::new(),
            show_hidden: false,
            show_experimental_backends: false,
            last_folder: None,
            recent_destinations: Vec::new(),
            sort: crate::browse::SortKey::Name,
            sort_ascending: true,
            show_device_panel: true,
            store_metadata: true,
        }
    }
}

pub fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl Config {
    /// Bring loaded values into their valid ranges.
    pub fn sanitize(&mut self) {
        self.streams = self.streams.clamp(1, MAX_STREAMS);
        if let Some(d) = &self.model_dir {
            if d.as_os_str().is_empty() {
                self.model_dir = None;
            }
        }
        if let OutputChoice::Folder(p) = &self.output {
            if p.as_os_str().is_empty() {
                self.output = OutputChoice::SameFolder;
            }
        }
        self.speeds.retain(|c| c.compress_bps.is_finite() && c.compress_bps > 0.0);
    }

    /// The model folder to use: Settings first, then `$TURBONACRITH_MODEL_DIR`. `None` lets the
    /// runtime use its own cache folder (and download the model there on first use).
    pub fn effective_model_dir(&self) -> Option<PathBuf> {
        self.model_dir.clone().or_else(|| std::env::var_os(MODEL_DIR_ENV).filter(|v| !v.is_empty()).map(PathBuf::from))
    }

    /// The cached speed of a device, if it is still good to use.
    pub fn speed_for(&self, device_key: &str, now_unix: u64) -> Option<&Calibration> {
        self.speeds.iter().find(|c| c.device_key == device_key && c.app_version == crate::APP_VERSION && now_unix.saturating_sub(c.measured_unix) <= CALIBRATION_MAX_AGE_SECS)
    }

    pub fn speed_for_mut(&mut self, device_key: &str) -> Option<&mut Calibration> {
        self.speeds.iter_mut().find(|c| c.device_key == device_key)
    }

    /// Put a destination at the top of the recent list.
    pub fn remember_destination(&mut self, dir: &Path) {
        self.recent_destinations.retain(|d| d != dir);
        self.recent_destinations.insert(0, dir.to_path_buf());
        self.recent_destinations.truncate(MAX_RECENT);
    }

    /// Store a measurement, replacing an older one of the same device.
    pub fn set_speed(&mut self, cal: Calibration) {
        self.speeds.retain(|c| c.device_key != cal.device_key);
        self.speeds.push(cal);
    }
}

/// Where the config file lives. `None`: no usable location (settings then last for the session only).
pub fn config_dir() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(CONFIG_DIR_ENV).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    directories::ProjectDirs::from("", "", "turbonacrith").map(|d| d.config_dir().to_path_buf())
}

/// Loads and saves the config file.
#[derive(Clone, Debug)]
pub struct ConfigStore {
    path: Option<PathBuf>,
}

impl ConfigStore {
    /// The standard location (see the module documentation).
    pub fn standard() -> ConfigStore {
        ConfigStore { path: config_dir().map(|d| d.join(FILE_NAME)) }
    }
    pub fn at(dir: &Path) -> ConfigStore {
        ConfigStore { path: Some(dir.join(FILE_NAME)) }
    }
    /// Nothing is read or written (tests, screenshots).
    pub fn in_memory() -> ConfigStore {
        ConfigStore { path: None }
    }
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// The stored config; defaults when there is none. A file that cannot be understood is
    /// kept as `gui.json.bad` and replaced by defaults, and the reason is returned.
    pub fn load(&self) -> (Config, Option<String>) {
        let Some(path) = &self.path else { return (Config::default(), None) };
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Config::default(), None),
            Err(e) => return (Config::default(), Some(format!("could not read {}: {e}", path.display()))),
        };
        match serde_json::from_str::<Config>(&text) {
            Ok(mut c) => {
                c.sanitize();
                (c, None)
            }
            Err(e) => {
                let bad = path.with_extension("json.bad");
                let _ = std::fs::rename(path, &bad);
                (Config::default(), Some(format!("the settings file could not be understood ({e}); it was set aside as {} and the defaults are used", bad.display())))
            }
        }
    }

    /// Write via a temporary file, so a crash never leaves half a config.
    pub fn save(&self, config: &Config) -> Result<(), String> {
        let Some(path) = &self.path else { return Ok(()) };
        let dir = path.parent().ok_or("the settings path has no folder")?;
        std::fs::create_dir_all(dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
        let text = serde_json::to_string_pretty(config).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("could not write {}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cal(key: &str, age: u64, version: &str) -> Calibration {
        Calibration { device_key: key.into(), device_label: key.into(), compress_bps: 6000.0, compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0, tokens_per_sec: 1650.0, setup_secs: 5.0, measured_unix: 100_000_000 - age, app_version: version.into() }
    }

    #[test]
    fn round_trip_and_defaults() {
        let dir = crate::testutil::temp_dir("config-roundtrip");
        let store = ConfigStore::at(&dir);
        let (c, warn) = store.load();
        assert_eq!(c, Config::default());
        assert!(warn.is_none());
        assert_eq!(c.streams, 32);
        let mut c = Config { streams: 8, device: DeviceChoice::Gpu("NVIDIA GeForce RTX 5060".into()), model_dir: Some("/models/x".into()), theme: ThemeChoice::Dark, output: OutputChoice::Folder("/out".into()), verify_after_compress: true, show_details: true, pack_together: false, show_hidden: true, last_folder: Some("/home/anna".into()), ..Config::default() };
        for i in 0..12 {
            c.remember_destination(Path::new(&format!("/out/{i}")));
        }
        c.remember_destination(Path::new("/out/3"));
        assert_eq!(c.recent_destinations.len(), MAX_RECENT);
        assert_eq!(c.recent_destinations[0], PathBuf::from("/out/3"));
        assert_eq!(c.recent_destinations[1], PathBuf::from("/out/11"));
        c.set_speed(cal("gpu|a|Vulkan", 0, crate::APP_VERSION));
        store.save(&c).unwrap();
        assert!(dir.join(FILE_NAME).is_file());
        assert!(!dir.join("gui.json.tmp").exists());
        let (back, warn) = store.load();
        assert!(warn.is_none());
        assert_eq!(back, c);
    }

    #[test]
    fn unknown_and_missing_fields_are_tolerated() {
        let dir = crate::testutil::temp_dir("config-fields");
        std::fs::write(dir.join(FILE_NAME), r#"{"streams": 100000, "theme": "Light", "from_a_newer_version": 1}"#).unwrap();
        let (c, warn) = ConfigStore::at(&dir).load();
        assert!(warn.is_none(), "{warn:?}");
        assert_eq!(c.streams, MAX_STREAMS); // clamped
        assert_eq!(c.theme, ThemeChoice::Light);
        assert_eq!(c.device, DeviceChoice::Auto);
    }

    #[test]
    fn broken_file_is_set_aside() {
        let dir = crate::testutil::temp_dir("config-broken");
        std::fs::write(dir.join(FILE_NAME), "{ this is not json").unwrap();
        let (c, warn) = ConfigStore::at(&dir).load();
        assert_eq!(c, Config::default());
        assert!(warn.unwrap().contains("set aside"));
        assert!(dir.join("gui.json.bad").is_file());
        assert!(!dir.join(FILE_NAME).exists());
    }

    #[test]
    fn speed_cache_rules() {
        let mut c = Config::default();
        c.set_speed(cal("gpu|a|Vulkan", 10, crate::APP_VERSION));
        c.set_speed(cal("cpu|16 threads", CALIBRATION_MAX_AGE_SECS + 1, crate::APP_VERSION));
        c.set_speed(cal("gpu|b|Metal", 10, "0.0.0-older"));
        assert!(c.speed_for("gpu|a|Vulkan", 100_000_000).is_some());
        assert!(c.speed_for("cpu|16 threads", 100_000_000).is_none(), "too old");
        assert!(c.speed_for("gpu|b|Metal", 100_000_000).is_none(), "measured by another version");
        assert!(c.speed_for("gpu|zzz", 100_000_000).is_none());
        // a new measurement replaces the old one
        let mut again = cal("gpu|a|Vulkan", 0, crate::APP_VERSION);
        again.compress_bps = 9000.0;
        c.set_speed(again);
        assert_eq!(c.speeds.iter().filter(|s| s.device_key == "gpu|a|Vulkan").count(), 1);
        assert_eq!(c.speed_for("gpu|a|Vulkan", 100_000_000).unwrap().compress_bps, 9000.0);
    }

    #[test]
    fn env_override_sets_the_folder() {
        // scripts/gui-test.sh sets TURBONACRITH_CONFIG_DIR; nothing may land in $HOME
        if let Some(v) = std::env::var_os(CONFIG_DIR_ENV) {
            assert_eq!(config_dir().unwrap(), PathBuf::from(v));
        }
        assert!(ConfigStore::in_memory().path().is_none());
        assert!(ConfigStore::in_memory().save(&Config::default()).is_ok());
    }
}
