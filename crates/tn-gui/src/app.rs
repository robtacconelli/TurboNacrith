//! The application state and everything a button does. No drawing here: `ui` reads this
//! state and calls these methods, and tests drive it directly with a clock value.

use crate::backend::{Calibration, CodecBackend, EntryType, JobSpec, Live, ModelStatus, Op, Phase, TncInfo};
use crate::browse::{self, Item, ItemKind};
use crate::config::{Config, ConfigStore};
use crate::device::{self, DeviceChoice, DeviceInfo, NoSystemGpuStats, SystemGpuSample, SystemGpuStats};
use crate::errors::{ErrorKind, UserError};
use crate::estimate::{self, Load};
use crate::explorer::{Explorer, NavKind};
use crate::files;
use crate::jobs::{After, JobQueue, JobState};
use crate::location::{self, Location, Resolved};
use crate::picker::Picker;
use crate::shell::{self, Shell, SystemShell, TrashError};
use crate::worker::{Command, Event, MakeBackend, Waker, Worker};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What to do when something with the same name is already there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exists {
    /// list what is in the way before starting, and ask
    Ask,
    Replace,
    /// leave the existing file alone and do not write this one (extracting)
    Skip,
    /// write the new one under a free name, `book (2).txt`
    KeepBoth,
}

impl Exists {
    pub fn label(self) -> &'static str {
        match self {
            Exists::Ask => "Ask me first",
            Exists::Replace => "Replace the existing file",
            Exists::Skip => "Skip it (keep the existing file)",
            Exists::KeepBoth => "Keep both (give the new one a new name)",
        }
    }
}

/// One input of a planned run: a file or folder to compress, or a `.tnc` file to extract
/// or test.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanItem {
    pub id: u64,
    pub name: String,
    pub input: PathBuf,
    /// compress: a folder (it makes an archive). Extract / test: the `.tnc` is an archive.
    pub archive: bool,
    /// files inside
    pub files: u64,
    /// bytes that are already compressed (photos, videos, zip files): they will not shrink
    pub packed_bytes: u64,
    /// bytes of the original (extract: of what is chosen)
    pub bytes: u64,
    pub text_fraction: f32,
    pub streams: u64,
    /// still being looked at (in the background)
    pub scanning: bool,
    /// this item cannot be done (unreadable, damaged); it is skipped and the reason shown
    pub problem: Option<UserError>,
    /// extract / test: what the file holds
    pub info: Option<Box<TncInfo>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PlanEstimate {
    /// the device's speed is being measured right now
    Measuring,
    /// `upto`: when the estimate is uncertain (small input, first extraction on this
    /// device), the time it may take at most; shown as a range
    Known { secs: f64, upto: Option<f64>, calibration: Calibration },
    /// no estimate possible; the text says why
    Unknown(String),
}

/// What the user is about to start: the dialog's choices, and an honest time estimate.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub op: Op,
    pub items: Vec<PlanItem>,
    pub device: Option<DeviceInfo>,
    pub estimate: PlanEstimate,
    pub model: ModelStatus,
    pub streams: usize,
    pub verify: bool,
    /// compress: everything into one `.tnc` file instead of one per item
    pub together: bool,
    /// why `together` is not on offer (two items with the same name)
    pub together_blocked: Option<String>,
    /// compress: the name of the `.tnc` file (one item, or all together)
    pub name: String,
    /// the destination folder, as typed
    pub dest: String,
    /// compress: store modification times and permissions
    pub metadata: bool,
    pub on_exists: Exists,
    /// extract: into a new folder named after the archive
    pub own_folder: bool,
    /// extract: open the destination when finished
    pub open_after: bool,
    /// extract from inside an archive: the chosen entries (empty = everything) and the
    /// archive folder they are chosen in
    pub select: Vec<String>,
    pub base: String,
    /// what is in the way (filled when Start is pressed with "Ask me first")
    pub conflicts: Vec<PathBuf>,
    /// start as soon as the files have been looked at ("Extract here": no dialog)
    pub auto_start: bool,
    /// folders shown under another name (see `App::path_alias`): `dest` is typed as shown
    pub alias: Vec<(PathBuf, String)>,
}

impl Plan {
    pub fn can_choose_together(&self) -> bool {
        self.op == Op::Compress && self.runnable().count() > 1
    }
    pub fn is_together(&self) -> bool {
        self.can_choose_together() && self.together && self.together_blocked.is_none()
    }
    /// The name field means something (one output file).
    pub fn has_name(&self) -> bool {
        self.op == Op::Compress && (self.runnable().count() <= 1 || self.is_together())
    }
    pub fn files(&self) -> u64 {
        self.runnable().map(|i| i.files).sum()
    }
    pub fn packed_bytes(&self) -> u64 {
        self.runnable().map(|i| i.packed_bytes.min(i.bytes)).sum()
    }
    /// Most of what is about to be compressed cannot get noticeably smaller.
    pub fn mostly_packed(&self) -> bool {
        self.op == Op::Compress && self.total_bytes() > 0 && self.packed_bytes() * 2 > self.total_bytes()
    }
    pub fn runnable(&self) -> impl Iterator<Item = &PlanItem> {
        self.items.iter().filter(|i| i.problem.is_none())
    }
    pub fn scanning(&self) -> bool {
        self.items.iter().any(|i| i.scanning)
    }
    pub fn total_bytes(&self) -> u64 {
        self.runnable().map(|i| i.bytes).sum()
    }
    pub fn text_bytes(&self) -> u64 {
        self.runnable().map(|i| (i.bytes as f64 * i.text_fraction as f64) as u64).sum()
    }
    fn loads(&self) -> Vec<Load> {
        self.runnable().map(|i| Load { bytes: i.bytes, text_fraction: i.text_fraction, streams: i.streams }).collect()
    }
    /// The destination folder (relative to `base`, the folder of the first input).
    pub fn dest_dir(&self) -> PathBuf {
        let mut t = location::normalize(&self.dest, cfg!(windows)).unwrap_or_default();
        for (prefix, shown) in &self.alias {
            // compared in the same normalized form (on Windows "/home/anna" becomes "\\home\\anna")
            let shown = location::normalize(shown, cfg!(windows)).unwrap_or_default();
            if let Some(rest) = t.strip_prefix(shown.as_str()) {
                if rest.is_empty() || rest.starts_with(std::path::MAIN_SEPARATOR) {
                    t = format!("{}{rest}", prefix.to_string_lossy());
                    break;
                }
            }
        }
        let p = PathBuf::from(&t);
        if p.is_relative() {
            self.items.first().and_then(|i| i.input.parent()).map(|d| d.join(&p)).unwrap_or(p)
        } else {
            p
        }
    }
    /// Compress: the `.tnc` file that one item, or everything together, becomes.
    pub fn named_output(&self) -> PathBuf {
        let mut n = self.name.trim().to_string();
        if !browse::has_tnc_extension(&n) {
            n.push_str(".tnc");
        }
        self.dest_dir().join(n)
    }
    /// Compress, one `.tnc` per item: where item `i` goes.
    pub fn item_output(&self, i: &PlanItem) -> PathBuf {
        if self.has_name() {
            return self.named_output();
        }
        self.dest_dir().join(format!("{}.{}", i.name, files::EXT))
    }
    /// Extract: the folder an archive's entries go below, or the file a single-file `.tnc`
    /// becomes.
    pub fn extract_target(&self, i: &PlanItem) -> PathBuf {
        let dest = self.dest_dir();
        if !i.archive {
            let fname = i.input.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            return dest.join(browse::single_name(&fname));
        }
        if self.own_folder {
            dest.join(archive_folder_name(&i.input))
        } else {
            dest
        }
    }
    /// The outputs of a compression, one per job.
    pub fn outputs(&self) -> Vec<PathBuf> {
        if self.has_name() {
            vec![self.named_output()]
        } else {
            self.runnable().map(|i| self.item_output(i)).collect()
        }
    }
    /// Why Start cannot be pressed (`None`: it can).
    pub fn blocked(&self) -> Option<String> {
        if self.scanning() {
            return Some("Looking at the files…".into());
        }
        if self.runnable().count() == 0 {
            return Some("There is nothing that can be done.".into());
        }
        if self.op != Op::Test {
            let t = self.dest.trim();
            if t.is_empty() {
                return Some("Choose where the result goes.".into());
            }
            let d = self.dest_dir();
            if d.exists() && !d.is_dir() {
                return Some("The destination is a file, not a folder.".into());
            }
        }
        if self.has_name() {
            let n = self.name.trim();
            if let Some(why) = shell::name_problem(n) {
                return Some(why.to_string());
            }
        }
        None
    }
}

/// "notes.tnc" -> "notes"; "book.txt.tnc" -> "book.txt".
pub fn archive_folder_name(tnc: &Path) -> String {
    let n = tnc.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    if browse::has_tnc_extension(&n) {
        n[..n.len() - 4].to_string()
    } else {
        format!("{n} (extracted)")
    }
}

/// The name compressing several things together suggests: the folder they are in.
pub fn together_name(inputs: &[PathBuf]) -> String {
    let parent = inputs.first().and_then(|p| p.parent());
    let common = parent.filter(|par| inputs.iter().all(|p| p.parent() == Some(*par)));
    let stem = common.and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()).filter(|n| !n.is_empty());
    format!("{}.{}", stem.unwrap_or_else(|| "Archive".to_string()), files::EXT)
}

#[derive(Clone, Debug, PartialEq)]
pub enum InfoState {
    Loading,
    Loaded(Box<TncInfo>),
    Failed(UserError),
}

/// Facts about an item that is not a `.tnc` file (or an entry inside one).
#[derive(Clone, Debug, PartialEq)]
pub struct Props {
    pub name: String,
    /// where it is (a folder on disk, or `notes.tnc › letters`)
    pub place: String,
    pub kind: String,
    pub size: Option<u64>,
    pub modified: Option<i64>,
    pub target: Option<String>,
    /// for entries of an archive: the archive
    pub archive: Option<PathBuf>,
}

/// The window that is open on top of the main view.
#[derive(Clone, Debug, PartialEq)]
pub enum Dialog {
    None,
    Settings,
    About,
    /// contents of a `.tnc` file
    Info { path: PathBuf, state: InfoState },
    Properties(Box<Props>),
    /// "Add to archive", "Extraction path and options", "Test": choices and the time estimate
    Confirm(Box<Plan>),
    /// some outputs exist: what to do
    Conflict(Box<Plan>),
    /// "Move 3 items to the Trash?"
    Delete { paths: Vec<PathBuf> },
    /// the trash could not be used: delete for good?
    DeletePermanently { paths: Vec<PathBuf>, reason: String },
    Rename { path: PathBuf, name: String, error: Option<String> },
    NewFolder { dir: PathBuf, name: String, error: Option<String> },
    Error(Box<UserError>),
}

/// A measurement of the current device that is under way.
struct Measuring {
    live: Arc<Live>,
    started: f64,
    /// last time something visibly moved (phase, bytes, download)
    moved: f64,
    last: (Phase, u64, u64),
    /// Cancel was asked at this time: if the worker has not answered within
    /// [`ABANDON_SECS`], it is stuck and is replaced
    cancelled_at: Option<f64>,
}

/// Seconds a cancelled measurement may take to stop before its thread is given up on.
pub const ABANDON_SECS: f64 = 2.0;

/// Seconds without any progress after which a measurement is called stuck.
pub const STALL_SECS: f64 = 60.0;

struct PendingNav {
    seq: u64,
    location: Location,
    how: NavKind,
    select: Vec<String>,
}

type FileStamp = (u64, Option<std::time::SystemTime>);

fn stamp(path: &Path) -> FileStamp {
    std::fs::metadata(path).map(|m| (m.len(), m.modified().ok())).unwrap_or((0, None))
}

pub struct App {
    pub config: Config,
    store: ConfigStore,
    worker: Worker,
    pub picker: Option<Box<dyn Picker>>,
    pub shell: Arc<dyn Shell>,
    /// folders shown under another name (screenshots and demos: a scratch folder as "Documents")
    pub path_alias: Vec<(PathBuf, String)>,
    pub gpu_stats: Box<dyn SystemGpuStats>,
    /// the last system-wide reading for the device in use (None: not available)
    pub gpu_sample: Option<SystemGpuSample>,

    pub explorer: Explorer,
    nav_seq: u64,
    pending_nav: Option<PendingNav>,

    pub queue: JobQueue,
    /// devices found (empty until the worker has answered)
    pub devices: Vec<DeviceInfo>,
    pub devices_known: bool,
    measuring: Option<Measuring>,
    /// key of the device whose model is loaded right now (measured or used last in this
    /// session): its estimates are not charged the loading time again
    warm_device: Option<String>,
    pub dialog: Dialog,
    /// a short message in the status bar, and the clock value until which it stays
    pub notice: Option<(String, f64)>,
    /// the clock, seconds (set by `tick`)
    pub now: f64,
    /// files being dragged over the window (drawn as a drop target)
    pub hovering_files: bool,
    model_status: Option<ModelStatus>,
    /// what `.tnc` files hold, read in the background: path, (size, time) when read,
    /// full check or not, the answer
    inspected: Vec<(PathBuf, FileStamp, bool, Result<TncInfo, UserError>)>,
    inspecting: BTreeSet<(PathBuf, bool)>,
    next_item_id: u64,
    /// text for the clipboard (the window puts it there)
    pub clipboard: Option<String>,
    /// the window should put the keyboard into the address bar
    pub focus_address: bool,
    /// files extracted to look at them ("View"): removed when the app ends
    view_dir: PathBuf,
    views: u64,
}

impl App {
    /// `make_backend` builds the compressor on the worker thread (again after a restart).
    pub fn new(make_backend: impl Fn() -> Box<dyn CodecBackend> + Send + Sync + 'static, store: ConfigStore) -> App {
        let (config, warning) = store.load();
        let make: MakeBackend = Arc::new(make_backend);
        let worker = Worker::spawn(make);
        worker.send(Command::ListDevices);
        let start = config.last_folder.clone().filter(|p| p.is_dir()).or_else(location::home).map(Location::Dir).unwrap_or(Location::Dir(PathBuf::from("/")));
        let mut explorer = Explorer::new(start);
        explorer.show_hidden = config.show_hidden;
        explorer.sort = config.sort;
        explorer.ascending = config.sort_ascending;
        // one folder per App (the tests run several Apps in one process, and each removes its own at the end)
        static APPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = APPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let view_dir = std::env::temp_dir().join(format!("turbonacrith-view-{}-{n}", std::process::id()));
        let mut app = App {
            config,
            store,
            worker,
            picker: None,
            shell: Arc::new(SystemShell),
            path_alias: Vec::new(),
            gpu_stats: Box::new(NoSystemGpuStats),
            gpu_sample: None,
            explorer,
            nav_seq: 0,
            pending_nav: None,
            queue: JobQueue::new(),
            devices: Vec::new(),
            devices_known: false,
            measuring: None,
            warm_device: None,
            dialog: Dialog::None,
            notice: None,
            now: 0.0,
            hovering_files: false,
            model_status: None,
            inspected: Vec::new(),
            inspecting: BTreeSet::new(),
            next_item_id: 0,
            clipboard: None,
            focus_address: false,
            view_dir,
            views: 0,
        };
        if let Some(w) = warning {
            app.say(&w, 12.0);
        }
        app
    }

    /// Wake the UI whenever the worker has news.
    pub fn set_waker(&self, w: Waker) {
        self.worker.set_waker(w);
    }

    pub fn is_simulated(&self) -> bool {
        self.worker.is_simulated()
    }

    pub fn backend_name(&self) -> &'static str {
        self.worker.backend_name()
    }

    pub fn config_path(&self) -> Option<&Path> {
        self.store.path()
    }

    /// How often the worker thread was given up on (a measurement stuck in a driver).
    pub fn worker_restarts(&self) -> u64 {
        self.worker.restarts
    }

    // ---- small helpers --------------------------------------------------------------------

    pub fn say(&mut self, text: &str, secs: f64) {
        self.notice = Some((text.to_string(), self.now + secs));
    }

    pub fn save_config(&mut self) {
        if let Err(e) = self.store.save(&self.config) {
            self.say(&format!("Settings could not be saved: {e}"), 10.0);
        }
    }

    /// The device jobs will run on (after resolving "Automatic").
    pub fn current_device(&self) -> Option<&DeviceInfo> {
        device::resolve(&self.config.device, &self.devices)
    }

    /// The cached speed of the current device.
    pub fn current_speed(&self) -> Option<&Calibration> {
        let key = self.current_device()?.key();
        self.config.speed_for(&key, crate::config::unix_now())
    }

    /// A device is being measured (and the user has not cancelled it).
    pub fn is_calibrating(&self) -> bool {
        self.measuring.as_ref().is_some_and(|m| m.cancelled_at.is_none())
    }

    /// Seconds the current measurement has been going.
    pub fn calibration_secs(&self) -> Option<f64> {
        self.measuring.as_ref().filter(|m| m.cancelled_at.is_none()).map(|m| self.now - m.started)
    }

    /// The measurement has shown no progress for [`STALL_SECS`].
    pub fn calibration_stalled(&self) -> bool {
        self.measuring.as_ref().is_some_and(|m| m.cancelled_at.is_none() && self.now - m.moved >= STALL_SECS)
    }

    /// A measurement ended (answered, or given up on): a dialog waiting for an estimate
    /// gets one, or a new measurement for the device now chosen.
    fn measurement_over(&mut self) {
        if let Dialog::Confirm(plan) = &self.dialog {
            if plan.estimate == PlanEstimate::Measuring {
                self.plan_changed();
            }
        }
    }

    pub fn model_status(&mut self) -> ModelStatus {
        if self.model_status.is_none() {
            self.model_status = Some(self.worker.model_status(self.config.effective_model_dir().as_deref()));
        }
        self.model_status.clone().unwrap()
    }

    fn forget_model_status(&mut self) {
        self.model_status = None;
    }

    /// A path as the windows show it (see `path_alias`).
    pub fn show_path(&self, path: &Path) -> String {
        for (prefix, shown) in &self.path_alias {
            if let Ok(rest) = path.strip_prefix(prefix) {
                if rest.as_os_str().is_empty() {
                    return shown.clone();
                }
                // a Unix-style name ("/home/anna") keeps '/' on every system
                let rest = rest.to_string_lossy();
                return if shown.starts_with('/') { format!("{}/{}", shown.trim_end_matches('/'), rest.replace('\\', "/")) } else { Path::new(shown).join(&*rest).to_string_lossy().to_string() };
            }
        }
        path.to_string_lossy().to_string()
    }

    /// The address bar's text for a location (with `path_alias`).
    pub fn show_location(&self, loc: &Location) -> String {
        match loc {
            Location::Drives => loc.address(),
            Location::Dir(p) => self.show_path(p),
            Location::Archive { file, inner } => {
                let mut s = self.show_path(file);
                if !inner.is_empty() {
                    s.push(std::path::MAIN_SEPARATOR);
                    s.push_str(&inner.replace('/', std::path::MAIN_SEPARATOR_STR));
                }
                s
            }
        }
    }

    /// Undo `path_alias` for something typed into the address bar.
    fn unalias(&self, text: &str) -> String {
        for (prefix, shown) in &self.path_alias {
            if let Some(rest) = text.strip_prefix(shown.as_str()) {
                if rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\') {
                    return format!("{}{rest}", prefix.to_string_lossy());
                }
            }
        }
        text.to_string()
    }

    fn next_id(&mut self) -> u64 {
        self.next_item_id += 1;
        self.next_item_id
    }

    // ---- browsing ---------------------------------------------------------------------------

    /// Start in `path`: a folder, a `.tnc` file (inside it), or a file (its folder, with
    /// it selected). Used for the command line.
    pub fn start_at(&mut self, path: &Path) {
        let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        if path.is_dir() {
            self.navigate(Location::Dir(path), NavKind::New, Vec::new());
        } else if path.is_file() && location::is_tnc_file(&path) {
            self.navigate(Location::archive(&path, ""), NavKind::New, Vec::new());
        } else if path.is_file() {
            let name = path.file_name().map(|n| n.to_string_lossy().to_string()).into_iter().collect();
            self.navigate(Location::Dir(path.parent().unwrap_or(Path::new("/")).to_path_buf()), NavKind::New, name);
        } else {
            self.say(&format!("{} was not found", path.display()), 8.0);
            self.refresh();
        }
    }

    /// Show the start folder (from the settings, else home).
    pub fn open_start_folder(&mut self) {
        let loc = self.explorer.location.clone();
        self.navigate(loc, NavKind::New, Vec::new());
    }

    /// Go to `loc`. The list keeps showing the old place until the new one has been read.
    pub fn navigate(&mut self, loc: Location, how: NavKind, select: Vec<String>) {
        self.nav_seq += 1;
        let seq = self.nav_seq;
        match &loc {
            Location::Drives => self.worker.list(seq, None),
            Location::Dir(p) => self.worker.list(seq, Some(p)),
            Location::Archive { file, inner } => {
                if let Some(Ok(info)) = self.inside(file, false).cloned() {
                    let items = browse::list_archive(&info, file, inner);
                    if !inner.is_empty() && items.is_empty() && !info.entries.iter().any(|e| e.path == *inner) {
                        self.say(&format!("There is no folder \"{inner}\" in this file"), 6.0);
                        return;
                    }
                    self.pending_nav = None;
                    self.show_listing(loc, items, how, &select);
                    return;
                }
                self.look_inside(file, false);
            }
        }
        self.explorer.loading = Some(loc.clone());
        self.pending_nav = Some(PendingNav { seq, location: loc, how, select });
    }

    fn show_listing(&mut self, loc: Location, items: Vec<Item>, how: NavKind, select: &[String]) {
        self.explorer.set_listing(loc, items, how, select);
        self.reset_address();
    }

    /// The address bar shows the current place again (Escape, a failed Enter).
    pub fn reset_address(&mut self) {
        self.explorer.address = self.show_location(&self.explorer.location);
    }

    pub fn refresh(&mut self) {
        let loc = self.explorer.location.clone();
        if let Location::Archive { file, .. } = &loc {
            // read the file again (it may have been replaced)
            self.inspected.retain(|(p, ..)| p != file);
        }
        self.navigate(loc, NavKind::Refresh, Vec::new());
    }

    /// Refresh and select these names.
    fn refresh_selecting(&mut self, names: Vec<String>) {
        let loc = self.explorer.location.clone();
        self.navigate(loc, NavKind::Refresh, names);
    }

    pub fn go_up(&mut self) {
        let loc = self.explorer.location.clone();
        if let Some(parent) = loc.parent() {
            let name = loc.leaf_name().into_iter().collect();
            self.navigate(parent, NavKind::New, name);
        }
    }

    pub fn can_go_up(&self) -> bool {
        self.explorer.location.parent().is_some()
    }

    pub fn go_back(&mut self) {
        if let Some(loc) = self.explorer.back.last().cloned() {
            let name = self.explorer.location.leaf_name().into_iter().collect();
            self.navigate(loc, NavKind::Back, name);
        }
    }

    pub fn go_forward(&mut self) {
        if let Some(loc) = self.explorer.forward.last().cloned() {
            self.navigate(loc, NavKind::Forward, Vec::new());
        }
    }

    /// Enter in the address bar.
    pub fn go_to_address(&mut self) {
        let text = self.unalias(&self.explorer.address.clone());
        let current = self.explorer.location.disk_folder().map(|p| p.to_path_buf());
        match location::resolve(&text, current.as_deref(), location::home().as_deref()) {
            Resolved::Go(loc) => self.navigate(loc, NavKind::New, Vec::new()),
            Resolved::File(f) => {
                let name = f.file_name().map(|n| n.to_string_lossy().to_string()).into_iter().collect();
                if let Some(dir) = f.parent() {
                    self.navigate(Location::Dir(dir.to_path_buf()), NavKind::New, name);
                }
            }
            Resolved::NotFound(what) => {
                self.say(&if what.is_empty() { "Type a folder to go to".to_string() } else { format!("Nothing was found at {what}") }, 6.0);
                self.reset_address();
            }
        }
    }

    pub fn set_show_hidden(&mut self, show: bool) {
        self.explorer.set_show_hidden(show);
        self.config.show_hidden = show;
        self.save_config();
    }

    pub fn sort_by(&mut self, key: browse::SortKey) {
        self.explorer.sort_by(key);
        self.config.sort = self.explorer.sort;
        self.config.sort_ascending = self.explorer.ascending;
    }

    /// The archive the list is inside of, if any.
    pub fn current_archive(&self) -> Option<(&Path, &str)> {
        match &self.explorer.location {
            Location::Archive { file, inner } => Some((file, inner)),
            _ => None,
        }
    }

    /// What the current archive holds (when the list is inside one).
    pub fn current_archive_info(&self) -> Option<&TncInfo> {
        let (file, _) = self.current_archive()?;
        self.inspected.iter().find(|(p, _, full, _)| p == file && !*full).and_then(|(_, _, _, r)| r.as_ref().ok())
    }

    /// Double-click or Enter on a row: a folder opens, a `.tnc` file opens like a folder,
    /// anything else opens in its default program (inside an archive: extracted to a
    /// temporary folder first).
    pub fn open_row(&mut self, row: usize) {
        let Some(it) = self.explorer.item_at(row).cloned() else { return };
        if let Some((file, _)) = self.current_archive() {
            let file = file.to_path_buf();
            if it.kind == ItemKind::Folder {
                self.navigate(Location::archive(&file, &it.inner), NavKind::New, Vec::new());
            } else if it.kind == ItemKind::File {
                self.view_entry(&file, &it);
            } else {
                self.say("Links inside an archive cannot be opened; extract them instead", 6.0);
            }
            return;
        }
        match it.kind {
            ItemKind::Folder | ItemKind::Drive | ItemKind::Link { to_folder: true } => self.navigate(Location::Dir(it.path.clone()), NavKind::New, Vec::new()),
            _ if it.tnc && location::is_tnc_file(&it.path) => self.navigate(Location::archive(&it.path, ""), NavKind::New, Vec::new()),
            _ => self.open_with_system(&it.path),
        }
    }

    /// "Open with default program" (a `.tnc` too: handed to the system as it is).
    pub fn open_row_with_system(&mut self, row: usize) {
        let Some(it) = self.explorer.item_at(row).cloned() else { return };
        if let Some((file, _)) = self.current_archive() {
            let file = file.to_path_buf();
            if it.kind == ItemKind::File {
                self.view_entry(&file, &it);
            }
            return;
        }
        self.open_with_system(&it.path);
    }

    fn open_with_system(&mut self, path: &Path) {
        if let Err(e) = self.shell.open(path) {
            self.dialog = Dialog::Error(Box::new(UserError::new(ErrorKind::Other, "This file could not be opened", format!("The system has no program for {} or could not start it.", self.show_path(path)), Some("Choose a program for this kind of file in the system's settings."), e)));
        }
    }

    /// Show the selected item (or the current folder) in the system's file manager.
    pub fn reveal_selection(&mut self) {
        let target = match self.current_archive() {
            Some((file, _)) => Some(file.to_path_buf()),
            None => self.explorer.selected_items().next().map(|i| i.path.clone()).or_else(|| self.explorer.location.disk_folder().map(|p| p.to_path_buf())),
        };
        if let Some(t) = target {
            if let Err(e) = self.shell.reveal(&t) {
                self.say(&format!("The file manager could not be opened: {e}"), 8.0);
            }
        }
    }

    /// The paths of the selection (inside an archive: as shown in the address bar).
    pub fn copy_paths(&mut self) {
        let lines: Vec<String> = match self.current_archive() {
            Some((file, _)) => {
                let file = file.to_path_buf();
                self.explorer.selected_items().map(|i| self.show_location(&Location::archive(&file, &i.inner))).collect()
            }
            None => self.explorer.selected_items().map(|i| i.path.to_string_lossy().to_string()).collect(),
        };
        let lines = if lines.is_empty() { vec![self.show_location(&self.explorer.location)] } else { lines };
        let n = lines.len();
        self.clipboard = Some(lines.join("\n"));
        self.say(&if n == 1 { "Path copied".to_string() } else { format!("{n} paths copied") }, 4.0);
    }

    /// Files and folders dropped on the window: one `.tnc` file opens; anything else is
    /// offered for compressing.
    pub fn drop_paths(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        if paths.len() == 1 && paths[0].is_file() && location::is_tnc_file(&paths[0]) {
            self.navigate(Location::archive(&paths[0], ""), NavKind::New, Vec::new());
        } else {
            self.request_compress(paths.to_vec());
        }
    }

    // ---- the selection as targets -------------------------------------------------------------

    /// Selected items on disk.
    pub fn selected_paths(&self) -> Vec<PathBuf> {
        if self.current_archive().is_some() {
            return Vec::new();
        }
        self.explorer.selected_items().filter(|i| i.kind != ItemKind::Drive).map(|i| i.path.clone()).collect()
    }

    fn selected_tnc(&self) -> Vec<PathBuf> {
        if let Some((file, _)) = self.current_archive() {
            return vec![file.to_path_buf()];
        }
        self.explorer.selected_items().filter(|i| i.tnc).map(|i| i.path.clone()).collect()
    }

    pub fn can_compress(&self) -> bool {
        !self.selected_paths().is_empty()
    }
    pub fn can_extract(&self) -> bool {
        !self.selected_tnc().is_empty()
    }
    pub fn can_delete(&self) -> bool {
        !self.selected_paths().is_empty()
    }
    pub fn can_rename(&self) -> bool {
        self.current_archive().is_none() && self.explorer.selected_count() == 1 && self.explorer.selected_items().all(|i| i.kind != ItemKind::Drive)
    }

    /// The toolbar's Add: compress the selection.
    pub fn compress_selection(&mut self) {
        let paths = self.selected_paths();
        if paths.is_empty() {
            let what = if self.current_archive().is_some() { "Files inside a .tnc file cannot be added to another one: extract them first" } else { "Select the files or folders to compress first" };
            self.say(what, 6.0);
            return;
        }
        self.request_compress(paths);
    }

    /// The toolbar's Extract: the selected `.tnc` files, or (inside one) the selected
    /// entries, or all of it when nothing is selected.
    pub fn extract_selection(&mut self) {
        if let Some((file, inner)) = self.current_archive() {
            let (file, inner) = (file.to_path_buf(), inner.to_string());
            let select: Vec<String> = self.explorer.selected_items().map(|i| i.inner.clone()).collect();
            let base = if select.is_empty() { String::new() } else { inner };
            self.request_extract(vec![file], select, base);
            return;
        }
        let tnc = self.selected_tnc();
        if tnc.is_empty() {
            self.say("Select a TurboNacrith file (.tnc) to extract", 6.0);
            return;
        }
        self.request_extract(tnc, Vec::new(), String::new());
    }

    /// "Extract here": into the folder the archive is in, without the dialog (a folder of
    /// its own when the archive holds several things; asks only if something is in the way).
    pub fn extract_here(&mut self) {
        self.extract_selection();
        if let Dialog::Confirm(plan) = &mut self.dialog {
            plan.auto_start = true;
        }
        self.maybe_auto_start();
    }

    fn maybe_auto_start(&mut self) {
        if let Dialog::Confirm(plan) = &self.dialog {
            if plan.auto_start && !plan.scanning() {
                if plan.blocked().is_some() {
                    // show the dialog with the reason
                    if let Dialog::Confirm(p) = &mut self.dialog {
                        p.auto_start = false;
                    }
                    return;
                }
                self.confirm_start();
            }
        }
    }

    pub fn test_selection(&mut self) {
        let tnc = self.selected_tnc();
        if tnc.is_empty() {
            self.say("Select a TurboNacrith file (.tnc) to test", 6.0);
            return;
        }
        self.request_test(tnc);
    }

    /// Info / Properties of the selection (the first selected item), or of the archive the
    /// list is in.
    pub fn info_selection(&mut self) {
        let it = self.explorer.selected_items().next().cloned().or_else(|| self.explorer.cursor.map(|c| self.explorer.items[c].clone()));
        if let Some((file, inner)) = self.current_archive() {
            let file = file.to_path_buf();
            match it {
                Some(it) => {
                    let place = format!("{} / {}", file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), inner.replace('/', " / "));
                    self.dialog = Dialog::Properties(Box::new(Props { name: it.name.clone(), place: place.trim_end_matches(" / ").to_string(), kind: it.type_label.clone(), size: it.size, modified: it.modified, target: it.target.clone(), archive: Some(file) }));
                }
                None => self.open_info(&file),
            }
            return;
        }
        match it {
            Some(it) if it.tnc => self.open_info(&it.path),
            Some(it) => {
                self.dialog = Dialog::Properties(Box::new(Props {
                    name: it.name.clone(),
                    place: it.path.parent().map(|p| self.show_path(p)).unwrap_or_default(),
                    kind: it.type_label.clone(),
                    size: it.size,
                    modified: it.modified,
                    target: it.target.clone(),
                    archive: None,
                }))
            }
            None => self.say("Select something to see its properties", 5.0),
        }
    }

    /// The contents of a `.tnc` file, every checksum read.
    pub fn open_info(&mut self, path: &Path) {
        let path = path.to_path_buf();
        self.dialog = match self.inside(&path, true).cloned() {
            Some(Ok(info)) => Dialog::Info { path, state: InfoState::Loaded(Box::new(info)) },
            Some(Err(e)) => Dialog::Info { path, state: InfoState::Failed(e) },
            None => {
                self.look_inside(&path, true);
                Dialog::Info { path, state: InfoState::Loading }
            }
        };
    }

    // ---- files: delete, rename, new folder ----------------------------------------------------

    pub fn delete_selection(&mut self) {
        let paths = self.selected_paths();
        if paths.is_empty() {
            let what = if self.current_archive().is_some() { "A .tnc file cannot be changed: extract it, change the files, and compress them again" } else { "Select what to delete first" };
            self.say(what, 6.0);
            return;
        }
        self.dialog = Dialog::Delete { paths };
    }

    /// "Move to Trash" in the confirmation.
    pub fn confirm_delete(&mut self) {
        let Dialog::Delete { paths } = std::mem::replace(&mut self.dialog, Dialog::None) else { return };
        self.worker.trash(self.shell.clone(), paths);
    }

    /// "Delete permanently" after the trash failed.
    pub fn confirm_delete_permanently(&mut self) {
        let Dialog::DeletePermanently { paths, .. } = std::mem::replace(&mut self.dialog, Dialog::None) else { return };
        match shell::delete_permanently(&paths) {
            Ok(()) => self.say(&format!("Deleted {}", items_words(paths.len())), 5.0),
            Err(e) => self.dialog = Dialog::Error(Box::new(UserError::new(ErrorKind::Other, "Not everything could be deleted", e.clone(), Some("The file may be open in another program, or you may not have permission to change this folder."), e))),
        }
        self.refresh();
    }

    pub fn start_rename(&mut self) {
        if !self.can_rename() {
            return;
        }
        if let Some(it) = self.explorer.selected_items().next() {
            self.dialog = Dialog::Rename { path: it.path.clone(), name: it.name.clone(), error: None };
        }
    }

    pub fn confirm_rename(&mut self) {
        let Dialog::Rename { path, name, .. } = self.dialog.clone() else { return };
        let fail = |app: &mut App, why: String| app.dialog = Dialog::Rename { path: path.clone(), name: name.clone(), error: Some(why) };
        let new_name = name.trim().to_string();
        if let Some(why) = shell::name_problem(&new_name) {
            return fail(self, why.to_string());
        }
        let target = path.with_file_name(&new_name);
        if target == path {
            self.dialog = Dialog::None;
            return;
        }
        // a change of case only is fine on a case-insensitive disk: it is the same file
        let same_file = path.file_name().map(|n| n.to_string_lossy().to_lowercase()) == Some(new_name.to_lowercase());
        if std::fs::symlink_metadata(&target).is_ok() && !same_file {
            return fail(self, format!("There is already something called \"{new_name}\" here."));
        }
        match std::fs::rename(&path, &target) {
            Ok(()) => {
                self.dialog = Dialog::None;
                self.refresh_selecting(vec![new_name]);
            }
            Err(e) => fail(self, format!("It could not be renamed: {e}")),
        }
    }

    pub fn start_new_folder(&mut self) {
        let Some(dir) = (match &self.explorer.location {
            Location::Dir(p) => Some(p.clone()),
            _ => None,
        }) else {
            self.say("A folder can only be made in a folder on the disk", 5.0);
            return;
        };
        let name = files::unique_path(&dir.join("New folder"), &|_| false).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "New folder".into());
        self.dialog = Dialog::NewFolder { dir, name, error: None };
    }

    pub fn confirm_new_folder(&mut self) {
        let Dialog::NewFolder { dir, name, .. } = self.dialog.clone() else { return };
        let new_name = name.trim().to_string();
        let fail = |app: &mut App, why: String| app.dialog = Dialog::NewFolder { dir: dir.clone(), name: name.clone(), error: Some(why) };
        if let Some(why) = shell::name_problem(&new_name) {
            return fail(self, why.to_string());
        }
        match std::fs::create_dir(dir.join(&new_name)) {
            Ok(()) => {
                self.dialog = Dialog::None;
                self.refresh_selecting(vec![new_name]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => fail(self, format!("There is already something called \"{new_name}\" here.")),
            Err(e) => fail(self, format!("The folder could not be made: {e}")),
        }
    }

    // ---- planning a run ---------------------------------------------------------------------

    fn base_plan(&mut self, op: Op, items: Vec<PlanItem>) -> Plan {
        self.forget_model_status();
        Plan {
            op,
            items,
            device: self.current_device().cloned(),
            estimate: PlanEstimate::Measuring,
            model: self.model_status(),
            streams: self.config.streams,
            verify: op == Op::Compress && self.config.verify_after_compress,
            together: self.config.pack_together,
            together_blocked: None,
            name: String::new(),
            dest: String::new(),
            metadata: self.config.store_metadata,
            on_exists: Exists::Ask,
            own_folder: true,
            open_after: false,
            select: Vec::new(),
            base: String::new(),
            conflicts: Vec::new(),
            auto_start: false,
            alias: self.path_alias.clone(),
        }
    }

    /// "Add to archive" for these files and folders.
    pub fn request_compress(&mut self, paths: Vec<PathBuf>) {
        let mut items = Vec::new();
        for p in paths.iter().filter(|p| p.extension().is_none_or(|e| e != "part")) {
            let id = self.next_id();
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.to_string_lossy().to_string());
            let dir = p.is_dir();
            items.push(PlanItem { id, name, input: p.clone(), archive: dir, files: if dir { 0 } else { 1 }, packed_bytes: 0, bytes: std::fs::metadata(p).map(|m| if dir { 0 } else { m.len() }).unwrap_or(0), text_fraction: 0.0, streams: 1, scanning: true, problem: None, info: None });
            self.worker.scan(id, p);
        }
        if items.is_empty() {
            return;
        }
        let mut plan = self.base_plan(Op::Compress, items);
        let mut names = BTreeSet::new();
        plan.together_blocked = paths.iter().filter_map(|p| p.file_name()).find(|n| !names.insert(n.to_os_string())).map(|n| format!("Two of these are both named \"{}\", so they cannot go into one file together.", n.to_string_lossy()));
        plan.name = if plan.items.len() == 1 { format!("{}.{}", plan.items[0].name, files::EXT) } else { together_name(&paths) };
        plan.dest = paths[0].parent().map(|p| self.show_path(p)).unwrap_or_default();
        self.fill_estimate(&mut plan);
        self.dialog = Dialog::Confirm(Box::new(plan));
    }

    /// "Extraction path and options" for these `.tnc` files (`select`/`base`: entries
    /// chosen inside one of them).
    pub fn request_extract(&mut self, tnc: Vec<PathBuf>, select: Vec<String>, base: String) {
        let items = self.tnc_items(&tnc);
        let mut plan = self.base_plan(Op::Extract, items);
        plan.select = select;
        plan.base = base;
        // the archive's own folder (recent destinations are one click away)
        plan.dest = tnc[0].parent().map(|p| self.show_path(p)).unwrap_or_default();
        self.settle_tnc_items(&mut plan);
        plan.own_folder = plan.select.is_empty() && plan.items.iter().any(|i| i.info.as_ref().is_some_and(|inf| inf.archive && files::top_level(inf.entries.iter().map(|e| e.path.as_str())).len() > 1));
        self.fill_estimate(&mut plan);
        self.dialog = Dialog::Confirm(Box::new(plan));
    }

    pub fn request_test(&mut self, tnc: Vec<PathBuf>) {
        let items = self.tnc_items(&tnc);
        let mut plan = self.base_plan(Op::Test, items);
        self.settle_tnc_items(&mut plan);
        self.fill_estimate(&mut plan);
        self.dialog = Dialog::Confirm(Box::new(plan));
    }

    fn tnc_items(&mut self, tnc: &[PathBuf]) -> Vec<PlanItem> {
        let mut items = Vec::new();
        for p in tnc {
            let id = self.next_id();
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            items.push(PlanItem { id, name, input: p.clone(), archive: false, files: 1, packed_bytes: 0, bytes: 0, text_fraction: 1.0, streams: 1, scanning: true, problem: None, info: None });
            self.look_inside(p, false);
        }
        items
    }

    /// Fill the items of an extract / test plan from what is known about their files.
    fn settle_tnc_items(&self, plan: &mut Plan) {
        let (select, base) = (plan.select.clone(), plan.base.clone());
        for item in plan.items.iter_mut().filter(|i| i.scanning) {
            let Some(r) = self.inside(&item.input, false) else { continue };
            item.scanning = false;
            match r {
                Ok(info) => {
                    let original = info.body.as_ref().map(|b| b.original_bytes).or(info.original_bytes).unwrap_or(0);
                    let text = info.body.as_ref().map(|b| b.text_bytes).unwrap_or(original);
                    item.text_fraction = if original > 0 { text as f32 / original as f32 } else { 0.0 };
                    item.streams = info.body.as_ref().map(|b| b.streams.max(1)).unwrap_or(1);
                    item.archive = info.archive;
                    item.bytes = original;
                    item.files = if info.archive { info.entries.iter().filter(|e| e.kind == EntryType::File).count() as u64 } else { 1 };
                    if info.archive && plan.op == Op::Extract && (!select.is_empty() || !base.is_empty()) {
                        // only what is chosen
                        match tn_codec::archive::select_entries(&as_table(&info.entries), &select, &base) {
                            Ok(sel) => {
                                item.bytes = sel.ranges.iter().map(|r| r.end - r.start).sum();
                                item.files = sel.entries.iter().filter(|e| e.kind == tn_codec::container::EntryKind::File).count() as u64;
                            }
                            Err(e) => item.problem = Some(UserError::other(format!("{e:#}"))),
                        }
                    }
                    if let (Some(p), None) = (&info.problem, &info.body) {
                        // the structure is broken: nothing can be extracted
                        if plan.op == Op::Extract {
                            item.problem = Some(p.clone());
                        }
                    }
                    item.info = Some(Box::new(info.clone()));
                }
                Err(e) => item.problem = Some(e.clone()),
            }
        }
    }

    /// A choice in the dialog changed: work out the estimate again.
    pub fn plan_changed(&mut self) {
        if let Dialog::Confirm(plan) = &self.dialog {
            let mut plan = plan.clone();
            if plan.op == Op::Compress {
                for i in plan.items.iter_mut() {
                    i.streams = estimate::expected_streams((i.bytes as f64 * i.text_fraction as f64) as u64, plan.streams);
                }
            }
            plan.device = self.current_device().cloned();
            self.fill_estimate(&mut plan);
            self.dialog = Dialog::Confirm(plan);
        }
    }

    /// What a `.tnc` file holds, if it has been read since it last changed.
    fn inside(&self, path: &Path, full: bool) -> Option<&Result<TncInfo, UserError>> {
        let now = stamp(path);
        self.inspected.iter().find(|(p, at, f, _)| p == path && *at == now && (*f || !full) && (*f == full || full)).map(|(.., r)| r)
    }

    /// Read a `.tnc` file in the background (no model involved).
    fn look_inside(&mut self, path: &Path, full: bool) {
        if self.inside(path, full).is_none() && self.inspecting.insert((path.to_path_buf(), full)) {
            self.worker.inspect(path, full);
        }
    }

    /// Put the time estimate into a plan; start measuring the device if its speed is unknown.
    fn fill_estimate(&mut self, plan: &mut Plan) {
        if plan.scanning() {
            plan.estimate = PlanEstimate::Unknown("Looking at the files…".into());
            return;
        }
        let Some(dev) = plan.device.clone() else {
            plan.estimate = PlanEstimate::Unknown("No device was found to run on".to_string());
            return;
        };
        if plan.text_bytes() == 0 {
            // no language model involved: quick, whatever the device
            let cal = Calibration { device_key: dev.key(), device_label: dev.label(), compress_bps: 1.0, compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0, tokens_per_sec: 0.0, setup_secs: 0.0, measured_unix: 0, app_version: String::new() };
            let secs = match plan.op {
                Op::Compress => estimate::compress_secs(&plan.loads(), &cal, false, dev.kind.is_gpu()),
                Op::Extract | Op::Test => estimate::extract_secs(&plan.loads(), &cal, dev.kind.is_gpu()),
            };
            plan.estimate = PlanEstimate::Known { secs, upto: None, calibration: cal };
            return;
        }
        if self.config.speed_for(&dev.key(), crate::config::unix_now()).is_some() {
            self.fill_estimate_from_cache(plan);
            return;
        }
        if self.measuring.is_some() {
            // (a stopped one that is still letting go: measured afterwards, see `measurement_over`)
            plan.estimate = if self.is_calibrating() || plan.estimate == PlanEstimate::Measuring { PlanEstimate::Measuring } else { plan.estimate.clone() };
        } else if self.queue.has_active() {
            plan.estimate = PlanEstimate::Unknown("The speed of this device has not been measured yet, and it is busy right now. The time will show once the job is running.".to_string());
        } else if !plan.model.installed && !plan.model.can_download {
            plan.estimate = PlanEstimate::Unknown("The language model was not found, so the speed cannot be measured.".to_string());
        } else {
            plan.estimate = PlanEstimate::Measuring;
            self.start_calibration();
        }
    }

    fn fill_estimate_from_cache(&mut self, plan: &mut Plan) {
        let Some(dev) = plan.device.clone() else { return };
        match self.config.speed_for(&dev.key(), crate::config::unix_now()).cloned() {
            Some(cal) => {
                let gpu = dev.kind.is_gpu();
                // the model stays loaded after a measurement or a job on this device
                let timing = if self.warm_device.as_deref() == Some(cal.device_key.as_str()) { estimate::warmed(&cal) } else { cal.clone() };
                let secs = match plan.op {
                    Op::Compress => estimate::compress_secs(&plan.loads(), &timing, plan.verify, gpu),
                    Op::Extract | Op::Test => estimate::extract_secs(&plan.loads(), &timing, gpu),
                };
                let up = estimate::uncertainty(&plan.loads(), &cal, plan.op != Op::Compress || plan.verify);
                plan.estimate = PlanEstimate::Known { secs, upto: (up > 1.0).then_some(secs * up), calibration: cal };
            }
            None => plan.estimate = PlanEstimate::Unknown("The speed of this device could not be measured.".to_string()),
        }
    }

    /// Measure the current device (about a second of work after the model is loaded).
    pub fn start_calibration(&mut self) {
        if self.measuring.is_some() || self.queue.has_active() || !self.devices_known {
            return;
        }
        let live = Live::new();
        self.worker.send(Command::Calibrate { device: self.config.device.clone(), model_dir: self.config.effective_model_dir(), live: live.clone() });
        self.measuring = Some(Measuring { live, started: self.now, moved: self.now, last: (Phase::Waiting, 0, 0), cancelled_at: None });
    }

    /// Stop measuring. A measurement can be stuck inside a graphics driver where nothing can
    /// interrupt it: if the worker has not stopped within [`ABANDON_SECS`], its thread (and
    /// the engine in it) is given up on and a fresh one takes over. No job starts meanwhile.
    pub fn cancel_calibration(&mut self) {
        let now = self.now;
        if let Some(m) = self.measuring.as_mut().filter(|m| m.cancelled_at.is_none()) {
            m.live.request_cancel();
            m.cancelled_at = Some(now);
            if let Dialog::Confirm(plan) = &mut self.dialog {
                if plan.estimate == PlanEstimate::Measuring {
                    plan.estimate = PlanEstimate::Unknown("Measuring was stopped. Choose another device, or start anyway: the time will show once the job is running.".into());
                }
            }
        }
    }

    /// Give up on a cancelled measurement that does not stop.
    fn abandon_stuck_measurement(&mut self) {
        let stuck = self.measuring.as_ref().and_then(|m| m.cancelled_at).is_some_and(|t| self.now - t >= ABANDON_SECS);
        if stuck {
            self.measuring = None;
            self.worker.restart();
            self.devices_known = false;
            self.say("The device did not respond, so TurboNacrith stopped waiting for it", 10.0);
            self.measurement_over();
        }
    }

    /// "Use another device" while measuring: stop, switch, and measure that one (once the
    /// stopped measurement has let go of the worker).
    pub fn use_device_instead(&mut self, choice: DeviceChoice) {
        self.cancel_calibration();
        self.set_device(choice);
        if let Dialog::Confirm(plan) = &mut self.dialog {
            plan.estimate = PlanEstimate::Measuring;
        }
        if self.measuring.is_none() {
            self.plan_changed();
        }
    }

    /// What the calibration is doing (for the "measuring" line).
    pub fn calibration_snapshot(&self) -> Option<crate::backend::LiveSnapshot> {
        self.measuring.as_ref().map(|m| m.live.snapshot())
    }

    /// "Start" in the dialog.
    pub fn confirm_start(&mut self) {
        let Dialog::Confirm(plan) = self.dialog.clone() else { return };
        if plan.blocked().is_some() {
            return;
        }
        let mut plan = *plan;
        if plan.op != Op::Test {
            plan.conflicts = self.conflicts_of(&plan);
            if !plan.conflicts.is_empty() && plan.on_exists == Exists::Ask {
                self.dialog = Dialog::Conflict(Box::new(plan));
                return;
            }
        }
        self.dialog = Dialog::None;
        let how = plan.on_exists;
        self.enqueue(plan, how);
    }

    /// "One file with everything" or "one file each".
    pub fn set_together(&mut self, together: bool) {
        if let Dialog::Confirm(plan) = &mut self.dialog {
            plan.together = together;
        }
        if self.config.pack_together != together {
            self.config.pack_together = together;
            self.save_config();
        }
    }

    /// The answer to "these already exist".
    pub fn resolve_conflict(&mut self, how: Exists) {
        let Dialog::Conflict(plan) = std::mem::replace(&mut self.dialog, Dialog::None) else { return };
        self.enqueue(*plan, how);
    }

    /// Back from "these already exist" to the dialog.
    pub fn conflict_back(&mut self) {
        if let Dialog::Conflict(plan) = std::mem::replace(&mut self.dialog, Dialog::None) {
            self.dialog = Dialog::Confirm(plan);
        }
    }

    /// Close whatever window is open. Leaving the dialog also stops a speed measurement.
    pub fn close_dialog(&mut self) {
        if matches!(self.dialog, Dialog::Confirm(_)) && self.measuring.is_some() {
            self.cancel_calibration();
        }
        self.dialog = Dialog::None;
    }

    /// The archive entries a plan item extracts, as (path in the archive, path made relative)
    /// pairs. Everything when nothing was chosen.
    fn chosen_entries(plan: &Plan, item: &PlanItem) -> Vec<(String, tn_codec::container::Entry)> {
        let Some(info) = &item.info else { return Vec::new() };
        let table = as_table(&info.entries);
        let Ok(sel) = tn_codec::archive::select_entries(&table, &plan.select, &plan.base) else { return Vec::new() };
        let base = plan.base.trim_matches('/');
        sel.entries.into_iter().map(|e| (if base.is_empty() { e.path.clone() } else { format!("{base}/{}", e.path) }, e)).collect()
    }

    /// What is in the way of a plan (files that exist, outputs other jobs will write).
    pub fn conflicts_of(&self, plan: &Plan) -> Vec<PathBuf> {
        let taken = |p: &Path| std::fs::symlink_metadata(p).is_ok() || self.queue.output_taken(p);
        match plan.op {
            Op::Compress => plan.outputs().into_iter().filter(|p| taken(p)).collect(),
            Op::Extract => {
                let mut out = Vec::new();
                for item in plan.runnable() {
                    let target = plan.extract_target(item);
                    if item.archive {
                        for (_, e) in Self::chosen_entries(plan, item) {
                            if e.kind != tn_codec::container::EntryKind::Dir && taken(&target.join(&e.path)) {
                                out.push(target.join(&e.path));
                            }
                        }
                    } else if taken(&target) {
                        out.push(target);
                    }
                }
                out
            }
            Op::Test => Vec::new(),
        }
    }

    fn job_spec(&self, op: Op, inputs: Vec<PathBuf>, output: PathBuf, result: PathBuf, archive: bool, plan: &Plan) -> JobSpec {
        JobSpec {
            id: 0,
            op,
            inputs,
            output,
            result,
            archive,
            overwrite: false,
            device: self.config.device.clone(),
            streams: plan.streams,
            verify: plan.verify,
            model_dir: self.config.effective_model_dir(),
            select: Vec::new(),
            base: String::new(),
            rename_existing: false,
            no_metadata: !plan.metadata,
        }
    }

    fn enqueue(&mut self, plan: Plan, how: Exists) {
        let per_byte = match &plan.estimate {
            PlanEstimate::Known { secs, .. } if plan.total_bytes() > 0 => Some(*secs / plan.total_bytes() as f64),
            _ => None,
        };
        let mut count = 0;
        let q_taken = |q: &JobQueue, p: &Path| q.output_taken(p);
        let dest = plan.dest_dir();
        match plan.op {
            Op::Compress => {
                let groups: Vec<(Vec<&PlanItem>, PathBuf)> = if plan.has_name() { vec![(plan.runnable().collect(), plan.named_output())] } else { plan.runnable().map(|i| (vec![i], plan.item_output(i))).collect() };
                for (items, mut output) in groups {
                    let exists = std::fs::symlink_metadata(&output).is_ok() || self.queue.output_taken(&output);
                    let mut overwrite = false;
                    if exists {
                        match how {
                            Exists::Replace if !self.queue.output_taken(&output) => overwrite = true,
                            Exists::Skip => continue,
                            _ => {
                                let q = &self.queue;
                                output = files::unique_path(&output, &|p: &Path| q_taken(q, p));
                            }
                        }
                    }
                    if let Err(e) = std::fs::create_dir_all(&dest) {
                        self.dialog = Dialog::Error(Box::new(UserError::from_anyhow(&anyhow::Error::from(e).context(format!("cannot create {}", dest.display())), false)));
                        return;
                    }
                    let inputs: Vec<PathBuf> = items.iter().map(|i| i.input.clone()).collect();
                    let bytes: u64 = items.iter().map(|i| i.bytes).sum();
                    let archive = items.len() > 1 || items.iter().any(|i| i.archive);
                    let name = if items.len() == 1 { items[0].name.clone() } else { format!("{} items into {}", items.len(), output.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()) };
                    let mut spec = self.job_spec(Op::Compress, inputs, output.clone(), output.clone(), archive, &plan);
                    spec.overwrite = overwrite;
                    let after = After { select_in: output.parent().map(|d| (d.to_path_buf(), output.file_name().map(|n| n.to_string_lossy().to_string()).into_iter().collect())), ..Default::default() };
                    self.queue.push_after(&name, bytes, spec, per_byte.map(|s| s * bytes as f64), after);
                    count += 1;
                }
            }
            Op::Extract => {
                for item in plan.runnable() {
                    let target = plan.extract_target(item);
                    let mut spec = self.job_spec(Op::Extract, vec![item.input.clone()], target.clone(), target.clone(), item.archive, &plan);
                    let shown: Vec<String>;
                    if item.archive {
                        spec.select = plan.select.clone();
                        spec.base = plan.base.clone();
                        let chosen = Self::chosen_entries(&plan, item);
                        let clash: Vec<&(String, tn_codec::container::Entry)> = chosen.iter().filter(|(_, e)| e.kind != tn_codec::container::EntryKind::Dir && std::fs::symlink_metadata(target.join(&e.path)).is_ok()).collect();
                        if !clash.is_empty() {
                            match how {
                                Exists::Replace => spec.overwrite = true,
                                Exists::KeepBoth | Exists::Ask => spec.rename_existing = true,
                                Exists::Skip => {
                                    // only the files that are not in the way
                                    let free: Vec<String> = chosen.iter().filter(|(_, e)| e.kind == tn_codec::container::EntryKind::File && std::fs::symlink_metadata(target.join(&e.path)).is_err()).map(|(full, _)| full.clone()).collect();
                                    if free.is_empty() {
                                        self.say(&format!("Nothing extracted from {}: every file is already there", item.name), 8.0);
                                        continue;
                                    }
                                    spec.select = free;
                                }
                            }
                        }
                        shown = files::top_level(chosen.iter().map(|(_, e)| e.path.as_str()));
                    } else {
                        let mut out = target.clone();
                        if std::fs::symlink_metadata(&out).is_ok() || self.queue.output_taken(&out) {
                            match how {
                                Exists::Replace if !self.queue.output_taken(&out) => spec.overwrite = true,
                                Exists::Skip => continue,
                                _ => {
                                    let q = &self.queue;
                                    out = files::unique_path(&out, &|p: &Path| q_taken(q, p));
                                }
                            }
                        }
                        spec.output = out.clone();
                        spec.result = out.clone();
                        shown = out.file_name().map(|n| n.to_string_lossy().to_string()).into_iter().collect();
                    }
                    // the list shows the results afterwards: in the destination, or the new folder
                    let select_in = if item.archive && plan.own_folder { target.parent().map(|d| (d.to_path_buf(), vec![archive_folder_name(&item.input)])) } else if item.archive { Some((target.clone(), shown)) } else { spec.result.parent().map(|d| (d.to_path_buf(), shown)) };
                    let after = After { select_in, open: plan.open_after.then(|| if item.archive { target.clone() } else { dest.clone() }), view: false };
                    self.queue.push_after(&item.name, item.bytes, spec, per_byte.map(|s| s * item.bytes as f64), after);
                    count += 1;
                }
                self.config.remember_destination(&dest);
                self.save_config();
            }
            Op::Test => {
                for item in plan.runnable() {
                    let spec = self.job_spec(Op::Test, vec![item.input.clone()], item.input.clone(), item.input.clone(), item.archive, &plan);
                    self.queue.push_after(&item.name, item.bytes, spec, per_byte.map(|s| s * item.bytes as f64), After::default());
                    count += 1;
                }
            }
        }
        if count > 0 {
            self.say(&format!("{count} {} started", if count == 1 { "job" } else { "jobs" }), 4.0);
        }
        self.pump();
    }

    /// Open a file that is inside an archive: extract it to a temporary folder (with
    /// progress), then hand it to its default program. Removed when the app ends.
    pub fn view_entry(&mut self, file: &Path, it: &Item) {
        let Some(Ok(info)) = self.inside(file, false).cloned() else { return };
        self.views += 1;
        let dir = self.view_dir.join(self.views.to_string());
        let plan = self.base_plan(Op::Extract, Vec::new());
        let mut spec = self.job_spec(Op::Extract, vec![file.to_path_buf()], dir.clone(), dir.join(&it.name), info.archive, &plan);
        if info.archive {
            spec.select = vec![it.inner.clone()];
            spec.base = it.inner.rsplit_once('/').map(|(a, _)| a.to_string()).unwrap_or_default();
        } else {
            spec.output = dir.join(&it.name);
        }
        let after = After { select_in: None, open: Some(dir.join(&it.name)), view: true };
        self.queue.push_after(&format!("{} (to look at it)", it.name), it.size.unwrap_or(0), spec, None, after);
        self.say(&format!("Extracting {} to open it…", it.name), 5.0);
        self.pump();
    }

    // ---- running ------------------------------------------------------------------------------

    pub fn cancel_job(&mut self, id: u64) {
        self.queue.cancel(id, self.now);
    }

    pub fn cancel_all(&mut self) {
        self.queue.cancel_all(self.now);
    }

    pub fn clear_finished_jobs(&mut self) {
        self.queue.clear_finished();
    }

    /// Advance the app: collect worker events, read the running job, start the next one.
    /// `now` is a clock in seconds that only needs to move forward.
    pub fn tick(&mut self, now: f64) {
        self.now = now;
        if self.notice.as_ref().is_some_and(|(_, until)| now >= *until) {
            self.notice = None;
        }
        for ev in self.worker.poll() {
            self.handle(ev);
        }
        self.abandon_stuck_measurement();
        if let Some(m) = &mut self.measuring {
            let s = m.live.snapshot();
            let at = (s.phase, s.done_bytes, s.download_done);
            if at != m.last {
                m.last = at;
                m.moved = now;
            }
        }
        self.pump();
    }

    fn pump(&mut self) {
        self.queue.observe(self.now);
        if self.measuring.is_none() {
            if let Some((spec, live)) = self.queue.start_next(self.now) {
                self.worker.send(Command::Run { spec, live });
                self.queue.observe(self.now);
            }
        }
        if let Some(name) = self.queue.running().and_then(|j| j.snap.device.as_ref()).filter(|d| d.kind.is_gpu()).map(|d| d.name.clone()) {
            self.gpu_sample = self.gpu_stats.sample(&name);
        } else {
            self.gpu_sample = None;
        }
    }

    fn handle(&mut self, ev: Event) {
        match ev {
            Event::Devices(list) => {
                self.devices = list;
                self.devices_known = true;
                // a choice saved in an older form (the card's name alone) becomes the entry
                // it means, so that the selector shows it as chosen
                if self.config.device != DeviceChoice::Auto && !self.devices.iter().any(|d| d.choice == self.config.device) {
                    if let Some(d) = crate::device::resolve(&self.config.device.clone(), &self.devices) {
                        let known = matches!(&self.config.device, DeviceChoice::Gpu(name) if *name == d.name);
                        self.config.device = if known { d.choice.clone() } else { DeviceChoice::Auto };
                        self.save_config();
                    }
                }
                // an experimental entry that is no longer listed: back to Automatic
                if !self.config.show_experimental_backends {
                    if let Some(d) = self.devices.iter().find(|d| d.choice == self.config.device) {
                        if device::hidden_by_default(d, &self.devices) {
                            let label = d.label();
                            self.config.device = DeviceChoice::Auto;
                            self.save_config();
                            self.say(&format!("{label} is experimental: TurboNacrith uses the Vulkan entry of this card instead (Settings can list it again)"), 12.0);
                        }
                    }
                }
                self.measurement_over();
            }
            Event::Notice(text) => self.say(&text, 15.0),
            Event::Calibrated { device, result } => {
                let was_cancelled = self.measuring.take().is_some_and(|m| m.cancelled_at.is_some());
                self.forget_model_status();
                match result {
                    Ok(cal) => {
                        self.warm_device = Some(cal.device_key.clone());
                        self.config.set_speed(cal);
                        self.save_config();
                    }
                    Err(e) if e.is_cancelled() || was_cancelled => {}
                    Err(e) => {
                        if device == self.config.device {
                            match &mut self.dialog {
                                Dialog::Confirm(plan) if plan.estimate == PlanEstimate::Measuring => {
                                    plan.estimate = PlanEstimate::Unknown(format!("The speed could not be measured: {}", e.message));
                                }
                                Dialog::Confirm(_) => {}
                                _ => self.dialog = Dialog::Error(Box::new(e)),
                            }
                        }
                    }
                }
                // a plan that was waiting for the measurement gets its estimate now
                self.measurement_over();
            }
            Event::JobFinished { id, result } => {
                self.forget_model_status();
                let op = self.queue.get(id).map(|j| j.spec.op);
                self.queue.finish(id, result, self.now);
                if let (Some(op), Some((after, state, jname))) = (op, self.queue.get(id).map(|j| (j.after.clone(), j.state.clone(), j.name.clone()))) {
                    match state {
                        JobState::Done(s) => {
                            self.learn(op, &s);
                            if let Some((dir, names)) = after.select_in {
                                if self.explorer.location == Location::Dir(dir.clone()) {
                                    self.refresh_selecting(names);
                                }
                            }
                            if let Some(p) = after.open {
                                self.open_with_system(&p);
                            }
                            if op == Op::Test {
                                self.say(&format!("{jname}: complete and undamaged"), 8.0);
                            }
                        }
                        JobState::Failed(e) if !self.queue.jobs.iter().any(|x| x.is_active()) && self.dialog == Dialog::None => {
                            // the last job of the run failed: show why (earlier failures stay on their cards)
                            self.dialog = Dialog::Error(Box::new(e));
                        }
                        _ => {}
                    }
                }
            }
            Event::Inspected { path, full, result } => {
                self.inspecting.remove(&(path.clone(), full));
                self.inspected.retain(|(p, _, f, _)| !(*p == path && *f == full));
                self.inspected.push((path.clone(), stamp(&path), full, result.clone()));
                if let Dialog::Info { path: p, state } = &mut self.dialog {
                    if *p == path && full && matches!(state, InfoState::Loading) {
                        *state = match &result {
                            Ok(info) => InfoState::Loaded(Box::new(info.clone())),
                            Err(e) => InfoState::Failed(e.clone()),
                        };
                    }
                }
                if !full {
                    // a plan waiting for it
                    if let Dialog::Confirm(plan) = &self.dialog {
                        if plan.items.iter().any(|i| i.scanning && i.input == path) {
                            let mut plan = plan.clone();
                            self.settle_tnc_items(&mut plan);
                            if plan.op == Op::Extract && plan.select.is_empty() {
                                plan.own_folder = plan.items.iter().any(|i| i.info.as_ref().is_some_and(|inf| inf.archive && files::top_level(inf.entries.iter().map(|e| e.path.as_str())).len() > 1));
                            }
                            self.fill_estimate(&mut plan);
                            self.dialog = Dialog::Confirm(plan);
                            self.maybe_auto_start();
                        }
                    }
                    // the list waiting to show its inside
                    if let Some(p) = self.pending_nav.take_if(|p| matches!(&p.location, Location::Archive { file, .. } if *file == path)) {
                        if let Location::Archive { file, inner } = &p.location {
                            {
                                match &result {
                                    Ok(info) => {
                                        let items = browse::list_archive(info, file, inner);
                                        self.show_listing(p.location.clone(), items, p.how, &p.select);
                                    }
                                    Err(e) => {
                                        self.explorer.loading = None;
                                        self.dialog = Dialog::Error(Box::new(e.clone()));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Event::Scanned { id, path, scan } => {
                if let Dialog::Confirm(plan) = &mut self.dialog {
                    if let Some(i) = plan.items.iter_mut().find(|i| i.id == id && i.input == path) {
                        i.scanning = false;
                        i.bytes = scan.size;
                        i.files = scan.files;
                        i.text_fraction = scan.text_fraction;
                        i.packed_bytes = scan.packed_bytes;
                        if let Some(p) = &scan.problem {
                            i.problem = Some(UserError::new(ErrorKind::NoPermission, "Cannot be read", format!("{} cannot be read ({p}).", i.name), None, p.clone()));
                        }
                        let streams = plan.streams;
                        i.streams = estimate::expected_streams((i.bytes as f64 * i.text_fraction as f64) as u64, streams);
                        let mut plan = plan.clone();
                        self.fill_estimate(&mut plan);
                        self.dialog = Dialog::Confirm(plan);
                    }
                }
            }
            Event::Listed { seq, path: _, result } => {
                let Some(p) = self.pending_nav.take_if(|p| p.seq == seq) else { return };
                match result {
                    Ok(items) => {
                        if let Location::Dir(d) = &p.location {
                            self.config.last_folder = Some(d.clone());
                        }
                        self.show_listing(p.location, items, p.how, &p.select);
                    }
                    Err(why) => {
                        self.explorer.loading = None;
                        self.reset_address();
                        if !self.explorer.ready {
                            // the start folder is gone: home instead
                            if let Some(h) = location::home().filter(|h| Location::Dir(h.clone()) != p.location) {
                                self.navigate(Location::Dir(h), NavKind::New, Vec::new());
                                return;
                            }
                        }
                        self.dialog = Dialog::Error(Box::new(UserError::new(ErrorKind::NoPermission, "This folder cannot be opened", why.clone(), Some("Choose another folder. If it is yours, check its permissions in the system's file manager."), why)));
                    }
                }
            }
            Event::Trashed { paths, result } => match result {
                Ok(()) => {
                    self.say(&format!("Moved {} to the Trash", items_words(paths.len())), 6.0);
                    self.refresh();
                }
                Err(e) => {
                    self.refresh();
                    self.dialog = Dialog::DeletePermanently { paths, reason: e.text().to_string() };
                    if let TrashError::Failed(_) = e {}
                }
            },
        }
    }

    /// Fold the real speed of a finished job into the cache, so the next estimate is better.
    fn learn(&mut self, op: Op, s: &crate::backend::JobSummary) {
        let Some(dev) = s.device.clone() else { return };
        let key = dev.key();
        self.warm_device = Some(key.clone());
        let compressing = op == Op::Compress;
        if self.config.speed_for_mut(&key).is_none() {
            if s.text_bytes < 16_000 || s.work_secs < 1.0 {
                return;
            }
            // no measurement yet: this job is the first one
            let bps = s.text_bytes as f64 / s.work_secs;
            let compress_bps = if compressing { bps } else { bps / estimate::extract_factor(s.streams as u64, dev.kind.is_gpu()) };
            self.config.set_speed(Calibration {
                device_key: key.clone(),
                device_label: dev.label(),
                compress_bps,
                compress_bps_start: None,
                extract_bps: None,
                extract_points: Vec::new(),
                decode_steps: Vec::new(),
                decode_steps_start: Vec::new(),
                window: 0,
                tokens_per_sec: s.tokens as f64 / s.work_secs,
                setup_secs: s.setup_secs,
                measured_unix: crate::config::unix_now(),
                app_version: crate::APP_VERSION.to_string(),
            });
        }
        if let Some(cal) = self.config.speed_for_mut(&key) {
            // the model is still loaded for the second job of a run: only a real load teaches the loading time
            let setup = if s.setup_secs > 1.0 { s.setup_secs } else { 0.0 };
            estimate::learn(cal, compressing, s.text_bytes, s.work_secs, setup, s.streams as u64, dev.kind.is_gpu());
            // extracting, testing, and the double-check after compressing show the real decode speed
            match op {
                Op::Extract | Op::Test => estimate::learn_extract(cal, s.text_bytes, s.work_secs, s.streams as u64),
                Op::Compress => estimate::learn_extract(cal, s.text_bytes, s.verify_secs, s.streams as u64),
            }
            cal.measured_unix = crate::config::unix_now();
            cal.app_version = crate::APP_VERSION.to_string();
        }
        self.save_config();
    }

    // ---- settings -----------------------------------------------------------------------------

    pub fn set_device(&mut self, choice: DeviceChoice) {
        if self.config.device != choice {
            self.config.device = choice;
            self.save_config();
        }
    }

    pub fn set_streams(&mut self, n: usize) {
        self.config.streams = n.clamp(1, crate::config::MAX_STREAMS);
        self.save_config();
    }

    pub fn set_model_dir(&mut self, dir: Option<PathBuf>) {
        self.config.model_dir = dir;
        self.forget_model_status();
        self.save_config();
    }

    /// The "Choose folder…" button for the model in Settings.
    pub fn pick_model_folder(&mut self) {
        let Some(p) = self.picker.as_mut() else { return };
        if let Some(dir) = p.pick_folder("Folder with the language model") {
            self.set_model_dir(Some(dir));
        }
    }

    /// "Browse…" next to a destination: the system's folder dialog.
    pub fn pick_destination(&mut self) {
        let Some(p) = self.picker.as_mut() else { return };
        let picked = p.pick_folder("Choose the destination folder");
        if let Some(dir) = picked {
            let shown = self.show_path(&dir);
            if let Dialog::Confirm(plan) = &mut self.dialog {
                plan.dest = shown;
            }
        }
    }

    /// The window is closing: stop the running job cleanly (its partial output is removed)
    /// and wait a little for the worker to confirm. A measurement is not waited for (it may
    /// be stuck in a driver); temporary files of "View" are removed.
    pub fn shutdown(&mut self) {
        self.queue.cancel_all(self.now);
        if let Some(m) = self.measuring.take() {
            m.live.request_cancel();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while self.queue.has_active() && std::time::Instant::now() < deadline {
            for ev in self.worker.poll() {
                if let Event::JobFinished { id, result } = ev {
                    self.queue.finish(id, result, self.now);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = std::fs::remove_dir_all(&self.view_dir);
        self.save_config();
    }

    /// Where "View" puts its temporary files.
    pub fn view_dir(&self) -> &Path {
        &self.view_dir
    }
}

pub fn items_words(n: usize) -> String {
    if n == 1 {
        "1 item".to_string()
    } else {
        format!("{} items", crate::fmt::commas(n as u64))
    }
}

/// An archive's file table as the codec's entries (paths and sizes are what selection needs).
pub fn as_table(entries: &[crate::backend::EntryInfo]) -> Vec<tn_codec::container::Entry> {
    use tn_codec::container::EntryKind;
    entries
        .iter()
        .map(|e| tn_codec::container::Entry {
            kind: match e.kind {
                EntryType::File => EntryKind::File,
                EntryType::Folder => EntryKind::Dir,
                EntryType::Link => EntryKind::Symlink,
            },
            path: e.path.clone(),
            size: if e.kind == EntryType::File { e.size } else { 0 },
            ..Default::default()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destination_names() {
        assert_eq!(archive_folder_name(Path::new("/a/notes.tnc")), "notes");
        assert_eq!(archive_folder_name(Path::new("/a/book.txt.TNC")), "book.txt");
        assert_eq!(archive_folder_name(Path::new("/a/odd")), "odd (extracted)");
        let p = |s: &str| PathBuf::from(s);
        assert_eq!(together_name(&[p("/home/anna/Documents/a.txt"), p("/home/anna/Documents/Letters")]), "Documents.tnc");
        assert_eq!(together_name(&[p("/home/anna/a.txt"), p("/srv/b.txt")]), "Archive.tnc");
        assert_eq!(together_name(&[p("/a.txt"), p("/b.txt")]), "Archive.tnc");
        assert_eq!(Exists::KeepBoth.label(), "Keep both (give the new one a new name)");
    }

    fn plan(op: Op, inputs: &[&str]) -> Plan {
        let items = inputs
            .iter()
            .enumerate()
            .map(|(k, i)| PlanItem { id: k as u64, name: Path::new(i).file_name().unwrap().to_string_lossy().to_string(), input: PathBuf::from(i), archive: false, files: 1, packed_bytes: 0, bytes: 10, text_fraction: 1.0, streams: 1, scanning: false, problem: None, info: None })
            .collect();
        Plan { op, items, device: None, estimate: PlanEstimate::Unknown(String::new()), model: ModelStatus::default(), streams: 32, verify: false, together: true, together_blocked: None, name: "x.tnc".into(), dest: "/out".into(), metadata: true, on_exists: Exists::Ask, own_folder: true, open_after: false, select: Vec::new(), base: String::new(), conflicts: Vec::new(), auto_start: false, alias: Vec::new() }
    }

    #[test]
    fn plan_outputs_follow_the_choices() {
        let mut p = plan(Op::Compress, &["/in/a.txt", "/in/b.txt"]);
        assert_eq!(p.outputs(), [PathBuf::from("/out/x.tnc")]);
        p.name = "Letters".into();
        assert_eq!(p.outputs(), [PathBuf::from("/out/Letters.tnc")], ".tnc is added");
        p.together = false;
        assert_eq!(p.outputs(), [PathBuf::from("/out/a.txt.tnc"), PathBuf::from("/out/b.txt.tnc")]);
        p.dest = "sub/dir".into();
        assert_eq!(p.outputs()[0], PathBuf::from("/in/sub/dir/a.txt.tnc"), "relative to the first item's folder");
        p.dest = "  ".into();
        assert!(p.blocked().is_some());
        p.dest = "/out".into();
        p.together = true;
        p.name = "a/b".into();
        assert!(p.blocked().is_some());
        p.name = "ok".into();
        assert!(p.blocked().is_none());
        p.items[0].scanning = true;
        assert_eq!(p.blocked().as_deref(), Some("Looking at the files…"));

        let mut x = plan(Op::Extract, &["/in/notes.tnc", "/in/book.txt.tnc"]);
        x.items[0].archive = true;
        assert_eq!(x.extract_target(&x.items[0]), PathBuf::from("/out/notes"));
        assert_eq!(x.extract_target(&x.items[1]), PathBuf::from("/out/book.txt"));
        x.own_folder = false;
        assert_eq!(x.extract_target(&x.items[0]), PathBuf::from("/out"));
    }
}
