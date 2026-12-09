//! The application state and everything a button does. No drawing here: `ui` reads this
//! state and calls these methods, and tests drive it directly with a clock value.

use crate::backend::{Calibration, CodecBackend, JobSpec, Live, ModelStatus, Op, TncInfo};
use crate::config::{Config, ConfigStore, OutputChoice};
use crate::device::{self, DeviceChoice, DeviceInfo, NoSystemGpuStats, SystemGpuSample, SystemGpuStats};
use crate::errors::UserError;
use crate::estimate::{self, Load};
use crate::files::{self, FileEntry, FileKind, FileStatus};
use crate::jobs::{self, JobQueue, JobState};
use crate::picker::Picker;
use crate::worker::{Command, Event, Waker, Worker};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One file of a planned run.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanItem {
    pub file_id: u64,
    pub name: String,
    pub input: PathBuf,
    /// what the user gets: a file, or (a folder, or an archive being extracted) a folder
    pub output: PathBuf,
    /// extract of an archive: the folder handed to the extractor (`output` or its parent)
    pub extract_into: Option<PathBuf>,
    /// a folder (compress) or an archive (extract)
    pub archive: bool,
    /// files inside
    pub files: u64,
    /// bytes that are already compressed (photos, videos, zip files): they will not shrink
    pub packed_bytes: u64,
    /// bytes of the original (extract: read from the `.tnc` file)
    pub bytes: u64,
    pub text_fraction: f32,
    pub streams: u64,
    /// the output name is already used by a file on disk
    pub exists: bool,
    /// this item cannot be done (damaged file); it is skipped and the reason shown
    pub problem: Option<UserError>,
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

/// What the user is about to start, shown for confirmation with an honest time estimate.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub op: Op,
    pub items: Vec<PlanItem>,
    pub device: Option<DeviceInfo>,
    pub estimate: PlanEstimate,
    pub model: ModelStatus,
    pub streams: usize,
    pub verify: bool,
    /// compress: everything into one `.tnc` file instead of one per list entry
    pub together: bool,
    /// why `together` is not on offer (two entries with the same name)
    pub together_blocked: Option<String>,
    /// where the one file goes, and whether that name is in use
    pub together_output: PathBuf,
    pub together_exists: bool,
}

impl Plan {
    /// Whether "one file or one each" is a real question for this plan.
    pub fn can_choose_together(&self) -> bool {
        self.op == Op::Compress && self.runnable().count() > 1
    }
    pub fn is_together(&self) -> bool {
        self.can_choose_together() && self.together && self.together_blocked.is_none()
    }
    pub fn files(&self) -> u64 {
        self.runnable().map(|i| i.files).sum()
    }
    /// Bytes of already-compressed data in a compression plan.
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
    pub fn total_bytes(&self) -> u64 {
        self.runnable().map(|i| i.bytes).sum()
    }
    pub fn text_bytes(&self) -> u64 {
        self.runnable().map(|i| (i.bytes as f64 * i.text_fraction as f64) as u64).sum()
    }
    pub fn conflicts(&self) -> usize {
        if self.is_together() {
            self.together_exists as usize
        } else {
            self.runnable().filter(|i| i.exists).count()
        }
    }
    /// The outputs that already exist.
    pub fn conflict_paths(&self) -> Vec<PathBuf> {
        if self.is_together() {
            self.together_exists.then(|| self.together_output.clone()).into_iter().collect()
        } else {
            self.runnable().filter(|i| i.exists).map(|i| i.output.clone()).collect()
        }
    }
    fn loads(&self) -> Vec<Load> {
        self.runnable().map(|i| Load { bytes: i.bytes, text_fraction: i.text_fraction, streams: i.streams }).collect()
    }
}

/// What to do when an output file already exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnConflict {
    Replace,
    KeepBoth,
}

#[derive(Clone, Debug, PartialEq)]
pub enum InfoState {
    Loading,
    Loaded(Box<TncInfo>),
    Failed(UserError),
}

/// The window that is open on top of the main view.
#[derive(Clone, Debug, PartialEq)]
pub enum Dialog {
    None,
    Settings,
    About,
    /// contents of a `.tnc` file
    Info { path: PathBuf, state: InfoState },
    /// "ready to start?" with the time estimate
    Confirm(Box<Plan>),
    /// some outputs exist: replace, keep both, or go back
    Conflict(Box<Plan>),
    Error(Box<UserError>),
}

pub struct App {
    pub config: Config,
    store: ConfigStore,
    worker: Worker,
    pub picker: Option<Box<dyn Picker>>,
    /// folders shown under another name (screenshots and demos: a scratch folder as "Documents")
    pub path_alias: Vec<(PathBuf, String)>,
    pub gpu_stats: Box<dyn SystemGpuStats>,
    /// the last system-wide reading for the device in use (None: not available)
    pub gpu_sample: Option<SystemGpuSample>,

    pub files: Vec<FileEntry>,
    next_file_id: u64,
    pub selected: BTreeSet<u64>,
    /// last row clicked without Shift (start of a Shift+click range)
    anchor: Option<u64>,

    pub queue: JobQueue,
    /// devices found (empty until the worker has answered)
    pub devices: Vec<DeviceInfo>,
    pub devices_known: bool,
    calibrating: Option<Arc<Live>>,
    /// key of the device whose model is loaded right now (measured or used last in this
    /// session): its estimates are not charged the loading time again
    warm_device: Option<String>,
    pub dialog: Dialog,
    /// a short message in the status bar, and the clock value until which it stays
    pub notice: Option<(String, f64)>,
    /// the clock, seconds (set by `tick`)
    pub now: f64,
    /// folders being dragged over the window (drawn as a drop target)
    pub hovering_files: bool,
    model_status: Option<ModelStatus>,
    /// what the `.tnc` files of the list hold, read in the background: path, the file's
    /// (size, modification time) when it was read, and the answer
    inspected: Vec<(PathBuf, FileStamp, Result<TncInfo, UserError>)>,
    /// `.tnc` files being read right now
    inspecting: BTreeSet<PathBuf>,
    /// Compress / Extract was chosen while files were still being looked at: it goes on
    /// when they are
    pub waiting_request: Option<Op>,
}

type FileStamp = (u64, Option<std::time::SystemTime>);

fn stamp(path: &Path) -> FileStamp {
    std::fs::metadata(path).map(|m| (m.len(), m.modified().ok())).unwrap_or((0, None))
}

impl App {
    /// `make_backend` runs on the worker thread and builds the compressor there.
    pub fn new(make_backend: impl FnOnce() -> Box<dyn CodecBackend> + Send + 'static, store: ConfigStore) -> App {
        let (config, warning) = store.load();
        let worker = Worker::spawn(make_backend);
        worker.send(Command::ListDevices);
        let mut app = App {
            config,
            store,
            worker,
            picker: None,
            path_alias: Vec::new(),
            gpu_stats: Box::new(NoSystemGpuStats),
            gpu_sample: None,
            files: Vec::new(),
            next_file_id: 0,
            selected: BTreeSet::new(),
            anchor: None,
            queue: JobQueue::new(),
            devices: Vec::new(),
            devices_known: false,
            calibrating: None,
            warm_device: None,
            dialog: Dialog::None,
            notice: None,
            now: 0.0,
            hovering_files: false,
            model_status: None,
            inspected: Vec::new(),
            inspecting: BTreeSet::new(),
            waiting_request: None,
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

    pub fn is_calibrating(&self) -> bool {
        self.calibrating.is_some()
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

    fn output_folder(&self) -> Option<&Path> {
        match &self.config.output {
            OutputChoice::SameFolder => None,
            OutputChoice::Folder(p) => Some(p),
        }
    }

    /// A path as the windows show it (see `path_alias`).
    pub fn show_path(&self, path: &Path) -> String {
        for (prefix, shown) in &self.path_alias {
            if let Ok(rest) = path.strip_prefix(prefix) {
                return if rest.as_os_str().is_empty() { shown.clone() } else { Path::new(shown).join(rest).to_string_lossy().to_string() };
            }
        }
        path.to_string_lossy().to_string()
    }

    pub fn file(&self, id: u64) -> Option<&FileEntry> {
        self.files.iter().find(|f| f.id == id)
    }

    // ---- the file list ----------------------------------------------------------------------

    /// Add files and folders (from the dialog, or dropped on the window). Returns how many rows were added.
    pub fn add_paths(&mut self, paths: &[PathBuf]) -> usize {
        let mut added = 0;
        let mut skipped = 0;
        for p in paths {
            // an unfinished output of ours is not something to compress
            if p.extension().is_some_and(|e| e == "part") {
                continue;
            }
            if self.files.iter().any(|e| e.path == *p) {
                skipped += 1;
                continue;
            }
            self.next_file_id += 1;
            if p.is_dir() {
                // a folder can hold thousands of files: it is read in the background and
                // the row says "Looking…" until then
                self.files.push(FileEntry::pending(self.next_file_id, p));
                self.worker.scan(self.next_file_id, p);
            } else {
                // one file: at most three 64 KB pieces are read
                let entry = FileEntry::new(self.next_file_id, p, None);
                if entry.kind == FileKind::Tnc {
                    self.look_inside(p);
                }
                self.files.push(entry);
            }
            added += 1;
        }
        let mut msg = match added {
            0 => "Nothing new to add".to_string(),
            1 => "1 item added".to_string(),
            n => format!("{n} items added"),
        };
        if skipped > 0 {
            msg += &format!(" ({skipped} already in the list)");
        }
        self.say(&msg, 5.0);
        added
    }

    /// The "Add files" button.
    pub fn pick_and_add(&mut self) {
        let Some(p) = self.picker.as_mut() else {
            self.say("Drop files onto the window to add them", 6.0);
            return;
        };
        let picked = p.pick_files();
        if !picked.is_empty() {
            self.add_paths(&picked);
        }
    }

    /// The "Add folder" button.
    pub fn pick_and_add_folder(&mut self) {
        let Some(p) = self.picker.as_mut() else {
            self.say("Drop a folder onto the window to add it", 6.0);
            return;
        };
        if let Some(dir) = p.pick_folder("Add a folder") {
            self.add_paths(&[dir]);
        }
    }

    /// A click on a row. `toggle`: Ctrl/Cmd held; `range`: Shift held.
    pub fn click_row(&mut self, id: u64, toggle: bool, range: bool) {
        if range {
            let pos = |x: u64| self.files.iter().position(|f| f.id == x);
            if let (Some(a), Some(b)) = (self.anchor.and_then(pos), pos(id)) {
                let (lo, hi) = (a.min(b), a.max(b));
                if !toggle {
                    self.selected.clear();
                }
                for f in &self.files[lo..=hi] {
                    self.selected.insert(f.id);
                }
                return;
            }
        }
        if toggle {
            if !self.selected.remove(&id) {
                self.selected.insert(id);
            }
        } else {
            self.selected.clear();
            self.selected.insert(id);
        }
        self.anchor = Some(id);
    }

    pub fn select_all(&mut self) {
        self.selected = self.files.iter().map(|f| f.id).collect();
    }

    pub fn clear_selection(&mut self) {
        self.selected.clear();
    }

    /// Rows an action applies to: the selected ones, or all when nothing is selected.
    fn targets(&self, ok: impl Fn(&FileEntry) -> bool) -> Vec<u64> {
        self.files.iter().filter(|f| (self.selected.is_empty() || self.selected.contains(&f.id)) && ok(f)).map(|f| f.id).collect()
    }

    pub fn can_compress(&self) -> bool {
        !self.targets(FileEntry::can_compress).is_empty()
    }

    pub fn can_extract(&self) -> bool {
        !self.targets(FileEntry::can_extract).is_empty()
    }

    pub fn can_remove(&self) -> bool {
        self.files.iter().any(|f| self.selected.contains(&f.id) && !f.status.is_busy())
    }

    /// Take the selected rows out of the list (the files on disk are not touched).
    pub fn remove_selected(&mut self) {
        let busy = self.files.iter().filter(|f| self.selected.contains(&f.id) && f.status.is_busy()).count();
        let before = self.files.len();
        let sel = self.selected.clone();
        self.files.retain(|f| !sel.contains(&f.id) || f.status.is_busy());
        let removed = before - self.files.len();
        self.selected.retain(|id| self.files.iter().any(|f| f.id == *id));
        if busy > 0 {
            self.say(&format!("{busy} file(s) are being worked on: cancel them first"), 6.0);
        } else if removed > 0 {
            self.say(&format!("Removed {removed} from the list (the files themselves are untouched)"), 5.0);
        }
    }

    /// Double-click on a row: show what is inside a `.tnc` file.
    pub fn open_info(&mut self, id: u64) {
        let Some(f) = self.file(id) else { return };
        if f.kind != FileKind::Tnc {
            self.say("Double-click a TurboNacrith file (.tnc) to see what is inside", 5.0);
            return;
        }
        let path = f.path.clone();
        self.dialog = match self.inside(&path).cloned() {
            Some(Ok(info)) => Dialog::Info { path, state: InfoState::Loaded(Box::new(info)) },
            Some(Err(e)) => Dialog::Info { path, state: InfoState::Failed(e) },
            None => {
                self.look_inside(&path);
                Dialog::Info { path, state: InfoState::Loading }
            }
        };
    }

    // ---- planning a run ---------------------------------------------------------------------

    /// The "Compress" / "Extract" buttons: build the plan and ask for confirmation.
    pub fn request(&mut self, op: Op) {
        let ids = match op {
            Op::Compress => self.targets(FileEntry::can_compress),
            Op::Extract => self.targets(FileEntry::can_extract),
        };
        if self.files.iter().any(|f| f.scanning && (self.selected.is_empty() || self.selected.contains(&f.id))) {
            self.waiting_request = Some(op);
            self.say("Looking at the files…", 4.0);
            return;
        }
        if ids.is_empty() {
            let what = if op == Op::Compress { "Add some files first, then choose Compress" } else { "Select a TurboNacrith file (.tnc) to extract" };
            self.say(what, 6.0);
            return;
        }
        if !self.devices_known {
            self.say("Still looking for devices — try again in a moment", 4.0);
            return;
        }
        // what the files hold is read in the background: go on when that is known
        if op == Op::Extract {
            let missing: Vec<PathBuf> = ids.iter().filter_map(|id| self.file(*id)).map(|f| f.path.clone()).filter(|p| self.inside(p).is_none()).collect();
            if !missing.is_empty() {
                for p in &missing {
                    self.look_inside(p);
                }
                self.waiting_request = Some(op);
                self.say("Reading the file…", 4.0);
                return;
            }
        }
        self.waiting_request = None;
        let folder = self.output_folder().map(|p| p.to_path_buf());
        let streams = self.config.streams;
        let mut items = Vec::new();
        for id in ids {
            let f = self.file(id).unwrap().clone();
            let output = files::output_path(op, &f.path, folder.as_deref());
            let mut item = PlanItem {
                file_id: f.id,
                name: f.name.clone(),
                input: f.path.clone(),
                exists: output.exists() || self.queue.output_taken(&output),
                output,
                extract_into: None,
                archive: f.kind == FileKind::Folder,
                files: f.files,
                packed_bytes: if op == Op::Compress { f.packed_bytes } else { 0 },
                bytes: f.size,
                text_fraction: f.text_fraction,
                streams: estimate::expected_streams((f.size as f64 * f.text_fraction as f64) as u64, streams),
                problem: None,
            };
            if op == Op::Extract {
                // the file itself says how large the original is and how it is laid out
                match self.inside(&f.path).cloned().unwrap_or_else(|| Err(UserError::other("the file could not be read"))) {
                    Ok(info) => match (&info.body, &info.problem) {
                        (Some(b), _) => {
                            if info.archive {
                                // an archive with one thing at its top goes straight into the
                                // folder; several things get a folder named after the archive
                                let tops = files::top_level(info.entries.iter().map(|e| e.path.as_str()));
                                let own_folder = item.output.clone();
                                let parent = own_folder.parent().map(|p| p.to_path_buf()).unwrap_or_default();
                                if tops.len() == 1 {
                                    item.output = parent.join(&tops[0]);
                                    item.extract_into = Some(parent);
                                } else {
                                    item.extract_into = Some(own_folder);
                                }
                                item.exists = item.output.exists() || self.queue.output_taken(&item.output);
                                item.archive = true;
                                item.files = info.entries.iter().filter(|e| e.kind == crate::backend::EntryType::File).count() as u64;
                            }
                            item.bytes = b.original_bytes;
                            item.text_fraction = if b.original_bytes > 0 { b.text_bytes as f32 / b.original_bytes as f32 } else { 0.0 };
                            item.streams = b.streams.max(1);
                        }
                        (None, Some(e)) => item.problem = Some(e.clone()),
                        (None, None) => {}
                    },
                    Err(e) => item.problem = Some(e),
                }
            }
            items.push(item);
        }
        if items.iter().all(|i| i.problem.is_some()) {
            // nothing can be done: say why right away
            let e = items[0].problem.clone().unwrap();
            for i in &items {
                self.set_file_status(i.file_id, FileStatus::Failed(i.problem.as_ref().unwrap().title.clone()));
            }
            self.dialog = Dialog::Error(Box::new(e));
            return;
        }
        self.forget_model_status();
        // one file for everything: named after the folder the entries are in
        let inputs: Vec<PathBuf> = items.iter().filter(|i| i.problem.is_none()).map(|i| i.input.clone()).collect();
        let together_output = files::archive_path(&inputs, folder.as_deref());
        let mut names = BTreeSet::new();
        let together_blocked = inputs.iter().filter_map(|p| p.file_name()).find(|n| !names.insert(n.to_os_string())).map(|n| format!("Two of these are both named \"{}\", so they cannot go into one file together.", n.to_string_lossy()));
        let mut plan = Plan {
            op,
            items,
            device: self.current_device().cloned(),
            estimate: PlanEstimate::Measuring,
            model: self.model_status(),
            streams,
            verify: op == Op::Compress && self.config.verify_after_compress,
            together: self.config.pack_together,
            together_blocked,
            together_exists: together_output.exists() || self.queue.output_taken(&together_output),
            together_output,
        };
        self.fill_estimate(&mut plan);
        self.dialog = Dialog::Confirm(Box::new(plan));
    }

    /// What a `.tnc` file holds, if it has been read since it last changed.
    fn inside(&self, path: &Path) -> Option<&Result<TncInfo, UserError>> {
        let now = stamp(path);
        self.inspected.iter().find(|(p, at, _)| p == path && *at == now).map(|(_, _, r)| r)
    }

    /// Read a `.tnc` file's header and tables in the background (no model involved).
    fn look_inside(&mut self, path: &Path) {
        if self.inside(path).is_none() && self.inspecting.insert(path.to_path_buf()) {
            self.worker.inspect(path);
        }
    }

    /// Something that was being looked at is known now: go on with a waiting request.
    fn resume_request(&mut self) {
        if self.inspecting.is_empty() && !self.files.iter().any(|f| f.scanning) {
            if let Some(op) = self.waiting_request.take() {
                if matches!(self.dialog, Dialog::None) {
                    self.request(op);
                }
            }
        }
    }

    /// Put the time estimate into a plan; start measuring the device if its speed is unknown.
    fn fill_estimate(&mut self, plan: &mut Plan) {
        let Some(dev) = plan.device.clone() else {
            plan.estimate = PlanEstimate::Unknown("No device was found to run on".to_string());
            return;
        };
        if plan.text_bytes() == 0 {
            // no language model involved: quick, whatever the device
            let cal = Calibration { device_key: dev.key(), device_label: dev.label(), compress_bps: 1.0, compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0, tokens_per_sec: 0.0, setup_secs: 0.0, measured_unix: 0, app_version: String::new() };
            let secs = match plan.op {
                Op::Compress => estimate::compress_secs(&plan.loads(), &cal, false, dev.kind.is_gpu()),
                Op::Extract => estimate::extract_secs(&plan.loads(), &cal, dev.kind.is_gpu()),
            };
            plan.estimate = PlanEstimate::Known { secs, upto: None, calibration: cal };
            return;
        }
        match self.config.speed_for(&dev.key(), crate::config::unix_now()).cloned() {
            Some(cal) => {
                let gpu = dev.kind.is_gpu();
                // the model stays loaded after a measurement or a job on this device
                let timing = if self.warm_device.as_deref() == Some(cal.device_key.as_str()) { estimate::warmed(&cal) } else { cal.clone() };
                let secs = match plan.op {
                    Op::Compress => estimate::compress_secs(&plan.loads(), &timing, plan.verify, gpu),
                    Op::Extract => estimate::extract_secs(&plan.loads(), &timing, gpu),
                };
                let up = estimate::uncertainty(&plan.loads(), &cal, plan.op == Op::Extract || plan.verify);
                plan.estimate = PlanEstimate::Known { secs, upto: (up > 1.0).then_some(secs * up), calibration: cal };
            }
            None if self.queue.has_active() => {
                plan.estimate = PlanEstimate::Unknown("The speed of this device has not been measured yet, and it is busy right now. The time will show once the job is running.".to_string());
            }
            None if !plan.model.installed && !plan.model.can_download => {
                plan.estimate = PlanEstimate::Unknown("The language model was not found, so the speed cannot be measured.".to_string());
            }
            None => {
                plan.estimate = PlanEstimate::Measuring;
                self.start_calibration();
            }
        }
    }

    /// Measure the current device (about a second of work after the model is loaded).
    pub fn start_calibration(&mut self) {
        if self.calibrating.is_some() || self.queue.has_active() {
            return;
        }
        let live = Live::new();
        self.worker.send(Command::Calibrate { device: self.config.device.clone(), model_dir: self.config.effective_model_dir(), live: live.clone() });
        self.calibrating = Some(live);
    }

    /// What the calibration is doing (for the "measuring" line).
    pub fn calibration_snapshot(&self) -> Option<crate::backend::LiveSnapshot> {
        self.calibrating.as_ref().map(|l| l.snapshot())
    }

    /// "Start" in the confirmation window.
    pub fn confirm_start(&mut self) {
        let Dialog::Confirm(plan) = std::mem::replace(&mut self.dialog, Dialog::None) else { return };
        if plan.conflicts() > 0 {
            self.dialog = Dialog::Conflict(plan);
        } else {
            self.enqueue(*plan, OnConflict::KeepBoth);
        }
    }

    /// "One file with everything" or "one file each", in the confirmation window.
    pub fn set_together(&mut self, together: bool) {
        if let Dialog::Confirm(plan) = &mut self.dialog {
            plan.together = together;
        }
        if self.config.pack_together != together {
            self.config.pack_together = together;
            self.save_config();
        }
    }

    /// The answer to "a file with that name already exists".
    pub fn resolve_conflict(&mut self, how: OnConflict) {
        let Dialog::Conflict(plan) = std::mem::replace(&mut self.dialog, Dialog::None) else { return };
        self.enqueue(*plan, how);
    }

    /// Close whatever window is open. Leaving the confirmation also stops a speed measurement.
    pub fn close_dialog(&mut self) {
        if matches!(self.dialog, Dialog::Confirm(_)) {
            if let Some(l) = &self.calibrating {
                l.request_cancel();
            }
        }
        self.dialog = Dialog::None;
    }

    fn enqueue(&mut self, plan: Plan, how: OnConflict) {
        let per_item = match &plan.estimate {
            PlanEstimate::Known { secs, .. } if plan.total_bytes() > 0 => Some(*secs / plan.total_bytes() as f64),
            _ => None,
        };
        let mut count = 0;
        let device = self.config.device.clone();
        let model_dir = self.config.effective_model_dir();
        if plan.is_together() {
            let mut output = plan.together_output.clone();
            let mut overwrite = false;
            if output.exists() || self.queue.output_taken(&output) {
                match how {
                    OnConflict::Replace if !self.queue.output_taken(&output) => overwrite = true,
                    _ => {
                        let q = &self.queue;
                        output = files::unique_path(&output, &|p: &Path| q.output_taken(p));
                    }
                }
            }
            let ids: Vec<u64> = plan.runnable().map(|i| i.file_id).collect();
            let inputs: Vec<PathBuf> = plan.runnable().map(|i| i.input.clone()).collect();
            let name = format!("{} items into {}", inputs.len(), output.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
            let secs = match &plan.estimate {
                PlanEstimate::Known { secs, .. } => Some(*secs),
                _ => None,
            };
            let spec = JobSpec { id: 0, op: plan.op, inputs, result: output.clone(), output, archive: true, overwrite, device, streams: plan.streams, verify: plan.verify, model_dir };
            self.queue.push(&ids, &name, plan.total_bytes(), spec, secs);
            for id in ids {
                self.set_file_status(id, FileStatus::Waiting(plan.op));
            }
            count = 1;
        } else {
            for item in &plan.items {
                if let Some(p) = &item.problem {
                    self.set_file_status(item.file_id, FileStatus::Failed(p.title.clone()));
                    continue;
                }
                let mut result = item.output.clone();
                let mut output = item.extract_into.clone().unwrap_or_else(|| result.clone());
                let mut overwrite = false;
                if result.exists() || self.queue.output_taken(&result) {
                    match how {
                        // never replace a file another waiting job is about to write
                        OnConflict::Replace if !self.queue.output_taken(&result) => overwrite = true,
                        _ => {
                            let q = &self.queue;
                            if item.extract_into.is_some() {
                                // an archive: a new folder named after it holds everything
                                let folder = files::output_path(Op::Extract, &item.input, item.extract_into.as_deref().filter(|d| *d != result.as_path()).or(result.parent()));
                                result = files::unique_path(&folder, &|p: &Path| q.output_taken(p));
                                output = result.clone();
                            } else {
                                result = files::unique_path(&result, &|p: &Path| q.output_taken(p));
                                output = result.clone();
                            }
                        }
                    }
                }
                let spec = JobSpec { id: 0, op: plan.op, inputs: vec![item.input.clone()], output, result, archive: item.archive, overwrite, device: device.clone(), streams: plan.streams, verify: plan.verify, model_dir: model_dir.clone() };
                self.queue.push(&[item.file_id], &item.name, item.bytes, spec, per_item.map(|s| s * item.bytes as f64));
                self.set_file_status(item.file_id, FileStatus::Waiting(plan.op));
                count += 1;
            }
        }
        self.selected.clear();
        self.say(&format!("{count} {} started", if count == 1 { "job" } else { "jobs" }), 4.0);
        self.pump();
    }

    // ---- running ------------------------------------------------------------------------------

    pub fn cancel_job(&mut self, id: u64) {
        self.queue.cancel(id, self.now);
        self.sync_file_statuses();
    }

    pub fn cancel_all(&mut self) {
        self.queue.cancel_all(self.now);
        self.sync_file_statuses();
    }

    pub fn clear_finished_jobs(&mut self) {
        self.queue.clear_finished();
    }

    fn set_file_status(&mut self, id: u64, st: FileStatus) {
        if let Some(f) = self.files.iter_mut().find(|f| f.id == id) {
            f.status = st;
        }
    }

    fn sync_file_statuses(&mut self) {
        let updates: Vec<(u64, FileStatus)> = self
            .queue
            .jobs
            .iter()
            .map(|j| {
                let st = match &j.state {
                    JobState::Waiting => FileStatus::Waiting(j.spec.op),
                    JobState::Running => FileStatus::Working(j.spec.op, if matches!(j.snap.phase, crate::backend::Phase::Working) { j.snap.fraction() } else { None }),
                    JobState::Done(s) => FileStatus::Done(jobs::done_status(j.spec.op, s)),
                    JobState::Failed(e) => FileStatus::Failed(e.title.clone()),
                    JobState::Cancelled => FileStatus::Cancelled,
                };
                j.file_ids.iter().map(move |id| (*id, st.clone())).collect::<Vec<_>>()
            })
            .flatten()
            .collect();
        // a file's row shows its most recent job
        for (id, st) in updates {
            self.set_file_status(id, st);
        }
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
        self.pump();
    }

    fn pump(&mut self) {
        self.queue.observe(self.now);
        if self.calibrating.is_none() {
            if let Some((spec, live)) = self.queue.start_next(self.now) {
                self.worker.send(Command::Run { spec, live });
                self.queue.observe(self.now);
            }
        }
        self.sync_file_statuses();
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
            }
            Event::Calibrated { device, result } => {
                self.calibrating = None;
                self.forget_model_status();
                match result {
                    Ok(cal) => {
                        self.warm_device = Some(cal.device_key.clone());
                        self.config.set_speed(cal);
                        self.save_config();
                    }
                    Err(e) if e.is_cancelled() => {}
                    Err(e) => {
                        if let Dialog::Confirm(plan) = &mut self.dialog {
                            if plan.estimate == PlanEstimate::Measuring {
                                plan.estimate = PlanEstimate::Unknown(format!("The speed could not be measured: {}", e.message));
                            }
                        }
                        if device == self.config.device && !matches!(self.dialog, Dialog::Confirm(_)) {
                            self.dialog = Dialog::Error(Box::new(e));
                        }
                    }
                }
                // a plan that was waiting for the measurement gets its estimate now
                if let Dialog::Confirm(plan) = &self.dialog {
                    if plan.estimate == PlanEstimate::Measuring {
                        let mut plan = plan.clone();
                        self.fill_estimate_from_cache(&mut plan);
                        self.dialog = Dialog::Confirm(plan);
                    }
                }
            }
            Event::JobFinished { id, result } => {
                self.forget_model_status();
                let op = self.queue.get(id).map(|j| j.spec.op);
                self.queue.finish(id, result, self.now);
                if let (Some(op), Some(j)) = (op, self.queue.get(id)) {
                    match j.state.clone() {
                        JobState::Done(s) => {
                            self.learn(op, &s);
                            if op == Op::Compress {
                                self.add_output_row(&s.output);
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
            Event::Inspected { path, result } => {
                self.inspecting.remove(&path);
                self.inspected.retain(|(p, _, _)| *p != path);
                self.inspected.push((path.clone(), stamp(&path), result.clone()));
                if let Dialog::Info { path: p, state } = &mut self.dialog {
                    if *p == path && matches!(state, InfoState::Loading) {
                        *state = match result {
                            Ok(info) => InfoState::Loaded(Box::new(info)),
                            Err(e) => InfoState::Failed(e),
                        };
                    }
                }
                self.resume_request();
            }
            Event::Scanned { id, path, scan } => {
                if let Some(f) = self.files.iter_mut().find(|f| f.id == id && f.path == path) {
                    f.apply(scan);
                }
                self.resume_request();
            }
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
                    Op::Extract => estimate::extract_secs(&plan.loads(), &timing, gpu),
                };
                let up = estimate::uncertainty(&plan.loads(), &cal, plan.op == Op::Extract || plan.verify);
                plan.estimate = PlanEstimate::Known { secs, upto: (up > 1.0).then_some(secs * up), calibration: cal };
            }
            None => plan.estimate = PlanEstimate::Unknown("The speed of this device could not be measured.".to_string()),
        }
    }

    /// Fold the real speed of a finished job into the cache, so the next estimate is better.
    fn learn(&mut self, op: Op, s: &crate::backend::JobSummary) {
        let Some(dev) = s.device.clone() else { return };
        let key = dev.key();
        self.warm_device = Some(key.clone());
        if self.config.speed_for_mut(&key).is_none() {
            if s.text_bytes < 16_000 || s.work_secs < 1.0 {
                return;
            }
            // no measurement yet: this job is the first one
            let bps = s.text_bytes as f64 / s.work_secs;
            let compress_bps = if op == Op::Compress { bps } else { bps / estimate::extract_factor(s.streams as u64, dev.kind.is_gpu()) };
            self.config.set_speed(Calibration {
                device_key: key.clone(),
                device_label: dev.label(),
                compress_bps,
                compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0,
                tokens_per_sec: s.tokens as f64 / s.work_secs,
                setup_secs: s.setup_secs,
                measured_unix: crate::config::unix_now(),
                app_version: crate::APP_VERSION.to_string(),
            });
        }
        if let Some(cal) = self.config.speed_for_mut(&key) {
            // the model is still loaded for the second job of a run: only a real load teaches the loading time
            let setup = if s.setup_secs > 1.0 { s.setup_secs } else { 0.0 };
            estimate::learn(cal, op == Op::Compress, s.text_bytes, s.work_secs, setup, s.streams as u64, dev.kind.is_gpu());
            // extracting, and the double-check after compressing, show the real decode speed
            match op {
                Op::Extract => estimate::learn_extract(cal, s.text_bytes, s.work_secs, s.streams as u64),
                Op::Compress => estimate::learn_extract(cal, s.text_bytes, s.verify_secs, s.streams as u64),
            }
            cal.measured_unix = crate::config::unix_now();
            cal.app_version = crate::APP_VERSION.to_string();
        }
        self.save_config();
    }

    fn add_output_row(&mut self, path: &Path) {
        if self.files.iter().any(|f| f.path == path) {
            // replaced in place: read it again
            if let Some(f) = self.files.iter_mut().find(|f| f.path == path) {
                if path.is_dir() {
                    f.scanning = true;
                    let id = f.id;
                    self.worker.scan(id, path);
                } else {
                    let fresh = FileEntry::new(f.id, path, None);
                    let tnc = fresh.kind == FileKind::Tnc;
                    *f = FileEntry { status: FileStatus::Ready, ..fresh };
                    if tnc {
                        self.look_inside(path);
                    }
                }
            }
            return;
        }
        self.next_file_id += 1;
        if path.is_dir() {
            self.files.push(FileEntry::pending(self.next_file_id, path));
            self.worker.scan(self.next_file_id, path);
        } else {
            let entry = FileEntry::new(self.next_file_id, path, None);
            if entry.kind == FileKind::Tnc {
                self.look_inside(path);
            }
            self.files.push(entry);
        }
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

    pub fn set_output(&mut self, out: OutputChoice) {
        self.config.output = out;
        self.save_config();
    }

    /// The "Choose folder…" button of the output row.
    pub fn pick_output_folder(&mut self) {
        let Some(p) = self.picker.as_mut() else { return };
        if let Some(dir) = p.pick_folder("Save results in this folder") {
            self.set_output(OutputChoice::Folder(dir));
        }
    }

    /// The "Choose folder…" button for the model in Settings.
    pub fn pick_model_folder(&mut self) {
        let Some(p) = self.picker.as_mut() else { return };
        if let Some(dir) = p.pick_folder("Folder with the language model") {
            self.set_model_dir(Some(dir));
        }
    }

    /// The window is closing: stop the running job cleanly (its partial output is removed)
    /// and wait a little for the worker to confirm.
    pub fn shutdown(&mut self) {
        self.queue.cancel_all(self.now);
        if let Some(l) = &self.calibrating {
            l.request_cancel();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while (self.queue.has_active() || self.calibrating.is_some()) && std::time::Instant::now() < deadline {
            for ev in self.worker.poll() {
                self.handle(ev);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        self.save_config();
    }
}
