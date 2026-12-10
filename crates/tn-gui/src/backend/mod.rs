//! The thin adapter between the app and the compressor.
//!
//! The app only knows [`CodecBackend`]. Two implementations:
//! - [`mock::MockBackend`]: a simulated job (no model, no GPU) for UI tests and demo mode;
//! - [`real::RealBackend`]: `tn-codec` on the CPU or a wgpu adapter.
//!
//! A job reports through [`Live`], a block of atomics that the worker writes and the UI
//! reads once per frame. Cancelling sets a flag in it that the backend checks often.

pub mod mock;
pub mod real;

use crate::device::{DeviceChoice, DeviceInfo};
use crate::errors::UserError;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Compress,
    Extract,
    /// decode a `.tnc` file completely, write nothing, report what is wrong
    Test,
}

/// Everything a backend needs to run one job.
#[derive(Clone, Debug)]
pub struct JobSpec {
    pub id: u64,
    pub op: Op,
    /// compress: one file, or several files and folders (these make an archive).
    /// Extract: the one `.tnc` file.
    pub inputs: Vec<PathBuf>,
    /// compress, and extract of a single file: the final output file (written as
    /// `<output>.part` and renamed at the end). Extract of an archive: the folder to
    /// extract into (created if needed).
    pub output: PathBuf,
    /// what the user ends up with: `output`, except for an archive with one top-level
    /// item extracted straight into `output`, where it is that item
    pub result: PathBuf,
    /// several files or folders in one `.tnc` (compress: will be; extract: the input is one)
    pub archive: bool,
    /// the user agreed to replace an existing output file
    pub overwrite: bool,
    pub device: DeviceChoice,
    /// compress: upper bound of streams per block. Extract: unused (the file decides).
    pub streams: usize,
    /// compress: extract the result again in memory and compare before keeping it
    pub verify: bool,
    /// folder with the model files; `None` = the per-user cache (downloaded on first use)
    pub model_dir: Option<PathBuf>,
    /// extract of an archive: only these entries (paths in the archive; a folder brings
    /// everything below it), re-rooted below the archive folder `base`. Empty = everything.
    pub select: Vec<String>,
    pub base: String,
    /// extract of an archive: a file whose name is taken is written under a free name
    pub rename_existing: bool,
    /// compress of an archive: store no times, permissions or attributes
    pub no_metadata: bool,
}

impl JobSpec {
    /// The first (for extraction: the only) input.
    pub fn input(&self) -> &Path {
        self.inputs.first().map(|p| p.as_path()).unwrap_or(Path::new(""))
    }
}

/// What a running job is doing right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    /// waiting for its turn
    Waiting = 0,
    /// reading the file / checking the model files
    Preparing = 1,
    /// fetching the language model (first run only)
    Downloading = 2,
    /// loading the model onto the device
    LoadingModel = 3,
    /// compressing or extracting
    Working = 4,
    /// compress with "double-check": extracting the result again and comparing
    Verifying = 5,
    /// renaming the finished file into place
    Finishing = 6,
}

impl Phase {
    fn from_u8(v: u8) -> Phase {
        match v {
            1 => Phase::Preparing,
            2 => Phase::Downloading,
            3 => Phase::LoadingModel,
            4 => Phase::Working,
            5 => Phase::Verifying,
            6 => Phase::Finishing,
            _ => Phase::Waiting,
        }
    }
}

/// What a progress source reports (the real backend reads it from `tn_codec::Progress`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    pub phase: Option<Phase>,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub tokens: u64,
    /// nanoseconds inside the model / in the entropy coder / reading, preparing and writing
    pub model_nanos: u64,
    pub coder_nanos: u64,
    pub host_nanos: u64,
    pub download_done: u64,
    pub download_total: u64,
    pub engine: String,
    /// archives: the file the progress is passing (index from 0, count, path inside)
    pub entry: Option<(u64, u64, String)>,
}

/// Reads the pipeline's own counters when the UI asks.
pub type ProgressSource = Arc<dyn Fn() -> Reading + Send + Sync>;
/// Called once when the user cancels (forwards the request to the pipeline).
pub type CancelHook = Arc<dyn Fn() + Send + Sync>;

/// Shared state of one job: written by the worker thread, read by the UI.
#[derive(Default)]
pub struct Live {
    cancel: AtomicBool,
    phase: AtomicU8,
    total_bytes: AtomicU64,
    done_bytes: AtomicU64,
    tokens: AtomicU64,
    /// nanoseconds inside model calls / in the coder / in everything else on the host
    model_nanos: AtomicU64,
    coder_nanos: AtomicU64,
    host_nanos: AtomicU64,
    /// streams in use (compress: the upper bound of the file layout; extract: decoded together)
    streams: AtomicU64,
    /// memory held by the engine's buffers on the device, 0 = unknown or none (CPU)
    device_mem_bytes: AtomicU64,
    /// streams the job asked to step together; more than `streams` when the device's
    /// memory made the runtime use fewer
    streams_wanted: AtomicU64,
    download_done: AtomicU64,
    download_total: AtomicU64,
    engine: Mutex<String>,
    /// the files of an archive job in order, with their sizes (a backend without a
    /// progress source of its own: the simulated one)
    entries: Mutex<Vec<(u64, String)>>,
    device: Mutex<Option<DeviceInfo>>,
    source: Mutex<Option<ProgressSource>>,
    on_cancel: Mutex<Option<CancelHook>>,
}

/// A consistent-enough copy of [`Live`] for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveSnapshot {
    pub phase: Phase,
    pub cancel_requested: bool,
    pub total_bytes: u64,
    pub done_bytes: u64,
    pub tokens: u64,
    /// seconds of the current phase inside the model / in the coder / in the rest (reading, writing)
    pub model_secs: f64,
    pub coder_secs: f64,
    pub host_secs: f64,
    pub streams: u64,
    pub device_mem_bytes: u64,
    /// streams the job wanted to step together (0 = as many as `streams`)
    pub streams_wanted: u64,
    /// archives: the file the progress is passing (index from 0, count, path inside)
    pub entry: Option<(u64, u64, String)>,
    pub download_done: u64,
    pub download_total: u64,
    /// technical name of the engine, empty until the model is ready
    pub engine: String,
    /// the device the job really runs on (after resolving "Auto")
    pub device: Option<DeviceInfo>,
}

impl Default for LiveSnapshot {
    fn default() -> Self {
        LiveSnapshot {
            phase: Phase::Waiting,
            cancel_requested: false,
            total_bytes: 0,
            done_bytes: 0,
            tokens: 0,
            model_secs: 0.0,
            coder_secs: 0.0,
            host_secs: 0.0,
            streams: 0,
            device_mem_bytes: 0,
            streams_wanted: 0,
            entry: None,
            download_done: 0,
            download_total: 0,
            engine: String::new(),
            device: None,
        }
    }
}

impl LiveSnapshot {
    /// Progress of the current phase, 0..=1 (`None` while the total is unknown).
    pub fn fraction(&self) -> Option<f32> {
        if self.total_bytes == 0 {
            return None;
        }
        Some((self.done_bytes.min(self.total_bytes) as f64 / self.total_bytes as f64) as f32)
    }
}

impl Live {
    pub fn new() -> Arc<Live> {
        Arc::new(Live::default())
    }

    // ---- UI side ----
    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        let hook = self.on_cancel.lock().unwrap().clone();
        if let Some(f) = hook {
            f();
        }
    }
    pub fn snapshot(&self) -> LiveSnapshot {
        let source = self.source.lock().unwrap().clone();
        let mut s = LiveSnapshot {
            phase: Phase::from_u8(self.phase.load(Ordering::Relaxed)),
            cancel_requested: self.cancel.load(Ordering::Relaxed),
            total_bytes: self.total_bytes.load(Ordering::Relaxed),
            done_bytes: self.done_bytes.load(Ordering::Relaxed),
            tokens: self.tokens.load(Ordering::Relaxed),
            model_secs: self.model_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            coder_secs: self.coder_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            host_secs: self.host_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            streams: self.streams.load(Ordering::Relaxed),
            device_mem_bytes: self.device_mem_bytes.load(Ordering::Relaxed),
            streams_wanted: self.streams_wanted.load(Ordering::Relaxed),
            entry: None,
            download_done: self.download_done.load(Ordering::Relaxed),
            download_total: self.download_total.load(Ordering::Relaxed),
            engine: self.engine.lock().unwrap().clone(),
            device: self.device.lock().unwrap().clone(),
        };
        {
            // which file the bytes done so far are in
            let entries = self.entries.lock().unwrap();
            let mut end = 0;
            for (i, (size, path)) in entries.iter().enumerate() {
                end += size;
                if s.done_bytes < end || i + 1 == entries.len() {
                    s.entry = Some((i as u64, entries.len() as u64, path.clone()));
                    break;
                }
            }
        }
        if let Some(f) = source {
            let r = f();
            if let Some(p) = r.phase {
                s.phase = p;
            }
            s.done_bytes = r.done_bytes;
            s.total_bytes = r.total_bytes;
            s.tokens = r.tokens;
            s.model_secs = r.model_nanos as f64 * 1e-9;
            s.coder_secs = r.coder_nanos as f64 * 1e-9;
            s.host_secs = r.host_nanos as f64 * 1e-9;
            s.download_done = r.download_done;
            s.download_total = r.download_total;
            if !r.engine.is_empty() {
                s.engine = r.engine;
            }
            s.entry = r.entry;
        }
        s
    }

    // ---- worker side ----
    /// The device could not step `wanted` streams together and uses `used`.
    pub fn set_streams_reduced(&self, wanted: u64, used: u64) {
        self.streams_wanted.store(wanted, Ordering::Relaxed);
        self.streams.store(used, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    /// `Err(cancelled)` once the user asked to stop.
    pub fn check_cancel(&self) -> Result<(), UserError> {
        if self.is_cancelled() {
            Err(UserError::cancelled())
        } else {
            Ok(())
        }
    }
    pub fn set_phase(&self, p: Phase) {
        self.phase.store(p as u8, Ordering::Relaxed);
    }
    /// Follow a pipeline: progress is read from `source` from now on, and a cancel request
    /// is forwarded through `on_cancel` (at once, if the user already asked).
    pub fn attach(&self, source: Option<ProgressSource>, on_cancel: Option<CancelHook>) {
        *self.source.lock().unwrap() = source;
        *self.on_cancel.lock().unwrap() = on_cancel.clone();
        if self.is_cancelled() {
            if let Some(f) = on_cancel {
                f();
            }
        }
    }
    pub fn set_progress(&self, done: u64, total: u64, tokens: u64) {
        self.done_bytes.store(done, Ordering::Relaxed);
        self.total_bytes.store(total, Ordering::Relaxed);
        self.tokens.store(tokens, Ordering::Relaxed);
    }
    pub fn set_times(&self, model_nanos: u64, coder_nanos: u64, host_nanos: u64) {
        self.model_nanos.store(model_nanos, Ordering::Relaxed);
        self.coder_nanos.store(coder_nanos, Ordering::Relaxed);
        self.host_nanos.store(host_nanos, Ordering::Relaxed);
    }
    /// The files an archive job goes through, in order, with their sizes.
    pub fn set_entries(&self, entries: Vec<(u64, String)>) {
        *self.entries.lock().unwrap() = entries;
    }
    pub fn set_streams(&self, n: u64) {
        self.streams.store(n, Ordering::Relaxed);
    }
    pub fn set_device_mem(&self, bytes: u64) {
        self.device_mem_bytes.store(bytes, Ordering::Relaxed);
    }
    pub fn set_download(&self, done: u64, total: u64) {
        self.download_done.store(done, Ordering::Relaxed);
        self.download_total.store(total, Ordering::Relaxed);
    }
    pub fn set_engine(&self, name: &str) {
        *self.engine.lock().unwrap() = name.to_string();
    }
    pub fn set_device(&self, d: Option<DeviceInfo>) {
        *self.device.lock().unwrap() = d;
    }
    /// The device shown for the job: after a graphics card was given up for the CPU (see
    /// `LocalProvider::set_cpu_fallback`), the CPU.
    pub fn engine_is_cpu(&self) {
        let mut d = self.device.lock().unwrap();
        if d.as_ref().is_some_and(|d| d.kind.is_gpu()) {
            *d = Some(DeviceInfo::cpu(crate::device::cpu_threads()));
        }
    }
}

/// What a finished job did.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct JobSummary {
    pub output: PathBuf,
    pub original_bytes: u64,
    pub compressed_bytes: u64,
    pub tokens: u64,
    /// original bytes coded with the language model / stored with the general-purpose compressor
    pub text_bytes: u64,
    pub binary_bytes: u64,
    pub blocks: u64,
    pub streams: usize,
    /// seconds: getting the model ready, compressing or extracting, double-checking
    pub setup_secs: f64,
    pub work_secs: f64,
    pub verify_secs: f64,
    /// seconds of `work_secs` spent inside the model / in the coder
    pub model_secs: f64,
    pub coder_secs: f64,
    pub engine: String,
    /// the result was extracted again and compared (compress), or all checksums passed (extract)
    pub verified: bool,
    pub device: Option<DeviceInfo>,
    /// an archive was written or extracted
    pub archive: bool,
    /// files in the archive (written or created); 1 for a single file
    pub files: u64,
    /// entries left out, each with its reason (unreadable names, special files, links)
    pub skipped: Vec<String>,
}

/// Measured speed of one device. Cached in the config file.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Calibration {
    /// [`DeviceInfo::key`]
    pub device_key: String,
    pub device_label: String,
    /// bytes of text per second while compressing, with the attention window full (long texts)
    pub compress_bps: f64,
    /// the same at the start of a stream (almost no context); `None` when not measured.
    /// Short texts never fill the window and run nearer to this rate.
    #[serde(default)]
    pub compress_bps_start: Option<f64>,
    /// bytes of text per second while extracting with many streams; `None` until a job measured it
    pub extract_bps: Option<f64>,
    /// extraction speeds that jobs really had: (streams per block, bytes of text per second)
    #[serde(default)]
    pub extract_points: Vec<(u64, f64)>,
    /// measured by `tn_runtime::benchmark`: (streams stepped together, seconds per decoding
    /// step) with the attention window full, and at the start of a stream
    #[serde(default)]
    pub decode_steps: Vec<(u64, f64)>,
    #[serde(default)]
    pub decode_steps_start: Vec<(u64, f64)>,
    /// the window length those figures refer to
    #[serde(default)]
    pub window: u64,
    pub tokens_per_sec: f64,
    /// seconds to get the model ready on this device
    pub setup_secs: f64,
    /// seconds since 1970 when measured
    pub measured_unix: u64,
    /// version of the app that measured (a new version measures again)
    pub app_version: String,
}

/// Whether the language model is on this computer.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ModelStatus {
    /// "SmolLM2-135M"
    pub name: String,
    pub folder: PathBuf,
    /// where the folder comes from: "Settings", "TURBONACRITH_MODEL_DIR", "automatic"
    pub folder_source: String,
    pub installed: bool,
    /// bytes still to fetch (0 when installed)
    pub download_bytes: u64,
    /// the app may fetch the missing files itself (only into its own cache folder)
    pub can_download: bool,
    /// why the status could not be determined
    pub problem: Option<String>,
}

/// What is inside a `.tnc` file, for the information window.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TncInfo {
    pub path: PathBuf,
    pub file_bytes: u64,
    // ---- header ----
    pub format_version: u64,
    pub numerics: String,
    pub model_repo: String,
    pub model_revision: String,
    pub weights_sha256: String,
    pub tokenizer_sha256: String,
    pub window: u64,
    pub sinks: u64,
    pub attention_bits: u64,
    pub predictor: String,
    pub coder: String,
    pub block_size: u64,
    pub max_streams_bound: u64,
    pub creator: Option<String>,
    /// several files and folders (true) or one file (false)
    pub archive: bool,
    /// size of the original (from the end record; also known when the blocks could not be walked)
    pub original_bytes: Option<u64>,
    /// the file table of an archive
    pub entries: Vec<EntryInfo>,
    // ---- body (present when the whole file could be walked) ----
    pub body: Option<TncBody>,
    /// why the body could not be read (damaged or incomplete file)
    pub problem: Option<UserError>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EntryType {
    #[default]
    File,
    Folder,
    Link,
}

/// One line of an archive's file table.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct EntryInfo {
    pub kind: EntryType,
    /// path inside the archive, `/`-separated
    pub path: String,
    pub size: u64,
    /// seconds since 1970, if recorded
    pub modified_unix: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct TncBody {
    pub original_bytes: u64,
    pub blocks: u64,
    pub tokens: u64,
    /// largest stream count of a block
    pub streams: u64,
    pub text_bytes: u64,
    pub text_stored_bytes: u64,
    pub binary_bytes: u64,
    pub binary_stored_bytes: u64,
    /// name and hex value of the whole-file checksum of the original
    pub checksum_name: String,
    pub checksum_hex: String,
    /// every block's stored checksum matched its payload
    pub payload_checksums_ok: bool,
}

/// The compressor as the app sees it. One instance lives on the worker thread (it is created
/// there and never leaves: engines hold GPU objects).
pub trait CodecBackend {
    /// "tn-codec" / "simulation"
    fn name(&self) -> &'static str;
    /// true when nothing real happens (demo mode); the UI says so.
    fn is_simulated(&self) -> bool {
        false
    }
    /// Devices that can run the model: every usable GPU adapter and the CPU.
    fn devices(&mut self) -> Vec<DeviceInfo>;
    /// Measure the speed of a device with about one second of real work.
    fn calibrate(&mut self, device: &DeviceChoice, model_dir: Option<&Path>, live: &Live) -> Result<Calibration, UserError>;
    /// Run one job to the end. Must stop soon after `live` is cancelled, returning
    /// `UserError::cancelled()` and leaving no partial output behind.
    fn run(&mut self, spec: &JobSpec, live: &Live) -> Result<JobSummary, UserError>;
    /// Functions that need neither the model nor the worker thread.
    fn tools(&self) -> Tools;
    /// Lines for the user since the last call (e.g. a graphics card that is no longer used
    /// because it gives wrong results).
    fn take_notices(&mut self) -> Vec<String> {
        Vec::new()
    }
    /// Whether [`CodecBackend::devices`] changed since the last call (a device was dropped).
    fn take_devices_changed(&mut self) -> bool {
        false
    }
}

/// Quick, model-free functions of a backend. They can be called from any thread while a job
/// runs on the worker.
#[derive(Clone)]
pub struct Tools {
    /// Read the header and structure of a `.tnc` file, checking every payload checksum
    /// (reads the whole file; no model).
    pub inspect: Arc<dyn Fn(&Path) -> Result<TncInfo, UserError> + Send + Sync>,
    /// The same without reading the payloads: header, block list and file table only
    /// (quick, for browsing inside a file and planning).
    pub list: Arc<dyn Fn(&Path) -> Result<TncInfo, UserError> + Send + Sync>,
    /// Is the language model on this computer, and if not, how much must be downloaded?
    pub model_status: Arc<dyn Fn(Option<&Path>) -> ModelStatus + Send + Sync>,
}

/// Output written as `<name>.part`, renamed when complete, removed when dropped early.
pub struct PartFile {
    final_path: PathBuf,
    part_path: PathBuf,
    file: Option<std::io::BufWriter<std::fs::File>>,
    committed: bool,
}

impl PartFile {
    pub fn create(path: &Path, overwrite: bool) -> Result<PartFile, UserError> {
        if path.exists() && !overwrite {
            return Err(UserError::output_exists(path));
        }
        let mut name = path.file_name().ok_or_else(|| UserError::other("the output path has no file name"))?.to_os_string();
        name.push(".part");
        let part_path = path.with_file_name(name);
        let file = std::fs::File::create(&part_path).map_err(|e| UserError::from_anyhow(&anyhow::Error::from(e).context(format!("cannot create {}", part_path.display())), false))?;
        Ok(PartFile { final_path: path.to_path_buf(), part_path, file: Some(std::io::BufWriter::with_capacity(1 << 20, file)), committed: false })
    }
    pub fn part_path(&self) -> &Path {
        &self.part_path
    }
    pub fn writer(&mut self) -> &mut std::io::BufWriter<std::fs::File> {
        self.file.as_mut().expect("open until commit")
    }
    /// Flush and close, keeping the `.part` name (to read it back before `commit`).
    pub fn close(&mut self) -> std::io::Result<()> {
        use std::io::Write;
        if let Some(mut f) = self.file.take() {
            f.flush()?;
            f.get_ref().sync_all().ok();
        }
        Ok(())
    }
    pub fn commit(mut self) -> std::io::Result<()> {
        self.close()?;
        std::fs::rename(&self.part_path, &self.final_path)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for PartFile {
    fn drop(&mut self) {
        self.file = None;
        if !self.committed {
            let _ = std::fs::remove_file(&self.part_path);
        }
    }
}
