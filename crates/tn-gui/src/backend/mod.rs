//! The thin adapter between the app and the compressor.
//!
//! The app only knows [`CodecBackend`]. Two implementations:
//! - [`mock::MockBackend`]: a simulated job (no model, no GPU) for UI tests and demo mode;
//! - [`real::RealBackend`]: `tn-codec` on the CPU or a wgpu adapter.
//!
//! A job reports through [`Live`], a block of atomics that the worker writes and the UI
//! reads once per frame. Cancelling sets a flag in it that the backend checks often.

pub mod mock;
pub mod model_store;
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
}

/// Everything a backend needs to run one job.
#[derive(Clone, Debug)]
pub struct JobSpec {
    pub id: u64,
    pub op: Op,
    pub input: PathBuf,
    /// final output path (the backend writes `<output>.part` and renames at the end)
    pub output: PathBuf,
    /// the user agreed to replace an existing output file
    pub overwrite: bool,
    pub device: DeviceChoice,
    /// compress: upper bound of streams per block. Extract: unused (the file decides).
    pub streams: usize,
    /// compress: extract the result again in memory and compare before keeping it
    pub verify: bool,
    /// folder with the model files; `None` = the per-user cache (downloaded on first use)
    pub model_dir: Option<PathBuf>,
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

/// (done bytes, total bytes, tokens) read from wherever the pipeline keeps them.
pub type ProgressSource = Arc<dyn Fn() -> (u64, u64, u64) + Send + Sync>;

/// Shared state of one job: written by the worker thread, read by the UI.
#[derive(Default)]
pub struct Live {
    cancel: AtomicBool,
    phase: AtomicU8,
    total_bytes: AtomicU64,
    done_bytes: AtomicU64,
    tokens: AtomicU64,
    /// nanoseconds inside model calls / since the current phase started coding
    model_nanos: AtomicU64,
    work_nanos: AtomicU64,
    /// streams in use (compress: the upper bound of the file layout; extract: decoded together)
    streams: AtomicU64,
    /// memory held by our own buffers on the device (estimate), 0 = unknown
    device_mem_bytes: AtomicU64,
    download_done: AtomicU64,
    download_total: AtomicU64,
    engine: Mutex<String>,
    device: Mutex<Option<DeviceInfo>>,
    source: Mutex<Option<ProgressSource>>,
}

/// A consistent-enough copy of [`Live`] for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveSnapshot {
    pub phase: Phase,
    pub cancel_requested: bool,
    pub total_bytes: u64,
    pub done_bytes: u64,
    pub tokens: u64,
    pub model_secs: f64,
    pub work_secs: f64,
    pub streams: u64,
    pub device_mem_bytes: u64,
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
            work_secs: 0.0,
            streams: 0,
            device_mem_bytes: 0,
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
    }
    pub fn snapshot(&self) -> LiveSnapshot {
        let (done, total, tokens) = match self.source.lock().unwrap().as_ref() {
            Some(f) => f(),
            None => (self.done_bytes.load(Ordering::Relaxed), self.total_bytes.load(Ordering::Relaxed), self.tokens.load(Ordering::Relaxed)),
        };
        LiveSnapshot {
            phase: Phase::from_u8(self.phase.load(Ordering::Relaxed)),
            cancel_requested: self.cancel.load(Ordering::Relaxed),
            total_bytes: total,
            done_bytes: done,
            tokens,
            model_secs: self.model_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            work_secs: self.work_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            streams: self.streams.load(Ordering::Relaxed),
            device_mem_bytes: self.device_mem_bytes.load(Ordering::Relaxed),
            download_done: self.download_done.load(Ordering::Relaxed),
            download_total: self.download_total.load(Ordering::Relaxed),
            engine: self.engine.lock().unwrap().clone(),
            device: self.device.lock().unwrap().clone(),
        }
    }

    // ---- worker side ----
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
    /// Start a phase with its own progress counters (compressing, then verifying).
    pub fn begin_phase(&self, p: Phase, source: Option<ProgressSource>) {
        *self.source.lock().unwrap() = source;
        self.done_bytes.store(0, Ordering::Relaxed);
        self.tokens.store(0, Ordering::Relaxed);
        self.model_nanos.store(0, Ordering::Relaxed);
        self.work_nanos.store(0, Ordering::Relaxed);
        self.set_phase(p);
    }
    pub fn set_progress(&self, done: u64, total: u64, tokens: u64) {
        self.done_bytes.store(done, Ordering::Relaxed);
        self.total_bytes.store(total, Ordering::Relaxed);
        self.tokens.store(tokens, Ordering::Relaxed);
    }
    pub fn set_total(&self, total: u64) {
        self.total_bytes.store(total, Ordering::Relaxed);
    }
    pub fn add_model_nanos(&self, n: u64) {
        self.model_nanos.fetch_add(n, Ordering::Relaxed);
    }
    pub fn set_times(&self, model_nanos: u64, work_nanos: u64) {
        self.model_nanos.store(model_nanos, Ordering::Relaxed);
        self.work_nanos.store(work_nanos, Ordering::Relaxed);
    }
    pub fn set_work_nanos(&self, n: u64) {
        self.work_nanos.store(n, Ordering::Relaxed);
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
    /// seconds of `work_secs` spent inside the model
    pub model_secs: f64,
    pub engine: String,
    /// the result was extracted again and compared (compress), or all checksums passed (extract)
    pub verified: bool,
    pub device: Option<DeviceInfo>,
}

/// Measured speed of one device. Cached in the config file.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Calibration {
    /// [`DeviceInfo::key`]
    pub device_key: String,
    pub device_label: String,
    /// bytes of text per second while compressing
    pub compress_bps: f64,
    /// bytes of text per second while extracting with many streams; `None` until a job measured it
    pub extract_bps: Option<f64>,
    pub tokens_per_sec: f64,
    /// seconds to get the model ready on this device
    pub setup_secs: f64,
    /// seconds since 1970 when measured
    pub measured_unix: u64,
    /// version of the app that measured (a new version measures again)
    pub app_version: String,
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
    // ---- body (present when the whole file could be walked) ----
    pub body: Option<TncBody>,
    /// why the body could not be read (damaged or incomplete file)
    pub problem: Option<UserError>,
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

/// The compressor as the app sees it. One instance lives on the worker thread.
pub trait CodecBackend: Send {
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
    /// Read the header and structure of a `.tnc` file. Needs no model.
    fn inspect(&self, path: &Path) -> Result<TncInfo, UserError>;
    /// A reader for `.tnc` files that can be used from another thread while a job runs.
    fn inspector(&self) -> Arc<dyn Fn(&Path) -> Result<TncInfo, UserError> + Send + Sync>;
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
