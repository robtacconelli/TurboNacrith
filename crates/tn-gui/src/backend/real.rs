//! The real compressor: `tn-codec` driven through `tn-runtime` (model store, device
//! selection, engine reuse) on the CPU or a wgpu adapter.

use super::{Calibration, CancelHook, CodecBackend, EntryInfo, EntryType, JobSpec, JobSummary, Live, ModelStatus, Op, Phase, ProgressSource, Reading, TncBody, TncInfo, Tools};
use crate::device::{self, DeviceChoice, DeviceInfo, DeviceKind};
use crate::errors::UserError;
use crate::estimate::BYTES_PER_TOKEN;
use anyhow::Context;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tn_codec::container::{self, hex, Header};
use tn_codec::files::WriteOptions;
use tn_codec::pipeline::{DecodeOptions, Engine, EngineReq, ModelInfo, ModelProvider, Params};
use tn_codec::tokens::TextTokenizer;
use tn_codec::{Progress, Snapshot};
use tn_runtime::model_store::{self, DirSource, Hooks};
use tn_runtime::LocalProvider;

struct Slot {
    device_id: String,
    /// the GPU was picked by "Automatic": if it cannot be used, the CPU runs the job
    fallback: bool,
    model_dir: Option<PathBuf>,
    provider: LocalProvider,
}

pub struct RealBackend {
    slot: Option<Slot>,
    devices: Option<Vec<DeviceInfo>>,
    /// runtime ids of graphics cards not used any more in this session (they failed the
    /// engine's self-test, or "Automatic" had to give them up for the CPU)
    refused: Vec<String>,
    notices: Vec<String>,
    devices_changed: bool,
    /// tests of the failure paths: see `inject_selftest_fault`, `inject_closing_fault`
    selftest_fault: bool,
    closing_fault: bool,
}

impl Default for RealBackend {
    fn default() -> Self {
        RealBackend::new()
    }
}

impl RealBackend {
    pub fn new() -> RealBackend {
        RealBackend { slot: None, devices: None, refused: Vec::new(), notices: Vec::new(), devices_changed: false, selftest_fault: false, closing_fault: false }
    }

    /// Make the GPU self-test of every engine this backend creates see one wrong value
    /// (`LocalProvider::inject_selftest_fault`). For tests of the failure paths only.
    #[doc(hidden)]
    pub fn inject_selftest_fault(&mut self) {
        self.selftest_fault = true;
    }

    /// The same for the closing check after a job only (`LocalProvider::inject_closing_fault`).
    #[doc(hidden)]
    pub fn inject_closing_fault(&mut self) {
        self.closing_fault = true;
    }

    fn device_list(&mut self) -> &[DeviceInfo] {
        if self.devices.is_none() {
            let mut gpus = Vec::new();
            for d in tn_runtime::devices() {
                let kind = match d.kind {
                    tn_runtime::DeviceKind::Auto | tn_runtime::DeviceKind::Cpu => continue,
                    tn_runtime::DeviceKind::DiscreteGpu => DeviceKind::DiscreteGpu,
                    tn_runtime::DeviceKind::IntegratedGpu => DeviceKind::IntegratedGpu,
                    tn_runtime::DeviceKind::Software => DeviceKind::SoftwareGpu,
                    tn_runtime::DeviceKind::VirtualGpu | tn_runtime::DeviceKind::Other => DeviceKind::OtherGpu,
                };
                if self.refused.contains(&d.id) {
                    continue;
                }
                let mut g = DeviceInfo::gpu(&d.name, &d.backend, kind, &d.detail);
                g.runtime_id = d.id.clone();
                gpus.push(g);
            }
            self.devices = Some(device::order_devices(gpus, DeviceInfo::cpu(device::cpu_threads())));
        }
        self.devices.as_deref().unwrap()
    }

    /// The device a choice means on this machine, and the id the runtime knows it by.
    fn resolve(&mut self, choice: &DeviceChoice) -> (Option<DeviceInfo>, String) {
        let dev = device::resolve(choice, self.device_list()).cloned();
        let id = match &dev {
            Some(d) => d.runtime_id.clone(),
            None => "auto".to_string(),
        };
        (dev, id)
    }

    /// The provider for (device, model folder); a new one when either changed. `fallback`:
    /// the device was picked by "Automatic", so a graphics card that cannot be used means the
    /// CPU (`LocalProvider::set_cpu_fallback`), as `auto` does on the command line.
    fn provider(&mut self, device_id: &str, fallback: bool, model_dir: Option<&Path>) -> &mut LocalProvider {
        let same = self.slot.as_ref().is_some_and(|s| s.device_id == device_id && s.fallback == fallback && s.model_dir.as_deref() == model_dir);
        if !same {
            // drop the old engines first: they hold device memory
            self.slot = None;
            let mut provider = LocalProvider::with_hooks(model_dir.map(|p| p.to_path_buf()), device_id, Hooks::quiet());
            provider.set_cpu_fallback(fallback);
            if self.selftest_fault {
                provider.inject_selftest_fault();
            }
            if self.closing_fault {
                provider.inject_closing_fault();
            }
            self.slot = Some(Slot { device_id: device_id.to_string(), fallback, model_dir: model_dir.map(|p| p.to_path_buf()), provider });
        }
        &mut self.slot.as_mut().unwrap().provider
    }

    /// Whether the GPU `dev` that "Automatic" picked was given up for the CPU in the last run
    /// (the provider says so); then the card is not offered again in this session.
    fn gave_up_gpu(&mut self, dev: &Option<DeviceInfo>) -> bool {
        let Some(f) = self.slot.as_mut().and_then(|s| s.provider.take_fallback()) else { return false };
        let Some(d) = dev.as_ref().filter(|d| d.kind.is_gpu()) else { return false };
        let why = match f.gpu_error {
            Some(tn_runtime::GpuError::WrongResults { .. }) => "it gives wrong results".to_string(),
            Some(tn_runtime::GpuError::WrongResultsLater { .. }) => "it stopped computing correctly during the job".to_string(),
            _ => "it could not run the model".to_string(),
        };
        self.refuse(d, &format!("{} is not used: {why}; the CPU was used instead", d.label()));
        true
    }

    /// Stop offering a graphics card for the rest of the session.
    fn refuse(&mut self, d: &DeviceInfo, notice: &str) {
        if !self.refused.contains(&d.runtime_id) {
            self.refused.push(d.runtime_id.clone());
            self.devices = None;
            self.devices_changed = true;
            self.notices.push(notice.to_string());
        }
    }

    /// After a calibration or a job on `dev`: a graphics card that failed the self-test, or
    /// that "Automatic" gave up for the CPU, is not offered again. Returns the device that
    /// really ran (the CPU after a fallback).
    fn after_run<T>(&mut self, dev: &Option<DeviceInfo>, result: &Result<T, UserError>) -> Option<DeviceInfo> {
        if self.gave_up_gpu(dev) {
            return Some(DeviceInfo::cpu(device::cpu_threads()));
        }
        if let (Err(e), Some(d)) = (result, dev.as_ref().filter(|d| d.kind.is_gpu())) {
            if e.kind == crate::errors::ErrorKind::GpuUnusable {
                self.refuse(d, &format!("{} is not used: it gives wrong results", d.label()));
            }
        }
        dev.clone()
    }

    fn compress(&mut self, spec: &JobSpec, live: &Live, dev: Option<DeviceInfo>, device_id: &str) -> Result<JobSummary, UserError> {
        let on_gpu = dev.as_ref().is_some_and(|d| d.kind.is_gpu());
        let err = |e: anyhow::Error| UserError::from_anyhow(&e, on_gpu);
        let prog = Arc::new(Progress::new());
        follow(live, &prog);
        live.set_streams(spec.streams as u64);
        // the counters start again for the double-check pass: keep the first pass's times
        let first_pass: Arc<Mutex<Snapshot>> = Arc::new(Mutex::new(Snapshot::default()));
        {
            let keep = first_pass.clone();
            prog.set_callback(move |s: &Snapshot| {
                if s.pass == 0 {
                    *keep.lock().unwrap() = s.clone();
                }
            });
        }
        let archive = spec.archive || tn_codec::files::needs_archive(&spec.inputs);
        // no settings of our own beyond the stream count: a file made here is byte-identical
        // to one made by the command-line tool with the same input and settings
        let params = Params { max_streams: spec.streams.max(1), ..Default::default() };
        let write = WriteOptions { overwrite: spec.overwrite, verify: spec.verify, no_metadata: spec.no_metadata };
        let provider = self.provider(device_id, spec.device == DeviceChoice::Auto, spec.model_dir.as_deref());
        provider.set_progress(Some(prog.clone()));
        let mut tap = Tap { inner: provider, live, decoding: false };
        let (st, skipped) = tn_codec::files::compress_paths_with(&spec.inputs, &spec.output, write, &params, &mut tap, &prog).map_err(err)?;
        let last = prog.snapshot();
        let first = if spec.verify { first_pass.lock().unwrap().clone() } else { last.clone() };
        let secs = |s: &Snapshot| (s.model_ns + s.coder_ns + s.host_ns) as f64 * 1e-9;
        live.set_phase(Phase::Finishing);
        Ok(JobSummary {
            output: spec.result.clone(),
            original_bytes: st.original,
            compressed_bytes: st.compressed,
            tokens: st.tokens,
            text_bytes: st.text_bytes,
            binary_bytes: st.binary_bytes,
            blocks: st.blocks,
            streams: st.max_streams,
            setup_secs: first.load_ns as f64 * 1e-9,
            work_secs: secs(&first),
            verify_secs: if spec.verify { secs(&last) } else { 0.0 },
            model_secs: first.model_ns as f64 * 1e-9,
            coder_secs: first.coder_ns as f64 * 1e-9,
            engine: st.engine.unwrap_or_default(),
            verified: spec.verify,
            device: dev,
            archive,
            files: if archive { st.entries } else { 1 },
            skipped,
        })
    }

    fn extract(&mut self, spec: &JobSpec, live: &Live, dev: Option<DeviceInfo>, device_id: &str) -> Result<JobSummary, UserError> {
        let on_gpu = dev.as_ref().is_some_and(|d| d.kind.is_gpu());
        let err = |e: anyhow::Error| UserError::from_anyhow(&e, on_gpu);
        let prog = Arc::new(Progress::new());
        follow(live, &prog);
        // look at the file before touching the model or the output path
        let input = spec.input();
        let idx = tn_codec::inspect_file(input, false).map_err(err)?;
        let archive = idx.trailer.entries.is_some();
        let text_bytes: u64 = idx.blocks.iter().map(|b| b.meta.text_len()).sum();
        let provider = self.provider(device_id, spec.device == DeviceChoice::Auto, spec.model_dir.as_deref());
        provider.set_progress(Some(prog.clone()));
        let mut tap = Tap { inner: provider, live, decoding: true };
        let (mut files, mut skipped) = (1u64, Vec::new());
        let st = if spec.op == Op::Test {
            // decode everything, write nothing
            let st = tn_codec::test_file(input, &DecodeOptions::default(), &mut tap, &prog).map_err(err)?;
            files = idx.trailer.entries.as_ref().map(|e| e.iter().filter(|e| e.kind == container::EntryKind::File).count() as u64).unwrap_or(1);
            st
        } else if archive {
            // into a folder; on an error or a cancel the codec removes whatever it created
            let xopts = tn_codec::archive::ExtractOptions { overwrite: spec.overwrite, rename_existing: spec.rename_existing, ..Default::default() };
            let (st, report) = if spec.select.is_empty() && spec.base.is_empty() {
                tn_codec::extract_archive(input, &spec.output, xopts, &DecodeOptions::default(), &mut tap, &prog).map_err(err)?
            } else {
                // only the blocks that hold the chosen files are decoded
                tn_codec::extract_archive_selected(input, &spec.output, &spec.select, &spec.base, xopts, &DecodeOptions::default(), &mut tap, &prog).map_err(err)?
            };
            files = report.files;
            skipped = report.skipped;
            skipped.extend(report.renamed.iter().map(|(e, p)| format!("{e}: saved as {} (the name was taken)", p.display())));
            live.set_phase(Phase::Finishing);
            st
        } else {
            if let Some(dir) = spec.output.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display())).map_err(err)?;
            }
            // written as `<name>.part` and renamed when complete, by the codec
            let st = tn_codec::decompress_file(input, &spec.output, spec.overwrite, &DecodeOptions::default(), &mut tap, &prog).map_err(err)?;
            live.set_phase(Phase::Finishing);
            st
        };
        let s = prog.snapshot();
        let total = idx.trailer.original_size;
        let text_bytes = if total > 0 && st.original < total { (text_bytes as u128 * st.original as u128 / total as u128) as u64 } else { text_bytes };
        Ok(JobSummary {
            output: spec.result.clone(),
            original_bytes: st.original,
            compressed_bytes: st.compressed,
            tokens: st.tokens,
            text_bytes,
            binary_bytes: st.original.saturating_sub(text_bytes),
            blocks: st.blocks,
            streams: st.max_streams,
            setup_secs: s.load_ns as f64 * 1e-9,
            work_secs: (s.model_ns + s.coder_ns + s.host_ns) as f64 * 1e-9,
            verify_secs: 0.0,
            model_secs: s.model_ns as f64 * 1e-9,
            coder_secs: s.coder_ns as f64 * 1e-9,
            engine: st.engine.unwrap_or_default(),
            verified: true,
            device: dev,
            archive,
            files,
            skipped,
        })
    }

    fn calibrate_inner(&mut self, live: &Live, dev: Option<DeviceInfo>, device_id: &str, fallback: bool, model_dir: Option<&Path>) -> Result<Calibration, UserError> {
        let on_gpu = dev.as_ref().is_some_and(|d| d.kind.is_gpu());
        let err = |e: anyhow::Error| UserError::from_anyhow(&e, on_gpu);
        let prog = Arc::new(Progress::new());
        follow(live, &prog);
        let provider = self.provider(device_id, fallback, model_dir);
        provider.set_progress(Some(prog.clone()));
        // the runtime's own measurement: one compression batch and a few decoding steps at
        // 1, 8 and 32 streams (about a second on a GPU, several on a CPU, plus the model load)
        let speed = tn_runtime::benchmark(provider, &prog).map_err(err)?;
        if !(speed.compress_tokens_per_sec.is_finite() && speed.compress_tokens_per_sec > 0.0) {
            return Err(UserError::other("the speed measurement produced no result"));
        }
        live.set_engine(&speed.engine.name);
        live.set_device_mem(speed.engine.device_bytes);
        if !speed.engine.is_gpu {
            live.engine_is_cpu();
        }
        let dev = dev.unwrap_or_else(|| DeviceInfo::cpu(device::cpu_threads()));
        let steps = |v: &[(usize, f64)]| v.iter().map(|&(n, t)| (n as u64, t)).collect::<Vec<_>>();
        Ok(Calibration {
            device_key: dev.key(),
            device_label: dev.label(),
            compress_bps: speed.compress_tokens_per_sec * BYTES_PER_TOKEN,
            // only when it really is faster: a noisy measurement must not slow the estimate down
            compress_bps_start: Some(speed.compress_tokens_per_sec_start * BYTES_PER_TOKEN).filter(|s| s.is_finite() && *s > speed.compress_tokens_per_sec * BYTES_PER_TOKEN),
            extract_bps: None,
            extract_points: Vec::new(),
            decode_steps: steps(&speed.decode_step_secs),
            decode_steps_start: steps(&speed.decode_step_secs_start),
            window: speed.window as u64,
            tokens_per_sec: speed.compress_tokens_per_sec,
            // a provider that was already warm says nothing about the loading time, and neither
            // does a load that had to download the model first
            setup_secs: if speed.load_secs > 0.5 && !speed.load_included_download { speed.load_secs } else { DEFAULT_SETUP_SECS },
            measured_unix: crate::config::unix_now(),
            app_version: crate::APP_VERSION.to_string(),
        })
    }
}

/// Loading time assumed until one has been measured.
const DEFAULT_SETUP_SECS: f64 = 5.0;

/// Make `live` show what `prog` reports, and forward the user's cancel request to it.
fn follow(live: &Live, prog: &Arc<Progress>) {
    let p = prog.clone();
    let source: ProgressSource = Arc::new(move || {
        let s = p.snapshot();
        let phase = match s.phase {
            tn_codec::Phase::Idle | tn_codec::Phase::Scanning => Phase::Preparing,
            tn_codec::Phase::DownloadingModel => Phase::Downloading,
            tn_codec::Phase::LoadingModel => Phase::LoadingModel,
            // the read-back check that "Double-check" adds after compressing
            tn_codec::Phase::Compressing | tn_codec::Phase::Decoding | tn_codec::Phase::Verifying if s.pass == 1 => Phase::Verifying,
            tn_codec::Phase::Compressing | tn_codec::Phase::Decoding => Phase::Working,
            tn_codec::Phase::Verifying | tn_codec::Phase::Done => Phase::Finishing,
        };
        Reading {
            phase: Some(phase),
            done_bytes: s.done_bytes,
            total_bytes: s.total_bytes,
            tokens: s.tokens,
            model_nanos: s.model_ns,
            coder_nanos: s.coder_ns,
            host_nanos: s.host_ns,
            download_done: s.aux_done,
            download_total: s.aux_total,
            engine: s.engine,
            entry: (s.entry_count > 0).then(|| (s.entry_index, s.entry_count, s.entry_path)),
        }
    });
    let p = prog.clone();
    let cancel: CancelHook = Arc::new(move || p.cancel());
    live.attach(Some(source), Some(cancel));
}

/// Tells the window about each engine the runtime hands to the pipeline: its name, the
/// device memory it really takes, and how many streams it steps together (fewer than asked
/// for when the device's memory is short).
struct Tap<'a> {
    inner: &'a mut LocalProvider,
    live: &'a Live,
    /// extracting: the streams of a block are stepped together
    decoding: bool,
}

impl ModelProvider for Tap<'_> {
    fn select(&mut self, want: Option<&Header>) -> anyhow::Result<ModelInfo> {
        self.inner.select(want)
    }
    fn tokenizer(&mut self) -> anyhow::Result<Arc<TextTokenizer>> {
        self.inner.tokenizer()
    }
    fn engine(&mut self, req: &EngineReq) -> anyhow::Result<Engine> {
        let e = self.inner.engine(req)?;
        self.live.set_engine(&e.name);
        if self.inner.last_engine().is_some_and(|i| !i.is_gpu) {
            // "Automatic" gave the graphics card up: the job runs on the CPU
            self.live.engine_is_cpu();
        }
        self.live.set_device_mem(self.inner.last_engine().map(|i| i.device_bytes).unwrap_or(0));
        if e.max_seqs < req.max_seqs {
            // the device's memory does not hold this many: the runtime steps the streams in
            // several groups (same result, slower)
            self.live.set_streams_reduced(req.max_seqs as u64, e.max_seqs.max(1) as u64);
        } else if self.decoding {
            self.live.set_streams(req.max_seqs.max(1) as u64);
        }
        Ok(e)
    }
    fn recycle(&mut self, engine: Engine) {
        self.inner.recycle(engine)
    }
    fn closing_check(&mut self, engine: &mut Engine) -> anyhow::Result<()> {
        self.inner.closing_check(engine)
    }
    fn redo_elsewhere(&mut self) -> bool {
        self.inner.redo_elsewhere()
    }
}

/// Read the header and the structure of a `.tnc` file, every payload checksum included.
pub fn inspect_tnc(path: &Path) -> Result<TncInfo, UserError> {
    read_tnc(path, true)
}

/// Header, block list and file table only (no payload is read): for browsing inside.
pub fn list_tnc(path: &Path) -> Result<TncInfo, UserError> {
    read_tnc(path, false)
}

fn read_tnc(path: &Path, verify_payloads: bool) -> Result<TncInfo, UserError> {
    let err = |e: anyhow::Error| UserError::from_anyhow(&e, false);
    let f = std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display())).map_err(err)?;
    let file_bytes = f.metadata().map(|m| m.len()).unwrap_or(0);
    let h = Header::read(&mut BufReader::new(f)).map_err(|e| UserError::from_format(&e))?;
    let mut info = TncInfo {
        path: path.to_path_buf(),
        file_bytes,
        format_version: h.format_version,
        numerics: h.numerics.clone(),
        model_repo: h.model.repo.clone(),
        model_revision: h.model.revision.clone(),
        weights_sha256: hex(&h.model.weights_sha256),
        tokenizer_sha256: hex(&h.tokenizer_sha256),
        window: h.window,
        sinks: h.sinks,
        attention_bits: h.attention_bits,
        predictor: if h.predictor.is_empty() { "language model only".to_string() } else { h.predictor.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", ") },
        coder: format!("{}, {}-bit", if h.coder_id == container::CODER_RC56 { "rc56".to_string() } else { format!("coder {}", h.coder_id) }, h.cdf_bits),
        block_size: h.block_size,
        max_streams_bound: h.max_streams,
        creator: h.creator.clone(),
        archive: h.content_kind == container::CONTENT_ARCHIVE,
        original_bytes: None,
        entries: Vec::new(),
        body: None,
        problem: None,
    };
    let table = |entries: &[container::Entry]| -> Vec<EntryInfo> {
        entries
            .iter()
            .map(|e| EntryInfo {
                kind: match e.kind {
                    container::EntryKind::File => EntryType::File,
                    container::EntryKind::Dir => EntryType::Folder,
                    container::EntryKind::Symlink => EntryType::Link,
                },
                path: e.path.clone(),
                size: e.size,
                modified_unix: e.mtime.map(|m| m.0),
            })
            .collect()
    };
    match tn_codec::inspect_file(path, verify_payloads) {
        Ok(idx) => {
            let t = &idx.trailer;
            info.original_bytes = Some(t.original_size);
            info.entries = t.entries.as_deref().map(table).unwrap_or_default();
            let (mut text, mut bin, mut text_stored, mut bin_stored) = (0u64, 0u64, 0u64, 0u64);
            for b in &idx.blocks {
                text += b.meta.text_len();
                bin += b.meta.blob_raw_len;
                text_stored += b.meta.streams.iter().map(|s| s.1).sum::<u64>();
                bin_stored += b.meta.blob_stored_len;
            }
            info.body = Some(TncBody {
                original_bytes: t.original_size,
                blocks: idx.blocks.len() as u64,
                tokens: t.token_count,
                streams: idx.max_streams() as u64,
                text_bytes: text,
                text_stored_bytes: text_stored,
                binary_bytes: bin,
                binary_stored_bytes: bin_stored,
                checksum_name: if t.checksum_alg == container::CHECKSUM_BLAKE3_256 { "BLAKE3".to_string() } else { format!("checksum {}", t.checksum_alg) },
                checksum_hex: hex(&t.checksum),
                payload_checksums_ok: verify_payloads,
            });
        }
        Err(e) => {
            // a damaged archive may still have a readable file table at its end
            if let Ok((_, t)) = tn_codec::files::read_ends(path) {
                info.entries = t.entries.as_deref().map(table).unwrap_or_default();
                info.original_bytes = Some(t.original_size);
            }
            info.problem = Some(UserError::from_anyhow(&e, false));
        }
    }
    Ok(info)
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "the compressor stopped unexpectedly".to_string())
}

impl RealBackend {
    /// Out-of-memory and lost devices arrive as typed errors. This only keeps a bug (a
    /// panic) in the libraries from taking the worker thread, and with it the window, down:
    /// it is reported as it is, and the next job starts with a fresh provider.
    fn guarded<T>(&mut self, f: impl FnOnce(&mut RealBackend) -> Result<T, UserError>) -> Result<T, UserError> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(self))) {
            Ok(r) => r,
            Err(p) => {
                self.slot = None;
                Err(UserError::other(format!("internal error: {}", panic_text(p))))
            }
        }
    }
}

impl CodecBackend for RealBackend {
    fn name(&self) -> &'static str {
        "tn-codec"
    }

    fn devices(&mut self) -> Vec<DeviceInfo> {
        self.device_list().to_vec()
    }

    fn calibrate(&mut self, device: &DeviceChoice, model_dir: Option<&Path>, live: &Live) -> Result<Calibration, UserError> {
        let (dev, id) = self.resolve(device);
        live.set_device(dev.clone());
        live.set_phase(Phase::Preparing);
        let auto = *device == DeviceChoice::Auto;
        let r = self.guarded(|me| me.calibrate_inner(live, dev.clone(), &id, auto, model_dir));
        // after a fallback the CPU was measured: the figures belong to the CPU
        let ran = self.after_run(&dev, &r);
        r.map(|mut c| {
            if let Some(d) = ran.filter(|d| d.kind == DeviceKind::Cpu && dev.as_ref().is_some_and(|g| g.kind.is_gpu())) {
                c.device_key = d.key();
                c.device_label = d.label();
            }
            c
        })
    }

    fn run(&mut self, spec: &JobSpec, live: &Live) -> Result<JobSummary, UserError> {
        let (dev, id) = self.resolve(&spec.device);
        live.set_device(dev.clone());
        live.set_phase(Phase::Preparing);
        let r = self.guarded(|me| match spec.op {
            Op::Compress => me.compress(spec, live, dev.clone(), &id),
            Op::Extract | Op::Test => me.extract(spec, live, dev.clone(), &id),
        });
        let ran = self.after_run(&dev, &r);
        r.map(|mut s| {
            s.device = ran;
            s
        })
    }

    fn take_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }

    fn take_devices_changed(&mut self) -> bool {
        std::mem::take(&mut self.devices_changed)
    }

    fn tools(&self) -> Tools {
        Tools { inspect: Arc::new(inspect_tnc), list: Arc::new(list_tnc), model_status: Arc::new(model_status) }
    }
}

/// Where the language model is and whether it is complete.
pub fn model_status(model_dir: Option<&Path>) -> ModelStatus {

    match model_store::status(model_dir) {
        Ok(s) => ModelStatus {
            name: s.repo.rsplit('/').next().unwrap_or(s.name).to_string(),
            folder: s.dir.clone(),
            folder_source: match s.source {
                DirSource::Cache => "automatic".to_string(),
                DirSource::Env(v) => format!("${v}"),
                DirSource::Flag => "Settings".to_string(),
            },
            installed: s.missing.is_empty(),
            download_bytes: s.download_bytes,
            can_download: s.auto_download,
            problem: None,
        },
        Err(e) => ModelStatus { problem: Some(format!("{e:#}")), ..Default::default() },
    }
}

/// Sleep helper for callers that poll (kept here so tests of the real backend share it).
pub fn wait_until(mut done: impl FnMut() -> bool, timeout: Duration) -> bool {
    let end = Instant::now() + timeout;
    while !done() {
        if Instant::now() >= end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::errors::ErrorKind;

    #[test]
    fn not_a_tnc_file_is_reported_plainly() {
        let d = crate::testutil::temp_dir("real-inspect");
        let p = d.join("notes.tnc");
        std::fs::write(&p, b"this is not a container").unwrap();
        assert_eq!(inspect_tnc(&p).unwrap_err().kind, ErrorKind::NotTnc);
        assert_eq!(inspect_tnc(&d.join("missing.tnc")).unwrap_err().kind, ErrorKind::FileMissing);
    }
}
