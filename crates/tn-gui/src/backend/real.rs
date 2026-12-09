//! The real compressor: `tn-codec` driven through `tn-runtime` (model store, device
//! selection, engine reuse) on the CPU or a wgpu adapter.

use super::{Calibration, CancelHook, CodecBackend, EntryInfo, EntryType, JobSpec, JobSummary, Live, ModelStatus, Op, PartFile, Phase, ProgressSource, Reading, TncBody, TncInfo, Tools};
use crate::device::{self, DeviceChoice, DeviceInfo, DeviceKind};
use crate::errors::{ErrorKind, UserError};
use crate::estimate::BYTES_PER_TOKEN;
use anyhow::Context;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tn_codec::container::{self, hex, Header};
use tn_codec::pipeline::{self, DecodeOptions, Engine, EngineReq, ModelInfo, ModelProvider, Params};
use tn_codec::tokens::TextTokenizer;
use tn_codec::{Progress, Snapshot};
use tn_model::ModelConfig;
use tn_runtime::model_store::{self, DirSource, Hooks};
use tn_runtime::LocalProvider;

/// Calibration works for at least this long after its first model step...
const CALIBRATION_SECS: f64 = 1.0;
/// ...and gives up waiting for a second step after this long (very slow devices).
const CALIBRATION_MAX_SECS: f64 = 20.0;

struct Slot {
    device_id: String,
    model_dir: Option<PathBuf>,
    provider: LocalProvider,
}

pub struct RealBackend {
    slot: Option<Slot>,
    devices: Option<Vec<DeviceInfo>>,
}

impl Default for RealBackend {
    fn default() -> Self {
        RealBackend::new()
    }
}

impl RealBackend {
    pub fn new() -> RealBackend {
        RealBackend { slot: None, devices: None }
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
                gpus.push(DeviceInfo::gpu(&d.name, &d.backend, kind, &d.detail));
            }
            self.devices = Some(device::order_devices(gpus, DeviceInfo::cpu(device::cpu_threads())));
        }
        self.devices.as_deref().unwrap()
    }

    /// The device a choice means on this machine, and the id the runtime knows it by.
    fn resolve(&mut self, choice: &DeviceChoice) -> (Option<DeviceInfo>, String) {
        let dev = device::resolve(choice, self.device_list()).cloned();
        let id = match &dev {
            Some(d) => runtime_id(d),
            None => "auto".to_string(),
        };
        (dev, id)
    }

    /// The provider for (device, model folder); a new one when either changed. Returns
    /// whether it is new (the model is not loaded yet).
    fn provider(&mut self, device_id: &str, model_dir: Option<&Path>) -> (&mut LocalProvider, bool) {
        let same = self.slot.as_ref().is_some_and(|s| s.device_id == device_id && s.model_dir.as_deref() == model_dir);
        if !same {
            // drop the old engines first: they hold device memory
            self.slot = None;
            self.slot = Some(Slot { device_id: device_id.to_string(), model_dir: model_dir.map(|p| p.to_path_buf()), provider: LocalProvider::with_hooks(model_dir.map(|p| p.to_path_buf()), device_id, Hooks::quiet()) });
        }
        (&mut self.slot.as_mut().unwrap().provider, !same)
    }

    fn compress(&mut self, spec: &JobSpec, live: &Live, dev: Option<DeviceInfo>, device_id: &str) -> Result<JobSummary, UserError> {
        let on_gpu = dev.as_ref().is_some_and(|d| d.kind.is_gpu());
        let err = |e: anyhow::Error| to_user_error(&e, on_gpu);
        let prog = Arc::new(Progress::new());
        follow(live, &prog, false);
        live.set_streams(spec.streams as u64);
        ensure_model(spec.model_dir.as_deref(), &prog).map_err(err)?;

        let archive = spec.archive || tn_codec::files::needs_archive(&spec.inputs);
        let mut out = PartFile::create(&spec.output, spec.overwrite)?;
        let params = Params { max_streams: spec.streams.max(1), creator: Some(format!("TurboNacrith {}", crate::APP_VERSION)), ..Default::default() };
        let cfg_dir = model_folder(spec.model_dir.as_deref());
        let (provider, _) = self.provider(device_id, spec.model_dir.as_deref());
        let mut tap = Tap { inner: provider, live, on_gpu, cfg_dir, report_streams: false };
        let mut skipped = Vec::new();
        let st = if archive {
            // the same steps as tn_codec::files::compress_paths, but with our own part file
            // so that the result can be double-checked before it gets its final name
            let mut found = tn_codec::archive::collect(&spec.inputs).map_err(err)?;
            let own: Vec<PathBuf> = [spec.output.as_path(), out.part_path()].iter().filter_map(|p| std::path::absolute(p).ok()).collect();
            found.items.retain(|it| match std::path::absolute(&it.source) {
                Ok(a) if own.contains(&a) => {
                    found.total_bytes = found.total_bytes.saturating_sub(it.entry.size);
                    false
                }
                _ => true,
            });
            prog.set_total(found.total_bytes);
            skipped = std::mem::take(&mut found.skipped);
            let mut src = tn_codec::archive::ArchiveSource::new(found.items);
            pipeline::compress_content(&mut src, None, out.writer(), &params, &mut tap, &prog).map_err(err)?
        } else {
            let input = spec.input();
            let f = std::fs::File::open(input).with_context(|| format!("cannot open {}", input.display())).map_err(err)?;
            let len = f.metadata().with_context(|| format!("cannot read {}", input.display())).map_err(err)?.len();
            let mut reader = BufReader::with_capacity(1 << 20, f);
            pipeline::compress(&mut reader, Some(len), out.writer(), &params, &mut tap, &prog).map_err(err)?
        };
        let s = prog.snapshot();

        let mut verify_secs = 0.0;
        if spec.verify {
            // read the finished file back before it gets its final name
            out.close().context("writing the output").map_err(err)?;
            let t = Instant::now();
            let prog2 = Arc::new(Progress::new());
            follow(live, &prog2, true);
            let part = std::fs::File::open(out.part_path()).context("reading the compressed file back").map_err(err)?;
            let mut sink = HashSink { hasher: blake3::Hasher::new(), bytes: 0 };
            pipeline::decompress(&mut BufReader::with_capacity(1 << 20, part), &mut sink, &mut tap, &DecodeOptions::default(), &prog2).map_err(err)?;
            if sink.bytes != st.original || sink.hasher.finalize().as_bytes()[..] != st.blake3[..] {
                return Err(UserError::new(
                    ErrorKind::Other,
                    "The double-check failed",
                    "Extracting the new file did not give back exactly the original, so the new file was thrown away. Your original file is untouched.",
                    Some("Please report this: it should never happen. Switching the device to CPU may work around it."),
                    format!("verify after compress: {} bytes back, {} expected, or BLAKE3 differs", sink.bytes, st.original),
                ));
            }
            verify_secs = t.elapsed().as_secs_f64();
        }
        live.set_phase(Phase::Finishing);
        out.commit().context("writing the output").map_err(err)?;
        Ok(JobSummary {
            output: spec.result.clone(),
            original_bytes: st.original,
            compressed_bytes: st.compressed,
            tokens: st.tokens,
            text_bytes: st.text_bytes,
            binary_bytes: st.binary_bytes,
            blocks: st.blocks,
            streams: st.max_streams,
            setup_secs: s.load_ns as f64 * 1e-9,
            work_secs: (s.model_ns + s.coder_ns + s.host_ns) as f64 * 1e-9,
            verify_secs,
            model_secs: s.model_ns as f64 * 1e-9,
            coder_secs: s.coder_ns as f64 * 1e-9,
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
        let err = |e: anyhow::Error| to_user_error(&e, on_gpu);
        let prog = Arc::new(Progress::new());
        follow(live, &prog, false);
        // look at the file before touching the model or the output path
        let input = spec.input();
        let idx = tn_codec::inspect_file(input, false).map_err(err)?;
        let archive = idx.trailer.entries.is_some();
        let text_bytes: u64 = idx.blocks.iter().map(|b| b.meta.text_len()).sum();
        if idx.tokens() > 0 {
            ensure_model(spec.model_dir.as_deref(), &prog).map_err(err)?;
        }
        let cfg_dir = model_folder(spec.model_dir.as_deref());
        let (provider, _) = self.provider(device_id, spec.model_dir.as_deref());
        let mut tap = Tap { inner: provider, live, on_gpu, cfg_dir, report_streams: true };
        let (mut files, mut skipped) = (1u64, Vec::new());
        let st = if archive {
            // into a folder; on an error or a cancel the codec removes whatever it created
            let xopts = tn_codec::archive::ExtractOptions { overwrite: spec.overwrite, ..Default::default() };
            let (st, report) = tn_codec::extract_archive(input, &spec.output, xopts, &DecodeOptions::default(), &mut tap, &prog).map_err(err)?;
            files = report.files;
            skipped = report.skipped;
            live.set_phase(Phase::Finishing);
            st
        } else {
            let f = std::fs::File::open(input).with_context(|| format!("cannot open {}", input.display())).map_err(err)?;
            let mut reader = BufReader::with_capacity(1 << 20, f);
            let mut out = PartFile::create(&spec.output, spec.overwrite)?;
            let st = pipeline::decompress(&mut reader, out.writer(), &mut tap, &DecodeOptions::default(), &prog).map_err(err)?;
            live.set_phase(Phase::Finishing);
            out.commit().context("writing the output").map_err(err)?;
            st
        };
        let s = prog.snapshot();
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

    fn calibrate_inner(&mut self, live: &Live, dev: Option<DeviceInfo>, device_id: &str, model_dir: Option<&Path>) -> Result<Calibration, UserError> {
        let on_gpu = dev.as_ref().is_some_and(|d| d.kind.is_gpu());
        let err = |e: anyhow::Error| to_user_error(&e, on_gpu);
        let prog = Arc::new(Progress::new());
        follow(live, &prog, false);
        ensure_model(model_dir, &prog).map_err(err)?;

        // (time, tokens) after every model step; stop once enough has been seen
        let marks: Arc<Mutex<Vec<(Instant, u64)>>> = Arc::new(Mutex::new(Vec::new()));
        let enough = Arc::new(AtomicBool::new(false));
        {
            let (marks, enough, weak) = (marks.clone(), enough.clone(), Arc::downgrade(&prog));
            prog.set_callback(move |s: &Snapshot| {
                if s.phase != tn_codec::Phase::Compressing || s.steps == 0 {
                    return;
                }
                let mut m = marks.lock().unwrap();
                if m.last().is_some_and(|l| l.1 == s.tokens) {
                    return;
                }
                m.push((Instant::now(), s.tokens));
                let since_first = m[0].0.elapsed().as_secs_f64();
                if (m.len() >= 3 && since_first >= CALIBRATION_SECS) || since_first >= CALIBRATION_MAX_SECS {
                    enough.store(true, Ordering::SeqCst);
                    if let Some(p) = weak.upgrade() {
                        p.cancel();
                    }
                }
            });
        }
        let sample = calibration_text(1 << 20);
        let params = Params { max_streams: 1, creator: None, ..Default::default() };
        let cfg_dir = model_folder(model_dir);
        let (provider, fresh) = self.provider(device_id, model_dir);
        let mut tap = Tap { inner: provider, live, on_gpu, cfg_dir, report_streams: false };
        let res = pipeline::compress(&mut sample.as_bytes(), Some(sample.len() as u64), &mut std::io::sink(), &params, &mut tap, &prog);
        match res {
            Ok(_) => {}
            Err(e) if tn_codec::is_cancelled(&e) && enough.load(Ordering::SeqCst) && !live.is_cancelled() => {}
            Err(e) => return Err(err(e)),
        }
        let s = prog.snapshot();
        let m = marks.lock().unwrap();
        // the first step includes warm-up (pipeline creation, caches): measure from its end
        let tokens_per_sec = match (m.first(), m.last()) {
            (Some(a), Some(b)) if b.1 > a.1 && b.0 > a.0 => (b.1 - a.1) as f64 / (b.0 - a.0).as_secs_f64(),
            _ => s.tokens as f64 / ((s.model_ns + s.coder_ns) as f64 * 1e-9).max(1e-3),
        };
        if !(tokens_per_sec.is_finite() && tokens_per_sec > 0.0) {
            return Err(UserError::other("the speed measurement produced no result"));
        }
        let dev = dev.unwrap_or_else(|| DeviceInfo::cpu(device::cpu_threads()));
        Ok(Calibration {
            device_key: dev.key(),
            device_label: dev.label(),
            compress_bps: tokens_per_sec * BYTES_PER_TOKEN,
            extract_bps: None, extract_points: Vec::new(),
            tokens_per_sec,
            // a provider that was already warm says nothing about the loading time
            setup_secs: if fresh { s.load_ns as f64 * 1e-9 } else { DEFAULT_SETUP_SECS },
            measured_unix: crate::config::unix_now(),
            app_version: crate::APP_VERSION.to_string(),
        })
    }
}

/// Loading time assumed until one has been measured.
const DEFAULT_SETUP_SECS: f64 = 5.0;

/// The id `tn-runtime` selects a device by.
fn runtime_id(d: &DeviceInfo) -> String {
    match &d.choice {
        DeviceChoice::Cpu | DeviceChoice::Auto if d.kind == DeviceKind::Cpu => "cpu".to_string(),
        // the runtime splits the id at ':' and matches the adapter name by substring
        DeviceChoice::Gpu(name) => format!("gpu:{}", name.split(':').next().unwrap_or("")),
        _ => "auto".to_string(),
    }
}

fn to_user_error(e: &anyhow::Error, on_gpu: bool) -> UserError {
    if tn_codec::is_cancelled(e) {
        return UserError::cancelled();
    }
    UserError::from_anyhow(e, on_gpu)
}

/// Make `live` show what `prog` reports, and forward the user's cancel request to it.
/// `verifying`: this run is the double-check after compressing.
fn follow(live: &Live, prog: &Arc<Progress>, verifying: bool) {
    let p = prog.clone();
    let source: ProgressSource = Arc::new(move || {
        let s = p.snapshot();
        let phase = match s.phase {
            _ if verifying => Phase::Verifying,
            tn_codec::Phase::Idle | tn_codec::Phase::Scanning => Phase::Preparing,
            tn_codec::Phase::DownloadingModel => Phase::Downloading,
            tn_codec::Phase::LoadingModel => Phase::LoadingModel,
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
        }
    });
    let p = prog.clone();
    let cancel: CancelHook = Arc::new(move || p.cancel());
    live.attach(Some(source), Some(cancel));
}

/// Download the model into the app's cache folder if it is not on this computer yet, with
/// progress and cancellation through `prog`. A folder chosen by the user is never filled
/// behind their back: a missing file there is reported by the run itself.
fn ensure_model(model_dir: Option<&Path>, prog: &Arc<Progress>) -> anyhow::Result<()> {
    let st = model_store::status(model_dir)?;
    if !st.missing.is_empty() && st.auto_download {
        model_store::install(model_dir, &Hooks { print: false, log: None, progress: Some(prog.clone()) })?;
    }
    Ok(())
}

fn model_folder(model_dir: Option<&Path>) -> Option<PathBuf> {
    model_store::status(model_dir).ok().map(|s| s.dir)
}

/// Watches the engines the runtime hands to the pipeline: their name, how many streams they
/// decode together, and how much device memory their buffers take.
struct Tap<'a> {
    inner: &'a mut LocalProvider,
    live: &'a Live,
    on_gpu: bool,
    cfg_dir: Option<PathBuf>,
    report_streams: bool,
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
        if self.report_streams {
            self.live.set_streams(req.max_seqs.min(e.max_seqs).max(1) as u64);
        }
        let mem = match (&self.cfg_dir, self.on_gpu) {
            (Some(dir), true) => ModelConfig::load(dir).map(|c| gpu_memory_estimate(&c, req.window, req.sinks, req.att16, e.max_batch, e.max_seqs)).unwrap_or(0),
            _ => 0,
        };
        self.live.set_device_mem(mem);
        Ok(e)
    }
    fn recycle(&mut self, engine: Engine) {
        self.inner.recycle(engine)
    }
}

/// Bytes of device memory the wgpu backend allocates for one engine: the int8 weights plus
/// the buffers of `tn_gpu::GpuBackend::new` (activations for `max_batch` rows, key/value
/// cache for `max_seqs` sequences). An estimate that mirrors that code; the driver's own
/// overhead is not included.
pub fn gpu_memory_estimate(c: &ModelConfig, window: usize, sinks: usize, att16: bool, max_batch: usize, max_seqs: usize) -> u64 {
    let (h, mlp, voc, nl, nh, nkv) = (c.hidden as u64, c.mlp as u64, c.vocab as u64, c.n_layers as u64, c.n_heads as u64, c.n_kv as u64);
    let (qd, kvd) = (c.q_dim() as u64, c.kv_dim() as u64);
    let (window, sinks, max_batch, max_seqs) = (window as u64, sinks as u64, max_batch as u64, max_seqs as u64);
    // weights: one byte per parameter, embedding shared with the output head
    let per_layer = h * (qd + 2 * kvd) + qd * h + h * 2 * mlp + mlp * h;
    let weights = voc * h + nl * per_layer;
    // activations for nmax rows
    let nmax = max_batch.max(max_seqs);
    let w_max = tn_gpu::W_MAX as u64;
    let chunks = w_max / 128; // attention chunks per row (default chunk of 128 keys)
    let per_row = 12 + h * 4 + 2 * mlp.max(h) + 8 + (2 * mlp).max(qd + 2 * kvd) * 4 + qd * if att16 { 2 } else { 1 } + nh * 8 + 8 + 16 + nh * w_max * 4 + 2 * nh * chunks * 4 + nh * chunks * 64 * 4 + voc * 4 + (1 + sinks) * 64 * 4;
    // key/value cache: ring of window + max_batch positions plus the sinks, per layer and sequence
    let kw = if att16 { 32 } else { 16 };
    let heads = nl * max_seqs * (window + max_batch + sinks) * nkv;
    let kv = heads * kw * 4 * 2 + heads * 8 + nl * max_seqs * sinks.max(1) * kvd * 4;
    weights + nmax * per_row + kv
}

struct HashSink {
    hasher: blake3::Hasher,
    bytes: u64,
}

impl Write for HashSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.hasher.update(buf);
        self.bytes += buf.len() as u64;
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// English text for the speed measurement. The model costs the same per token whatever the
/// text is, so a repeated passage measures speed as well as a book would.
fn calibration_text(bytes: usize) -> String {
    const PASSAGE: &str = "It was the kind of morning that made the whole town move slowly. The baker had opened his shop before sunrise, as he did every day, and the smell of warm bread drifted down the narrow street toward the harbour. A few fishing boats were already coming back, low in the water, followed by a patient cloud of gulls. Nobody hurried. The post office would open at nine, the school bell would ring a little after, and until then there was nothing to do but watch the light change on the water and wonder whether the weather would hold until the weekend.\n\nAnna had lived here all her life and still noticed these things. She kept a small notebook in her coat pocket, and on most mornings she wrote a line or two in it: the colour of the sky, the name of a boat she had not seen before, something a neighbour had said. \"You could write a book with all that,\" her brother told her once. \"Perhaps I will,\" she answered, \"when I have understood what it is about.\"\n\n";
    let mut s = String::with_capacity(bytes + PASSAGE.len());
    while s.len() < bytes {
        s.push_str(PASSAGE);
    }
    s
}

/// Read the header and the structure of a `.tnc` file.
pub fn inspect_tnc(path: &Path) -> Result<TncInfo, UserError> {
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
    match tn_codec::inspect_file(path, true) {
        Ok(idx) => {
            let t = &idx.trailer;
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
                payload_checksums_ok: true,
            });
        }
        Err(e) => {
            // a damaged archive may still have a readable file table at its end
            if let Ok((_, t)) = tn_codec::files::read_ends(path) {
                info.entries = t.entries.as_deref().map(table).unwrap_or_default();
            }
            info.problem = Some(UserError::from_anyhow(&e, false));
        }
    }
    Ok(info)
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "the compressor stopped unexpectedly".to_string())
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
        let on_gpu = dev.as_ref().is_some_and(|d| d.kind.is_gpu());
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.calibrate_inner(live, dev, &id, model_dir))) {
            Ok(r) => r,
            Err(p) => {
                self.slot = None;
                Err(UserError::from_text(&panic_text(p), on_gpu))
            }
        }
    }

    fn run(&mut self, spec: &JobSpec, live: &Live) -> Result<JobSummary, UserError> {
        let (dev, id) = self.resolve(&spec.device);
        live.set_device(dev.clone());
        live.set_phase(Phase::Preparing);
        let on_gpu = dev.as_ref().is_some_and(|d| d.kind.is_gpu());
        // The GPU layer reports some failures (out of memory, lost device) by panicking:
        // turn those into an error message and start with a fresh provider next time.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match spec.op {
            Op::Compress => self.compress(spec, live, dev, &id),
            Op::Extract => self.extract(spec, live, dev, &id),
        }));
        match res {
            Ok(r) => r,
            Err(p) => {
                self.slot = None;
                let text = panic_text(p);
                let mut e = UserError::from_text(&text, on_gpu);
                if e.kind == ErrorKind::Other && on_gpu {
                    e = UserError::from_text(&format!("gpu: {text}"), true);
                }
                Err(e)
            }
        }
    }

    fn tools(&self) -> Tools {
        Tools { inspect: Arc::new(inspect_tnc), model_status: Arc::new(model_status) }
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

    fn smollm2() -> ModelConfig {
        ModelConfig { n_layers: 30, hidden: 576, mlp: 1536, n_heads: 9, n_kv: 3, head_dim: 64, vocab: 49152, rope_theta: 10000.0, rms_eps: 1e-5 }
    }

    #[test]
    fn memory_estimate_matches_the_engine_notes() {
        let c = smollm2();
        // README: "KV cache per stream (window 2048): att8 25.1 MB, att16 48.7 MB"
        let per_stream = |att16| (gpu_memory_estimate(&c, 2048, 4, att16, 1, 33) - gpu_memory_estimate(&c, 2048, 4, att16, 1, 1)) as f64 / 32.0;
        let mb8 = per_stream(false) / 1e6;
        let mb16 = per_stream(true) / 1e6;
        assert!((mb8 - 25.1).abs() < 0.9, "{mb8}");
        assert!((mb16 - 48.7).abs() < 1.2, "{mb16}");
        // the weights are about one byte per parameter of a 135M-parameter model
        let small = gpu_memory_estimate(&c, 2048, 4, false, 1, 1) as f64 / 1e6;
        assert!(small > 130.0 && small < 200.0, "{small}");
        // compressing (1024 rows per call) needs a few hundred MB, extracting 32 streams about 1 GB
        let enc = gpu_memory_estimate(&c, 2048, 4, false, 1024, 1) as f64 / 1e6;
        let dec = gpu_memory_estimate(&c, 2048, 4, false, 1, 32) as f64 / 1e6;
        assert!(enc > 350.0 && enc < 700.0, "{enc}");
        assert!(dec > 800.0 && dec < 1100.0, "{dec}");
    }

    #[test]
    fn runtime_ids() {
        assert_eq!(runtime_id(&DeviceInfo::cpu(8)), "cpu");
        assert_eq!(runtime_id(&DeviceInfo::gpu("NVIDIA GeForce RTX 5060", "Vulkan", DeviceKind::DiscreteGpu, "")), "gpu:NVIDIA GeForce RTX 5060");
        assert_eq!(runtime_id(&DeviceInfo::gpu("Odd: Name", "Vulkan", DeviceKind::OtherGpu, "")), "gpu:Odd");
    }

    #[test]
    fn calibration_text_is_long_enough() {
        let t = calibration_text(100_000);
        assert!(t.len() >= 100_000 && t.is_ascii());
    }

    #[test]
    fn not_a_tnc_file_is_reported_plainly() {
        let d = crate::testutil::temp_dir("real-inspect");
        let p = d.join("notes.tnc");
        std::fs::write(&p, b"this is not a container").unwrap();
        assert_eq!(inspect_tnc(&p).unwrap_err().kind, ErrorKind::NotTnc);
        assert_eq!(inspect_tnc(&d.join("missing.tnc")).unwrap_err().kind, ErrorKind::FileMissing);
    }
}
