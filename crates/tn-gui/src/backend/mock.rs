//! A simulated compressor: no model, no GPU, no real compression. It walks through the same
//! phases, counters and errors as the real one, at a configurable speed, and writes
//! stand-in files. Used by the UI tests, the screenshots and `--demo`.
//!
//! Two modes:
//! - automatic: progress advances with the wall clock (`MockOptions::text_bps`);
//! - manual: a test moves the job with [`MockHandle`] (exact fractions, exact timings), which
//!   makes screenshots of a job "in the middle" reproducible.

use super::{Calibration, CodecBackend, EntryInfo, EntryType, JobSpec, JobSummary, Live, ModelStatus, Op, PartFile, Phase, TncBody, TncInfo, Tools};
use crate::device::{self, DeviceChoice, DeviceInfo, DeviceKind};
use crate::errors::UserError;
use crate::estimate::{self, BYTES_PER_TOKEN};
use tn_codec::container::{self, EntryKind};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const MOCK_MAGIC: &[u8] = b"TNMOCK1\n";
/// simulated stored size / original size of data that is not text
const BINARY_RATIO: f64 = 0.97;

#[derive(Clone, Debug)]
pub struct MockOptions {
    /// simulated speed on the first GPU, bytes of text per second (the CPU is 5x slower)
    pub text_bps: f64,
    /// simulated time to load the model
    pub setup: Duration,
    /// how often the simulated job advances
    pub tick: Duration,
    /// compressed size / original size of the stand-in output
    pub ratio: f64,
    pub devices: Vec<DeviceInfo>,
    /// jobs wait for [`MockHandle`] instead of the clock
    pub manual: bool,
    pub model_installed: bool,
    /// graphics cards step at most this many streams together (as when memory is short)
    pub streams_limit: Option<u64>,
    /// measuring a device whose name contains this never comes back and ignores Cancel
    /// (an engine creation stuck inside a graphics driver), until `MockHandle::release`
    pub hang_on: Option<String>,
}

impl Default for MockOptions {
    fn default() -> Self {
        MockOptions { text_bps: 6000.0, setup: Duration::from_millis(1500), tick: Duration::from_millis(50), ratio: 0.116, devices: demo_devices(), manual: false, model_installed: true, streams_limit: None, hang_on: None }
    }
}

impl MockOptions {
    /// As fast as possible: for tests that only care about the flow.
    pub fn instant() -> MockOptions {
        MockOptions { text_bps: 1e12, setup: Duration::ZERO, tick: Duration::from_millis(1), ..Default::default() }
    }
    pub fn manual() -> MockOptions {
        MockOptions { manual: true, setup: Duration::ZERO, tick: Duration::from_millis(1), ..Default::default() }
    }
}

/// The devices of a typical desktop.
pub fn demo_devices() -> Vec<DeviceInfo> {
    device::order_devices(
        vec![
            DeviceInfo::gpu("NVIDIA GeForce RTX 5060", "Vulkan", DeviceKind::DiscreteGpu, "NVIDIA 580.95.05"),
            DeviceInfo::gpu("llvmpipe (LLVM 20.1.2, 256 bits)", "Vulkan", DeviceKind::SoftwareGpu, "llvmpipe Mesa 25.0.7"),
        ],
        DeviceInfo::cpu(16),
    )
}

/// What a test sets while a manual job runs.
#[derive(Clone, Debug, PartialEq)]
pub struct ManualState {
    pub phase: Phase,
    /// 0..=1 of the current phase
    pub fraction: f64,
    /// seconds inside the model / coder / rest so far
    pub model_secs: f64,
    pub coder_secs: f64,
    pub host_secs: f64,
    /// download progress (phase `Downloading`)
    pub download: (u64, u64),
}

impl Default for ManualState {
    fn default() -> Self {
        ManualState { phase: Phase::Preparing, fraction: 0.0, model_secs: 0.0, coder_secs: 0.0, host_secs: 0.0, download: (0, 0) }
    }
}

#[derive(Default)]
struct Shared {
    manual: Mutex<ManualState>,
    finish: AtomicBool,
    fail_next: Mutex<Option<UserError>>,
    /// jobs started / finished (any outcome)
    started: AtomicU64,
    finished: AtomicU64,
    model_installed: AtomicBool,
    /// measurements that got stuck (`hang_on`), and the switch that lets them go
    hung: AtomicU64,
    release: AtomicBool,
}

/// Remote control of a [`MockBackend`] that lives on the worker thread.
#[derive(Clone)]
pub struct MockHandle(Arc<Shared>);

impl MockHandle {
    /// Move the running manual job.
    pub fn set(&self, state: ManualState) {
        *self.0.manual.lock().unwrap() = state;
    }
    /// Let the running manual job complete successfully.
    pub fn finish(&self) {
        self.0.finish.store(true, Ordering::SeqCst);
    }
    /// The next job fails with `e` once it is under way.
    pub fn fail_next(&self, e: UserError) {
        *self.0.fail_next.lock().unwrap() = Some(e);
    }
    pub fn jobs_started(&self) -> u64 {
        self.0.started.load(Ordering::SeqCst)
    }
    pub fn jobs_finished(&self) -> u64 {
        self.0.finished.load(Ordering::SeqCst)
    }
    /// Measurements stuck so far (`MockOptions::hang_on`).
    pub fn hung(&self) -> u64 {
        self.0.hung.load(Ordering::SeqCst)
    }
    /// Let stuck measurements end (with an error).
    pub fn release(&self) {
        self.0.release.store(true, Ordering::SeqCst);
    }
    pub fn set_model_installed(&self, yes: bool) {
        self.0.model_installed.store(yes, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub struct MockBackend {
    opts: MockOptions,
    shared: Arc<Shared>,
}

/// What a stand-in `.tnc` file holds.
struct Stored {
    header: MockHeader,
    /// the original bytes (files written by this version of the simulation; older stand-ins
    /// and hand-made ones have none, and extract as filler text)
    data: Option<Vec<u8>>,
}

impl MockBackend {
    pub fn new(opts: MockOptions) -> (MockBackend, MockHandle) {
        let shared = Arc::new(Shared::default());
        shared.model_installed.store(opts.model_installed, Ordering::SeqCst);
        (MockBackend { opts, shared: shared.clone() }, MockHandle(shared))
    }

    fn device(&self, choice: &DeviceChoice) -> DeviceInfo {
        device::resolve(choice, &self.opts.devices).cloned().unwrap_or_else(|| DeviceInfo::cpu(1))
    }

    fn bps(&self, d: &DeviceInfo) -> f64 {
        match d.kind {
            DeviceKind::Cpu => self.opts.text_bps / 5.0,
            DeviceKind::SoftwareGpu => self.opts.text_bps / 20.0,
            _ => self.opts.text_bps,
        }
    }

    /// Sleep in ticks; `Err` as soon as the job is cancelled.
    fn wait(&self, d: Duration, live: &Live) -> Result<(), UserError> {
        let end = Instant::now() + d;
        loop {
            live.check_cancel()?;
            let now = Instant::now();
            if now >= end {
                return Ok(());
            }
            std::thread::sleep(self.opts.tick.min(end - now));
        }
    }

    /// The working phase: returns (model, coder, host) seconds.
    fn work(&self, total: u64, text_bytes: u64, bps: f64, live: &Live, phase: Phase) -> Result<(f64, f64, f64), UserError> {
        live.set_phase(phase);
        live.set_progress(0, total, 0);
        live.set_times(0, 0, 0);
        if self.opts.manual {
            loop {
                live.check_cancel()?;
                let m = self.shared.manual.lock().unwrap().clone();
                live.set_phase(m.phase);
                let done = (total as f64 * m.fraction.clamp(0.0, 1.0)) as u64;
                live.set_progress(done, total, (done as f64 * text_bytes as f64 / total.max(1) as f64 / BYTES_PER_TOKEN) as u64);
                live.set_times((m.model_secs * 1e9) as u64, (m.coder_secs * 1e9) as u64, (m.host_secs * 1e9) as u64);
                live.set_download(m.download.0, m.download.1);
                if let Some(e) = self.shared.fail_next.lock().unwrap().take() {
                    return Err(e);
                }
                if self.shared.finish.swap(false, Ordering::SeqCst) {
                    live.set_progress(total, total, (text_bytes as f64 / BYTES_PER_TOKEN) as u64);
                    return Ok((m.model_secs, m.coder_secs, m.host_secs));
                }
                std::thread::sleep(self.opts.tick);
            }
        }
        let t0 = Instant::now();
        let fail = self.shared.fail_next.lock().unwrap().take();
        loop {
            live.check_cancel()?;
            let el = t0.elapsed().as_secs_f64();
            let done = ((el * bps) as u64).min(total);
            live.set_progress(done, total, (done as f64 * text_bytes as f64 / total.max(1) as f64 / BYTES_PER_TOKEN) as u64);
            let ns = (el * 1e9) as u64;
            live.set_times(ns / 100 * 91, ns / 100 * 4, ns / 100 * 5);
            if let Some(e) = &fail {
                if done * 10 >= total * 3 {
                    return Err(e.clone());
                }
            }
            if done >= total {
                return Ok((el * 0.91, el * 0.04, el * 0.05));
            }
            std::thread::sleep(self.opts.tick);
        }
    }

    fn run_inner(&self, spec: &JobSpec, live: &Live) -> Result<JobSummary, UserError> {
        let dev = self.device(&spec.device);
        live.set_device(Some(dev.clone()));
        live.set_phase(Phase::Preparing);
        let t_setup = Instant::now();
        let open_err = |e: std::io::Error, p: &Path| UserError::from_anyhow(&anyhow::Error::from(e).context(format!("cannot open {}", p.display())), false);
        let io = |e: std::io::Error| UserError::from_anyhow(&anyhow::Error::from(e).context("writing the output"), false);
        let input_len = std::fs::metadata(spec.input()).map_err(|e| open_err(e, spec.input()))?.len();
        let mut entries: Vec<EntryInfo> = Vec::new();
        let mut content: Vec<u8> = Vec::new();
        let mut stored: Option<Stored> = None;
        // (bytes to work through, share of text, streams)
        let (original, text_fraction, streams) = match spec.op {
            Op::Compress => {
                let (mut bytes, mut text) = (0u64, 0f64);
                for input in &spec.inputs {
                    let md = std::fs::metadata(input).map_err(|e| open_err(e, input))?;
                    let top = input.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    if md.is_dir() {
                        let scan = crate::files::scan(input);
                        text += scan.size as f64 * scan.text_fraction as f64;
                        entries.push(EntryInfo { kind: EntryType::Folder, path: top.clone(), size: 0, modified_unix: mtime(&md) });
                        for f in crate::files::expand(std::slice::from_ref(input)).0.iter() {
                            let rel = f.strip_prefix(input).map(|r| r.to_string_lossy().replace('\\', "/")).unwrap_or_default();
                            // every folder on the way is an entry of its own, as in a real archive
                            let parts: Vec<&str> = rel.split('/').collect();
                            for depth in 1..parts.len() {
                                let dir = format!("{top}/{}", parts[..depth].join("/"));
                                if !entries.iter().any(|e| e.path == dir) {
                                    entries.push(EntryInfo { kind: EntryType::Folder, path: dir, size: 0, modified_unix: mtime(&md) });
                                }
                            }
                            let data = std::fs::read(f).map_err(|e| open_err(e, f))?;
                            let fmd = std::fs::metadata(f).ok();
                            entries.push(EntryInfo { kind: EntryType::File, path: format!("{top}/{rel}"), size: data.len() as u64, modified_unix: if spec.no_metadata { None } else { fmd.as_ref().and_then(mtime) } });
                            bytes += data.len() as u64;
                            content.extend_from_slice(&data);
                        }
                    } else {
                        let data = std::fs::read(input).map_err(|e| open_err(e, input))?;
                        let tf = crate::files::scan(input).text_fraction as f64;
                        bytes += data.len() as u64;
                        text += data.len() as f64 * tf;
                        entries.push(EntryInfo { kind: EntryType::File, path: top, size: data.len() as u64, modified_unix: if spec.no_metadata { None } else { mtime(&md) } });
                        content.extend_from_slice(&data);
                    }
                }
                let tf = if bytes > 0 { text / bytes as f64 } else { 0.0 };
                (bytes, tf, estimate::expected_streams(text as u64, spec.streams))
            }
            Op::Extract | Op::Test => {
                let st = read_mock(spec.input())?;
                entries = st.header.entries.clone();
                let h = (st.header.original, st.header.text_fraction, st.header.streams);
                stored = Some(st);
                h
            }
        };
        let archive = match spec.op {
            Op::Compress => spec.archive,
            Op::Extract | Op::Test => !entries.is_empty(),
        };
        // extraction of an archive: what is chosen, where it goes, and that nothing is in the way
        let into_folder = spec.op == Op::Extract && archive;
        let mut plan: Vec<(container::Entry, std::ops::Range<u64>, PathBuf)> = Vec::new();
        let mut work_bytes = original;
        let mut renamed = 0usize;
        if into_folder {
            let table = as_table(&entries);
            let sel = tn_codec::archive::select_entries(&table, &spec.select, &spec.base).map_err(|e| UserError::from_anyhow(&e, false))?;
            let mut ranges = sel.ranges.iter();
            let mut promised: Vec<PathBuf> = Vec::new();
            for e in sel.entries {
                let r = if e.kind == EntryKind::File && e.size > 0 { ranges.next().cloned().unwrap_or(0..0) } else { 0..0 };
                let mut target = spec.output.join(&e.path);
                if e.kind == EntryKind::File && std::fs::symlink_metadata(&target).is_ok() {
                    if spec.rename_existing && !spec.overwrite {
                        target = tn_codec::archive::free_name(&target, &|p| promised.iter().any(|q| q == p));
                        renamed += 1;
                    } else if !spec.overwrite {
                        return Err(UserError::output_exists(&target));
                    }
                }
                promised.push(target.clone());
                plan.push((e, r, target));
            }
            work_bytes = plan.iter().map(|(_, r, _)| r.end - r.start).sum();
        }
        let files = if archive { if into_folder { plan.iter().filter(|p| p.0.kind == EntryKind::File).count() as u64 } else { entries.iter().filter(|e| e.kind == EntryType::File).count() as u64 } } else { 1 };
        if !self.opts.manual && !self.shared.model_installed.load(Ordering::SeqCst) {
            live.set_phase(Phase::Downloading);
            let total = 271_165_812u64;
            for i in 0..=10u64 {
                live.set_download(total * i / 10, total);
                self.wait(self.opts.tick, live)?;
            }
            self.shared.model_installed.store(true, Ordering::SeqCst);
        }
        let mut out = match spec.op {
            Op::Compress => Some(PartFile::create(&spec.output, spec.overwrite)?),
            Op::Extract if !into_folder => {
                if let Some(dir) = spec.output.parent() {
                    std::fs::create_dir_all(dir).map_err(io)?;
                }
                Some(PartFile::create(&spec.output, spec.overwrite)?)
            }
            _ => None,
        };
        live.set_phase(Phase::LoadingModel);
        self.wait(self.opts.setup, live)?;
        live.set_engine(&format!("simulated {}", dev.label()));
        match self.opts.streams_limit {
            Some(limit) if dev.kind.is_gpu() && streams > limit => live.set_streams_reduced(streams, limit),
            _ => live.set_streams(streams),
        }
        if into_folder {
            live.set_entries(plan.iter().filter(|p| p.0.kind == EntryKind::File).map(|p| (p.1.end - p.1.start, p.0.path.clone())).collect());
        } else if archive {
            live.set_entries(entries.iter().filter(|e| e.kind == EntryType::File).map(|e| (e.size, e.path.clone())).collect());
        }
        live.set_device_mem(if dev.kind.is_gpu() { 130_000_000 + streams * 25_100_000 + 300_000_000 } else { 0 });
        let setup_secs = t_setup.elapsed().as_secs_f64();

        let text_bytes = (work_bytes as f64 * text_fraction) as u64;
        let bps = match spec.op {
            Op::Compress => self.bps(&dev),
            Op::Extract | Op::Test => self.bps(&dev) * estimate::extract_factor(streams, dev.kind.is_gpu()),
        };
        let t_work = Instant::now();
        let (model_secs, coder_secs, _host) = self.work(work_bytes.max(1), text_bytes, bps, live, Phase::Working)?;
        let work_secs = t_work.elapsed().as_secs_f64();

        let mut verify_secs = 0.0;
        if spec.op == Op::Compress && spec.verify && !self.opts.manual {
            let t = Instant::now();
            self.work(original.max(1), text_bytes, self.bps(&dev) * estimate::extract_factor(streams, dev.kind.is_gpu()), live, Phase::Verifying)?;
            verify_secs = t.elapsed().as_secs_f64();
        }

        live.set_phase(Phase::Finishing);
        let compressed = match (spec.op, out.as_mut()) {
            (Op::Compress, Some(out)) => {
                // text shrinks a lot; other data (photos, archives) hardly at all
                let body = ((text_bytes as f64 * self.opts.ratio + (original - text_bytes) as f64 * BINARY_RATIO) as u64).max(16);
                let list: Vec<serde_json::Value> = if archive { entries.iter().map(|e| serde_json::json!([if e.kind == EntryType::Folder { "d" } else { "f" }, e.path, e.size, e.modified_unix])).collect() } else { Vec::new() };
                let (method, packed) = tn_codec::blob::pack(&content, 1);
                let header = format!("{}\n", serde_json::json!({"original": original, "text_fraction": text_fraction, "streams": streams, "entries": list, "data": {"method": method, "raw": content.len(), "len": packed.len(), "xxh3": format!("{:016x}", container::xxh3(&content))}}));
                let w = out.writer();
                w.write_all(MOCK_MAGIC).map_err(io)?;
                w.write_all(header.as_bytes()).map_err(io)?;
                w.write_all(&packed).map_err(io)?;
                let used = (MOCK_MAGIC.len() + header.len() + packed.len()) as u64;
                write_filler(w, body.saturating_sub(used)).map_err(io)?;
                body.max(used)
            }
            (Op::Extract, Some(out)) => {
                match stored.as_ref().and_then(|s| s.data.as_ref()) {
                    Some(d) => out.writer().write_all(d).map_err(io)?,
                    None => write_filler(out.writer(), original).map_err(io)?,
                }
                input_len
            }
            (Op::Extract, None) => {
                std::fs::create_dir_all(&spec.output).map_err(io)?;
                let data = stored.as_ref().and_then(|s| s.data.as_ref());
                for (e, r, p) in &plan {
                    if e.kind == EntryKind::Dir {
                        std::fs::create_dir_all(p).map_err(io)?;
                    } else if e.kind == EntryKind::File {
                        if let Some(dir) = p.parent() {
                            std::fs::create_dir_all(dir).map_err(io)?;
                        }
                        let mut f = std::fs::File::create(p).map_err(io)?;
                        match data {
                            Some(d) => f.write_all(&d[r.start as usize..r.end as usize]).map_err(io)?,
                            None => write_filler(&mut f, e.size).map_err(io)?,
                        }
                    }
                }
                input_len
            }
            _ => input_len,
        };
        if let Some(out) = out {
            out.commit().map_err(io)?;
        }
        let _ = renamed;
        Ok(JobSummary {
            output: spec.result.clone(),
            original_bytes: work_bytes,
            compressed_bytes: compressed,
            tokens: (text_bytes as f64 / BYTES_PER_TOKEN) as u64,
            text_bytes,
            binary_bytes: work_bytes - text_bytes.min(work_bytes),
            blocks: original.div_ceil(4 << 20).max(1),
            streams: streams as usize,
            setup_secs,
            work_secs,
            verify_secs,
            model_secs,
            coder_secs,
            engine: format!("simulated {}", dev.label()),
            verified: spec.op != Op::Compress || spec.verify,
            device: Some(dev),
            archive,
            files,
            skipped: Vec::new(),
        })
    }
}

/// The simulated file table as the codec's own entries (paths and sizes; enough for
/// `tn_codec::archive::select_entries`).
fn as_table(entries: &[EntryInfo]) -> Vec<container::Entry> {
    entries
        .iter()
        .map(|e| container::Entry {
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

fn write_filler(w: &mut impl Write, mut n: u64) -> std::io::Result<()> {
    const LINE: &[u8] = b"This file was written by the TurboNacrith simulation. It holds no real data.\n";
    while n > 0 {
        let k = (n as usize).min(LINE.len());
        w.write_all(&LINE[..k])?;
        n -= k as u64;
    }
    Ok(())
}

struct MockHeader {
    original: u64,
    text_fraction: f64,
    streams: u64,
    entries: Vec<EntryInfo>,
}

fn mtime(md: &std::fs::Metadata) -> Option<i64> {
    md.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs() as i64)
}

fn read_mock_header(path: &Path, check: bool) -> Result<MockHeader, UserError> {
    read_mock_checked(path, check).map(|s| s.header)
}

fn read_mock(path: &Path) -> Result<Stored, UserError> {
    read_mock_checked(path, true)
}

/// `check`: unpack the stored bytes and compare their checksum (else the header only, as
/// browsing reads a real file).
fn read_mock_checked(path: &Path, check: bool) -> Result<Stored, UserError> {
    let buf = std::fs::read(path).map_err(|e| UserError::from_anyhow(&anyhow::Error::from(e).context(format!("cannot open {}", path.display())), false))?;
    if !buf.starts_with(MOCK_MAGIC) {
        return Err(UserError::from_format(&tn_codec::FormatError::BadMagic));
    }
    let rest = &buf[MOCK_MAGIC.len()..];
    let nl = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
    let v: serde_json::Value = serde_json::from_slice(&rest[..nl]).map_err(|_| UserError::from_format(&tn_codec::FormatError::Corrupt("header checksum mismatch".into())))?;
    let entries = v["entries"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|e| EntryInfo { kind: if e[0] == "d" { EntryType::Folder } else { EntryType::File }, path: e[1].as_str().unwrap_or("").to_string(), size: e[2].as_u64().unwrap_or(0), modified_unix: e[3].as_i64() })
                .collect()
        })
        .unwrap_or_default();
    let header = MockHeader { original: v["original"].as_u64().unwrap_or(0), text_fraction: v["text_fraction"].as_f64().unwrap_or(1.0), streams: v["streams"].as_u64().unwrap_or(1), entries };
    let data = match v.get("data") {
        Some(d) if d.is_object() && check => {
            let len = d["len"].as_u64().unwrap_or(0) as usize;
            let body = rest.get(nl + 1..nl + 1 + len).ok_or_else(|| UserError::from_format(&tn_codec::FormatError::Truncated("the file ends inside block 0".into())))?;
            let damaged = || UserError::from_format(&tn_codec::FormatError::Corrupt("block 0 (original bytes 0..1): payload checksum mismatch".into()));
            let raw = tn_codec::blob::unpack(d["method"].as_u64().unwrap_or(0), body, d["raw"].as_u64().unwrap_or(0) as usize).map_err(|_| damaged())?;
            if format!("{:016x}", container::xxh3(&raw)) != d["xxh3"].as_str().unwrap_or("") {
                return Err(damaged());
            }
            Some(raw)
        }
        _ => None,
    };
    Ok(Stored { header, data })
}

/// Header and tables (browsing).
fn mock_list(path: &Path) -> Result<TncInfo, UserError> {
    mock_info(path, read_mock_header(path, false)?)
}

/// Everything checked (the Info window): damage is reported in the description, as a real
/// file's would be.
fn mock_inspect(path: &Path) -> Result<TncInfo, UserError> {
    let h = read_mock_header(path, false)?;
    let mut info = mock_info(path, h)?;
    if let Err(e) = read_mock_header(path, true) {
        if let Some(b) = info.body.as_mut() {
            b.payload_checksums_ok = false;
        }
        info.problem = Some(e);
    }
    Ok(info)
}

fn mock_info(path: &Path, h: MockHeader) -> Result<TncInfo, UserError> {
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let text = (h.original as f64 * h.text_fraction) as u64;
    let mut info = sample_info(path.to_path_buf(), file_bytes, h.original, text, h.streams);
    info.original_bytes = Some(h.original);
    info.archive = !h.entries.is_empty();
    info.entries = h.entries;
    Ok(info)
}

/// A `.tnc` description with the values a real file made today would show.
pub fn sample_info(path: PathBuf, file_bytes: u64, original: u64, text_bytes: u64, streams: u64) -> TncInfo {
    let binary = original - text_bytes;
    let binary_stored = (binary as f64 * BINARY_RATIO) as u64;
    TncInfo {
        path,
        file_bytes,
        format_version: 0,
        numerics: "numerics-1-draft".into(),
        model_repo: "HuggingFaceTB/SmolLM2-135M".into(),
        model_revision: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2".into(),
        weights_sha256: "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1".into(),
        tokenizer_sha256: "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c".into(),
        window: 2048,
        sinks: 4,
        attention_bits: 8,
        predictor: "language model only".into(),
        coder: "rc56, 24-bit".into(),
        block_size: 4 << 20,
        max_streams_bound: 32,
        creator: Some("TurboNacrith (simulation)".into()),
        archive: false,
        original_bytes: Some(original),
        entries: Vec::new(),
        body: Some(TncBody {
            original_bytes: original,
            blocks: original.div_ceil(4 << 20).max(1),
            tokens: (text_bytes as f64 / BYTES_PER_TOKEN) as u64,
            streams,
            text_bytes,
            text_stored_bytes: file_bytes.saturating_sub(binary_stored + 300),
            binary_bytes: binary,
            binary_stored_bytes: binary_stored,
            checksum_name: "BLAKE3".into(),
            checksum_hex: "5f2b0c8a41d97e36b0a4c1e89d3f7a2256c08e1b94d7f3a06e2c5b81f9d04a73".into(),
            payload_checksums_ok: true,
        }),
        problem: None,
    }
}

impl CodecBackend for MockBackend {
    fn name(&self) -> &'static str {
        "simulation"
    }
    fn is_simulated(&self) -> bool {
        true
    }
    fn devices(&mut self) -> Vec<DeviceInfo> {
        self.opts.devices.clone()
    }
    fn calibrate(&mut self, device: &DeviceChoice, _model_dir: Option<&Path>, live: &Live) -> Result<Calibration, UserError> {
        let dev = self.device(device);
        live.set_device(Some(dev.clone()));
        live.set_phase(Phase::LoadingModel);
        if self.opts.hang_on.as_deref().is_some_and(|h| dev.label().contains(h)) {
            // stuck in the "driver": deaf to Cancel
            self.shared.hung.fetch_add(1, Ordering::SeqCst);
            while !self.shared.release.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            return Err(UserError::other("the simulated driver gave up"));
        }
        self.wait(self.opts.setup, live)?;
        live.set_phase(Phase::Working);
        if self.opts.manual {
            // a test decides when the measurement ends
            while !self.shared.finish.swap(false, Ordering::SeqCst) {
                live.check_cancel()?;
                std::thread::sleep(self.opts.tick);
            }
        } else {
            self.wait(self.opts.tick * 4, live)?;
        }
        let bps = self.bps(&dev);
        Ok(Calibration {
            device_key: dev.key(),
            device_label: dev.label(),
            compress_bps: bps,
            compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0,
            tokens_per_sec: bps / BYTES_PER_TOKEN,
            setup_secs: if dev.kind.is_gpu() { 6.0 } else { 3.0 },
            measured_unix: crate::config::unix_now(),
            app_version: crate::APP_VERSION.to_string(),
        })
    }
    fn run(&mut self, spec: &JobSpec, live: &Live) -> Result<JobSummary, UserError> {
        self.shared.started.fetch_add(1, Ordering::SeqCst);
        let r = self.run_inner(spec, live);
        self.shared.finished.fetch_add(1, Ordering::SeqCst);
        r
    }
    fn tools(&self) -> Tools {
        let shared = self.shared.clone();
        Tools {
            inspect: Arc::new(mock_inspect),
            list: Arc::new(mock_list),
            model_status: Arc::new(move |model_dir: Option<&Path>| {
                let installed = shared.model_installed.load(Ordering::SeqCst);
                ModelStatus {
                    name: "SmolLM2-135M".into(),
                    folder: model_dir.map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("(simulated)")),
                    folder_source: if model_dir.is_some() { "Settings".into() } else { "automatic".into() },
                    installed,
                    download_bytes: if installed { 0 } else { 271_165_812 },
                    can_download: model_dir.is_none(),
                    problem: None,
                }
            }),
        }
    }
}
