//! `ModelProvider` for applications (CLI, GUI): model directory + registry + device selection
//! + engine reuse.

use crate::model_store::{self, DirSource, Hooks, ModelSpec};
use crate::selftest::{self, SelfTest};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tn_codec::container::Header;
use tn_codec::pipeline::{Engine, EngineReq, ModelInfo, ModelProvider};
use tn_codec::tokens::TextTokenizer;
use tn_gpu::GpuError;
use tn_model::{BackendOpts, QModel};

/// Rows per call on the CPU (keeps the logit buffer and the progress steps small).
const CPU_BATCH: usize = 256;

/// The name the CLI uses.
pub type CliProvider = LocalProvider;

pub struct LocalProvider {
    model_dir_flag: Option<PathBuf>,
    /// auto | cpu | cpu-scalar | gpu[:adapter-substring][:manual] | gpu#<n>
    device: String,
    hooks: Hooks,
    spec: Option<&'static ModelSpec>,
    dir: Option<PathBuf>,
    qm: Option<Arc<QModel>>,
    tk: Option<Arc<TextTokenizer>>,
    /// the adapter chosen by the first probe (one probe per process)
    gpu: Option<GpuInfo>,
    /// engines handed back by the pipeline, reused by later requests of this process
    pool: Vec<Pooled>,
    /// what the engine currently lent to the pipeline was built for
    lent: Option<EngineReq>,
    /// the engine made or reused last
    last: Option<EngineInfo>,
    /// a GPU that cannot be used means the CPU (as for `auto`); see `set_cpu_fallback`
    cpu_fallback: bool,
    /// why the GPU was given up for the CPU, until `take_fallback`
    fallback: Option<Fallback>,
    /// make the self-test see a wrong value (tests of the failure paths)
    selftest_fault: bool,
    /// the same for the closing check only
    closing_fault: bool,
    /// the GPU error of a closing check that failed in this provider (with an injected fault
    /// it is not recorded for the process, so it is kept here)
    failed_gpu: Option<GpuError>,
    /// a closing check failed and the provider moved to the CPU: the job may be done again
    /// (`redo_elsewhere`); the line to say then
    redo: Option<Fallback>,
}

/// Why a provider that may fall back to the CPU (`auto`) gave up its GPU.
#[derive(Clone, Debug)]
pub struct Fallback {
    /// the line said through `Hooks::say`
    pub message: String,
    /// the device error, if it was one (`GpuError::WrongResults`: the self-test failed)
    pub gpu_error: Option<GpuError>,
}

/// The engine a provider handed out last: what `auto` resolved to and the real batch limits
/// (the adapter's buffer limits and memory can make them smaller than requested).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineInfo {
    /// backend name as shown in results, e.g. `gpu: NVIDIA GeForce RTX 5060 (Vulkan, dot4I8Packed)` or `cpu-simd-avx2`
    pub name: String,
    pub is_gpu: bool,
    /// sequences (streams) stepped together when decoding
    pub max_seqs: usize,
    /// rows per model call when compressing
    pub max_batch: usize,
    /// bytes of device memory the engine's buffers take (weights, key/value cache,
    /// activations); 0 on the CPU
    pub device_bytes: u64,
    /// what the GPU self-test did before this engine was handed out
    pub self_test: SelfTest,
}

// A provider can be built on one thread and used on another (it is not `Sync`: one run at a time).
const _: fn() = || {
    fn is_send<T: Send>() {}
    is_send::<LocalProvider>();
};

#[derive(Clone)]
struct GpuInfo {
    /// what selects this adapter again: its name, or `#n`
    name: String,
    software: bool,
    max_binding: u64,
    /// identity and code path, for the self-test's records
    adapter: String,
}

struct Pooled {
    req: EngineReq,
    engine: Engine,
    info: EngineInfo,
}

/// Idle engines kept (each holds device memory).
const POOL: usize = 2;

/// Resolve (and if needed download) the directory of `spec`.
pub fn model_dir(flag: Option<&Path>, spec: &'static ModelSpec, hooks: &Hooks) -> Result<PathBuf> {
    let (dir, source): (PathBuf, DirSource) = model_store::resolve_dir(flag, spec)?;
    model_store::ensure(&dir, source, spec, hooks)?;
    Ok(dir)
}

impl LocalProvider {
    /// `device`: a `DeviceInfo::id` from [`crate::devices`] (`auto`, `cpu`, `gpu:<adapter name>`, `gpu#<n>`).
    /// Messages go to stderr unless `quiet`.
    pub fn new(model_dir_flag: Option<PathBuf>, device: &str, quiet: bool) -> LocalProvider {
        LocalProvider::with_hooks(model_dir_flag, device, Hooks::from_quiet(quiet))
    }

    /// Like `new`, with the messages, download progress and cancellation routed through `hooks`.
    pub fn with_hooks(model_dir_flag: Option<PathBuf>, device: &str, hooks: Hooks) -> LocalProvider {
        LocalProvider {
            model_dir_flag,
            device: device.to_string(),
            hooks,
            spec: None,
            dir: None,
            qm: None,
            tk: None,
            gpu: None,
            pool: Vec::new(),
            lent: None,
            last: None,
            cpu_fallback: false,
            fallback: None,
            selftest_fault: false,
            closing_fault: false,
            failed_gpu: None,
            redo: None,
        }
    }

    /// Treat the chosen GPU like `auto` does: when its engine cannot be created or fails the
    /// self-test, say why (`Hooks::say`) and run on the CPU instead of returning the error.
    /// For a GPU picked on the user's behalf (an application's "automatic" choice).
    pub fn set_cpu_fallback(&mut self, on: bool) {
        self.cpu_fallback = on;
    }

    /// Why the GPU was given up for the CPU since the last call (`auto` or `set_cpu_fallback`).
    pub fn take_fallback(&mut self) -> Option<Fallback> {
        self.fallback.take()
    }

    /// Make the GPU self-test of this provider's engines see one wrong value, as on a device
    /// that computes wrongly. For tests of the failure paths only: no front end calls it, and
    /// its outcomes are not recorded for other providers.
    #[doc(hidden)]
    pub fn inject_selftest_fault(&mut self) {
        self.selftest_fault = true;
    }

    /// Make only the closing check (`ModelProvider::closing_check`, run after a job) see one
    /// wrong value, as on a device that goes wrong while it works. For tests only, like
    /// `inject_selftest_fault`.
    #[doc(hidden)]
    pub fn inject_closing_fault(&mut self) {
        self.closing_fault = true;
    }

    /// What identifies the model for the self-test's reference (its files are verified by
    /// SHA-256 against the pinned specification).
    fn model_key(&self) -> String {
        self.spec.map(|s| format!("{}@{}", s.repo, s.revision)).unwrap_or_default()
    }

    /// Route the model download's progress and cancellation to the `Progress` of the next
    /// run (a `Progress` belongs to one run; the provider lives for the application).
    pub fn set_progress(&mut self, progress: Option<Arc<tn_codec::Progress>>) {
        self.hooks.progress = progress;
    }

    /// The engine handed out last, `None` before the first run that needed the model.
    pub fn last_engine(&self) -> Option<&EngineInfo> {
        self.last.as_ref()
    }

    /// Whether the default model's files are already on disk (no download needed to use it).
    pub fn model_present(&self) -> bool {
        let Ok(spec) = model_store::by_name(model_store::DEFAULT_MODEL) else { return false };
        match model_store::resolve_dir(self.model_dir_flag.as_deref(), spec) {
            Ok((dir, _)) => model_store::missing_files(&dir, spec).is_empty(),
            Err(_) => false,
        }
    }

    /// Drop the idle engines (they hold device memory) and keep the loaded model.
    pub fn release_engines(&mut self) {
        self.pool.clear();
    }

    fn dir(&self) -> Result<&Path> {
        self.dir.as_deref().context("model not selected")
    }

    fn qmodel(&mut self, max_pos: usize) -> Result<Arc<QModel>> {
        // rows beyond the table are computed on demand (`Tables::rope_at`)
        let need = (max_pos + 2).next_power_of_two().clamp(4096, 65536);
        if let Some(m) = &self.qm {
            if m.tables.rope_max_pos >= need {
                return Ok(m.clone());
            }
        }
        let t = Instant::now();
        let m = Arc::new(QModel::load(self.dir()?, need)?);
        self.hooks.say(&format!("model loaded and quantized in {:.1} s", t.elapsed().as_secs_f64()));
        self.qm = Some(m.clone());
        Ok(m)
    }
}

impl LocalProvider {
    /// A GPU engine for `req` with at most `max_batch` rows per call and `max_seqs` sequences
    /// (fewer sequences when the device memory is short), checked by the self-test. Returns the
    /// engine and its real limits.
    fn gpu_engine(&mut self, m: &Arc<QModel>, req: &EngineReq, g: &GpuInfo, manual: bool, max_batch: usize, max_seqs: usize) -> Result<(tn_gpu::GpuBackend, usize, usize, SelfTest)> {
        let fault = self.selftest_fault;
        // an adapter that failed the self-test in this process is refused at once
        if let Some(e) = selftest::known_failure(&g.adapter).filter(|_| !fault).or_else(|| self.failed_gpu.clone()) {
            return Err(e.into());
        }
        let (mut max_batch, mut max_seqs) = (max_batch, max_seqs);
        let opts = BackendOpts { window: req.window, sinks: req.sinks, att16: req.att16, max_batch, max_seqs };
        let mut reference = None;
        if fault || (selftest::enabled() && !selftest::passed_before(&g.adapter, &opts)) {
            // The test's prefill call needs this many rows in one call (an engine for
            // decoding is asked for one row per sequence). Its CPU reference is computed
            // while the engine is created.
            let (b, s) = gpu_capacity(g.max_binding, m, &EngineReq { max_batch: req.max_batch.max(selftest::prefill_rows()), ..req.clone() });
            max_batch = max_batch.max(b);
            max_seqs = max_seqs.min(s).max(1);
            reference = Some(selftest::start_reference(m.clone(), req.window, req.sinks, req.att16));
        }
        let mut b = loop {
            let opts = BackendOpts { window: req.window, sinks: req.sinks, att16: req.att16, max_batch, max_seqs };
            match tn_gpu::GpuBackend::new(m.clone(), opts, &g.name, manual) {
                Ok(b) => break b,
                // idle engines hold device memory: free them and try once more
                Err(_) if !self.pool.is_empty() => self.pool.clear(),
                // Not enough device memory for this many sequences: decoding works with
                // fewer (the streams are stepped in several groups), only slower.
                Err(e) if matches!(e.downcast_ref::<GpuError>(), Some(GpuError::OutOfMemory)) && max_seqs > 1 => {
                    self.hooks.say(&format!("not enough GPU memory to step {max_seqs} streams together; trying {}", max_seqs / 2));
                    max_seqs /= 2;
                }
                Err(e) => return Err(e.context(format!("cannot create the engine on {}", g.name))),
            }
        };
        let progress = self.hooks.progress.clone();
        let cancel = move || -> Result<()> {
            match &progress {
                Some(p) => p.check(),
                None => Ok(()),
            }
        };
        let test = selftest::check(&mut b, &self.model_key(), reference, fault, &cancel)?;
        Ok((b, max_batch, max_seqs, test))
    }
}

/// Largest (rows per call, sequences) the wgpu kernels can be given under an adapter's
/// buffer limits. Mirrors the buffer sizes of `tn_gpu::GpuBackend::new`.
fn gpu_capacity(max_binding: u64, m: &QModel, req: &EngineReq) -> (usize, usize) {
    let c = &m.cfg;
    let binding = max_binding - max_binding / 64; // margin
    let per_row = (c.vocab * 4).max(c.n_heads * tn_gpu::W_MAX * 4).max(2 * c.mlp * 4) as u64;
    let max_rows = (binding / per_row).max(1) as usize;
    let kw = if req.att16 { 32 } else { 16 };
    // the KV cache is one buffer per layer (tn-gpu since 81147b3): the binding limit applies
    // to one layer's share, not to all layers together
    let per_seq = |batch: usize| ((req.window + batch + req.sinks) * c.n_kv * kw * 4) as u64;
    let batch = req.max_batch.min(max_rows).max(1);
    let seqs = (req.max_seqs as u64).min(binding / per_seq(batch)).min(max_rows as u64).max(1) as usize;
    (batch, seqs)
}

impl ModelProvider for LocalProvider {
    fn select(&mut self, want: Option<&Header>) -> Result<ModelInfo> {
        // a new job: a redo offered after an earlier one is void
        self.redo = None;
        let spec = match want {
            None => model_store::by_name(model_store::DEFAULT_MODEL)?,
            Some(h) => model_store::by_id(&h.model, &h.tokenizer_sha256)?,
        };
        let same = self.spec.map(|s| std::ptr::eq(s, spec)).unwrap_or(false) && self.dir.is_some();
        if !same {
            let dir = model_dir(self.model_dir_flag.as_deref(), spec, &self.hooks)?;
            // Compressed files are tied to the exact model files: check them on every run.
            for name in [model_store::CONFIG, model_store::TOKENIZER, model_store::WEIGHTS] {
                model_store::verify_file(&dir, spec, name)?;
            }
            self.spec = Some(spec);
            self.dir = Some(dir);
            self.qm = None;
            self.tk = None;
            self.pool.clear();
        }
        Ok(ModelInfo { id: spec.id(), tokenizer_sha256: spec.tokenizer_sha256(), bos: spec.bos })
    }

    fn tokenizer(&mut self) -> Result<Arc<TextTokenizer>> {
        if self.tk.is_none() {
            self.tk = Some(Arc::new(TextTokenizer::from_file(&self.dir()?.join(model_store::TOKENIZER))?));
        }
        Ok(self.tk.clone().unwrap())
    }

    fn engine(&mut self, req: &EngineReq) -> Result<Engine> {
        tn_cpu::check_opts(&BackendOpts { window: req.window, sinks: req.sinks, att16: req.att16, max_batch: 1, max_seqs: 1 })?;
        let m = self.qmodel(req.max_pos)?;
        let vocab = m.cfg.vocab;
        let lut = Arc::new(m.tables.voc_exp2.clone());
        let spec = self.device.to_lowercase();
        let (cpu_kernel, filter, manual) = if spec == "cpu" || spec == "cpu-simd" {
            (Some(tn_cpu::gemm::Kernel::Simd), String::new(), false)
        } else if spec == "cpu-scalar" {
            (Some(tn_cpu::gemm::Kernel::Scalar), String::new(), false)
        } else if spec == "auto" {
            (None, String::new(), false)
        } else if let Some(n) = spec.strip_prefix("gpu#") {
            // the n-th adapter of `tn_runtime::devices()` / `tn devices`
            (None, format!("#{n}"), false)
        } else if let Some(rest) = spec.strip_prefix("gpu") {
            let mut parts = rest.split(':').filter(|s| !s.is_empty());
            let name = parts.next().unwrap_or("").to_string();
            if name == "manual" {
                (None, String::new(), true)
            } else {
                (None, name, parts.any(|p| p == "manual"))
            }
        } else {
            bail!("unknown device '{}' (use auto, cpu, gpu, gpu:<adapter name> or gpu#<number in the device list>)", self.device);
        };
        // probe the adapter once: its type decides `auto`, its limits decide the batch sizes
        let mut cpu_kernel = cpu_kernel;
        if cpu_kernel.is_none() && self.gpu.is_none() {
            match tn_gpu::Gpu::new(&filter, manual) {
                Ok(g) => {
                    self.gpu = Some(GpuInfo {
                        name: if filter.starts_with('#') { filter.clone() } else { g.info.name.clone() },
                        software: g.info.device_type == wgpu::DeviceType::Cpu,
                        max_binding: (g.limits.max_storage_buffer_binding_size as u64).min(g.limits.max_buffer_size),
                        adapter: selftest::adapter_key(&g.identity(), g.native_dot),
                    })
                }
                Err(e) if spec == "auto" => {
                    self.hooks.say(&format!("no usable GPU ({e}); using the CPU"));
                    self.device = "cpu".into();
                    cpu_kernel = Some(tn_cpu::gemm::Kernel::Simd);
                }
                Err(e) => return Err(e),
            }
        }
        if spec == "auto" && self.gpu.as_ref().map(|g| g.software).unwrap_or(false) {
            // a software rasterizer (lavapipe, WARP) is slower than the CPU backend
            cpu_kernel = Some(tn_cpu::gemm::Kernel::Simd);
        }
        let (max_batch, max_seqs) = match (&cpu_kernel, &self.gpu) {
            (Some(_), _) => (req.max_batch.min(CPU_BATCH).max(1), req.max_seqs.max(1)),
            (None, Some(g)) => gpu_capacity(g.max_binding, &m, req),
            (None, None) => unreachable!(),
        };
        // an idle engine of this process that can do the job?
        let fits = |p: &Pooled| {
            p.req.window == req.window && p.req.sinks == req.sinks && p.req.att16 == req.att16 && p.req.max_pos >= req.max_pos && p.engine.max_batch >= max_batch && p.engine.max_seqs >= max_seqs
        };
        if let Some(i) = self.pool.iter().position(fits) {
            let p = self.pool.remove(i);
            let mut e = p.engine;
            e.backend.reset();
            self.lent = Some(p.req);
            self.last = Some(p.info);
            return Ok(e);
        }
        let (backend, max_batch, max_seqs, device_bytes, self_test): (Box<dyn tn_model::Backend + Send>, usize, usize, u64, SelfTest) = match (cpu_kernel, self.gpu.clone()) {
            (Some(k), _) => (Box::new(tn_cpu::CpuBackend::new(m.clone(), k, BackendOpts { window: req.window, sinks: req.sinks, att16: req.att16, max_batch, max_seqs })), max_batch, max_seqs, 0, SelfTest::NotGpu),
            (None, Some(g)) => match self.gpu_engine(&m, req, &g, manual, max_batch, max_seqs) {
                Ok((b, batch, seqs, test)) => {
                    let bytes = b.gpu.allocated_bytes();
                    (Box::new(b), batch, seqs, bytes, test)
                }
                // `auto` (or a GPU chosen on the user's behalf): run on the CPU instead
                Err(e) if (spec == "auto" || self.cpu_fallback) && !tn_codec::is_cancelled(&e) => {
                    let why = format!("{e:#}").replace(['\n', '\r'], " ");
                    let message = match e.chain().find_map(|c| c.downcast_ref::<GpuError>()) {
                        Some(GpuError::WrongResults { adapter, at }) => format!("{adapter} gives wrong results (GPU self-test, first difference: {at}); using the CPU"),
                        _ => format!("the GPU cannot be used ({why}); using the CPU"),
                    };
                    self.hooks.say(&message);
                    self.fallback = Some(Fallback { message, gpu_error: e.chain().find_map(|c| c.downcast_ref::<GpuError>()).cloned() });
                    self.device = "cpu".into();
                    // idle GPU engines of earlier runs are not handed out from now on
                    self.pool.clear();
                    return self.engine(req);
                }
                Err(e) => return Err(e),
            },
            (None, None) => unreachable!(),
        };
        let name = backend.name();
        // an engine serves any position
        self.lent = Some(EngineReq { max_pos: usize::MAX, ..req.clone() });
        self.last = Some(EngineInfo { name: name.clone(), is_gpu: cpu_kernel.is_none(), max_seqs, max_batch, device_bytes, self_test });
        Ok(Engine { backend, name, max_seqs, max_batch, vocab, cdf_lut: lut, device_cdf: true })
    }

    fn recycle(&mut self, engine: Engine) {
        let Some(req) = self.lent.take() else { return };
        // an engine whose device reported an error is not reused
        // (the pipeline only returns engines after a success or a cancellation)
        let Some(info) = self.last.clone() else { return };
        self.pool.push(Pooled { req, engine, info });
        while self.pool.len() > POOL {
            self.pool.remove(0);
        }
    }

    fn closing_check(&mut self, engine: &mut Engine) -> Result<()> {
        let Some(b) = engine.backend.as_any_mut().and_then(|a| a.downcast_mut::<tn_gpu::GpuBackend>()) else { return Ok(()) };
        let progress = self.hooks.progress.clone();
        let cancel = move || -> Result<()> {
            match &progress {
                Some(p) => p.check(),
                None => Ok(()),
            }
        };
        let e = match selftest::closing_check(b, &self.model_key(), self.closing_fault, &cancel) {
            Ok(_) => return Ok(()),
            Err(e) if tn_codec::is_cancelled(&e) => return Err(e),
            Err(e) => e,
        };
        let gpu_error = e.downcast_ref::<GpuError>().cloned();
        self.failed_gpu = gpu_error.clone();
        // idle engines of that device are not handed out again
        self.pool.clear();
        if self.device.eq_ignore_ascii_case("auto") || self.cpu_fallback {
            let message = match &gpu_error {
                Some(GpuError::WrongResultsLater { adapter, at }) => format!("{adapter} stopped computing correctly during the job (closing GPU self-test, first difference: {at}); its result was thrown away; doing the job again on the CPU"),
                _ => format!("the GPU failed after the job ({}); its result was thrown away; doing the job again on the CPU", format!("{e:#}").replace(['\n', '\r'], " ")),
            };
            self.device = "cpu".into();
            self.redo = Some(Fallback { message, gpu_error });
        }
        Err(e)
    }

    fn redo_elsewhere(&mut self) -> bool {
        match self.redo.take() {
            Some(f) => {
                self.hooks.say(&f.message);
                self.fallback = Some(f);
                true
            }
            None => false,
        }
    }
}
