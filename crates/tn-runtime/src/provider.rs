//! `ModelProvider` for applications (CLI, GUI): model directory + registry + device selection
//! + engine reuse.

use crate::model_store::{self, DirSource, Hooks, ModelSpec};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tn_codec::container::Header;
use tn_codec::pipeline::{Engine, EngineReq, ModelInfo, ModelProvider};
use tn_codec::tokens::TextTokenizer;
use tn_model::{BackendOpts, QModel};

/// Rows per call on the CPU (keeps the logit buffer and the progress steps small).
const CPU_BATCH: usize = 256;

/// The name the CLI uses.
pub type CliProvider = LocalProvider;

pub struct LocalProvider {
    model_dir_flag: Option<PathBuf>,
    /// auto | cpu | cpu-scalar | gpu[:adapter-substring][:manual]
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
}

#[derive(Clone)]
struct GpuInfo {
    name: String,
    software: bool,
    max_binding: u64,
}

struct Pooled {
    req: EngineReq,
    engine: Engine,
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
    /// `device`: a `DeviceInfo::id` from [`crate::devices`] (`auto`, `cpu`, `gpu:<adapter name>`).
    /// Messages go to stderr unless `quiet`.
    pub fn new(model_dir_flag: Option<PathBuf>, device: &str, quiet: bool) -> LocalProvider {
        LocalProvider::with_hooks(model_dir_flag, device, Hooks::from_quiet(quiet))
    }

    /// Like `new`, with the messages, download progress and cancellation routed through `hooks`.
    pub fn with_hooks(model_dir_flag: Option<PathBuf>, device: &str, hooks: Hooks) -> LocalProvider {
        LocalProvider { model_dir_flag, device: device.to_string(), hooks, spec: None, dir: None, qm: None, tk: None, gpu: None, pool: Vec::new(), lent: None }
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

/// Largest (rows per call, sequences) the wgpu kernels can be given under an adapter's
/// buffer limits. Mirrors the buffer sizes of `tn_gpu::GpuBackend::new`.
fn gpu_capacity(max_binding: u64, m: &QModel, req: &EngineReq) -> (usize, usize) {
    let c = &m.cfg;
    let binding = max_binding - max_binding / 64; // margin
    let per_row = (c.vocab * 4).max(c.n_heads * tn_gpu::W_MAX * 4).max(2 * c.mlp * 4) as u64;
    let max_rows = (binding / per_row).max(1) as usize;
    let kw = if req.att16 { 32 } else { 16 };
    let per_seq = |batch: usize| (c.n_layers * (req.window + batch + req.sinks) * c.n_kv * kw * 4) as u64;
    let batch = req.max_batch.min(max_rows).max(1);
    let seqs = (req.max_seqs as u64).min(binding / per_seq(batch)).min(max_rows as u64).max(1) as usize;
    (batch, seqs)
}

impl ModelProvider for LocalProvider {
    fn select(&mut self, want: Option<&Header>) -> Result<ModelInfo> {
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
        } else if let Some(rest) = spec.strip_prefix("gpu") {
            let mut parts = rest.split(':').filter(|s| !s.is_empty());
            let name = parts.next().unwrap_or("").to_string();
            if name == "manual" {
                (None, String::new(), true)
            } else {
                (None, name, parts.any(|p| p == "manual"))
            }
        } else {
            bail!("unknown device '{}' (use auto, cpu, gpu or gpu:<adapter name>)", self.device);
        };
        // probe the adapter once: its type decides `auto`, its limits decide the batch sizes
        let mut cpu_kernel = cpu_kernel;
        if cpu_kernel.is_none() && self.gpu.is_none() {
            match tn_gpu::Gpu::new(&filter, manual) {
                Ok(g) => {
                    self.gpu = Some(GpuInfo {
                        name: g.info.name.clone(),
                        software: g.info.device_type == wgpu::DeviceType::Cpu,
                        max_binding: (g.limits.max_storage_buffer_binding_size as u64).min(g.limits.max_buffer_size),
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
            return Ok(e);
        }
        let opts = BackendOpts { window: req.window, sinks: req.sinks, att16: req.att16, max_batch, max_seqs };
        let backend: Box<dyn tn_model::Backend> = match (cpu_kernel, &self.gpu) {
            (Some(k), _) => Box::new(tn_cpu::CpuBackend::new(m.clone(), k, opts)),
            (None, Some(g)) => match tn_gpu::GpuBackend::new(m.clone(), opts.clone(), &g.name, manual) {
                Ok(b) => Box::new(b),
                Err(e) if self.pool.is_empty() => return Err(e),
                Err(_) => {
                    // idle engines hold device memory: free them and try once more
                    self.pool.clear();
                    Box::new(tn_gpu::GpuBackend::new(m.clone(), opts, &g.name, manual)?)
                }
            },
            (None, None) => unreachable!(),
        };
        let name = backend.name();
        // an engine serves any position
        self.lent = Some(EngineReq { max_pos: usize::MAX, ..req.clone() });
        Ok(Engine { backend, name, max_seqs, max_batch, vocab, cdf_lut: lut, device_cdf: true })
    }

    fn recycle(&mut self, engine: Engine) {
        let Some(req) = self.lent.take() else { return };
        self.pool.push(Pooled { req, engine });
        while self.pool.len() > POOL {
            self.pool.remove(0);
        }
    }
}
