//! `ModelProvider` of the CLI: model directory + registry + device selection.

use crate::model_store::{self, DirSource, ModelSpec};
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

pub struct CliProvider {
    model_dir_flag: Option<PathBuf>,
    /// auto | cpu | cpu-scalar | gpu[:adapter-substring][:manual]
    device: String,
    quiet: bool,
    spec: Option<&'static ModelSpec>,
    dir: Option<PathBuf>,
    qm: Option<Arc<QModel>>,
    tk: Option<Arc<TextTokenizer>>,
}

/// Resolve (and if needed download) the directory of `spec`.
pub fn model_dir(flag: Option<&Path>, spec: &'static ModelSpec, quiet: bool) -> Result<PathBuf> {
    let (dir, source): (PathBuf, DirSource) = model_store::resolve_dir(flag, spec)?;
    model_store::ensure(&dir, source, spec, quiet)?;
    Ok(dir)
}

impl CliProvider {
    pub fn new(model_dir_flag: Option<PathBuf>, device: &str, quiet: bool) -> CliProvider {
        CliProvider { model_dir_flag, device: device.to_string(), quiet, spec: None, dir: None, qm: None, tk: None }
    }

    fn dir(&self) -> Result<&Path> {
        self.dir.as_deref().context("model not selected")
    }

    fn qmodel(&mut self, max_pos: usize) -> Result<Arc<QModel>> {
        let need = (max_pos + 2).next_power_of_two().max(4096);
        if let Some(m) = &self.qm {
            if m.tables.rope_max_pos >= need {
                return Ok(m.clone());
            }
        }
        let t = Instant::now();
        let m = Arc::new(QModel::load(self.dir()?, need)?);
        if !self.quiet {
            eprintln!("model loaded and quantized in {:.1} s ({} positions)", t.elapsed().as_secs_f64(), need);
        }
        self.qm = Some(m.clone());
        Ok(m)
    }
}

/// Largest (rows per call, sequences) the wgpu kernels can be given under an adapter's
/// buffer limits. Mirrors the buffer sizes of `tn_gpu::GpuBackend::new`.
fn gpu_capacity(gpu: &tn_gpu::Gpu, m: &QModel, req: &EngineReq, max_batch: usize) -> (usize, usize) {
    let c = &m.cfg;
    let binding = (gpu.limits.max_storage_buffer_binding_size as u64).min(gpu.limits.max_buffer_size);
    let binding = binding - binding / 64; // margin
    let per_row = (c.vocab * 4).max(c.n_heads * tn_gpu::W_MAX * 4).max(2 * c.mlp * 4) as u64;
    let max_rows = (binding / per_row).max(1) as usize;
    let kw = if req.att16 { 32 } else { 16 };
    let per_seq = |batch: usize| (c.n_layers * (req.window + batch + req.sinks) * c.n_kv * kw * 4) as u64;
    let batch = max_batch.min(max_rows).max(1);
    let seqs = (req.max_seqs as u64).min(binding / per_seq(batch)).min(max_rows as u64).max(1) as usize;
    (batch, seqs)
}

impl ModelProvider for CliProvider {
    fn select(&mut self, want: Option<&Header>) -> Result<ModelInfo> {
        let spec = match want {
            None => model_store::by_name(model_store::DEFAULT_MODEL)?,
            Some(h) => model_store::by_id(&h.model, &h.tokenizer_sha256)?,
        };
        let dir = model_dir(self.model_dir_flag.as_deref(), spec, self.quiet)?;
        // Compressed files are tied to the exact model files: check them on every run.
        for name in [model_store::CONFIG, model_store::TOKENIZER, model_store::WEIGHTS] {
            model_store::verify_file(&dir, spec, name)?;
        }
        self.spec = Some(spec);
        self.dir = Some(dir);
        self.qm = None;
        self.tk = None;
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
        let mk = |backend: Box<dyn tn_model::Backend>, max_seqs: usize, max_batch: usize| {
            let name = backend.name();
            Engine { backend, name, max_seqs, max_batch, vocab, cdf_lut: lut.clone(), device_cdf: true }
        };
        let cpu = |kernel: tn_cpu::gemm::Kernel| {
            let (max_batch, max_seqs) = (req.max_batch.min(CPU_BATCH).max(1), req.max_seqs.max(1));
            let opts = BackendOpts { window: req.window, sinks: req.sinks, att16: req.att16, max_batch, max_seqs };
            mk(Box::new(tn_cpu::CpuBackend::new(m.clone(), kernel, opts)), max_seqs, max_batch)
        };
        if spec == "cpu" || spec == "cpu-simd" {
            return Ok(cpu(tn_cpu::gemm::Kernel::Simd));
        }
        if spec == "cpu-scalar" {
            return Ok(cpu(tn_cpu::gemm::Kernel::Scalar));
        }
        let (filter, manual) = if spec == "auto" {
            (String::new(), false)
        } else if let Some(rest) = spec.strip_prefix("gpu") {
            let mut parts = rest.split(':').filter(|s| !s.is_empty());
            let name = parts.next().unwrap_or("").to_string();
            if name == "manual" {
                (String::new(), true)
            } else {
                (name, parts.any(|p| p == "manual"))
            }
        } else {
            bail!("unknown device '{}' (use auto, cpu, gpu or gpu:<adapter name>)", self.device);
        };
        // probe the adapter: its type decides `auto`, its limits decide the batch sizes
        let probe = match tn_gpu::Gpu::new(&filter, manual) {
            Ok(g) => g,
            Err(e) if spec == "auto" => {
                if !self.quiet {
                    eprintln!("no usable GPU ({e}); using the CPU");
                }
                return Ok(cpu(tn_cpu::gemm::Kernel::Simd));
            }
            Err(e) => return Err(e),
        };
        if spec == "auto" && probe.info.device_type == wgpu::DeviceType::Cpu {
            // a software rasterizer (lavapipe, WARP) is slower than the CPU backend
            return Ok(cpu(tn_cpu::gemm::Kernel::Simd));
        }
        let (max_batch, max_seqs) = gpu_capacity(&probe, &m, req, req.max_batch);
        let adapter = probe.info.name.clone();
        drop(probe);
        let opts = BackendOpts { window: req.window, sinks: req.sinks, att16: req.att16, max_batch, max_seqs };
        let g = tn_gpu::GpuBackend::new(m.clone(), opts, &adapter, manual)?;
        Ok(mk(Box::new(g), max_seqs, max_batch))
    }
}
