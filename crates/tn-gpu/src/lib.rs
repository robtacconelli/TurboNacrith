//! tn-gpu: wgpu (WGSL compute) backend of the integer SmolLM2 forward pass.
//!
//! Every kernel mirrors a function of `tn_model::ints` / `tn_cpu` and uses only
//! integer arithmetic, so any conforming implementation (NVIDIA, AMD, Intel,
//! Apple, lavapipe) produces the same bits.

mod kernels;
pub mod tests;

use anyhow::{anyhow, bail, Context, Result};
use std::sync::Arc;
use tn_model::ints::{self, Dy};
use tn_model::{Backend, BackendOpts, QModel, Row};

pub use kernels::Kernels;
use kernels::Kernel;

/// Longest attention window the GPU kernels support (workgroup score buffer).
pub const W_MAX: usize = 2048;
/// Keys per attention chunk (att_common.wgsl CH): one workgroup per row, KV group and chunk,
/// so a row with more keys than this combines several chunks.
pub fn att_chunk() -> usize {
    kernels::att_ch()
}

/// keys per attention chunk (att_common.wgsl CH) and chunks per row
fn maxch() -> usize {
    W_MAX / kernels::att_ch()
}

/// Graphics APIs whose adapters are offered: env `TN_BACKENDS` (comma list of vulkan, dx12,
/// metal, gl), else the primary ones (Vulkan, Metal, DirectX 12). For diagnosis: on Windows
/// each card is listed once per API, and `TN_BACKENDS=dx12` or `=vulkan` keeps one of them.
/// Changing it renumbers the `#n` adapter indices.
pub fn backends() -> wgpu::Backends {
    static B: std::sync::OnceLock<wgpu::Backends> = std::sync::OnceLock::new();
    *B.get_or_init(|| match std::env::var("TN_BACKENDS") {
        Ok(v) if !wgpu::Backends::from_comma_list(&v).is_empty() => wgpu::Backends::from_comma_list(&v),
        _ => wgpu::Backends::PRIMARY,
    })
}

static VERBOSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Print each stage of device and engine setup (adapter, device, every pipeline, buffers, the
/// first forward pass) with the elapsed time on stderr. Also on with env `TN_GPU_VERBOSE=1`.
pub fn set_verbose(on: bool) {
    VERBOSE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn verbose() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    VERBOSE.load(std::sync::atomic::Ordering::Relaxed) || *ENV.get_or_init(|| std::env::var_os("TN_GPU_VERBOSE").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// One line of the verbose stage log: seconds since the first line of this process.
pub fn stage(msg: std::fmt::Arguments) {
    if verbose() {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let t = T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64();
        eprintln!("[gpu {t:8.3} s] {msg}");
    }
}

/// One wgpu Instance per process, shared by every Gpu: creating many instances (one per device)
/// made the NVIDIA Vulkan adapter disappear from enumeration after ~15 devices.
fn instance() -> wgpu::Instance {
    static INST: std::sync::OnceLock<wgpu::Instance> = std::sync::OnceLock::new();
    INST.get_or_init(|| {
        stage(format_args!("creating the wgpu instance, backends {:?}", backends()));
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = backends();
        let inst = wgpu::Instance::new(desc);
        stage(format_args!("instance ready"));
        inst
    })
    .clone()
}

/// Every adapter wgpu offers (name, backend, device type, driver), in enumeration order.
pub fn adapter_infos() -> Vec<wgpu::AdapterInfo> {
    let inst = instance();
    pollster::block_on(inst.enumerate_adapters(backends())).iter().map(|a| a.get_info()).collect()
}

pub fn list_adapters() -> Vec<String> {
    let inst = instance();
    let ads = pollster::block_on(inst.enumerate_adapters(backends()));
    let lf = inst.wgsl_language_features();
    ads.iter()
        .map(|a| {
            let i = a.get_info();
            let l = a.limits();
            format!(
                "{} | {:?} | {:?} | driver {} {} | max_buffer {} MiB, max_storage_binding {} MiB | packed_4x8_dot (instance) {}",
                i.name,
                i.backend,
                i.device_type,
                i.driver,
                i.driver_info,
                l.max_buffer_size >> 20,
                l.max_storage_buffer_binding_size >> 20,
                lf.contains(wgpu::WgslLanguageFeatures::Packed4x8IntegerDotProduct)
            )
        })
        .collect()
}

/// A device failure reported by wgpu outside an error scope. Without a handler wgpu panics
/// on these; `Gpu` records the first one instead and every later call on that device returns
/// it (`err.downcast_ref::<GpuError>()`). A `Gpu` that reported one must be dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    /// a buffer could not be allocated (device memory exhausted)
    OutOfMemory,
    /// the device went away (driver reset, adapter removed); the text is the driver's reason
    DeviceLost(String),
    /// any other error raised by the device (a validation or internal error: a bug)
    Device(String),
    /// no adapter of this machine matches the requested name or index
    NoAdapter(String),
    /// The engine's self-test (`tn-runtime`) found an output that differs from the CPU
    /// backend's: the device computes integers wrongly, and a file compressed on it could not
    /// be decompressed anywhere else. `adapter`: name and graphics API; `at`: the first
    /// difference (which call, row and value).
    WrongResults { adapter: String, at: String },
    /// The self-test run again after a job (the closing check) found a difference although
    /// the engine passed before the job: the device stopped computing correctly while it
    /// worked, so what it produced must not be kept.
    WrongResultsLater { adapter: String, at: String },
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::OutOfMemory => write!(f, "the GPU ran out of memory"),
            GpuError::DeviceLost(why) => write!(f, "the GPU device was lost ({why})"),
            GpuError::Device(what) => write!(f, "GPU device error: {what}"),
            GpuError::NoAdapter(which) if which.is_empty() => write!(f, "no GPU adapter found"),
            GpuError::NoAdapter(which) => write!(f, "no adapter matching '{which}'"),
            GpuError::WrongResults { adapter, at } => write!(
                f,
                "this GPU gives wrong results and cannot be used for compression: {adapter} does not compute the same numbers as the CPU (self-test, first difference: {at}); use the CPU instead"
            ),
            GpuError::WrongResultsLater { adapter, at } => write!(
                f,
                "the GPU stopped computing correctly during the job, so its result was thrown away and no file was written: {adapter} passed the self-test before the job but not after it (first difference: {at}); use the CPU instead"
            ),
        }
    }
}

impl std::error::Error for GpuError {}

type Fault = Arc<std::sync::Mutex<Option<GpuError>>>;

pub struct Gpu {
    /// first device error seen by the uncaptured-error or device-lost callbacks
    fault: Fault,
    /// bytes of all buffers created through `buf` / `buf_init`
    allocated: std::sync::atomic::AtomicU64,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    /// dot4I8Packed used (else manual unpacking)
    pub native_dot: bool,
    pub limits: wgpu::Limits,
}

impl Gpu {
    /// Pick the first adapter whose name contains `filter` (case-insensitive), or the n-th
    /// enumerated adapter for a filter `#n`; with an empty filter, prefer a real GPU over a
    /// CPU implementation.
    pub fn new(filter: &str, force_manual_dot: bool) -> Result<Gpu> {
        let inst = instance();
        let ads = pollster::block_on(inst.enumerate_adapters(backends()));
        stage(format_args!("{} adapter(s) enumerated", ads.len()));
        let f = filter.to_lowercase();
        // `#n`: the n-th adapter of the enumeration (`adapter_infos` order), for machines where
        // one card is listed under two APIs or two cards share a name
        let mut cands: Vec<wgpu::Adapter> = match f.strip_prefix('#').map(|n| n.parse::<usize>()) {
            Some(Ok(n)) => ads.into_iter().nth(n).into_iter().collect(),
            Some(Err(_)) => Vec::new(),
            None => ads.into_iter().filter(|a| a.get_info().name.to_lowercase().contains(&f)).collect(),
        };
        cands.sort_by_key(|a| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::Cpu => 3,
            _ => 2,
        });
        let adapter = cands.into_iter().next().ok_or_else(|| GpuError::NoAdapter(filter.to_string()))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        stage(format_args!(
            "adapter '{}' ({:?}, {:?}, driver {} {}); requesting the device",
            info.name, info.backend, info.device_type, info.driver, info.driver_info
        ));
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("tn"),
            required_features: if std::env::var_os("TN_GPU_PROF").is_some() { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
            required_limits: limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: Default::default(),
        }))
        .context("request_device")?;
        stage(format_args!("device ready"));
        let lf = inst.wgsl_language_features();
        let native_dot = !force_manual_dot && lf.contains(wgpu::WgslLanguageFeatures::Packed4x8IntegerDotProduct);
        // Record device errors instead of letting wgpu's default handler panic.
        let fault: Fault = Arc::default();
        let slot = fault.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let g = match &e {
                wgpu::Error::OutOfMemory { .. } => GpuError::OutOfMemory,
                other => GpuError::Device(other.to_string()),
            };
            slot.lock().unwrap().get_or_insert(g);
        }));
        let slot = fault.clone();
        device.set_device_lost_callback(move |reason, why| {
            // `Destroyed` is the normal end of a device (it was dropped)
            if reason != wgpu::DeviceLostReason::Destroyed {
                *slot.lock().unwrap() = Some(GpuError::DeviceLost(why));
            }
        });
        Ok(Gpu { fault, allocated: Default::default(), device, queue, info, native_dot, limits })
    }

    /// Bytes of the long-lived buffers created on this device (weights, key/value cache,
    /// activations); the short-lived staging buffers of read-backs are not counted.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `Err(GpuError)` once the device reported an error (see [`GpuError`]).
    pub fn check(&self) -> Result<()> {
        match self.fault.lock().unwrap().clone() {
            Some(e) => Err(e.into()),
            None => Ok(()),
        }
    }

    pub fn name(&self) -> String {
        format!("{} ({:?}{})", self.info.name, self.info.backend, if self.native_dot { ", dot4I8Packed" } else { ", manual dot4" })
    }

    /// What tells this adapter apart from every other one of the machine: name, graphics API,
    /// type, vendor and device ids, driver.
    pub fn identity(&self) -> String {
        let i = &self.info;
        format!("{} | {:?} | {:?} | {:04x}:{:04x} | {} {}", i.name, i.backend, i.device_type, i.vendor, i.device, i.driver, i.driver_info)
    }

    pub fn buf_init<T: bytemuck::Pod>(&self, label: &str, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return self.buf(label, 16, usage);
        }
        // `create_buffer_init` of wgpu panics when the buffer could not be allocated; here an
        // allocation failure is recorded by the uncaptured-error handler and reported by `check`.
        let align = wgpu::COPY_BUFFER_ALIGNMENT - 1;
        let size = ((bytes.len() as u64 + align) & !align).max(wgpu::COPY_BUFFER_ALIGNMENT);
        self.allocated.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: true });
        match buffer.get_mapped_range_mut(..) {
            Ok(mut map) => map.slice(..bytes.len()).copy_from_slice(bytes),
            Err(e) => {
                self.fault.lock().unwrap().get_or_insert(GpuError::Device(format!("buffer '{label}' could not be mapped: {e:?}")));
            }
        }
        buffer.unmap();
        buffer
    }

    pub fn buf(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        if label != "staging" {
            self.allocated.fetch_add(size.max(16), std::sync::atomic::Ordering::Relaxed);
        }
        self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false })
    }

    pub fn storage_ro<T: bytemuck::Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        self.buf_init(label, data, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)
    }

    pub fn storage_rw(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.buf(label, size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC)
    }

    /// Copy `size` bytes of `src` to the host (blocking).
    pub fn read(&self, src: &wgpu::Buffer, size: u64, enc: Option<wgpu::CommandEncoder>) -> Result<Vec<u8>> {
        let st = self.buf("staging", size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut enc = enc.unwrap_or_else(|| self.device.create_command_encoder(&Default::default()));
        enc.copy_buffer_to_buffer(src, 0, &st, 0, size);
        self.queue.submit([enc.finish()]);
        let sl = st.slice(..size);
        let (tx, rx) = std::sync::mpsc::channel();
        sl.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let polled = self.device.poll(wgpu::PollType::wait_indefinitely());
        // a recorded device error explains whatever failed after it
        self.check()?;
        polled.map_err(|e| anyhow!("poll: {e:?}"))?;
        rx.recv()?.map_err(|e| anyhow!("map: {e:?}"))?;
        let v = sl.get_mapped_range().map_err(|e| anyhow!("{e:?}"))?.to_vec();
        st.unmap();
        Ok(v)
    }

    pub fn wait(&self) -> Result<()> {
        let polled = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.check()?;
        polled.map_err(|e| anyhow!("poll: {e:?}"))?;
        Ok(())
    }
}

pub fn dy_words(d: &[Dy]) -> Vec<[u32; 2]> {
    d.iter().map(|x| [x.m, x.e as u32]).collect()
}

pub fn pack_i8(q: &[i8]) -> Vec<u32> {
    q.chunks_exact(4).map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect()
}

/// Static per-dispatch parameters (mirror of `struct P` in bindings.wgsl).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub struct Params {
    pub k4: u32,
    pub ncols: u32,
    pub f: i32,
    pub mode: u32,
    pub layer: u32,
    pub seqs: u32,
    pub cap: u32,
    pub window: u32,
    pub dy0: [u32; 2],
    /// gemm: 1 = int8 activations (W8A8 test path), 0 = int16 as two int8 planes
    pub a8: u32,
    /// attention sinks
    pub sinks: u32,
}

struct Act {
    rows: wgpu::Buffer,
    call: wgpu::Buffer,
    res: wgpu::Buffer,
    xq: wgpu::Buffer,
    xl: wgpu::Buffer,
    xs: wgpu::Buffer,
    y: wgpu::Buffer,
    qq: wgpu::Buffer,
    qs: wgpu::Buffer,
    sc: wgpu::Buffer,
    qry: wgpu::Buffer,
    ans: wgpu::Buffer,
    cmax: wgpu::Buffer,
    csum: wgpu::Buffer,
    pacc: wgpu::Buffer,
    lp: wgpu::Buffer,
    /// per layer (one buffer each keeps every binding under the 2 GiB limit)
    kc: Vec<wgpu::Buffer>,
    ksc: Vec<wgpu::Buffer>,
    vc: Vec<wgpu::Buffer>,
    ksink: Vec<wgpu::Buffer>,
}

struct GemmCall {
    bg: wgpu::BindGroup,
    ncols: usize,
    /// bind group of the fused RMSNorm + GEMV variant (inputs: residual and gamma)
    nbg: Option<wgpu::BindGroup>,
}

struct LayerBgs {
    norm1: wgpu::BindGroup,
    qkv: GemmCall,
    post: wgpu::BindGroup,
    att: wgpu::BindGroup,
    att_out: wgpu::BindGroup,
    o: GemmCall,
    norm2: wgpu::BindGroup,
    gu: GemmCall,
    swiglu: wgpu::BindGroup,
    d: GemmCall,
}

pub struct GpuBackend {
    pub gpu: Gpu,
    m: Arc<QModel>,
    opts: BackendOpts,
    k: Kernels,
    act: Act,
    embed_bg: wgpu::BindGroup,
    layers: Vec<LayerBgs>,
    normf: wgpu::BindGroup,
    head: GemmCall,
    cdf_bg: wgpu::BindGroup,
    /// per-call RoPE rows [n][1 + sinks][64]
    rope: wgpu::Buffer,
    _keep: Vec<wgpu::Buffer>,
    prof: Option<Prof>,
    /// rows up to which the small-batch GEMM is used (tiled above)
    pub small_max: usize,
    /// rows up to which the GEMV-style kernel is used
    pub gemv_max: usize,
    /// rows up to which RMSNorm is fused into the GEMV (<= 4; default 0: measured no gain, the
    /// redundant per-workgroup norm costs as much as the saved dispatch)
    pub fuse_max: usize,
    /// dispatches per submit for calls of at most `submit_rows_max` rows (0: one submit per
    /// call). Default 60 for up to 64 rows (env TN_SUBMIT_CHUNK / TN_SUBMIT_ROWS;
    /// TN_SUBMIT_CHUNK=0 turns it off): decode steps of few streams are partly bound by the
    /// host recording ~360 dispatches, and the device starts on the first chunk meanwhile.
    pub submit_chunk: usize,
    pub submit_rows_max: usize,
    /// row counts already run once (verbose stage log)
    seen_rows: Vec<usize>,
}

impl GpuBackend {
    pub fn new(m: Arc<QModel>, opts: BackendOpts, filter: &str, manual_dot: bool) -> Result<GpuBackend> {
        if opts.window > W_MAX || opts.sinks >= opts.window {
            bail!("GPU backend supports windows up to {W_MAX} (and sinks < window)");
        }
        let gpu = Gpu::new(filter, manual_dot)?;
        let c = &m.cfg;
        stage(format_args!("compiling the kernels ({})", gpu.name()));
        let k = Kernels::new(&gpu, &m, opts.att16)?;
        let cap = opts.window + opts.max_batch;
        let nmax = opts.max_batch.max(opts.max_seqs);
        let (h, qd, kvd, mlp, voc, nl) = (c.hidden, c.q_dim(), c.kv_dim(), c.mlp, c.vocab, c.n_layers);
        let lp_bytes = (nmax * voc * 4) as u64;
        if lp_bytes > gpu.limits.max_storage_buffer_binding_size as u64 {
            bail!("max_batch too large for this adapter's storage binding size");
        }
        // per layer: ring slots [seq][slot][kv], then a sink region [seq][sink][kv] (V copies;
        // sink K lives in ksink)
        let kw = if opts.att16 { 32 } else { 16 }; // u32 words per 64-element head vector
        let heads = (opts.max_seqs * (cap + opts.sinks) * c.n_kv) as u64;
        let kv_words = heads * kw;
        if kv_words * 4 > gpu.limits.max_storage_buffer_binding_size as u64 {
            bail!("KV cache of one layer ({} MB) exceeds this adapter's storage binding size; use fewer streams", kv_words * 4 >> 20);
        }
        let act = Act {
            rows: gpu.buf("rows", (nmax * 12) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            call: gpu.buf("call", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            res: gpu.storage_rw("res", (nmax * h * 4) as u64),
            xq: gpu.storage_rw("xq", (nmax * mlp.max(h)) as u64),
            xl: gpu.storage_rw("xl", (nmax * mlp.max(h)) as u64),
            xs: gpu.storage_rw("xs", (nmax * 8) as u64),
            y: gpu.storage_rw("y", (nmax * (2 * mlp).max(c.qkv_dim()) * 4) as u64),
            qq: gpu.storage_rw("qq", (nmax * qd * if opts.att16 { 2 } else { 1 }) as u64),
            qs: gpu.storage_rw("qs", (nmax * c.n_heads * 8) as u64),
            qry: gpu.storage_rw("qry", (nmax * 8) as u64),
            ans: gpu.storage_rw("ans", (nmax * 16) as u64),
            sc: gpu.storage_rw("sc", (nmax * c.n_heads * W_MAX * 4) as u64),
            cmax: gpu.storage_rw("cmax", (nmax * c.n_heads * maxch() * 4) as u64),
            csum: gpu.storage_rw("csum", (nmax * c.n_heads * maxch() * 4) as u64),
            pacc: gpu.storage_rw("pacc", (nmax * c.n_heads * maxch() * 64 * 4) as u64),
            lp: gpu.storage_rw("lp", lp_bytes),
            kc: (0..nl).map(|_| gpu.storage_rw("kc", kv_words * 4)).collect(),
            ksc: (0..nl).map(|_| gpu.storage_rw("ksc", heads * 8)).collect(),
            vc: (0..nl).map(|_| gpu.storage_rw("vc", kv_words * 4)).collect(),
            ksink: (0..nl).map(|_| gpu.storage_rw("ksink", ((opts.max_seqs * opts.sinks.max(1) * kvd) * 4) as u64)).collect(),
        };
        let mut keep = Vec::new();
        let uni = |p: Params| gpu.buf_init("p", &[p], wgpu::BufferUsages::UNIFORM);
        let base = Params { seqs: opts.max_seqs as u32, cap: cap as u32, window: opts.window as u32, sinks: opts.sinks as u32, ..Default::default() };

        let emb_w = gpu.storage_ro("emb", &m.emb.packed());
        let emb_s = gpu.storage_ro("emb_s", &dy_words(&m.emb.s));
        let head_s = gpu.storage_ro("head_s", &dy_words(&m.head_s));
        let rope = gpu.storage_rw("rope", (nmax * (1 + opts.sinks) * 64 * 4) as u64);
        let silu = gpu.storage_ro("silu", &m.tables.silu);
        let att_lut = gpu.storage_ro("att_exp2", &m.tables.att_exp2);
        let mut vsw: Vec<u32> = Vec::new();
        for lw in &m.layers {
            let v = if opts.att16 { &lw.v16 } else { &lw.v8 };
            for (s, i) in v.s.iter().zip(&v.inv) {
                vsw.extend([s.m, s.e as u32, i.m, i.e as u32]);
            }
        }
        let vscale = gpu.storage_ro("vscale", &vsw);

        let p0 = uni(base);
        let embed_bg = k.bg(&k.embed, &[&act.call, &p0, &act.rows, &emb_w, &emb_s, &act.res]);
        keep.push(p0);

        #[allow(clippy::too_many_arguments)]
        let gemm_call = |keep: &mut Vec<wgpu::Buffer>, w: &wgpu::Buffer, s: &wgpu::Buffer, wsum: &[i32], kk: usize, out: &wgpu::Buffer, add: bool, f: i32| {
            let n = wsum.len();
            let pb = uni(Params { k4: (kk / 4) as u32, ncols: n as u32, f, mode: add as u32, ..base });
            let wsb = gpu.storage_ro("wsum", wsum);
            let bg = k.bg(&k.gemm_small, &[&act.call, &pb, &act.xq, &act.xs, w, s, out, &act.xl, &wsb]);
            keep.push(pb);
            keep.push(wsb);
            GemmCall { bg, ncols: n, nbg: None }
        };
        // GEMV with the preceding RMSNorm fused in (used for few rows)
        let fuse_norm = |keep: &mut Vec<wgpu::Buffer>, gc: &mut GemmCall, w: &wgpu::Buffer, s: &wgpu::Buffer, wsum: &[i32], kk: usize, out: &wgpu::Buffer, f: i32, g: &tn_model::quant::QGamma| {
            let pb = uni(Params { k4: (kk / 4) as u32, ncols: wsum.len() as u32, f, mode: 0, ..base });
            let wsb = gpu.storage_ro("wsum", wsum);
            let gb = gpu.storage_ro("gamma", &g.g);
            gc.nbg = Some(k.bg(&k.gemm_vn[0].1, &[&act.call, &pb, &act.res, &gb, w, s, out, &wsb]));
            keep.extend([pb, wsb, gb]);
        };
        let norm_bg = |keep: &mut Vec<wgpu::Buffer>, g: &tn_model::quant::QGamma| {
            let gb = gpu.storage_ro("gamma", &g.g);
            let pb = uni(base);
            let bg = k.bg(&k.rmsnorm, &[&act.call, &pb, &act.res, &gb, &act.xq, &act.xs, &act.xl]);
            keep.push(gb);
            keep.push(pb);
            bg
        };

        let mut layers = Vec::new();
        for (l, lw) in m.layers.iter().enumerate() {
            let pl = uni(Params { layer: l as u32, ..base });
            let mut mats = Vec::new();
            for q in [&lw.wqkv, &lw.wo, &lw.wgu, &lw.wd] {
                mats.push((gpu.storage_ro("w", &q.packed()), gpu.storage_ro("ws", &dy_words(&q.s)), q.row_sums(), q.k));
            }
            let mut lb = LayerBgs {
                norm1: norm_bg(&mut keep, &lw.g1),
                qkv: gemm_call(&mut keep, &mats[0].0, &mats[0].1, &mats[0].2, mats[0].3, &act.y, false, ints::FX),
                post: k.bg(&k.qkv_post, &[&act.call, &pl, &act.rows, &act.y, &rope, &act.qq, &act.qs, &act.kc[l], &act.ksc[l], &act.vc[l], &act.ksink[l], &vscale]),
                att: k.bg(
                    &k.att_score,
                    &[
                        &act.call, &pl, &act.rows, &act.qq, &act.qs, &act.kc[l], &act.ksc[l], &act.vc[l], &act.ksink[l], &att_lut, &act.sc, &rope, &vscale,
                        &act.cmax, &act.csum, &act.pacc,
                    ],
                ),
                att_out: k.bg(&k.att_out, &[&act.call, &pl, &act.rows, &vscale, &act.pacc, &act.xq, &act.xs, &act.xl]),
                o: gemm_call(&mut keep, &mats[1].0, &mats[1].1, &mats[1].2, mats[1].3, &act.res, true, ints::FR),
                norm2: norm_bg(&mut keep, &lw.g2),
                gu: gemm_call(&mut keep, &mats[2].0, &mats[2].1, &mats[2].2, mats[2].3, &act.y, false, ints::FX),
                swiglu: k.bg(&k.swiglu, &[&act.call, &pl, &act.y, &silu, &act.xq, &act.xs, &act.xl]),
                d: gemm_call(&mut keep, &mats[3].0, &mats[3].1, &mats[3].2, mats[3].3, &act.res, true, ints::FR),
            };
            fuse_norm(&mut keep, &mut lb.qkv, &mats[0].0, &mats[0].1, &mats[0].2, mats[0].3, &act.y, ints::FX, &lw.g1);
            fuse_norm(&mut keep, &mut lb.gu, &mats[2].0, &mats[2].1, &mats[2].2, mats[2].3, &act.y, ints::FX, &lw.g2);
            for (w, s, _, _) in mats {
                keep.push(w);
                keep.push(s);
            }
            keep.push(pl);
            layers.push(lb);
        }
        let normf = norm_bg(&mut keep, &m.gf);
        let mut head = gemm_call(&mut keep, &emb_w, &head_s, &m.emb.row_sums(), h, &act.lp, false, ints::FL);
        fuse_norm(&mut keep, &mut head, &emb_w, &head_s, &m.emb.row_sums(), h, &act.lp, ints::FL, &m.gf);
        let voc_lut = gpu.storage_ro("voc_exp2", &m.tables.voc_exp2);
        let pl0 = uni(base);
        let cdf_bg = k.bg(&k.cdf, &[&act.call, &pl0, &act.lp, &voc_lut, &act.qry, &act.ans]);
        keep.extend([emb_w, emb_s, head_s, silu, att_lut, vscale, voc_lut, pl0]);
        let prof = if std::env::var_os("TN_GPU_PROF").is_some() {
            let cnt = 2 * (20 * c.n_layers as u32 + 8);
            let qs = gpu.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("ts"), ty: wgpu::QueryType::Timestamp, count: cnt });
            let resolve = gpu.buf("resolve", cnt as u64 * 8, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            Some(Prof { qs, resolve, acc: Default::default(), calls: Default::default() })
        } else {
            None
        };
        // buffer allocation failures (out of memory) are reported here, not by a panic
        gpu.check()?;
        stage(format_args!("engine ready: {} MB of buffers, {} rows per call, {} sequences", gpu.allocated_bytes() >> 20, opts.max_batch, opts.max_seqs));
        Ok(GpuBackend { gpu, m, opts, k, act, embed_bg, layers, normf, head, cdf_bg, rope, prof, _keep: keep, seen_rows: Vec::new(), submit_chunk: std::env::var("TN_SUBMIT_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(60), submit_rows_max: std::env::var("TN_SUBMIT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(64), fuse_max: std::env::var("TN_FUSE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(4), gemv_max: std::env::var("TN_GEMV_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16), small_max: std::env::var("TN_SMALL_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16) })
    }

    fn gemm<'a>(&'a self, d: &mut Vec<Disp<'a>>, name: &'static str, g: &'a GemmCall, n: usize) {
        if n <= self.gemv_max {
            // up to 8 rows per workgroup (weights read once per 8 rows)
            let r = self.k.gemm_v.iter().map(|x| x.0).find(|&r| r >= n.min(8)).unwrap_or(8);
            let kk = &self.k.gemm_v.iter().find(|x| x.0 == r).unwrap().1;
            d.push(Disp { name, k: kk, bg: &g.bg, wg: [(g.ncols / 16) as u32, n.div_ceil(r) as u32, 1] });
        } else if n <= self.small_max {
            d.push(Disp { name, k: &self.k.gemm_small, bg: &g.bg, wg: [(g.ncols / 4) as u32, n.div_ceil(8) as u32, 1] });
        } else {
            d.push(Disp { name, k: &self.k.gemm_tiled, bg: &g.bg, wg: [(g.ncols / 64) as u32, n.div_ceil(64) as u32, 1] });
        }
    }

    /// RMSNorm (bind group `nb`) followed by the GEMM `g`; fused into one dispatch for few rows.
    fn norm_gemm<'a>(&'a self, d: &mut Vec<Disp<'a>>, name: &'static str, nb: &'a wgpu::BindGroup, g: &'a GemmCall, n: usize) {
        if let (Some(nbg), true) = (&g.nbg, n <= self.fuse_max) {
            let r = self.k.gemm_vn.iter().map(|x| x.0).find(|&r| r >= n).unwrap();
            let kk = &self.k.gemm_vn.iter().find(|x| x.0 == r).unwrap().1;
            d.push(Disp { name, k: kk, bg: nbg, wg: [(g.ncols / 16) as u32, n.div_ceil(r) as u32, 1] });
        } else {
            d.push(Disp { name: "rmsnorm", k: &self.k.rmsnorm, bg: nb, wg: [n as u32, 1, 1] });
            self.gemm(d, name, g, n);
        }
    }

    fn check_rows(&self, rows: &[Row]) -> Result<()> {
        if rows.len() > self.opts.max_batch.max(self.opts.max_seqs) {
            bail!("too many rows");
        }
        for r in rows {
            if r.seq as usize >= self.opts.max_seqs {
                bail!("row out of range: {r:?}");
            }
        }
        Ok(())
    }

    /// The dispatch list of one forward pass over n rows.
    fn dispatches(&self, n: usize) -> Vec<Disp<'_>> {
        let c = &self.m.cfg;
        let k = &self.k;
        let nn = n as u32;
        let mut d: Vec<Disp> = Vec::with_capacity(16 * c.n_layers + 8);
        d.push(Disp { name: "embed", k: &k.embed, bg: &self.embed_bg, wg: [nn, 1, 1] });
        for lb in &self.layers {
            self.norm_gemm(&mut d, "gemm_qkv", &lb.norm1, &lb.qkv, n);
            d.push(Disp { name: "qkv_post", k: &k.qkv_post, bg: &lb.post, wg: [nn, (c.n_heads + 2 * c.n_kv) as u32, 1] });
            let ag = [nn, c.n_kv as u32, maxch() as u32];
            let (ksc, kex) = if n <= self.gemv_max { (&k.att_score, &k.att_exp) } else { (&k.att_score64, &k.att_exp64) };
            d.push(Disp { name: "att_score", k: ksc, bg: &lb.att, wg: ag });
            d.push(Disp { name: "att_exp", k: kex, bg: &lb.att, wg: ag });
            let kpv = if n <= self.gemv_max || std::env::var_os("TN_PV256").is_some() { &k.att_pv } else { &k.att_pv64 };
            d.push(Disp { name: "att_pv", k: kpv, bg: &lb.att, wg: ag });
            d.push(Disp { name: "att_out", k: &k.att_out, bg: &lb.att_out, wg: [nn, 1, 1] });
            self.gemm(&mut d, "gemm_o", &lb.o, n);
            self.norm_gemm(&mut d, "gemm_gu", &lb.norm2, &lb.gu, n);
            d.push(Disp { name: "swiglu", k: &k.swiglu, bg: &lb.swiglu, wg: [nn, 1, 1] });
            self.gemm(&mut d, "gemm_down", &lb.d, n);
        }
        self.norm_gemm(&mut d, "gemm_head", &self.normf, &self.head, n);
        d
    }

    /// The compiled pipelines a forward call of `n` rows dispatches (the row count selects the
    /// GEMM and attention variants; see `gemm`, `norm_gemm`, `dispatches`), plus `cdf` when the
    /// CDF is computed on the device. Each name once, in dispatch order.
    pub fn kernels_for(&self, n: usize, cdf: bool) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for d in self.dispatches(n.max(1)) {
            if !out.iter().any(|x| *x == d.k.name) {
                out.push(d.k.name.clone());
            }
        }
        if cdf {
            out.push(self.k.cdf.name.clone());
        }
        out
    }

    /// Every pipeline compiled for this engine (some are reached only with diagnostic
    /// settings, e.g. `gemm_small` and `gemm_vn*`).
    pub fn kernel_names(&self) -> Vec<String> {
        self.k.all().iter().map(|k| k.name.clone()).collect()
    }

    /// The options the engine was made with.
    pub fn opts(&self) -> BackendOpts {
        self.opts
    }

    /// The model the engine runs.
    pub fn model(&self) -> &Arc<QModel> {
        &self.m
    }

    /// Record, submit and wait for one forward pass; optionally read back the logits (Q.16).
    fn run(&mut self, rows: &[Row], read: Out) -> Result<Option<Vec<u8>>> {
        let n = rows.len();
        // verbose: time the first call of each row count (drivers may finish compiling here)
        let first = (verbose() && !self.seen_rows.contains(&n)).then(|| {
            stage(format_args!("first forward pass with {n} row(s): submitting"));
            std::time::Instant::now()
        });
        let c = &self.m.cfg;
        let words: Vec<u32> = rows.iter().flat_map(|r| [r.seq, r.pos, r.token]).collect();
        self.gpu.queue.write_buffer(&self.act.rows, 0, bytemuck::cast_slice(&words));
        self.gpu.queue.write_buffer(&self.act.call, 0, bytemuck::cast_slice(&[n as u32, 0, 0, 0]));
        // per-call RoPE rows: slot 0 = the row's position, slots 1.. = its sink keys' effective positions
        let rs = 1 + self.opts.sinks;
        let mut rp = vec![0i32; n * rs * 64];
        for (i, r) in rows.iter().enumerate() {
            let pos = r.pos as usize;
            rp[i * rs * 64..i * rs * 64 + 64].copy_from_slice(&self.m.tables.rope_at(pos));
            let (nsk, lo) = tn_model::key_range(pos, self.opts.window, self.opts.sinks);
            for j in 0..nsk {
                let o = (i * rs + 1 + j) * 64;
                rp[o..o + 64].copy_from_slice(&self.m.tables.rope_at(lo - nsk + j));
            }
        }
        self.gpu.queue.write_buffer(&self.rope, 0, bytemuck::cast_slice(&rp));
        if let Out::Cdf(q) = &read {
            let w: Vec<[u32; 2]> = q
                .iter()
                .map(|q| match *q {
                    ints::CdfQuery::Encode(t) => [0, t],
                    ints::CdfQuery::Decode(v) => [1, v],
                })
                .collect();
            self.gpu.queue.write_buffer(&self.act.qry, 0, bytemuck::cast_slice(&w));
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let mut disp = self.dispatches(n);
        if let Out::Cdf(_) = read {
            disp.push(Disp { name: "cdf", k: &self.k.cdf, bg: &self.cdf_bg, wg: [n as u32, 1, 1] });
        }
        match &self.prof {
            None => {
                // For few rows the device is waiting on the host: recording ~300 dispatches takes
                // a good part of the step. Submitting every `submit_chunk` dispatches lets the
                // device start on the first layers while the rest is recorded. Same commands in
                // the same order, so the same results.
                let chunk = if self.submit_chunk > 0 && n <= self.submit_rows_max { self.submit_chunk } else { disp.len() };
                let mut i = 0;
                while i < disp.len() {
                    let end = (i + chunk).min(disp.len());
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                        for d in &disp[i..end] {
                            pass.set_pipeline(&d.k.pipeline);
                            pass.set_bind_group(0, d.bg, &[]);
                            pass.dispatch_workgroups(d.wg[0], d.wg[1], d.wg[2]);
                        }
                    }
                    i = end;
                    if i < disp.len() {
                        let done = std::mem::replace(&mut enc, self.gpu.device.create_command_encoder(&Default::default()));
                        self.gpu.queue.submit([done.finish()]);
                    }
                }
            }
            Some(p) => {
                // one pass per dispatch, timestamped (TN_GPU_PROF=1)
                for (i, d) in disp.iter().enumerate() {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                            query_set: &p.qs,
                            beginning_of_pass_write_index: Some(2 * i as u32),
                            end_of_pass_write_index: Some(2 * i as u32 + 1),
                        }),
                    });
                    pass.set_pipeline(&d.k.pipeline);
                    pass.set_bind_group(0, d.bg, &[]);
                    pass.dispatch_workgroups(d.wg[0], d.wg[1], d.wg[2]);
                }
                enc.resolve_query_set(&p.qs, 0..2 * disp.len() as u32, &p.resolve, 0);
            }
        }
        let names: Vec<&'static str> = disp.iter().map(|d| d.name).collect();
        drop(disp);
        let out = if let Out::Logits = read {
            Some(self.gpu.read(&self.act.lp, (n * c.vocab * 4) as u64, Some(enc))?)
        } else if let Out::Cdf(_) = read {
            Some(self.gpu.read(&self.act.ans, (n * 16) as u64, Some(enc))?)
        } else {
            self.gpu.queue.submit([enc.finish()]);
            self.gpu.wait()?;
            None
        };
        if let Some(t) = first {
            stage(format_args!("first forward pass with {n} row(s): done in {:.3} s", t.elapsed().as_secs_f64()));
            self.seen_rows.push(n);
        }
        if self.prof.is_some() {
            let p = self.prof.as_ref().unwrap();
            let bytes = self.gpu.read(&p.resolve, (names.len() * 16) as u64, None)?;
            let ts: &[u64] = bytemuck::cast_slice(&bytes);
            let period = self.gpu.queue.get_timestamp_period() as f64;
            let p = self.prof.as_mut().unwrap();
            p.calls.entry(n).and_modify(|c| *c += 1).or_insert(1);
            for (i, nm) in names.iter().enumerate() {
                let e = p.acc.entry((n, nm)).or_insert((0.0, 0));
                e.0 += (ts[2 * i + 1].saturating_sub(ts[2 * i])) as f64 * period * 1e-6;
                e.1 += 1;
            }
        }
        Ok(out)
    }
}

/// What a forward pass returns to the host.
enum Out<'a> {
    None,
    Logits,
    Cdf(&'a [ints::CdfQuery]),
}

/// One recorded dispatch.
struct Disp<'a> {
    name: &'static str,
    k: &'a Kernel,
    bg: &'a wgpu::BindGroup,
    wg: [u32; 3],
}

/// GPU timestamp profiling (TN_GPU_PROF=1): per kernel-name totals, printed on drop.
struct Prof {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    acc: std::collections::BTreeMap<(usize, &'static str), (f64, usize)>,
    calls: std::collections::BTreeMap<usize, usize>,
}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        if let Some(p) = &self.prof {
            for (&n, &calls) in &p.calls {
                eprintln!("GPU kernel time, {n} rows, {calls} calls (ms per call):");
                let mut tot = 0.0;
                for ((nn, k), v) in &p.acc {
                    if *nn == n {
                        eprintln!("  {:<12} {:8.3} ms  ({} dispatches/call)", k, v.0 / calls as f64, v.1 / calls);
                        tot += v.0;
                    }
                }
                eprintln!("  {:<12} {:8.3} ms", "total", tot / calls as f64);
            }
        }
    }
}

impl Backend for GpuBackend {
    fn name(&self) -> String {
        format!("gpu: {}", self.gpu.name())
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn reset(&mut self) {
        // Stale K/V entries are never read: a row only attends to positions of its own
        // sequence written since the last reset (callers feed positions in order).
    }

    fn forward(&mut self, rows: &[Row], out: Option<&mut [i32]>) -> Result<()> {
        let n = rows.len();
        if n == 0 {
            return Ok(());
        }
        self.check_rows(rows)?;
        self.gpu.check()?;
        let bytes = self.run(rows, if out.is_some() { Out::Logits } else { Out::None })?;
        if let (Some(o), Some(b)) = (out, bytes) {
            o[..n * self.m.cfg.vocab].copy_from_slice(bytemuck::cast_slice(&b));
        }
        Ok(())
    }

    fn forward_cdf(&mut self, rows: &[Row], queries: &[ints::CdfQuery], out: &mut [ints::CdfAnswer]) -> Result<()> {
        let n = rows.len();
        if n == 0 {
            return Ok(());
        }
        self.check_rows(rows)?;
        self.gpu.check()?;
        let b = self.run(rows, Out::Cdf(&queries[..n]))?.unwrap();
        let w: &[u32] = bytemuck::cast_slice(&b);
        for i in 0..n {
            out[i] = ints::CdfAnswer { token: w[4 * i], lo: w[4 * i + 1], hi: w[4 * i + 2] };
        }
        Ok(())
    }
}
