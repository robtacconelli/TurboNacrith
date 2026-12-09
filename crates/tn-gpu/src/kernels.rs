//! Shader assembly and pipelines.
use crate::Gpu;
use anyhow::Result;
use tn_model::ints::{self, Dy};
use tn_model::QModel;

const COMMON: &str = include_str!("shaders/common.wgsl");
const BINDINGS: &str = include_str!("shaders/bindings.wgsl");
const REDUCE: &str = include_str!("shaders/reduce.wgsl");

#[derive(Clone, Copy)]
pub enum B {
    U,
    Ro,
    Rw,
}

pub struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
    pub bindings: Vec<u32>,
}

pub struct Kernels {
    pub embed: Kernel,
    pub rmsnorm: Kernel,
    pub rowquant: Kernel,
    pub swiglu: Kernel,
    pub qkv_post: Kernel,
    pub attention: Kernel,
    pub gemm_small: Kernel,
    pub gemm_tiled: Kernel,
    device: wgpu::Device,
}

fn dy_const(name: &str, d: Dy) -> String {
    format!("const {name}: Dy = Dy({}u, {});\n", d.m, d.e)
}

/// Constants and dot4 prepended to every shader.
pub fn shader_header(m: Option<&QModel>, native_dot: bool, att16: bool) -> String {
    let mut s = String::new();
    if let Some(m) = m {
        let c = &m.cfg;
        s += &format!(
            "const HIDDEN: u32 = {}u;\nconst QD: u32 = {}u;\nconst KVD: u32 = {}u;\nconst QKVD: u32 = {}u;\nconst MLP: u32 = {}u;\nconst VOCAB: u32 = {}u;\nconst NH: u32 = {}u;\nconst NKV: u32 = {}u;\nconst GROUP: u32 = {}u;\nconst NLAYERS: u32 = {}u;\n",
            c.hidden,
            c.q_dim(),
            c.kv_dim(),
            c.qkv_dim(),
            c.mlp,
            c.vocab,
            c.n_heads,
            c.n_kv,
            c.n_heads / c.n_kv,
            c.n_layers
        );
    }
    s += &format!("const W_MAX: u32 = {}u;\n", crate::W_MAX);
    s += &format!("const FR: i32 = {};\nconst FX: i32 = {};\nconst FS: i32 = {};\nconst FL: i32 = {};\n", ints::FR, ints::FX, ints::FS, ints::FL);
    s += &format!(
        "const FG: i32 = {};\nconst FROPE: u32 = {}u;\nconst EPS_INT: u32 = {}u;\nconst L2E_Q16: u32 = {}u;\n",
        ints::FG,
        ints::FROPE,
        ints::EPS_INT,
        ints::L2E_Q16
    );
    s += &format!(
        "const ATT16: bool = {};\nconst KW: u32 = {}u;\nconst QMAXV: i32 = {};\nconst PB: u32 = {}u;\n",
        att16,
        if att16 { 32 } else { 16 },
        if att16 { 32767 } else { 127 },
        if att16 { 15 } else { 16 }
    );
    s += &dy_const("INV127", ints::inv127());
    s += &dy_const("INV32767", ints::inv32767());
    if native_dot {
        s += "fn dot4(a: u32, b: u32) -> i32 { return dot4I8Packed(a, b); }\n";
    } else {
        s += "fn dot4(a: u32, b: u32) -> i32 {\n    let x = bitcast<i32>(a);\n    let y = bitcast<i32>(b);\n    return ((x << 24u) >> 24u) * ((y << 24u) >> 24u) + ((x << 16u) >> 24u) * ((y << 16u) >> 24u)\n         + ((x << 8u) >> 24u) * ((y << 8u) >> 24u) + (x >> 24u) * (y >> 24u);\n}\n";
    }
    s
}

pub fn build(gpu: &Gpu, header: &str, body: &str, label: &str, binds: &[(u32, B)]) -> Kernel {
    let src = format!("{header}\n{COMMON}\n{BINDINGS}\n{REDUCE}\n{body}");
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.clone().into()) });
    let _ = pollster::block_on(scope.pop());
    let info = pollster::block_on(module.get_compilation_info());
    for msg in &info.messages {
        if msg.message_type == wgpu::CompilationMessageType::Error {
            let line = msg.location.map(|l| l.line_number as usize).unwrap_or(0);
            let ctx = src.lines().nth(line.saturating_sub(1)).unwrap_or("");
            eprintln!("shader {label}: line {line}: {}\n    {ctx}", msg.message);
        }
    }
    let entries: Vec<wgpu::BindGroupLayoutEntry> = binds
        .iter()
        .map(|&(b, k)| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: match k {
                B::U => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                B::Ro => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                B::Rw => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            },
            count: None,
        })
        .collect();
    let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries });
    let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, layout, bindings: binds.iter().map(|b| b.0).collect() }
}

fn seq(kinds: &[B]) -> Vec<(u32, B)> {
    kinds.iter().enumerate().map(|(i, &k)| (i as u32, k)).collect()
}

impl Kernels {
    pub fn new(gpu: &Gpu, m: &QModel, att16: bool) -> Result<Kernels> {
        use B::*;
        let h = shader_header(Some(m), gpu.native_dot, att16);
        let gemm_b = seq(&[U, U, Ro, Ro, Ro, Ro, Rw, Ro, Ro]);
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let k = Kernels {
            embed: build(gpu, &h, include_str!("shaders/embed.wgsl"), "embed", &seq(&[U, U, Ro, Ro, Ro, Rw])),
            rmsnorm: build(gpu, &h, include_str!("shaders/rmsnorm.wgsl"), "rmsnorm", &seq(&[U, U, Ro, Ro, Rw, Rw, Rw])),
            rowquant: build(gpu, &h, include_str!("shaders/rowquant.wgsl"), "rowquant", &[(0, U), (1, U), (2, Ro), (4, Rw), (5, Rw), (6, Rw)]),
            swiglu: build(gpu, &h, include_str!("shaders/swiglu.wgsl"), "swiglu", &seq(&[U, U, Ro, Ro, Rw, Rw, Rw])),
            qkv_post: build(gpu, &h, include_str!("shaders/qkv_post.wgsl"), "qkv_post", &seq(&[U, U, Ro, Ro, Ro, Rw, Rw, Rw, Rw, Rw, Rw, Ro])),
            attention: build(gpu, &h, include_str!("shaders/attention.wgsl"), "attention", &seq(&[U, U, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Rw, Ro, Ro])),
            gemm_small: build(gpu, &h, include_str!("shaders/gemm_small.wgsl"), "gemm_small", &gemm_b),
            gemm_tiled: build(gpu, &h, include_str!("shaders/gemm_tiled.wgsl"), "gemm_tiled", &gemm_b),
            device: gpu.device.clone(),
        };
        if let Some(e) = pollster::block_on(scope.pop()) {
            anyhow::bail!("shader/pipeline error: {e}");
        }
        Ok(k)
    }

    /// Bind group for kernel `k`; buffers in the order of its bindings.
    pub fn bg(&self, k: &Kernel, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        bg(&self.device, k, bufs)
    }
}

pub fn bg(device: &wgpu::Device, k: &Kernel, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    assert_eq!(bufs.len(), k.bindings.len());
    let entries: Vec<wgpu::BindGroupEntry> =
        k.bindings.iter().zip(bufs).map(|(&b, buf)| wgpu::BindGroupEntry { binding: b, resource: buf.as_entire_binding() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &k.layout, entries: &entries })
}
