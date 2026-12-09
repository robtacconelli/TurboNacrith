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
    pub swiglu: Kernel,
    pub qkv_post: Kernel,
    pub att_score: Kernel,
    pub att_exp: Kernel,
    /// 64-thread variants (two keys per thread): faster for large batches
    pub att_score64: Kernel,
    pub att_exp64: Kernel,
    pub att_pv64: Kernel,
    pub att_pv: Kernel,
    pub att_out: Kernel,
    /// whole attention of a row in one workgroup (few rows); opt-in, see `Optional`
    pub att_row: Option<Kernel>,
    pub gemm_small: Kernel,
    pub cdf: Kernel,
    /// gemm_v with R = 1, 2, 4, 8 rows per workgroup
    pub gemm_v: Vec<(usize, Kernel)>,
    /// gemm_v with fused RMSNorm prologue, R = 1, 2, 4
    pub gemm_vn: Vec<(usize, Kernel)>,
    /// SwiGLU fused into the gate/up GEMV (epilogue) and the down GEMV (prologue), R = 1, 2;
    /// opt-in (empty otherwise), see `Optional`
    pub gemm_gs: Vec<(usize, Kernel)>,
    pub gemm_dq: Vec<(usize, Kernel)>,
    pub gemm_tiled: Kernel,
    device: wgpu::Device,
}

/// Kernels that are alternatives to the default path and are only compiled on request. They
/// need more from the adapter than the default kernels (att_row: 19 buffer bindings and about
/// 20 KiB of workgroup memory); when one cannot be built on an adapter it is left out and the
/// default path is used.
#[derive(Clone, Copy, Default)]
pub struct Optional {
    pub att_row: bool,
    pub swiglu_fused: bool,
}

/// `build` for an optional kernel: None when the adapter rejects the shader or the pipeline.
fn build_opt(gpu: &Gpu, header: &str, body: &str, label: &str, binds: &[(u32, B)]) -> Option<Kernel> {
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let k = build(gpu, header, body, label, binds);
    match pollster::block_on(scope.pop()) {
        Some(_) => None,
        None => Some(k),
    }
}

fn dy_const(name: &str, d: Dy) -> String {
    format!("const {name}: Dy = Dy({}u, {});\n", d.m, d.e)
}

/// Constants and dot4 prepended to every shader.
const ATT_SRC: &str = include_str!("shaders/att_common.wgsl");

/// Keys per attention chunk (one workgroup per row x KV group x chunk); 64 or 128.
pub fn att_ch() -> usize {
    std::env::var("TN_ATT_CH").ok().and_then(|v| v.parse().ok()).filter(|&c| c == 64 || c == 128).unwrap_or(128)
}

/// Register-tiled W8A16 GEMM for large batches: 64x64 output tile, 256 threads, 4x4 outputs per
/// thread (rows ty*4.., columns tx*4..), K staged through k-major workgroup memory 16 words at a
/// time with 16-byte global loads; unrolled scalar accumulators (two int8 planes). Exact.
pub fn gemm_t_src() -> String {
    let mut decl = String::new();
    let mut inner = String::new();
    let mut epi = String::new();
    for i in 0..4 {
        inner += &format!("            let a{i} = Ah[kw * 64u + ty * 4u + {i}u];\n            let l{i} = Al[kw * 64u + ty * 4u + {i}u];\n");
    }
    for j in 0..4 {
        inner += &format!("            let b{j} = Bs[kw * 64u + tx * 4u + {j}u];\n");
    }
    for i in 0..4 {
        for j in 0..4 {
            decl += &format!("    var h{i}{j} = 0;\n    var l{i}{j} = 0;\n");
            inner += &format!("            h{i}{j} += dot4(a{i}, b{j});\n            l{i}{j} += dot4(l{i}, b{j});\n");
        }
    }
    for i in 0..4 {
        epi += &format!("    {{\n        let rr = r0 + ty * 4u + {i}u;\n        if (rr < call.n) {{\n            let xd = dy_load(xs[rr]);\n");
        for j in 0..4 {
            epi += &format!("            store(rr, c0 + tx * 4u + {j}u, xd, h{i}{j}, l{i}{j}, a8);\n");
        }
        epi += "        }\n    }\n";
    }
    format!(
        r#"
@group(0) @binding(2) var<storage, read> xh4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> ws: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out: array<i32>;
@group(0) @binding(7) var<storage, read> xl4: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read> wsum: array<i32>;

var<workgroup> Ah: array<u32, 1024>;   // [16 k-words][64 rows]
var<workgroup> Al: array<u32, 1024>;
var<workgroup> Bs: array<u32, 1024>;   // [16 k-words][64 columns]

fn store(rr: u32, cc: u32, xd: Dy, sh: i32, sl: i32, a8: bool) {{
    let tot = gemm_total(sh, sl, wsum[cc], a8);
    let d = dy_mul(xd, dy_load(ws[cc]));
    let o = rr * p.ncols + cc;
    if (p.mode == 0u) {{
        out[o] = apply64(tot, d, p.f);
    }} else {{
        out[o] = res_add(out[o], apply64(tot, d, FR));
    }}
}}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let c0 = wid.x * 64u;
    let r0 = wid.y * 64u;
    let tx = t % 16u;
    let ty = t / 16u;
    let a8 = p.a8 != 0u;
    let k16 = p.k4 / 4u;
    // loader: thread t moves vec4 (4 k-words) kq of row/column lr
    let lr = t / 4u;
    let kq = t % 4u;
    let ar = min(r0 + lr, call.n - 1u) * k16;
    let br = (c0 + lr) * k16;
{decl}
    for (var kb = 0u; kb < k16; kb += 4u) {{
        let va = xh4[ar + kb + kq];
        var vl = vec4<u32>(0u, 0u, 0u, 0u);
        if (!a8) {{ vl = xl4[ar + kb + kq]; }}
        let vb = w4[br + kb + kq];
        let k0 = kq * 4u * 64u + lr;
        Ah[k0] = va.x; Ah[k0 + 64u] = va.y; Ah[k0 + 128u] = va.z; Ah[k0 + 192u] = va.w;
        Al[k0] = vl.x; Al[k0 + 64u] = vl.y; Al[k0 + 128u] = vl.z; Al[k0 + 192u] = vl.w;
        Bs[k0] = vb.x; Bs[k0 + 64u] = vb.y; Bs[k0 + 128u] = vb.z; Bs[k0 + 192u] = vb.w;
        workgroupBarrier();
        for (var kw = 0u; kw < 16u; kw++) {{
{inner}
        }}
        workgroupBarrier();
    }}
{epi}
}}
"#
    )
}

/// gemm_v with the RMSNorm (+ int16 quantization) of its R input rows fused in as a prologue:
/// every workgroup recomputes the normalized rows (identical integers to rmsnorm.wgsl) into
/// workgroup memory, saving one dispatch per norm for small n.
pub fn gemm_vn_src(r: usize) -> String {
    let base = gemm_v_src(r);
    let mut s = base
        .replace(
            "@group(0) @binding(2) var<storage, read> xh4: array<vec4<u32>>;\n@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;",
            "@group(0) @binding(2) var<storage, read> res: array<i32>;\n@group(0) @binding(3) var<storage, read> gamma: array<i32>;",
        )
        .replace("@group(0) @binding(7) var<storage, read> xl4: array<vec4<u32>>;\n", "");
    s = s.replace(
        "var<workgroup> red:",
        r#"const NG: u32 = HIDDEN / 4u;
var<workgroup> nh: array<u32, R * NG>;
var<workgroup> nl: array<u32, R * NG>;
var<workgroup> nxs: array<vec2<u32>, R>;

fn xh4_at(i: u32) -> vec4<u32> { return vec4<u32>(nh[4u * i], nh[4u * i + 1u], nh[4u * i + 2u], nh[4u * i + 3u]); }
fn xl4_at(i: u32) -> vec4<u32> { return vec4<u32>(nl[4u * i], nl[4u * i + 1u], nl[4u * i + 2u], nl[4u * i + 3u]); }

// = rmsnorm.wgsl for HIDDEN <= 1024 (one 4-element group per thread)
fn norm_row(lid: u32, rr: u32, ri: u32) {
    var ym: array<vec2<u32>, 4>;
    var yn: array<bool, 4>;
    var ss = vec2<u32>(0u, 0u);
    var amax = vec2<u32>(0u, 0u);
    for (var b = 0u; b < 4u; b++) {
        var m = vec2<u32>(0u, 0u);
        var ng = false;
        if (lid < NG) {
            let x = res[rr * HIDDEN + 4u * lid + b];
            let gm = gamma[4u * lid + b];
            ss = add64(ss, mul_wide(uabs(x), uabs(x)));
            m = mul_wide(uabs(x), uabs(gm));
            ng = (x < 0) != (gm < 0);
        }
        ym[b] = m;
        yn[b] = ng;
        amax = max64(amax, m);
    }
    ss = wg256_add_64(lid, ss);
    amax = wg256_max_64(lid, amax);
    let rms = isqrt64(add64(div64_32(ss, HIDDEN), vec2<u32>(EPS_INT, 0u)));
    let k = sat_sub_u32(bitlen64(amax), 16u);
    let am = rsr64(amax, k).x;
    if (lid < NG) {
        let q0 = quant16_64(ym[0], yn[0], k, am);
        let q1 = quant16_64(ym[1], yn[1], k, am);
        let q2 = quant16_64(ym[2], yn[2], k, am);
        let q3 = quant16_64(ym[3], yn[3], k, am);
        nh[ri * NG + lid] = pack_hi(q0, q1, q2, q3);
        nl[ri * NG + lid] = pack_lo(q0, q1, q2, q3);
    }
    if (lid == 0u) { nxs[ri] = dy_pack(row_scale(dy_shl(dy_recip(dy_from_u32(rms)), -FG), am, k, INV32767)); }
}

var<workgroup> red:"#,
    );
    s = s.replace(
        "    let a8 = p.a8 != 0u;\n",
        "    let a8 = false;\n    for (var ri = 0u; ri < R; ri++) { norm_row(t, min(r0 + ri, call.n - 1u), ri); }\n    workgroupBarrier();\n",
    );
    for i in 0..r {
        s = s.replace(&format!("let o{i} = min(r0 + {i}u, call.n - 1u) * k16;"), &format!("let o{i} = {i}u * k16;"));
        s = s.replace(&format!("xh4[o{i} + kv]"), &format!("xh4_at(o{i} + kv)")).replace(&format!("xl4[o{i} + kv]"), &format!("xl4_at(o{i} + kv)"));
    }
    s.replace("dy_load(xs[rr])", "dy_load(nxs[ri])")
}

/// GEMV-style W8A16 GEMM for few rows: 256 threads = 16 output columns x 16 lanes splitting K,
/// 16-byte loads, R rows per workgroup with unrolled scalar accumulators. Exact: i32 partials
/// (|sum w*hi| <= K*127*128 < 2^31), exact i64 total (gemm_total).
pub fn gemm_v_src(r: usize) -> String {
    let mut decl = String::new();
    let mut body = String::new();
    let mut store = String::new();
    for i in 0..r {
        decl += &format!("    var h{i} = 0;\n    var l{i} = 0;\n    let o{i} = min(r0 + {i}u, call.n - 1u) * k16;\n");
        body += &format!(
            "        let a{i} = xh4[o{i} + kv];\n        h{i} += dot4(a{i}.x, wv.x) + dot4(a{i}.y, wv.y) + dot4(a{i}.z, wv.z) + dot4(a{i}.w, wv.w);\n        if (!a8) {{ let b{i} = xl4[o{i} + kv];\n        l{i} += dot4(b{i}.x, wv.x) + dot4(b{i}.y, wv.y) + dot4(b{i}.z, wv.z) + dot4(b{i}.w, wv.w); }}\n"
        );
        store += &format!("    red[({i}u * 256u + t) * 2u] = h{i};\n    red[({i}u * 256u + t) * 2u + 1u] = l{i};\n");
    }
    format!(
        r#"
@group(0) @binding(2) var<storage, read> xh4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> ws: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out: array<i32>;
@group(0) @binding(7) var<storage, read> xl4: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read> wsum: array<i32>;

const R: u32 = {r}u;
var<workgroup> red: array<i32, {red}>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let col = wid.x * 16u + t / 16u;
    let lane = t % 16u;
    let r0 = wid.y * R;
    let k16 = p.k4 / 4u;
    let a8 = p.a8 != 0u;
{decl}
    for (var kv = lane; kv < k16; kv += 16u) {{
        let wv = w4[col * k16 + kv];
{body}
    }}
{store}
    workgroupBarrier();
    // finalize: thread t < 16 * R handles (column t % 16, row t / 16)
    if (t < 16u * R) {{
        let ci = t % 16u;
        let ri = t / 16u;
        let rr = r0 + ri;
        if (rr < call.n) {{
            var sh = 0;
            var sl = 0;
            for (var l = 0u; l < 16u; l++) {{
                sh += red[(ri * 256u + ci * 16u + l) * 2u];
                sl += red[(ri * 256u + ci * 16u + l) * 2u + 1u];
            }}
            let cc = wid.x * 16u + ci;
            let tot = gemm_total(sh, sl, wsum[cc], a8);
            let d = dy_mul(dy_load(xs[rr]), dy_load(ws[cc]));
            let o = rr * p.ncols + cc;
            if (p.mode == 0u) {{
                out[o] = apply64(tot, d, p.f);
            }} else {{
                out[o] = res_add(out[o], apply64(tot, d, FR));
            }}
        }}
    }}
}}
"#,
        red = 512 * r
    )
}

/// SwiGLU fused into its two neighbouring GEMVs (few rows), part 1: the gate/up GEMV with
/// H = silu(gate) * up in its epilogue. A workgroup computes 8 MLP channels: threads
/// 0..127 the gate columns, 128..255 the matching up columns (16 lanes each, as gemm_v).
/// It writes |H| with the sign in bit 63 ([n][MLP] pairs of u32) instead of the Q16 gate/up
/// rows. Same integers as gemm_v followed by the first half of swiglu.wgsl.
pub fn gemm_gs_src(r: usize) -> String {
    let mut decl = String::new();
    let mut body = String::new();
    let mut store = String::new();
    for i in 0..r {
        decl += &format!("    var h{i} = 0;\n    var l{i} = 0;\n    let o{i} = min(r0 + {i}u, call.n - 1u) * k16;\n");
        body += &format!(
            "        let a{i} = xh4[o{i} + kv];\n        h{i} += dot4(a{i}.x, wv.x) + dot4(a{i}.y, wv.y) + dot4(a{i}.z, wv.z) + dot4(a{i}.w, wv.w);\n        let b{i} = xl4[o{i} + kv];\n        l{i} += dot4(b{i}.x, wv.x) + dot4(b{i}.y, wv.y) + dot4(b{i}.z, wv.z) + dot4(b{i}.w, wv.w);\n"
        );
        store += &format!("    red[({i}u * 256u + t) * 2u] = h{i};\n    red[({i}u * 256u + t) * 2u + 1u] = l{i};\n");
    }
    format!(
        r#"
@group(0) @binding(2) var<storage, read> xh4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> ws: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> hout: array<vec2<u32>>;   // [n][MLP]: |H|, sign in bit 63
@group(0) @binding(7) var<storage, read> xl4: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read> wsum: array<i32>;
@group(0) @binding(9) var<storage, read> silu_lut: array<i32>;

const R: u32 = {r}u;
var<workgroup> red: array<i32, {red}>;

// = swiglu.wgsl silu_q16 (ints::silu_q16)
fn silu_q16(g: i32) -> i32 {{
    let LIM = 16 << 16u;
    if (g >= LIM) {{ return g; }}
    if (g <= -LIM) {{ return 0; }}
    let u = bitcast<u32>(g + LIM);
    let idx = u >> 10u;
    let fr = bitcast<i32>(u & 1023u);
    let a = silu_lut[idx];
    let b = silu_lut[idx + 1u];
    return a + (((b - a) * fr + 512) >> 10u);
}}

// linear output (Q16) of row rr, column cc, from the 16 lane partials of thread slot `slot`
fn lin(ri: u32, slot: u32, rr: u32, cc: u32) -> i32 {{
    var sh = 0;
    var sl = 0;
    for (var l = 0u; l < 16u; l++) {{
        sh += red[(ri * 256u + slot * 16u + l) * 2u];
        sl += red[(ri * 256u + slot * 16u + l) * 2u + 1u];
    }}
    let tot = gemm_total(sh, sl, wsum[cc], false);
    return apply64(tot, dy_mul(dy_load(xs[rr]), dy_load(ws[cc])), p.f);
}}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let slot = t / 16u;                     // 0..7: gate columns, 8..15: up columns
    let col = wid.x * 8u + (slot % 8u) + (slot / 8u) * MLP;
    let lane = t % 16u;
    let r0 = wid.y * R;
    let k16 = p.k4 / 4u;
{decl}
    for (var kv = lane; kv < k16; kv += 16u) {{
        let wv = w4[col * k16 + kv];
{body}
    }}
{store}
    workgroupBarrier();
    // finalize: thread t < 8 * R handles (channel t % 8, row t / 8)
    if (t < 8u * R) {{
        let ci = t % 8u;
        let ri = t / 8u;
        let rr = r0 + ri;
        if (rr < call.n) {{
            let cg = wid.x * 8u + ci;
            let s = silu_q16(lin(ri, ci, rr, cg));
            let u = lin(ri, ci + 8u, rr, cg + MLP);
            let m = mul_wide(uabs(s), uabs(u));   // < 2^62
            hout[rr * MLP + cg] = vec2<u32>(m.x, m.y | select(0u, 0x80000000u, (s < 0) != (u < 0)));
        }}
    }}
}}
"#,
        red = 512 * r
    )
}

/// SwiGLU fused into its two neighbouring GEMVs, part 2: the down GEMV with the int16
/// quantization of H (second half of swiglu.wgsl) as a prologue. Every workgroup quantizes
/// its R rows into workgroup memory (identical integers), then runs gemm_v on them.
pub fn gemm_dq_src(r: usize) -> String {
    let base = gemm_v_src(r);
    let mut s = base
        .replace(
            "@group(0) @binding(2) var<storage, read> xh4: array<vec4<u32>>;\n@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;",
            "@group(0) @binding(2) var<storage, read> hin: array<vec2<u32>>;   // [n][MLP]: |H|, sign in bit 63",
        )
        .replace("@group(0) @binding(7) var<storage, read> xl4: array<vec4<u32>>;\n", "");
    s = s.replace(
        "var<workgroup> red:",
        r#"const NG: u32 = MLP / 4u;
const GPT: u32 = (NG + 255u) / 256u;
var<workgroup> nh: array<u32, R * NG>;
var<workgroup> nl: array<u32, R * NG>;
var<workgroup> nxs: array<vec2<u32>, R>;

fn xh4_at(i: u32) -> vec4<u32> { return vec4<u32>(nh[4u * i], nh[4u * i + 1u], nh[4u * i + 2u], nh[4u * i + 3u]); }
fn xl4_at(i: u32) -> vec4<u32> { return vec4<u32>(nl[4u * i], nl[4u * i + 1u], nl[4u * i + 2u], nl[4u * i + 3u]); }

// = the quantization of swiglu.wgsl (ints::quant16 on H, scale 2^-32 am 2^k / 32767)
fn quant_row(lid: u32, rr: u32, ri: u32) {
    var hm: array<vec2<u32>, 4 * GPT>;
    var hn: array<bool, 4 * GPT>;
    var amax = vec2<u32>(0u, 0u);
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 256u * i;
        for (var b = 0u; b < 4u; b++) {
            var m = vec2<u32>(0u, 0u);
            var ng = false;
            if (g < NG) {
                let v = hin[rr * MLP + 4u * g + b];
                m = vec2<u32>(v.x, v.y & 0x7fffffffu);
                ng = (v.y >> 31u) != 0u;
            }
            hm[4u * i + b] = m;
            hn[4u * i + b] = ng;
            amax = max64(amax, m);
        }
    }
    amax = wg256_max_64(lid, amax);
    let k = sat_sub_u32(bitlen64(amax), 16u);
    let am = rsr64(amax, k).x;
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 256u * i;
        if (g < NG) {
            let q0 = quant16_64(hm[4u * i], hn[4u * i], k, am);
            let q1 = quant16_64(hm[4u * i + 1u], hn[4u * i + 1u], k, am);
            let q2 = quant16_64(hm[4u * i + 2u], hn[4u * i + 2u], k, am);
            let q3 = quant16_64(hm[4u * i + 3u], hn[4u * i + 3u], k, am);
            nh[ri * NG + g] = pack_hi(q0, q1, q2, q3);
            nl[ri * NG + g] = pack_lo(q0, q1, q2, q3);
        }
    }
    if (lid == 0u) { nxs[ri] = dy_pack(row_scale(dy_shl(dy_from_u32(1u), -2 * FX), am, k, INV32767)); }
}

var<workgroup> red:"#,
    );
    s = s.replace(
        "    let a8 = p.a8 != 0u;\n",
        "    let a8 = false;\n    for (var ri = 0u; ri < R; ri++) { quant_row(t, min(r0 + ri, call.n - 1u), ri); }\n    workgroupBarrier();\n",
    );
    for i in 0..r {
        s = s.replace(&format!("let o{i} = min(r0 + {i}u, call.n - 1u) * k16;"), &format!("let o{i} = {i}u * k16;"));
        s = s.replace(&format!("xh4[o{i} + kv]"), &format!("xh4_at(o{i} + kv)")).replace(&format!("xl4[o{i} + kv]"), &format!("xl4_at(o{i} + kv)"));
    }
    let s = s.replace("dy_load(xs[rr])", "dy_load(nxs[ri])");
    assert!(!s.contains("xh4[") && !s.contains("xl4[") && !s.contains("(xs[") && s.contains("quant_row(t,"), "gemm_dq: template drift");
    s
}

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
    pub fn new(gpu: &Gpu, m: &QModel, att16: bool, opt: Optional) -> Result<Kernels> {
        use B::*;
        let h = shader_header(Some(m), gpu.native_dot, att16);
        let gemm_b = seq(&[U, U, Ro, Ro, Ro, Ro, Rw, Ro, Ro]);
        let att_b = seq(&[U, U, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Rw, Ro, Ro, Rw, Rw, Rw]);
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let k = Kernels {
            embed: build(gpu, &h, include_str!("shaders/embed.wgsl"), "embed", &seq(&[U, U, Ro, Ro, Ro, Rw])),
            rmsnorm: build(gpu, &h, include_str!("shaders/rmsnorm.wgsl"), "rmsnorm", &seq(&[U, U, Ro, Ro, Rw, Rw, Rw])),
            swiglu: build(gpu, &h, include_str!("shaders/swiglu.wgsl"), "swiglu", &seq(&[U, U, Ro, Ro, Rw, Rw, Rw])),
            qkv_post: build(gpu, &h, include_str!("shaders/qkv_post.wgsl"), "qkv_post", &seq(&[U, U, Ro, Ro, Ro, Rw, Rw, Rw, Rw, Rw, Rw, Ro])),
            att_score: build(gpu, &h, &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_score.wgsl")), "att_score", &att_b),
            att_exp: build(gpu, &h, &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_exp.wgsl")), "att_exp", &att_b),
            att_exp64: build(gpu, &h, &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_exp64.wgsl")), "att_exp", &att_b),
            att_pv64: build(gpu, &h, &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_pv64.wgsl")), "att_pv", &att_b),
            att_score64: build(gpu, &h, &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_score64.wgsl")), "att_score", &att_b),
            att_pv: build(gpu, &h, &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_pv.wgsl")), "att_pv", &att_b),
            att_out: build(
                gpu,
                &h,
                &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_out.wgsl")),
                "att_out",
                &[(0, U), (1, U), (2, Ro), (12, Ro), (15, Rw), (16, Rw), (17, Rw), (18, Rw)],
            ),
            att_row: if opt.att_row {
                let mut b = att_b.clone();
                b.extend([(16, Rw), (17, Rw), (18, Rw)]);
                build_opt(gpu, &h, &format!("{}\n{}", ATT_SRC.replace("const CH: u32 = 128u;", &format!("const CH: u32 = {}u;", att_ch())), include_str!("shaders/att_row.wgsl")), "att_row", &b)
            } else {
                None
            },
            gemm_small: build(gpu, &h, include_str!("shaders/gemm_small.wgsl"), "gemm_small", &gemm_b),
            cdf: build(gpu, &h, include_str!("shaders/cdf.wgsl"), "cdf", &seq(&[U, U, Rw, Ro, Ro, Rw])),
            gemm_v: [1usize, 2, 4, 8].iter().map(|&r| (r, build(gpu, &h, &gemm_v_src(r), "gemm_v", &gemm_b))).collect(),
            gemm_vn: [1usize, 2, 4]
                .iter()
                .map(|&r| (r, build(gpu, &h, &gemm_vn_src(r), "gemm_vn", &[(0, U), (1, U), (2, Ro), (3, Ro), (4, Ro), (5, Ro), (6, Rw), (8, Ro)])))
                .collect(),
            gemm_gs: {
                let mut b = gemm_b.clone();
                b.push((9, Ro));
                let rs: &[usize] = if opt.swiglu_fused { &[1, 2] } else { &[] };
                rs.iter().filter_map(|&r| Some((r, build_opt(gpu, &h, &gemm_gs_src(r), "gemm_gs", &b)?))).collect()
            },
            gemm_dq: {
                let rs: &[usize] = if opt.swiglu_fused { &[1, 2] } else { &[] };
                rs.iter().filter_map(|&r| Some((r, build_opt(gpu, &h, &gemm_dq_src(r), "gemm_dq", &[(0, U), (1, U), (2, Ro), (4, Ro), (5, Ro), (6, Rw), (8, Ro)])?))).collect()
            },
            gemm_tiled: build(gpu, &h, &gemm_t_src(), "gemm_tiled", &gemm_b),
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
