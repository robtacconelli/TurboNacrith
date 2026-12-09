//! GPU-side test harnesses: integer primitives and stand-alone matrix products.
use crate::kernels::{self, build, shader_header, Kernel, B};
use crate::{dy_words, pack_i8, Gpu, Params};
use anyhow::Result;
use tn_model::ints::{self, Dy};

pub const PRIM_OUTS: usize = 33;

fn mk_dy(m: u32, e: u32) -> Dy {
    if e & 0x3f == 0 {
        return Dy::ZERO;
    }
    Dy { m: m | 0x8000_0000, e: (e & 0x7f) as i32 - 100 }
}

fn dot4_ref(a: u32, b: u32) -> i32 {
    (0..4).map(|i| ((a >> (8 * i)) as u8 as i8 as i32) * ((b >> (8 * i)) as u8 as i8 as i32)).sum()
}

/// CPU reference of prims.wgsl (uses tn_model::ints).
pub fn prims_ref(v: [u32; 4]) -> [u32; PRIM_OUTS] {
    let [a, b, c, d] = v;
    let d1 = mk_dy(b, c);
    let d2 = mk_dy(d, c >> 8);
    let f = ((c >> 16) % 48) as i32 - 8;
    let mut o = [0u32; PRIM_OUTS];
    o[0] = ints::apply(a as i32, d1, f) as u32;
    let m = d1.mul(d2);
    o[1] = m.m;
    o[2] = m.e as u32;
    let r = if d1.m != 0 { d1.rsqrt() } else { Dy::ZERO };
    o[3] = r.m;
    o[4] = r.e as u32;
    let q = if d1.m != 0 { d1.recip() } else { Dy::ZERO };
    o[5] = q.m;
    o[6] = q.e as u32;
    let s = d1.add(d2);
    o[7] = s.m;
    o[8] = s.e as u32;
    o[9] = ints::apply64(((d as u64) << 32 | a as u64) as i64, d1, f) as u32;
    let w = ints::rsr64(a as u64 * b as u64, c % 70);
    o[10] = w as u32;
    o[11] = (w >> 32) as u32;
    let u = Dy::from_u64(if c & 1 != 0 { (d as u64) << 32 | a as u64 } else { a as u64 });
    o[12] = u.m;
    o[13] = u.e as u32;
    o[14] = ints::srs32(a as i32, (c >> 4) % 34) as u32;
    o[15] = ints::rsr32(b, (c >> 4) % 34);
    o[16] = ints::sat_add(a as i32, d as i32) as u32;
    o[17] = dot4_ref(a, b) as u32;
    // quant1 mirror (valid when rsr(|x|, k) <= am)
    {
        let x = (a as i32) >> 8;
        let k = (c >> 8) % 9;
        let am = ((d >> 7) | 1).max(ints::rsr32(x.unsigned_abs(), k));
        let aa = ints::rsr32(x.unsigned_abs(), k);
        o[18] = ints::qdiv(aa, am, 254, x < 0) as u32;
    }
    let mw = a as u64 * b as u64;
    o[19] = mw as u32;
    o[20] = (mw >> 32) as u32;
    o[21] = ints::apply((a as i32) >> (c % 32), d1, f) as u32;
    o[22] = ints::bitlen32(a >> (b % 32));
    let hi = if c & 2 != 0 { d >> (c % 32) } else { 0 };
    o[23] = (((hi as u64) << 32) | (a >> (b % 32)) as u64).leading_zeros();
    let w64 = (d as u64) << 32 | a as u64;
    o[24] = ints::isqrt64(w64);
    let q = w64 / ((b >> 1) | 1) as u64;
    o[25] = q as u32;
    o[26] = (q >> 32) as u32;
    let (r0, r1) = ints::rope_pair(a as i32, d as i32, (b as i32) >> 17, (c as i32) >> 17);
    o[27] = r0 as u32;
    o[28] = r1 as u32;
    o[29] = ints::res_add((a as i32) >> 4, d as i32) as u32;
    let am = (b >> 16) | 1;
    o[30] = ints::qdiv((a >> 16).min(am), am, 65534, c & 4 != 0) as u32;
    let rm = ints::rnd_mag(w64, c % 70, c & 8 != 0);
    o[31] = rm as u32;
    o[32] = (rm >> 32) as u32;
    o
}

pub fn prims_gpu(gpu: &Gpu, inputs: &[[u32; 4]]) -> Result<Vec<u32>> {
    let h = shader_header(None, gpu.native_dot, false);
    let k = build(gpu, &h, include_str!("shaders/prims.wgsl"), "prims", &[(0, B::U), (1, B::U), (2, B::Ro), (3, B::Rw)]);
    let n = inputs.len();
    let call = gpu.buf_init("call", &[n as u32, 0, 0, 0], wgpu::BufferUsages::UNIFORM);
    let p = gpu.buf_init("p", &[Params::default()], wgpu::BufferUsages::UNIFORM);
    let inp = gpu.storage_ro("inp", inputs);
    let out = gpu.storage_rw("out", (n * PRIM_OUTS * 4) as u64);
    let bg = kernels::bg(&gpu.device, &k, &[&call, &p, &inp, &out]);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&k.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(64) as u32, 1, 1);
    }
    let b = gpu.read(&out, (n * PRIM_OUTS * 4) as u64, Some(enc))?;
    Ok(bytemuck::cast_slice(&b).to_vec())
}

/// GEMM activations for the tester.
pub enum Acts<'a> {
    A8(&'a [i8]),
    A16(&'a [i16]),
}

/// Stand-alone GEMM with the production kernels (epilogue mode 0).
pub struct MatmulTester {
    small: Kernel,
    tiled: Kernel,
    gemv: Vec<(usize, Kernel)>,
}

/// GEMM kernels under test: 0 = gemm_small, 1 = gemm_tiled, 2 = gemm_v.
pub const GEMM_VARIANTS: [(usize, &str); 3] = [(0, "S"), (1, "T"), (2, "V")];

impl MatmulTester {
    pub fn new(gpu: &Gpu) -> MatmulTester {
        let h = shader_header(None, gpu.native_dot, false);
        let b = [(0, B::U), (1, B::U), (2, B::Ro), (3, B::Ro), (4, B::Ro), (5, B::Ro), (6, B::Rw), (7, B::Ro), (8, B::Ro)];
        MatmulTester {
            small: build(gpu, &h, include_str!("shaders/gemm_small.wgsl"), "gemm_small", &b),
            tiled: build(gpu, &h, include_str!("shaders/gemm_tiled.wgsl"), "gemm_tiled", &b),
            gemv: [1usize, 2, 4, 8].iter().map(|&r| (r, build(gpu, &h, &kernels::gemm_v_src(r), "gemm_v", &b))).collect(),
        }
    }

    /// out[r][j] = apply64(sum_k x[r][k] w[j][k], xs[r] * ws[j], f). m % 64 == 0, k % 64 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, gpu: &Gpu, x: Acts, xs: &[Dy], w: &[i8], ws: &[Dy], n: usize, m: usize, k: usize, f: i32, variant: usize) -> Result<Vec<i32>> {
        let (hi, lo, a8): (Vec<i8>, Vec<i8>, bool) = match x {
            Acts::A8(v) => (v.to_vec(), vec![0; v.len()], true),
            Acts::A16(v) => {
                let (h, l): (Vec<i8>, Vec<i8>) = v.iter().map(|&q| ints::split16(q)).unzip();
                (h, l, false)
            }
        };
        let wsum: Vec<i32> = w.chunks_exact(k).map(|r| r.iter().map(|&q| q as i32).sum()).collect();
        let call = gpu.buf_init("call", &[n as u32, 0, 0, 0], wgpu::BufferUsages::UNIFORM);
        let p = gpu.buf_init(
            "p",
            &[Params { k4: (k / 4) as u32, ncols: m as u32, f, a8: a8 as u32, ..Default::default() }],
            wgpu::BufferUsages::UNIFORM,
        );
        let xh = gpu.storage_ro("xh", &pack_i8(&hi));
        let xl = gpu.storage_ro("xl", &pack_i8(&lo));
        let xsb = gpu.storage_ro("xs", &dy_words(xs));
        let wb = gpu.storage_ro("w", &pack_i8(w));
        let wsb = gpu.storage_ro("ws", &dy_words(ws));
        let wsumb = gpu.storage_ro("wsum", &wsum);
        let out = gpu.storage_rw("out", (n * m * 4) as u64);
        let r = self.gemv.iter().map(|x| x.0).find(|&r| r >= n.min(8)).unwrap_or(8);
        let kk = match variant {
            0 => &self.small,
            1 => &self.tiled,
            _ => &self.gemv.iter().find(|x| x.0 == r).unwrap().1,
        };
        let bg = kernels::bg(&gpu.device, kk, &[&call, &p, &xh, &xsb, &wb, &wsb, &out, &xl, &wsumb]);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&kk.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            match variant {
                0 => pass.dispatch_workgroups((m / 4) as u32, n.div_ceil(8) as u32, 1),
                1 => pass.dispatch_workgroups((m / 64) as u32, n.div_ceil(64) as u32, 1),
                _ => pass.dispatch_workgroups((m / 16) as u32, n.div_ceil(r) as u32, 1),
            }
        }
        let b = gpu.read(&out, (n * m * 4) as u64, Some(enc))?;
        Ok(bytemuck::cast_slice(&b).to_vec())
    }
}
