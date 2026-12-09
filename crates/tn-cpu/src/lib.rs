//! tn-cpu: reference CPU backend of the integer SmolLM2 forward pass (numerics-1).
//!
//! `Kernel::Scalar` uses plain loops everywhere; `Kernel::Simd` swaps only the
//! matrix products for the AVX2 path. Both give identical bits.

pub mod gemm;
pub mod simd;

use anyhow::{bail, Result};
use gemm::Kernel;
use rayon::prelude::*;
use std::sync::Arc;
use tn_model::ints::{self, Dy, FL, FR, FS, FX};
use tn_model::quant::QMat;
use tn_model::{Backend, BackendOpts, QModel, Row};

/// Sink re-rotation rule (numerics-1 open point; A is the default):
/// A = sink K kept before RoPE on the Q.16 grid (i32), rotated + quantized at query time
///     exactly like a fresh key at the effective position;
/// B = sink K kept as its quantized rotated int8/int16 key, rotated by (lo - S) with the
///     table and re-quantized (CPU only, for the comparison).
fn sink_rule_b() -> bool {
    std::env::var("TN_SINK_RULE").map(|v| v == "b").unwrap_or(false)
}

/// Per-sequence KV cache (ring of `cap` slots per layer). K/V values are stored with their
/// natural width (`es` = 1 byte for int8 attention, 2 for int16) as raw native-endian bytes.
struct SeqKv {
    k: Vec<u8>, // [layer][slot][kv][64] elements
    ks: Vec<Dy>, // [layer][slot][kv]
    v: Vec<u8>,
    // attention sinks per [layer][sink][kv]: K (rule A: Q.16 pre-RoPE; B: quantized rotated), V
    sk: Vec<i32>,
    sks: Vec<Dy>,
    sv: Vec<u8>,
}

/// Store 64 quantized values at element offset `off` (width `es`).
///
/// # Safety
/// `dst` must hold at least (off + 64) * es bytes.
#[inline(always)]
unsafe fn put64(dst: *mut u8, off: usize, src: &[i16; 64], es: usize) {
    if es == 1 {
        for i in 0..64 {
            *dst.add(off + i) = src[i] as i8 as u8;
        }
    } else {
        std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst.add(off * 2), 128);
    }
}

pub struct CpuBackend {
    m: Arc<QModel>,
    kernel: Kernel,
    opts: BackendOpts,
    cap: usize,
    kv: Vec<Option<SeqKv>>,
    pool: Arc<rayon::ThreadPool>,
    rule_b: bool,
}

/// Raw pointer wrapper for disjoint parallel writes.
#[derive(Clone, Copy)]
struct P<T>(*mut T);
unsafe impl<T> Send for P<T> {}
unsafe impl<T> Sync for P<T> {}

impl CpuBackend {
    pub fn new(m: Arc<QModel>, kernel: Kernel, opts: BackendOpts) -> CpuBackend {
        let cap = opts.window + opts.max_batch;
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().build().expect("thread pool"));
        CpuBackend { kv: (0..opts.max_seqs).map(|_| None).collect(), m, kernel, opts, cap, pool, rule_b: sink_rule_b() }
    }

    /// Exact W8A16 product: int16 activations x int8 weights -> i64
    fn matmul(&self, x: &[i16], n: usize, w: &QMat, acc: &mut Vec<i64>) {
        acc.resize(n * w.n, 0);
        match self.kernel {
            Kernel::Scalar => gemm::gemm_scalar(&x[..n * w.k], &w.q, n, w.n, w.k, acc),
            Kernel::Simd => gemm::gemm_simd(&x[..n * w.k], &w.q, n, w.n, w.k, acc),
        }
    }
}

impl CpuBackend {
    /// out[r][j] = apply64(x w, xs[r] ws[j], f) (add = false) or
    /// out[r][j] = res_add(out[r][j], apply64(x w, xs[r] ws[j], FR)) (add = true).
    /// The SIMD path fuses the epilogue into the GEMM; the scalar path keeps the separate passes.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, x: &[i16], n: usize, w: &QMat, ws: &[Dy], xs: &[Dy], f: i32, add: bool, out: &mut [i32], acc: &mut Vec<i64>) {
        let m = ws.len();
        match self.kernel {
            Kernel::Scalar => {
                self.matmul(x, n, w, acc);
                if add {
                    epilogue_add(acc, xs, ws, &mut out[..n * m]);
                } else {
                    epilogue(acc, xs, ws, f, &mut out[..n * m]);
                }
            }
            Kernel::Simd => {
                let p = P(out.as_mut_ptr());
                let p = &p;
                // SAFETY: each (r, j) is visited once
                gemm::gemm_simd_sink(&x[..n * w.k], &w.q, n, w.n, w.k, &|r, j, a| unsafe {
                    let o = p.0.add(r * m + j);
                    *o = if add { ints::res_add(*o, ints::apply64(a, xs[r].mul(ws[j]), FR)) } else { ints::apply64(a, xs[r].mul(ws[j]), f) };
                });
            }
        }
    }
}

/// y[r][j] = apply64(acc[r][j], xs[r] * ws[j], f)
fn epilogue(acc: &[i64], xs: &[Dy], ws: &[Dy], f: i32, out: &mut [i32]) {
    let m = ws.len();
    out.par_chunks_mut(m).zip(acc.par_chunks(m)).enumerate().for_each(|(r, (o, a))| {
        for j in 0..m {
            o[j] = ints::apply64(a[j], xs[r].mul(ws[j]), f);
        }
    });
}

/// X[r][j] = clamp(X + apply64(acc, xs[r] * ws[j], FR), +-2^27)
fn epilogue_add(acc: &[i64], xs: &[Dy], ws: &[Dy], res: &mut [i32]) {
    let m = ws.len();
    res.par_chunks_mut(m).zip(acc.par_chunks(m)).enumerate().for_each(|(r, (o, a))| {
        for j in 0..m {
            o[j] = ints::res_add(o[j], ints::apply64(a[j], xs[r].mul(ws[j]), FR));
        }
    });
}

/// One attention key: quantized rotated K (int8 or int16 values) with its scale, and V.
pub struct KeyRef<'a> {
    pub k: &'a [i16],
    pub ks: Dy,
    pub v: &'a [i16],
}

/// Attention of one query head (quantized, scale qs) over `keys`. `sv`: static V scales of
/// the KV head (64). `pb`: probability bits (16 for int8 attention, 15 for int16).
pub fn attend(q: &[i16], qs: Dy, keys: &[KeyRef], sv: &[Dy], pb: u32, lut: &[u32], out: &mut [i32]) {
    let mut sc: Vec<i32> = keys
        .iter()
        .map(|k| {
            let mut acc: i64 = 0;
            for i in 0..64 {
                acc += q[i] as i64 * k.k[i] as i64;
            }
            ints::apply64(acc, qs.mul(k.ks), FS - 3)
        })
        .collect();
    let mx = *sc.iter().max().unwrap();
    let mut sum: u32 = 0;
    for x in sc.iter_mut() {
        let e = ints::att_weight(mx.wrapping_sub(*x) as u32, lut);
        sum += e;
        *x = e as i32;
    }
    let mut acc = [0i64; 64];
    for (i, k) in keys.iter().enumerate() {
        let p = ints::att_prob(sc[i] as u32, sum, pb) as i64;
        if p == 0 {
            continue;
        }
        for c in 0..64 {
            acc[c] += p * k.v[c] as i64;
        }
    }
    for c in 0..64 {
        out[c] = ints::apply64(acc[c], sv[c], FX - pb as i32);
    }
}

/// = ints::att_prob(e, d, pb) (floor((e 2^pb + floor(d/2)) / d)) via an f64 quotient estimate
/// and an exact integer fix-up (numerator < 2^34 and the estimate is within 1 of the quotient).
#[inline(always)]
fn att_prob_fast(e: u32, d: u64, inv: f64, pb: u32) -> u32 {
    let n = ((e as u64) << pb) + d / 2;
    let mut q = (n as f64 * inv) as u64;
    if q * d > n {
        q -= 1;
    } else if (q + 1) * d <= n {
        q += 1;
    }
    q as u32
}

/// = ints::cdf_query (bit-identical): the per-token division floor(e * free / sum) uses an f64
/// estimate with an exact integer fix-up (e * free < 2^54, so q * sum stays below 2^55).
pub fn cdf_query_fast(l: &[i32], lut: &[u32], q: ints::CdfQuery, cnt: &mut Vec<u32>) -> ints::CdfAnswer {
    let nv = l.len();
    cnt.resize(nv, 0);
    let mx = *l.iter().max().unwrap() as i64;
    let mut sum: u64 = 0;
    for (o, &x) in cnt.iter_mut().zip(l) {
        let d = (mx - x as i64) as u64;
        let t = (d * ints::L2E_Q16) >> 20;
        let ip = t >> 12;
        let e = if ip >= 31 { 0 } else { lut[(t & 4095) as usize] >> ip };
        *o = e;
        sum += e as u64;
    }
    let free = ints::CDF_TOTAL - nv as u64;
    let r = free as f64 / sum as f64;
    let mut tot: u64 = 0;
    let (mut best, mut bc) = (0usize, 0u32);
    for (i, o) in cnt.iter_mut().enumerate() {
        let n = *o as u64 * free;
        let mut qq = (*o as f64 * r) as u64;
        while qq * sum > n {
            qq -= 1;
        }
        while (qq + 1) * sum <= n {
            qq += 1;
        }
        let c = qq as u32 + 1;
        *o = c;
        tot += c as u64;
        if c > bc {
            bc = c;
            best = i;
        }
    }
    cnt[best] += (ints::CDF_TOTAL - tot) as u32;
    let mut lo: u32 = 0;
    match q {
        ints::CdfQuery::Encode(t) => {
            let t = t as usize;
            lo = cnt[..t].iter().sum();
            ints::CdfAnswer { token: t as u32, lo, hi: lo + cnt[t] }
        }
        ints::CdfQuery::Decode(target) => {
            for (i, &c) in cnt.iter().enumerate() {
                if target < lo + c {
                    return ints::CdfAnswer { token: i as u32, lo, hi: lo + c };
                }
                lo += c;
            }
            panic!("CDF target {target} out of range");
        }
    }
}

/// Scratch of `attend_group`.
#[derive(Default)]
pub struct AttScratch {
    raw: Vec<i64>,
    sc: Vec<i32>,
    pub keys: Vec<simd::KeyPtr>,
    /// use the vector kernels (Kernel::Simd)
    pub vec: bool,
}

/// Attention of the G query heads of one KV group over `scr.keys`, bit-identical to `attend`
/// per head. P.V is accumulated in i32: sum_j p_j <= 2^pb + nk/2, so |sum p v| <=
/// (2^16 + 1024) * 127 (int8) or (2^15 + 1024) * 32767 (int16) < 2^31.
#[allow(clippy::too_many_arguments)]
pub fn attend_group(q: &[i16], qs: &[Dy], sv: &[Dy], pb: u32, wide: bool, lut: &[u32], scr: &mut AttScratch, out: &mut [i32]) {
    let g = qs.len();
    let nk = scr.keys.len();
    scr.raw.resize(g * nk, 0);
    scr.sc.resize(g * nk, 0);
    simd::qk_raw(q, g, &scr.keys, wide, &mut scr.raw, scr.vec);
    for h in 0..g {
        let mut mx = i32::MIN;
        for j in 0..nk {
            let s = ints::apply64(scr.raw[h * nk + j], qs[h].mul(scr.keys[j].ks), FS - 3);
            scr.sc[h * nk + j] = s;
            mx = mx.max(s);
        }
        let row = &mut scr.sc[h * nk..(h + 1) * nk];
        let mut sum = 0u32;
        for x in row.iter_mut() {
            let e = ints::att_weight(mx.wrapping_sub(*x) as u32, lut);
            sum += e;
            *x = e as i32;
        }
        let d = sum as u64;
        let inv = 1.0 / d as f64;
        for x in row.iter_mut() {
            *x = att_prob_fast(*x as u32, d, inv, pb) as i32;
        }
    }
    let mut acc = vec![[0i32; 64]; g];
    simd::pv(&scr.sc, g, &scr.keys, wide, &mut acc, scr.vec);
    for h in 0..g {
        for c in 0..64 {
            out[h * 64 + c] = ints::apply64(acc[h][c] as i64, sv[c], FX - pb as i32);
        }
    }
}

/// `attend_group` with the keys split into chunks processed in parallel (for few rows, e.g.
/// single-stream decode). Same integers: per-chunk maxima and sums are combined exactly, and
/// P.V partials of a chunk are bounded by the total bound.
#[allow(clippy::too_many_arguments)]
pub fn attend_group_split(q: &[i16], qs: &[Dy], sv: &[Dy], pb: u32, wide: bool, lut: &[u32], keys: &[simd::KeyPtr], vec: bool, out: &mut [i32]) {
    const CH: usize = 256;
    let g = qs.len();
    // 1. scores per chunk, chunk maxima
    let mut parts: Vec<(Vec<i32>, Vec<i32>)> = keys
        .par_chunks(CH)
        .map(|kc| {
            let n = kc.len();
            let mut raw = vec![0i64; g * n];
            simd::qk_raw(q, g, kc, wide, &mut raw, vec);
            let mut sc = vec![0i32; g * n];
            let mut mx = vec![i32::MIN; g];
            for h in 0..g {
                for j in 0..n {
                    let v = ints::apply64(raw[h * n + j], qs[h].mul(kc[j].ks), FS - 3);
                    sc[h * n + j] = v;
                    mx[h] = mx[h].max(v);
                }
            }
            (sc, mx)
        })
        .collect();
    let mx: Vec<i32> = (0..g).map(|h| parts.iter().map(|p| p.1[h]).max().unwrap()).collect();
    // 2. weights and their exact sums
    let sums: Vec<Vec<u32>> = parts
        .par_iter_mut()
        .map(|(sc, _)| {
            let n = sc.len() / g;
            (0..g)
                .map(|h| {
                    let mut s = 0u32;
                    for x in sc[h * n..(h + 1) * n].iter_mut() {
                        let e = ints::att_weight(mx[h].wrapping_sub(*x) as u32, lut);
                        s += e;
                        *x = e as i32;
                    }
                    s
                })
                .collect()
        })
        .collect();
    let sum: Vec<u32> = (0..g).map(|h| sums.iter().map(|s| s[h]).sum()).collect();
    // 3. probabilities and P.V partials
    let acc = parts
        .par_iter_mut()
        .zip(keys.par_chunks(CH))
        .map(|((sc, _), kc)| {
            let n = kc.len();
            for h in 0..g {
                let d = sum[h] as u64;
                let inv = 1.0 / d as f64;
                for x in sc[h * n..(h + 1) * n].iter_mut() {
                    *x = att_prob_fast(*x as u32, d, inv, pb) as i32;
                }
            }
            let mut a = vec![[0i32; 64]; g];
            simd::pv(sc, g, kc, wide, &mut a, vec);
            a
        })
        .reduce(
            || vec![[0i32; 64]; g],
            |mut a, b| {
                for h in 0..g {
                    for c in 0..64 {
                        a[h][c] += b[h][c];
                    }
                }
                a
            },
        );
    for h in 0..g {
        for c in 0..64 {
            out[h * 64 + c] = ints::apply64(acc[h][c] as i64, sv[c], FX - pb as i32);
        }
    }
}

/// Quantized rotated key at RoPE row `cs` from the Q.16 pre-RoPE vector (rule A).
fn key_from_q16(x: &[i32], cs: &[i32], att16: bool, c: &ints::RowConsts, out: &mut [i16; 64]) -> Dy {
    if att16 {
        ints::head_quant16(x, cs, c.inv32767, out)
    } else {
        let mut o8 = [0i8; 64];
        let s = ints::head_quant8(x, cs, c.inv127, &mut o8);
        for i in 0..64 {
            out[i] = o8[i] as i16;
        }
        s
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        match self.kernel {
            Kernel::Scalar => "cpu-scalar".into(),
            Kernel::Simd => format!("cpu-simd{}", if gemm::have_avx2() { "-avx2" } else { "" }),
        }
    }

    fn reset(&mut self) {
        self.kv.iter_mut().for_each(|s| *s = None);
    }

    fn forward(&mut self, rows: &[Row], out: Option<&mut [i32]>) -> Result<()> {
        // run on a pool worker so tiny parallel loops execute inline (no cross-thread handoff)
        let pool = self.pool.clone();
        pool.install(|| self.forward_inner(rows, out))
    }

    fn forward_cdf(&mut self, rows: &[Row], queries: &[ints::CdfQuery], out: &mut [ints::CdfAnswer]) -> Result<()> {
        let voc = self.m.cfg.vocab;
        let mut lg = vec![0i32; rows.len() * voc];
        self.forward(rows, Some(&mut lg))?;
        let m = self.m.clone();
        self.pool.install(|| {
            out[..rows.len()].par_iter_mut().zip(lg.par_chunks(voc)).zip(queries.par_iter()).for_each(|((o, l), &q)| {
                let mut scratch = Vec::new();
                *o = cdf_query_fast(l, &m.tables.voc_exp2, q, &mut scratch);
            });
        });
        Ok(())
    }
}

impl CpuBackend {
    fn forward_inner(&mut self, rows: &[Row], out: Option<&mut [i32]>) -> Result<()> {
        let m = self.m.clone();
        let c = &m.cfg;
        let (n, h, nl) = (rows.len(), c.hidden, c.n_layers);
        let (nh, nkv, qd, kvd, mlp, voc) = (c.n_heads, c.n_kv, c.q_dim(), c.kv_dim(), c.mlp, c.vocab);
        let group = nh / nkv;
        let cap = self.cap;
        let ns = self.opts.sinks;
        for r in rows {
            if r.seq as usize >= self.opts.max_seqs {
                bail!("row out of range: {r:?}");
            }
        }
        // per sequence: rows in this call must not exceed max_batch
        let mut cnt = vec![0usize; self.opts.max_seqs];
        for r in rows {
            cnt[r.seq as usize] += 1;
        }
        if cnt.iter().any(|&x| x > self.opts.max_batch) {
            bail!("more than max_batch rows of one sequence");
        }
        let att16 = self.opts.att16;
        let (qmax, pb): (i32, u32) = if att16 { (32767, 15) } else { (127, 16) };
        let rule_b = self.rule_b;
        let es = if att16 { 2 } else { 1 };
        for (s, &k) in cnt.iter().enumerate() {
            if k > 0 && self.kv[s].is_none() {
                self.kv[s] = Some(SeqKv {
                    k: vec![0; nl * cap * kvd * es],
                    ks: vec![Dy::ZERO; nl * cap * nkv],
                    v: vec![0; nl * cap * kvd * es],
                    sk: vec![0; nl * ns.max(1) * kvd],
                    sks: vec![Dy::ZERO; nl * ns.max(1) * nkv],
                    sv: vec![0; nl * ns.max(1) * kvd * es],
                });
            }
        }

        // embedding
        let mut res = vec![0i32; n * h];
        res.par_chunks_mut(h).zip(rows.par_iter()).for_each(|(o, r)| {
            let t = r.token as usize;
            let (q, s) = (m.emb.row(t), m.emb.s[t]);
            for i in 0..h {
                o[i] = ints::res_add(0, ints::apply(q[i] as i32, s, FR));
            }
        });

        let mut xq = vec![0i16; n * mlp.max(h)];
        let mut xs = vec![Dy::ZERO; n];
        let mut acc = Vec::new();
        let mut y = vec![0i32; n * (2 * mlp).max(c.qkv_dim())];
        let mut qq = vec![0i16; n * qd];
        let mut qs = vec![Dy::ZERO; n * nh];
        let mut att = vec![0i32; n * qd];
        let consts = &m.consts;

        let norm = |res: &[i32], g: &tn_model::quant::QGamma, xq: &mut [i16], xs: &mut [Dy]| {
            xq[..n * h].par_chunks_mut(h).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                let mut tmp = vec![0i64; h];
                *s = ints::rmsnorm_quant(&res[r * h..(r + 1) * h], &g.g, consts, &mut tmp, o);
            });
        };

        let prof = std::env::var_os("TN_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        let mut st: Vec<(&str, f64)> = Vec::new();
        let mut tl = std::time::Instant::now();
        let mut mark = |name: &'static str| {
            if prof {
                let e = tl.elapsed().as_secs_f64();
                match st.iter_mut().find(|x| x.0 == name) {
                    Some(x) => x.1 += e,
                    None => st.push((name, e)),
                }
                tl = std::time::Instant::now();
            }
        };
        for l in 0..nl {
            let lw = &m.layers[l];
            let vsc = if att16 { &lw.v16 } else { &lw.v8 };
            // --- attention block
            norm(&res, &lw.g1, &mut xq, &mut xs);
            mark("norm");
            self.linear(&xq, n, &lw.wqkv, &lw.wqkv.s, &xs, FX, false, &mut y, &mut acc);
            mark("gemm_qkv");
            let qkvd = c.qkv_dim();
            mark("epilogue");
            // rope + quant; write K/V
            {
                type Ptrs = (P<u8>, P<Dy>, P<u8>, P<i32>, P<Dy>, P<u8>);
                let kvp: Vec<Option<Ptrs>> = self
                    .kv
                    .iter_mut()
                    .map(|s| {
                        s.as_mut().map(|s| {
                            (P(s.k.as_mut_ptr()), P(s.ks.as_mut_ptr()), P(s.v.as_mut_ptr()), P(s.sk.as_mut_ptr()), P(s.sks.as_mut_ptr()), P(s.sv.as_mut_ptr()))
                        })
                    })
                    .collect();
                let y = &y;
                let kvp = &kvp;
                qq.par_chunks_mut(qd).zip(qs.par_chunks_mut(nh)).enumerate().for_each(|(r, (qo, so))| {
                    let row = rows[r];
                    let yr = &y[r * qkvd..(r + 1) * qkvd];
                    let rope = &m.tables.rope_at(row.pos as usize);
                    let mut kq = [0i16; 64];
                    for hh in 0..nh {
                        so[hh] = key_from_q16(&yr[hh * 64..hh * 64 + 64], rope, att16, consts, &mut kq);
                        qo[hh * 64..hh * 64 + 64].copy_from_slice(&kq);
                    }
                    let (kp, ksp, vp, skp, sksp, svp) = kvp[row.seq as usize].unwrap();
                    let pos = row.pos as usize;
                    let slot = pos % cap;
                    for g in 0..nkv {
                        let off = (l * cap + slot) * nkv + g;
                        let kx = &yr[qd + g * 64..qd + g * 64 + 64];
                        let vx = &yr[qd + kvd + g * 64..qd + kvd + g * 64 + 64];
                        let ksc = key_from_q16(kx, rope, att16, consts, &mut kq);
                        let mut vq = [0i16; 64];
                        for i in 0..64 {
                            vq[i] = ints::v_quant(vx[i], vsc.inv[g * 64 + i], qmax) as i16;
                        }
                        // SAFETY: (seq, slot) are distinct per row within a call (max_batch <= cap - window)
                        unsafe {
                            put64(kp.0, off * 64, &kq, es);
                            *ksp.0.add(off) = ksc;
                            put64(vp.0, off * 64, &vq, es);
                        }
                        if pos < ns {
                            let so = (l * ns + pos) * nkv + g;
                            unsafe {
                                for i in 0..64 {
                                    *skp.0.add(so * 64 + i) = if rule_b { kq[i] as i32 } else { kx[i] };
                                }
                                *sksp.0.add(so) = ksc;
                                put64(svp.0, so * 64, &vq, es);
                            }
                        }
                    }
                });
            }
            mark("qkv_post");
            // attention
            {
                let kv = &self.kv;
                let use_vec = self.kernel == Kernel::Simd;
                // few (row, group) tasks: also split each task's keys across threads
                let split = n * nkv < 2 * rayon::current_num_threads();
                let window = self.opts.window;
                let (qq, qs) = (&qq, &qs);
                att.par_chunks_mut(64 * group).enumerate().for_each_init(|| AttScratch { vec: use_vec, ..Default::default() }, |scr, (i, o)| {
                    let (r, g) = (i / nkv, i % nkv);
                    let row = rows[r];
                    let s = kv[row.seq as usize].as_ref().unwrap();
                    let pos = row.pos as usize;
                    let (nsk, lo) = tn_model::key_range(pos, window, ns);
                    let mut sinks = vec![([0i16; 64], Dy::ZERO); nsk];
                    for (i, sk) in sinks.iter_mut().enumerate() {
                        let so = (l * ns + i) * nkv + g;
                        let x = &s.sk[so * 64..so * 64 + 64];
                        if !rule_b {
                            sk.1 = key_from_q16(x, &m.tables.rope_at(lo - nsk + i), att16, consts, &mut sk.0);
                        } else {
                            // rotate the quantized key by (lo - nsk) and re-quantize
                            let mut t = [0i32; 64];
                            let cs = m.tables.rope_at(lo - nsk);
                            for j in 0..32 {
                                let (a, b) = (x[j], x[j + 32]);
                                t[j] = a * cs[2 * j] - b * cs[2 * j + 1];
                                t[j + 32] = b * cs[2 * j] + a * cs[2 * j + 1];
                            }
                            let base = s.sks[so].shl(-(ints::FROPE as i32));
                            if att16 {
                                let (am, k) = ints::quant16_i32(&t, &mut sk.0);
                                sk.1 = ints::row_scale(base, am, k, consts.inv32767);
                            } else {
                                let mut o8 = [0i8; 64];
                                let (am, k) = ints::quant8(&t, &mut o8);
                                for j in 0..64 {
                                    sk.0[j] = o8[j] as i16;
                                }
                                sk.1 = ints::row_scale(base, am, k, consts.inv127);
                            }
                        }
                    }
                    scr.keys.clear();
                    let mut sk8 = vec![[0u8; 128]; nsk];
                    for (j, sk) in sinks.iter().enumerate() {
                        let so = (l * ns + j) * nkv + g;
                        unsafe { put64(sk8[j].as_mut_ptr(), 0, &sk.0, es) };
                        scr.keys.push(simd::KeyPtr { k: sk8[j].as_ptr(), ks: sk.1, v: s.sv[so * 64 * es..].as_ptr() });
                    }
                    let mut sl = lo % cap;
                    for _ in lo..=pos {
                        let off = (l * cap + sl) * nkv + g;
                        scr.keys.push(simd::KeyPtr { k: s.k[off * 64 * es..(off + 1) * 64 * es].as_ptr(), ks: s.ks[off], v: s.v[off * 64 * es..(off + 1) * 64 * es].as_ptr() });
                        sl += 1;
                        if sl == cap {
                            sl = 0;
                        }
                    }
                    let h0 = r * nh + g * group;
                    if split && scr.keys.len() > 512 {
                        attend_group_split(&qq[h0 * 64..(h0 + group) * 64], &qs[h0..h0 + group], &vsc.s[g * 64..g * 64 + 64], pb, att16, &m.tables.att_exp2, &scr.keys, use_vec, o);
                    } else {
                        attend_group(&qq[h0 * 64..(h0 + group) * 64], &qs[h0..h0 + group], &vsc.s[g * 64..g * 64 + 64], pb, att16, &m.tables.att_exp2, scr, o);
                    }
                });
            }
            mark("attention");
            xq[..n * qd].par_chunks_mut(qd).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                *s = ints::att_out_quant(&att[r * qd..(r + 1) * qd], consts.inv32767, o);
            });
            mark("rowquant");
            self.linear(&xq, n, &lw.wo, &lw.wo.s, &xs, FR, true, &mut res, &mut acc);
            mark("gemm_o");
            mark("epilogue");

            // --- MLP block
            norm(&res, &lw.g2, &mut xq, &mut xs);
            mark("norm");
            self.linear(&xq, n, &lw.wgu, &lw.wgu.s, &xs, FX, false, &mut y, &mut acc);
            mark("gemm_gu");
            mark("epilogue");
            {
                let y = &y;
                xq[..n * mlp].par_chunks_mut(mlp).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                    let yr = &y[r * 2 * mlp..(r + 1) * 2 * mlp];
                    let mut tmp = vec![0i64; mlp];
                    *s = ints::swiglu_quant(&yr[..mlp], &yr[mlp..], &m.tables.silu, consts.inv32767, &mut tmp, o);
                });
            }
            mark("swiglu");
            self.linear(&xq, n, &lw.wd, &lw.wd.s, &xs, FR, true, &mut res, &mut acc);
            mark("gemm_down");
            mark("epilogue");
        }

        let t1 = std::time::Instant::now();
        // final norm + head: logits Q.16 (the CDF is computed by the caller, tn_model::ints::cdf_counts)
        norm(&res, &m.gf, &mut xq, &mut xs);
        mark("norm");
        let mut lg = vec![0i32; n * voc];
        self.linear(&xq, n, &m.emb, &m.head_s, &xs, FL, false, &mut lg, &mut acc);
        mark("gemm_head");
        mark("epilogue");
        if prof {
            let tot: f64 = st.iter().map(|x| x.1).sum();
            let parts: Vec<String> = st.iter().map(|(k, v)| format!("{k} {:.2}", v * 1e3)).collect();
            eprintln!("cpu n={n}: layers {:?} head {:?} | ms: {} | total {:.2}", t1 - t0, t1.elapsed(), parts.join(", "), tot * 1e3);
        }
        if let Some(o) = out {
            o[..n * voc].copy_from_slice(&lg);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdf_fast_matches_reference() {
        let t = tn_model::tables::Tables::new(10000.0, 64, 1);
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed >> 33
        };
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for case in 0..60 {
            let spread: i64 = [1, 1 << 10, 1 << 16, 1 << 20, 1 << 24, 1 << 30][case % 6];
            let mut l: Vec<i32> = (0..49152).map(|_| ((rnd() as i64 % spread) - spread / 2) as i32).collect();
            if case % 5 == 0 {
                l[(rnd() % 49152) as usize] = i32::MAX / 2; // one dominant token
            }
            let qs = [ints::CdfQuery::Encode((rnd() % 49152) as u32), ints::CdfQuery::Decode((rnd() % (1 << 24)) as u32), ints::CdfQuery::Decode((1 << 24) - 1), ints::CdfQuery::Decode(0)];
            for q in qs {
                assert_eq!(cdf_query_fast(&l, &t.voc_exp2, q, &mut a), ints::cdf_query(&l, &t.voc_exp2, q, &mut b), "case {case} {q:?}");
            }
        }
    }
}
