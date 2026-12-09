//! tn-cpu: reference CPU backend of the integer SmolLM2 forward pass (numerics-1).
//!
//! `Kernel::Scalar` uses plain loops everywhere; `Kernel::Simd` swaps only the
//! matrix products for the AVX2 path. Both give identical bits.

pub mod gemm;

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

/// Per-sequence KV cache (ring of `cap` slots per layer). The CPU stores int8 keys/values
/// in i16 too (same arithmetic).
struct SeqKv {
    k: Vec<i16>, // [layer][slot][kv][64]
    ks: Vec<Dy>, // [layer][slot][kv]
    v: Vec<i16>,
    // attention sinks per [layer][sink][kv]: K (rule A: Q.16 pre-RoPE; B: quantized rotated), V
    sk: Vec<i32>,
    sks: Vec<Dy>,
    sv: Vec<i16>,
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
                *o = ints::cdf_query(l, &m.tables.voc_exp2, q, &mut scratch);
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
            if r.seq as usize >= self.opts.max_seqs || r.pos as usize >= m.tables.rope_max_pos {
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
        for (s, &k) in cnt.iter().enumerate() {
            if k > 0 && self.kv[s].is_none() {
                self.kv[s] = Some(SeqKv {
                    k: vec![0; nl * cap * kvd],
                    ks: vec![Dy::ZERO; nl * cap * nkv],
                    v: vec![0; nl * cap * kvd],
                    sk: vec![0; nl * ns.max(1) * kvd],
                    sks: vec![Dy::ZERO; nl * ns.max(1) * nkv],
                    sv: vec![0; nl * ns.max(1) * kvd],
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
        for l in 0..nl {
            let lw = &m.layers[l];
            let vsc = if att16 { &lw.v16 } else { &lw.v8 };
            // --- attention block
            norm(&res, &lw.g1, &mut xq, &mut xs);
            self.matmul(&xq, n, &lw.wqkv, &mut acc);
            let qkvd = c.qkv_dim();
            epilogue(&acc, &xs, &lw.wqkv.s, FX, &mut y[..n * qkvd]);
            // rope + quant; write K/V
            {
                type Ptrs = (P<i16>, P<Dy>, P<i16>, P<i32>, P<Dy>, P<i16>);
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
                    let rope = m.tables.rope_row(row.pos as usize);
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
                            std::ptr::copy_nonoverlapping(kq.as_ptr(), kp.0.add(off * 64), 64);
                            *ksp.0.add(off) = ksc;
                            std::ptr::copy_nonoverlapping(vq.as_ptr(), vp.0.add(off * 64), 64);
                        }
                        if pos < ns {
                            let so = (l * ns + pos) * nkv + g;
                            unsafe {
                                for i in 0..64 {
                                    *skp.0.add(so * 64 + i) = if rule_b { kq[i] as i32 } else { kx[i] };
                                }
                                *sksp.0.add(so) = ksc;
                                std::ptr::copy_nonoverlapping(vq.as_ptr(), svp.0.add(so * 64), 64);
                            }
                        }
                    }
                });
            }
            // attention
            {
                let kv = &self.kv;
                let window = self.opts.window;
                let (qq, qs) = (&qq, &qs);
                att.par_chunks_mut(64).enumerate().for_each(|(i, o)| {
                    let (r, hh) = (i / nh, i % nh);
                    let row = rows[r];
                    let s = kv[row.seq as usize].as_ref().unwrap();
                    let pos = row.pos as usize;
                    let g = hh / group;
                    let (nsk, lo) = tn_model::key_range(pos, window, ns);
                    let mut sinks = vec![([0i16; 64], Dy::ZERO); nsk];
                    for (i, sk) in sinks.iter_mut().enumerate() {
                        let so = (l * ns + i) * nkv + g;
                        let x = &s.sk[so * 64..so * 64 + 64];
                        if !rule_b {
                            sk.1 = key_from_q16(x, m.tables.rope_row(lo - nsk + i), att16, consts, &mut sk.0);
                        } else {
                            // rotate the quantized key by (lo - nsk) and re-quantize
                            let mut t = [0i32; 64];
                            let cs = m.tables.rope_row(lo - nsk);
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
                    let mut keys = Vec::with_capacity(pos + 1 - lo + nsk);
                    for (i, sk) in sinks.iter().enumerate() {
                        let so = (l * ns + i) * nkv + g;
                        keys.push(KeyRef { k: &sk.0, ks: sk.1, v: &s.sv[so * 64..so * 64 + 64] });
                    }
                    for p in lo..=pos {
                        let off = (l * cap + p % cap) * nkv + g;
                        keys.push(KeyRef { k: &s.k[off * 64..off * 64 + 64], ks: s.ks[off], v: &s.v[off * 64..off * 64 + 64] });
                    }
                    attend(&qq[r * qd + hh * 64..r * qd + hh * 64 + 64], qs[r * nh + hh], &keys, &vsc.s[g * 64..g * 64 + 64], pb, &m.tables.att_exp2, o);
                });
            }
            xq[..n * qd].par_chunks_mut(qd).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                *s = ints::att_out_quant(&att[r * qd..(r + 1) * qd], consts.inv32767, o);
            });
            self.matmul(&xq, n, &lw.wo, &mut acc);
            epilogue_add(&acc, &xs, &lw.wo.s, &mut res);

            // --- MLP block
            norm(&res, &lw.g2, &mut xq, &mut xs);
            self.matmul(&xq, n, &lw.wgu, &mut acc);
            epilogue(&acc, &xs, &lw.wgu.s, FX, &mut y[..n * 2 * mlp]);
            {
                let y = &y;
                xq[..n * mlp].par_chunks_mut(mlp).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                    let yr = &y[r * 2 * mlp..(r + 1) * 2 * mlp];
                    let mut tmp = vec![0i64; mlp];
                    *s = ints::swiglu_quant(&yr[..mlp], &yr[mlp..], &m.tables.silu, consts.inv32767, &mut tmp, o);
                });
            }
            self.matmul(&xq, n, &lw.wd, &mut acc);
            epilogue_add(&acc, &xs, &lw.wd.s, &mut res);
        }

        let t1 = std::time::Instant::now();
        // final norm + head: logits Q.16 (the CDF is computed by the caller, tn_model::ints::cdf_counts)
        norm(&res, &m.gf, &mut xq, &mut xs);
        self.matmul(&xq, n, &m.emb, &mut acc);
        let mut lg = vec![0i32; n * voc];
        epilogue(&acc, &xs, &m.head_s, FL, &mut lg);
        if prof {
            eprintln!("layers {:?} head {:?}", t1 - t0, t1.elapsed());
        }
        if let Some(o) = out {
            o[..n * voc].copy_from_slice(&lg);
        }
        Ok(())
    }
}
