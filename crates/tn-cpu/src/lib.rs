//! tn-cpu: reference CPU backend of the integer SmolLM2 forward pass.
//!
//! `Kernel::Scalar` uses plain loops everywhere; `Kernel::Simd` swaps only the
//! matrix products for the widened/AVX2 path. Both give identical bits.

pub mod gemm;

use anyhow::{bail, Result};
use gemm::Kernel;
use rayon::prelude::*;
use std::sync::Arc;
use tn_model::ints::{self, Dy, FL, FR, FS, FX};
use tn_model::quant::QMat;
use tn_model::{Backend, BackendOpts, QModel, Row};

/// Per-sequence KV cache (ring of `cap` slots per layer).
struct SeqKv {
    k: Vec<i8>,  // [layer][slot][kv][64]
    ks: Vec<Dy>, // [layer][slot][kv]
    v: Vec<i8>,
    vs: Vec<Dy>,
    // attention sinks: K unrotated, V, per [layer][sink][kv]
    sk: Vec<i8>,
    sks: Vec<Dy>,
    sv: Vec<i8>,
    svs: Vec<Dy>,
}

pub struct CpuBackend {
    m: Arc<QModel>,
    kernel: Kernel,
    opts: BackendOpts,
    cap: usize,
    kv: Vec<Option<SeqKv>>,
    pool: Arc<rayon::ThreadPool>,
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
        CpuBackend { kv: (0..opts.max_seqs).map(|_| None).collect(), m, kernel, opts, cap, pool }
    }

    /// Exact W8A16 product: int16 activations x int8 weights -> i64
    fn matmul(&self, x: &[i16], n: usize, w: &QMat, _widx: usize, acc: &mut Vec<i64>) {
        acc.resize(n * w.n, 0);
        match self.kernel {
            Kernel::Scalar => gemm::gemm_scalar(&x[..n * w.k], &w.q, n, w.n, w.k, acc),
            Kernel::Simd => gemm::gemm_simd(&x[..n * w.k], &w.q, n, w.n, w.k, acc),
        }
    }
}

/// y[r][j] = apply(acc[r][j], xs[r] * ws[j], f)
fn epilogue(acc: &[i64], xs: &[Dy], ws: &[Dy], f: i32, out: &mut [i32]) {
    let m = ws.len();
    out.par_chunks_mut(m).zip(acc.par_chunks(m)).enumerate().for_each(|(r, (o, a))| {
        for j in 0..m {
            o[j] = ints::apply64(a[j], xs[r].mul(ws[j]), f);
        }
    });
}

/// R[r][j] += apply(acc, xs[r] * ws[j], FR), saturating
fn epilogue_add(acc: &[i64], xs: &[Dy], ws: &[Dy], res: &mut [i32]) {
    let m = ws.len();
    res.par_chunks_mut(m).zip(acc.par_chunks(m)).enumerate().for_each(|(r, (o, a))| {
        for j in 0..m {
            o[j] = ints::sat_add(o[j], ints::apply64(a[j], xs[r].mul(ws[j]), FR));
        }
    });
}

/// One attention key: int8 K (rotated, or unrotated + `rope` row for sinks) and V with scales.
pub struct KeyRef<'a> {
    pub k: &'a [i8],
    pub ks: Dy,
    pub v: &'a [i8],
    pub vs: Dy,
    /// Some(cos/sin row of the effective position) for attention sinks stored unrotated
    pub rope: Option<&'a [i32]>,
}

/// Attention of one query head vector (int8, scale qs incl. log2(e)/8) over `keys`.
pub fn attend(q: &[i8], qs: Dy, keys: &[KeyRef], lut: &[u32], out: &mut [i32]) {
    let mut sc: Vec<i32> = keys
        .iter()
        .map(|k| match k.rope {
            None => ints::apply(gemm::dot64(q.try_into().unwrap(), k.k.try_into().unwrap()), qs.mul(k.ks), FS),
            Some(cs) => ints::apply(ints::sink_score_acc(q, k.k, cs), qs.mul(k.ks).shl(-7), FS),
        })
        .collect();
    let mx = *sc.iter().max().unwrap();
    let mut psum: u32 = 0;
    let mut emax = i32::MIN;
    for (i, k) in keys.iter().enumerate() {
        let p = ints::att_exp2(mx.wrapping_sub(sc[i]) as u32, lut);
        psum += p;
        sc[i] = p as i32;
        if k.vs.m != 0 {
            emax = emax.max(k.vs.e);
        }
    }
    let mut acc = [0i64; 64];
    if emax != i32::MIN {
        // |w * v| <= 2^16 * 128 = 2^23: chunks of 255 keys sum exactly in i32 (vectorizes)
        for (ci, chunk) in keys.chunks(255).enumerate() {
            let mut part = [0i32; 64];
            for (ii, k) in chunk.iter().enumerate() {
                if k.vs.m == 0 {
                    continue;
                }
                let i = ci * 255 + ii;
                let w = ints::rsr64(sc[i] as u64 * k.vs.m as u64, (32 + emax - k.vs.e) as u32) as i32;
                let v: &[i8; 64] = k.v.try_into().unwrap();
                for c in 0..64 {
                    part[c] += w * v[c] as i32;
                }
            }
            for c in 0..64 {
                acc[c] += part[c] as i64;
            }
        }
    }
    let scale = if emax == i32::MIN { Dy::ZERO } else { Dy::from_u32(psum).recip().shl(emax + 32) };
    for c in 0..64 {
        out[c] = ints::apply64(acc[c], scale, FX);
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
        for (s, &k) in cnt.iter().enumerate() {
            if k > 0 && self.kv[s].is_none() {
                self.kv[s] = Some(SeqKv {
                    k: vec![0; nl * cap * kvd],
                    ks: vec![Dy::ZERO; nl * cap * nkv],
                    v: vec![0; nl * cap * kvd],
                    vs: vec![Dy::ZERO; nl * cap * nkv],
                    sk: vec![0; nl * ns.max(1) * kvd],
                    sks: vec![Dy::ZERO; nl * ns.max(1) * nkv],
                    sv: vec![0; nl * ns.max(1) * kvd],
                    svs: vec![Dy::ZERO; nl * ns.max(1) * nkv],
                });
            }
        }

        // embedding
        let mut res = vec![0i32; n * h];
        res.par_chunks_mut(h).zip(rows.par_iter()).for_each(|(o, r)| {
            let t = r.token as usize;
            let (q, s) = (m.emb.row(t), m.emb.s[t]);
            for i in 0..h {
                o[i] = ints::apply(q[i] as i32, s, FR);
            }
        });

        let mut xq = vec![0i16; n * mlp.max(h)];
        let mut xs = vec![Dy::ZERO; n];
        let mut acc = Vec::new();
        let mut y = vec![0i32; n * (2 * mlp).max(c.qkv_dim())];
        let mut qq = vec![0i8; n * qd];
        let mut qs = vec![Dy::ZERO; n * nh];
        let mut att = vec![0i32; n * qd];
        let consts = &m.consts;

        let norm = |res: &[i32], g: &tn_model::quant::QGamma, xq: &mut [i16], xs: &mut [Dy]| {
            xq[..n * h].par_chunks_mut(h).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                let mut tmp = vec![0i32; h];
                *s = ints::rmsnorm_quant(&res[r * h..(r + 1) * h], &g.g, g.s, consts, &mut tmp, o);
            });
        };

        let prof = std::env::var_os("TN_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        for l in 0..nl {
            let lw = &m.layers[l];
            // --- attention block
            norm(&res, &lw.g1, &mut xq, &mut xs);
            self.matmul(&xq, n, &lw.wqkv, l * 4, &mut acc);
            let qkvd = c.qkv_dim();
            epilogue(&acc, &xs, &lw.wqkv.s, FX, &mut y[..n * qkvd]);
            // rope + quant; write K/V
            {
                type Ptrs = (P<i8>, P<Dy>, P<i8>, P<Dy>, P<i8>, P<Dy>, P<i8>, P<Dy>);
                let kvp: Vec<Option<Ptrs>> = self
                    .kv
                    .iter_mut()
                    .map(|s| {
                        s.as_mut().map(|s| {
                            (
                                P(s.k.as_mut_ptr()),
                                P(s.ks.as_mut_ptr()),
                                P(s.v.as_mut_ptr()),
                                P(s.vs.as_mut_ptr()),
                                P(s.sk.as_mut_ptr()),
                                P(s.sks.as_mut_ptr()),
                                P(s.sv.as_mut_ptr()),
                                P(s.svs.as_mut_ptr()),
                            )
                        })
                    })
                    .collect();
                let y = &y;
                let kvp = &kvp;
                qq.par_chunks_mut(qd).zip(qs.par_chunks_mut(nh)).enumerate().for_each(|(r, (qo, so))| {
                    let row = rows[r];
                    let yr = &y[r * qkvd..(r + 1) * qkvd];
                    let rope = m.tables.rope_row(row.pos as usize);
                    for hh in 0..nh {
                        so[hh] = ints::head_quant(&yr[hh * 64..hh * 64 + 64], Some(rope), consts.inv127, &mut qo[hh * 64..hh * 64 + 64])
                            .mul(m.att_c);
                    }
                    let (kp, ksp, vp, vsp, skp, sksp, svp, svsp) = kvp[row.seq as usize].unwrap();
                    let pos = row.pos as usize;
                    let slot = row.pos as usize % cap;
                    for g in 0..nkv {
                        let off = (l * cap + slot) * nkv + g;
                        // SAFETY: (seq, slot) are distinct per row within a call (max_batch <= cap - window)
                        let ko = unsafe { std::slice::from_raw_parts_mut(kp.0.add(off * 64), 64) };
                        let s = ints::head_quant(&yr[qd + g * 64..qd + g * 64 + 64], Some(rope), consts.inv127, ko);
                        unsafe { *ksp.0.add(off) = s };
                        let vo = unsafe { std::slice::from_raw_parts_mut(vp.0.add(off * 64), 64) };
                        let s = ints::head_quant(&yr[qd + kvd + g * 64..qd + kvd + g * 64 + 64], None, consts.inv127, vo);
                        unsafe { *vsp.0.add(off) = s };
                        if pos < ns {
                            // sinks keep their own copy (the ring slot is reused later); K unrotated
                            let so = (l * ns + pos) * nkv + g;
                            let sko = unsafe { std::slice::from_raw_parts_mut(skp.0.add(so * 64), 64) };
                            let s = ints::head_quant(&yr[qd + g * 64..qd + g * 64 + 64], None, consts.inv127, sko);
                            unsafe { *sksp.0.add(so) = s };
                            unsafe {
                                std::ptr::copy_nonoverlapping(vo.as_ptr(), svp.0.add(so * 64), 64);
                                *svsp.0.add(so) = *vsp.0.add(off);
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
                    let mut keys = Vec::with_capacity(pos + 1 - lo + nsk);
                    for i in 0..nsk {
                        let so = (l * ns + i) * nkv + g;
                        keys.push(KeyRef {
                            k: &s.sk[so * 64..so * 64 + 64],
                            ks: s.sks[so],
                            v: &s.sv[so * 64..so * 64 + 64],
                            vs: s.svs[so],
                            rope: Some(m.tables.rope_row(lo - nsk + i)),
                        });
                    }
                    for p in lo..=pos {
                        let off = (l * cap + p % cap) * nkv + g;
                        keys.push(KeyRef { k: &s.k[off * 64..off * 64 + 64], ks: s.ks[off], v: &s.v[off * 64..off * 64 + 64], vs: s.vs[off], rope: None });
                    }
                    attend(&qq[r * qd + hh * 64..r * qd + hh * 64 + 64], qs[r * nh + hh], &keys, &m.tables.att_exp2, o);
                });
            }
            xq[..n * qd].par_chunks_mut(qd).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                *s = ints::row_quant16(&att[r * qd..(r + 1) * qd], Dy::from_u32(1).shl(-FX), consts.inv32767, o);
            });
            self.matmul(&xq, n, &lw.wo, l * 4 + 1, &mut acc);
            epilogue_add(&acc, &xs, &lw.wo.s, &mut res);

            // --- MLP block
            norm(&res, &lw.g2, &mut xq, &mut xs);
            self.matmul(&xq, n, &lw.wgu, l * 4 + 2, &mut acc);
            epilogue(&acc, &xs, &lw.wgu.s, FX, &mut y[..n * 2 * mlp]);
            {
                let y = &y;
                xq[..n * mlp].par_chunks_mut(mlp).zip(xs.par_iter_mut()).enumerate().for_each(|(r, (o, s))| {
                    let yr = &y[r * 2 * mlp..(r + 1) * 2 * mlp];
                    let mut tmp = vec![0i32; mlp];
                    *s = ints::swiglu_quant(&yr[..mlp], &yr[mlp..], &m.tables.silu, consts.inv32767, &mut tmp, o);
                });
            }
            self.matmul(&xq, n, &lw.wd, l * 4 + 3, &mut acc);
            epilogue_add(&acc, &xs, &lw.wd.s, &mut res);
        }

        let t1 = std::time::Instant::now();
        // final norm + head + log-softmax
        norm(&res, &m.gf, &mut xq, &mut xs);
        self.matmul(&xq, n, &m.emb, nl * 4, &mut acc);
        let mut lp = vec![0i32; n * voc];
        epilogue(&acc, &xs, &m.head_s, FL, &mut lp);
        let t2 = std::time::Instant::now();
        lp.par_chunks_mut(voc).for_each(|row| ints::log_softmax_q16(row, &m.tables.voc_exp2, &m.tables.log2));
        if prof {
            eprintln!("layers {:?} head {:?} lsm {:?}", t1 - t0, t2 - t1, t2.elapsed());
        }
        if let Some(o) = out {
            o[..n * voc].copy_from_slice(&lp);
        }
        Ok(())
    }
}
