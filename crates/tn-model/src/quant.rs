//! Load-time quantization of the BF16 checkpoint to the integer format.
//!
//! numerics-1 (docs/NUMERICS.md, "Load time"). Weights: symmetric int8 per output row,
//! q = round_ha((w * 127) / max|w|) with correctly rounded f64 operations, scale
//! fx24(max|w| / 127). RMSNorm gammas: floor(g * 4096 + 0.5). V: static per-(layer, kv head,
//! channel) scales fx24(amax / qmax) from the calibration file, and inv = 1 / (s * 2^16)
//! truncated to 32 bits.

use crate::config::ModelConfig;
use crate::detmath::round_ha;
use crate::ints::{self, Dy};
use crate::safetensors::{self, Tensor};
use crate::tables::Tables;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// int8 matrix [n_out, k], row-major, one Dy scale per output row.
pub struct QMat {
    pub n: usize,
    pub k: usize,
    pub q: Vec<i8>,
    pub s: Vec<Dy>,
}

impl QMat {
    /// sum_k w[j][k] per output row (used by the GPU split-int16 GEMM)
    pub fn row_sums(&self) -> Vec<i32> {
        self.q.chunks_exact(self.k).map(|r| r.iter().map(|&x| x as i32).sum()).collect()
    }
    pub fn row(&self, j: usize) -> &[i8] {
        &self.q[j * self.k..(j + 1) * self.k]
    }
    /// little-endian packing, 4 int8 per u32 (element 4i in the low byte)
    pub fn packed(&self) -> Vec<u32> {
        self.q.chunks_exact(4).map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect()
    }
}

pub struct QGamma {
    pub g: Vec<i32>,
}

/// Static V scales of one layer, per [kv][channel]: s = fx24(amax / qmax), inv = 2^-16 / s.
pub struct VScales {
    pub s: Vec<Dy>,
    pub inv: Vec<Dy>,
}

pub struct QLayer {
    pub g1: QGamma,
    /// rows: q (n_heads*64), k (n_kv*64), v (n_kv*64)
    pub wqkv: QMat,
    pub wo: QMat,
    pub g2: QGamma,
    /// rows: gate (mlp), up (mlp)
    pub wgu: QMat,
    pub wd: QMat,
    pub v8: VScales,
    pub v16: VScales,
}

pub struct QModel {
    pub cfg: ModelConfig,
    /// embedding rows (also the tied head): scale = per-row Dy
    pub emb: QMat,
    /// head scales (= embedding row scales; logits in natural-log units, Q.16)
    pub head_s: Vec<Dy>,
    pub layers: Vec<QLayer>,
    pub gf: QGamma,
    pub tables: Tables,
    pub consts: ints::RowConsts,
}

/// Calibrated max|v| per [layer][kv][channel] (study/calib_v.pt: float model, 4094 tokens of
/// enwik8 from offset 20,000,000), shipped as model data and part of the definition of
/// numerics-1: 30 * 3 * 64 = 5760 f64 values, little-endian, in that index order (layer
/// slowest, channel fastest). Its SHA-256 is pinned by a test (tn-runtime, numerics_pins).
pub const V_CALIBRATION: &[u8] = include_bytes!("../../../data/smollm2-135m.v_amax.f64");

fn v_scales(amax: &[f64], qmax: f64) -> VScales {
    let s: Vec<Dy> = amax.iter().map(|&a| ints::fx24(a / qmax)).collect();
    let inv = s.iter().map(|d| Dy::from_f64(1.0 / (d.to_f64() * 65536.0))).collect();
    VScales { s, inv }
}

fn quant_rows(rows: &[&Tensor]) -> QMat {
    let k = rows[0].shape[1];
    let n: usize = rows.iter().map(|t| t.shape[0]).sum();
    let mut q = Vec::with_capacity(n * k);
    let mut s = Vec::with_capacity(n);
    for t in rows {
        assert_eq!(t.shape[1], k);
        for r in t.data.chunks_exact(k) {
            let amax = r.iter().fold(0.0f64, |a, &x| a.max((x as f64).abs()));
            if amax == 0.0 {
                q.extend(std::iter::repeat(0i8).take(k));
                s.push(Dy::ZERO);
                continue;
            }
            for &x in r {
                let v = round_ha(x as f64 * 127.0 / amax);
                q.push(v.clamp(-127.0, 127.0) as i8);
            }
            s.push(ints::fx24(amax / 127.0));
        }
    }
    QMat { n, k, q, s }
}

fn quant_gamma(t: &Tensor) -> QGamma {
    let g: Vec<i32> = t.data.iter().map(|&x| (x as f64 * 4096.0 + 0.5).floor() as i32).collect();
    assert!(g.iter().all(|x| x.unsigned_abs() < 32768), "gamma out of Q.12 int16 range");
    QGamma { g }
}

impl QModel {
    pub fn load(dir: &Path, rope_max_pos: usize) -> Result<QModel> {
        let cfg = ModelConfig::load(dir)?;
        let w: HashMap<String, Tensor> = safetensors::load(&dir.join("model.safetensors"))?;
        let get = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let emb = quant_rows(&[get("model.embed_tokens.weight")?]);
        let head_s = emb.s.clone();
        let vam: Vec<f64> = V_CALIBRATION.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        let per = cfg.n_kv * cfg.head_dim;
        assert_eq!(vam.len(), cfg.n_layers * per, "V calibration size");
        let mut layers = Vec::new();
        for l in 0..cfg.n_layers {
            let p = format!("model.layers.{l}.");
            let t = |n: &str| get(&format!("{p}{n}"));
            layers.push(QLayer {
                g1: quant_gamma(t("input_layernorm.weight")?),
                wqkv: quant_rows(&[t("self_attn.q_proj.weight")?, t("self_attn.k_proj.weight")?, t("self_attn.v_proj.weight")?]),
                wo: quant_rows(&[t("self_attn.o_proj.weight")?]),
                g2: quant_gamma(t("post_attention_layernorm.weight")?),
                wgu: quant_rows(&[t("mlp.gate_proj.weight")?, t("mlp.up_proj.weight")?]),
                wd: quant_rows(&[t("mlp.down_proj.weight")?]),
                v8: v_scales(&vam[l * per..(l + 1) * per], 127.0),
                v16: v_scales(&vam[l * per..(l + 1) * per], 32767.0),
            });
        }
        let gf = quant_gamma(get("model.norm.weight")?);
        let tables = Tables::new(cfg.rope_theta, cfg.head_dim, rope_max_pos);
        let consts = ints::RowConsts { inv127: ints::inv127(), inv32767: ints::inv32767() };
        Ok(QModel { cfg, emb, head_s, layers, gf, tables, consts })
    }

    /// Fingerprint of every integer the model uses: XXH3-64 (seed 0) of the byte string
    /// described in docs/NUMERICS.md ("Model fingerprint"). It does not depend on how many RoPE
    /// rows were precomputed (`rope_max_pos`): the RoPE part is the rows of positions
    /// 0..FINGERPRINT_ROPE_POSITIONS from `rope_at`.
    pub fn fingerprint(&self) -> u64 {
        let mut b: Vec<u8> = Vec::new();
        let put_dy = |b: &mut Vec<u8>, d: &Dy| {
            b.extend_from_slice(&d.m.to_le_bytes());
            b.extend_from_slice(&d.e.to_le_bytes());
        };
        let put_mat = |b: &mut Vec<u8>, m: &QMat| {
            b.extend(m.q.iter().map(|&x| x as u8));
            for s in &m.s {
                put_dy(b, s);
            }
        };
        let put_g = |b: &mut Vec<u8>, g: &QGamma| {
            for x in &g.g {
                b.extend_from_slice(&x.to_le_bytes());
            }
        };
        put_mat(&mut b, &self.emb);
        for l in &self.layers {
            put_g(&mut b, &l.g1);
            put_mat(&mut b, &l.wqkv);
            put_mat(&mut b, &l.wo);
            put_g(&mut b, &l.g2);
            put_mat(&mut b, &l.wgu);
            put_mat(&mut b, &l.wd);
            for d in l.v8.s.iter().chain(&l.v8.inv).chain(&l.v16.s).chain(&l.v16.inv) {
                put_dy(&mut b, d);
            }
        }
        put_g(&mut b, &self.gf);
        put_dy(&mut b, &self.consts.inv127);
        put_dy(&mut b, &self.consts.inv32767);
        self.tables.put_luts(&mut b);
        for p in 0..crate::tables::FINGERPRINT_ROPE_POSITIONS {
            for v in self.tables.rope_at(p) {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        crate::hash_bytes(&b)
    }
}
