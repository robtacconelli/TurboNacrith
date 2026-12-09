//! Load-time quantization of the BF16 checkpoint to the integer format.
//!
//! Weights: symmetric int8 per output channel, q = round(w * 127 / max|w|)
//! (computed with exact f64 basic operations, so identical everywhere), scale
//! Dy(max|w| / 127). RMSNorm gammas: int16-range ints with one scale per tensor.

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
    pub s: Dy,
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
}

pub struct QModel {
    pub cfg: ModelConfig,
    /// embedding rows (also the tied head): scale = per-row Dy
    pub emb: QMat,
    /// head scales = emb scales * log2(e) (logits come out in log2 units)
    pub head_s: Vec<Dy>,
    pub layers: Vec<QLayer>,
    pub gf: QGamma,
    pub tables: Tables,
    pub consts: ints::RowConsts,
    pub att_c: Dy,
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
            s.push(Dy::from_f64(amax / 127.0));
        }
    }
    QMat { n, k, q, s }
}

fn quant_gamma(t: &Tensor) -> QGamma {
    let amax = t.data.iter().fold(0.0f64, |a, &x| a.max((x as f64).abs()));
    let g = t.data.iter().map(|&x| round_ha(x as f64 * 32767.0 / amax) as i32).collect();
    QGamma { g, s: Dy::from_f64(amax / 32767.0) }
}

impl QModel {
    pub fn load(dir: &Path, rope_max_pos: usize) -> Result<QModel> {
        let cfg = ModelConfig::load(dir)?;
        let w: HashMap<String, Tensor> = safetensors::load(&dir.join("model.safetensors"))?;
        let get = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let emb = quant_rows(&[get("model.embed_tokens.weight")?]);
        let l2e = ints::log2e();
        let head_s = emb.s.iter().map(|s| s.mul(l2e)).collect();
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
            });
        }
        let gf = quant_gamma(get("model.norm.weight")?);
        let tables = Tables::new(cfg.rope_theta, cfg.head_dim, rope_max_pos);
        let consts = ints::RowConsts {
            inv127: ints::inv127(),
            inv32767: ints::inv32767(),
            inv_hidden: ints::inv_hidden(cfg.hidden),
            eps: Dy::from_f64(cfg.rms_eps),
        };
        Ok(QModel { cfg, emb, head_s, layers, gf, tables, consts, att_c: ints::att_c() })
    }

    /// Hash of every integer the model uses (weights, scales, gammas, tables, constants).
    pub fn hash(&self) -> u64 {
        let mut b: Vec<u8> = Vec::new();
        let put_mat = |b: &mut Vec<u8>, m: &QMat| {
            b.extend(m.q.iter().map(|&x| x as u8));
            for s in &m.s {
                b.extend_from_slice(&s.m.to_le_bytes());
                b.extend_from_slice(&s.e.to_le_bytes());
            }
        };
        let put_g = |b: &mut Vec<u8>, g: &QGamma| {
            for x in &g.g {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b.extend_from_slice(&g.s.m.to_le_bytes());
            b.extend_from_slice(&g.s.e.to_le_bytes());
        };
        put_mat(&mut b, &self.emb);
        for l in &self.layers {
            put_g(&mut b, &l.g1);
            put_mat(&mut b, &l.wqkv);
            put_mat(&mut b, &l.wo);
            put_g(&mut b, &l.g2);
            put_mat(&mut b, &l.wgu);
            put_mat(&mut b, &l.wd);
        }
        put_g(&mut b, &self.gf);
        for d in [self.consts.inv127, self.consts.inv32767, self.consts.inv_hidden, self.consts.eps, self.att_c] {
            b.extend_from_slice(&d.m.to_le_bytes());
            b.extend_from_slice(&d.e.to_le_bytes());
        }
        b.extend_from_slice(&self.tables.hash().to_le_bytes());
        crate::hash_bytes(&b)
    }
}
