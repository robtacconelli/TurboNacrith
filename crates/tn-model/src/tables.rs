//! Lookup tables of numerics-1, generated deterministically (own f64 exp/ln/sincos from basic
//! IEEE operations, no libm), so every platform builds the same integers. `hash()` pins them.
use crate::detmath::{exp, ln, round_ha, sincos};

pub struct Tables {
    /// round(2^16 * 2^(-i/1024)), i in 0..1024 (attention softmax)
    pub att_exp2: Vec<u32>,
    /// round(2^30 * 2^(-i/4096)), i in 0..4096 (vocab softmax)
    pub voc_exp2: Vec<u32>,
    /// round(2^16 * log2(1 + i/4096)), i in 0..=4096
    pub log2: Vec<i32>,
    /// round(2^16 * silu(-16 + i/64)), i in 0..=2048
    pub silu: Vec<i32>,
    /// RoPE: [pos][32] interleaved (cos, sin), round(2^14 * .)
    pub rope: Vec<i32>,
    pub rope_max_pos: usize,
}

const LN2: f64 = std::f64::consts::LN_2;

impl Tables {
    pub fn new(theta: f64, head_dim: usize, rope_max_pos: usize) -> Tables {
        let att_exp2 = (0..1024).map(|i| round_ha(65536.0 * exp(-(i as f64) / 1024.0 * LN2)) as u32).collect();
        let voc_exp2 = (0..4096).map(|i| round_ha(1073741824.0 * exp(-(i as f64) / 4096.0 * LN2)) as u32).collect();
        let log2 = (0..=4096).map(|i| round_ha(65536.0 * ln(1.0 + i as f64 / 4096.0) / LN2) as i32).collect();
        let silu = (0..=2048)
            .map(|i| {
                let x = -16.0 + i as f64 / 64.0;
                round_ha(65536.0 * x / (1.0 + exp(-x))) as i32
            })
            .collect();
        let half = head_dim / 2;
        let lt = ln(theta);
        let inv_freq: Vec<f64> = (0..half).map(|i| exp(-((2 * i) as f64 / head_dim as f64) * lt)).collect();
        let mut rope = Vec::with_capacity(rope_max_pos * half * 2);
        for p in 0..rope_max_pos {
            for &f in &inv_freq {
                let (s, c) = sincos(p as f64 * f);
                rope.push(round_ha(16384.0 * c) as i32);
                rope.push(round_ha(16384.0 * s) as i32);
            }
        }
        Tables { att_exp2, voc_exp2, log2, silu, rope, rope_max_pos }
    }

    pub fn rope_row(&self, pos: usize) -> &[i32] {
        &self.rope[pos * 64..pos * 64 + 64]
    }

    pub fn hash(&self) -> u64 {
        let mut b: Vec<u8> = Vec::new();
        for v in self.att_exp2.iter().chain(&self.voc_exp2) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.log2.iter().chain(&self.silu).chain(&self.rope) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        crate::hash_bytes(&b)
    }
}
