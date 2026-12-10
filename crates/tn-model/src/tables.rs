//! Lookup tables of numerics-1, generated deterministically (own f64 exp/ln/sincos from basic
//! IEEE operations, no libm), so every platform builds the same integers. The code below, not
//! the closed formulas in the comments, defines the values (docs/NUMERICS.md, "Tables").
//! `QModel::fingerprint` pins the LUTs and the RoPE rows of positions below
//! `FINGERPRINT_ROPE_POSITIONS`; `rope_rows_hash` with `ROPE_HASH` pins every position below 2^24.
use crate::detmath::{exp, ln, round_ha, sincos};

/// rope_theta of the numerics-1 model (SmolLM2-135M config.json), for the checks that run
/// without the model (`tn check rope`). The model's own config is what `QModel::load` uses.
pub const ROPE_THETA: f64 = 100_000.0;
/// Positions covered by `ROPE_HASH` (a stream holds at most 2^24 tokens).
pub const ROPE_HASH_POSITIONS: usize = 1 << 24;
/// `rope_rows_hash(ROPE_HASH_POSITIONS)` for theta = ROPE_THETA, head_dim 64.
pub const ROPE_HASH: u64 = 0xf435_ad1c_3d94_8675;
/// RoPE positions whose rows enter `QModel::fingerprint`.
pub const FINGERPRINT_ROPE_POSITIONS: usize = 1 << 16;

pub struct Tables {
    /// round(2^16 * 2^(-i/1024)), i in 0..1024 (attention softmax)
    pub att_exp2: Vec<u32>,
    /// round(2^30 * 2^(-i/4096)), i in 0..4096 (vocab softmax)
    pub voc_exp2: Vec<u32>,
    /// round(2^16 * silu(-16 + i/64)), i in 0..=2048
    pub silu: Vec<i32>,
    /// RoPE: [pos][32] interleaved (cos, sin), round(2^14 * .)
    pub rope: Vec<i32>,
    /// positions with a precomputed row; any position works (`rope_at` computes the rest)
    pub rope_max_pos: usize,
    inv_freq: Vec<f64>,
}

/// One RoPE row: 32 interleaved (cos, sin) pairs at Q14.
pub type RopeRow = [i32; 64];

fn rope_row_of(p: usize, inv_freq: &[f64], out: &mut [i32]) {
    for (i, &f) in inv_freq.iter().enumerate() {
        let (s, c) = sincos(p as f64 * f);
        out[2 * i] = round_ha(16384.0 * c) as i32;
        out[2 * i + 1] = round_ha(16384.0 * s) as i32;
    }
}

const LN2: f64 = std::f64::consts::LN_2;

impl Tables {
    pub fn new(theta: f64, head_dim: usize, rope_max_pos: usize) -> Tables {
        let att_exp2 = (0..1024).map(|i| round_ha(65536.0 * exp(-(i as f64) / 1024.0 * LN2)) as u32).collect();
        let voc_exp2 = (0..4096).map(|i| round_ha(1073741824.0 * exp(-(i as f64) / 4096.0 * LN2)) as u32).collect();
        let silu = (0..=2048)
            .map(|i| {
                let x = -16.0 + i as f64 / 64.0;
                round_ha(65536.0 * x / (1.0 + exp(-x))) as i32
            })
            .collect();
        let half = head_dim / 2;
        let lt = ln(theta);
        let inv_freq: Vec<f64> = (0..half).map(|i| exp(-((2 * i) as f64 / head_dim as f64) * lt)).collect();
        let mut rope = vec![0i32; rope_max_pos * half * 2];
        for (p, r) in rope.chunks_exact_mut(half * 2).enumerate() {
            rope_row_of(p, &inv_freq, r);
        }
        Tables { att_exp2, voc_exp2, silu, rope, rope_max_pos, inv_freq }
    }

    /// RoPE row of any position: round_ha(2^14 * (cos, sin)(pos * inv_freq_i)) with the
    /// deterministic sincos; positions are not bounded by the precomputed table.
    pub fn rope_at(&self, pos: usize) -> RopeRow {
        let mut r = [0i32; 64];
        if pos < self.rope_max_pos {
            r.copy_from_slice(&self.rope[pos * 64..pos * 64 + 64]);
        } else {
            rope_row_of(pos, &self.inv_freq, &mut r);
        }
        r
    }

    /// The LUTs in fingerprint order: att_exp2, voc_exp2 (u32), silu (i32), little-endian.
    pub fn put_luts(&self, b: &mut Vec<u8>) {
        for v in self.att_exp2.iter().chain(&self.voc_exp2) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.silu {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// XXH3-64 (seed 0) of the RoPE rows of positions 0..n, in position order, each row as its
    /// 64 i32 (cos, sin interleaved) little-endian: 256 bytes per position. The rows come from
    /// `rope_at`, so the value does not depend on `rope_max_pos`. Rows are computed on all
    /// cores; the bytes are hashed in order.
    pub fn rope_rows_hash(&self, n: usize) -> u64 {
        const CH: usize = 1 << 13; // positions per thread and round
        let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1).min(64);
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        let mut start = 0;
        while start < n {
            let parts: Vec<Vec<u8>> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        let a = (start + t * CH).min(n);
                        let e = (a + CH).min(n);
                        sc.spawn(move || {
                            let mut b = Vec::with_capacity((e - a) * 256);
                            for p in a..e {
                                for v in self.rope_at(p) {
                                    b.extend_from_slice(&v.to_le_bytes());
                                }
                            }
                            b
                        })
                    })
                    .collect();
                hs.into_iter().map(|x| x.join().expect("rope worker")).collect()
            });
            for b in &parts {
                h.update(b);
            }
            start += threads * CH;
        }
        h.digest()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_rows_are_the_code_not_the_formula() {
        let t = Tables::new(ROPE_THETA, 64, 4096);
        // first entry where the code and round(2^14 cos(p theta_j)) differ: exact 9633.5000008
        assert_eq!(t.rope_at(1_890_373)[2], 9633);
        // the reviewer's example: exact 2131.5000083
        assert_eq!(t.rope_at(16_284_867)[2], 2131);
        assert_eq!(t.rope_at(0)[..4], [16384, 0, 16384, 0]);
        // table rows and computed rows agree
        let u = Tables::new(ROPE_THETA, 64, 1);
        for p in [0, 1, 2, 1000, 2047, 4095] {
            assert_eq!(t.rope_at(p), u.rope_at(p));
        }
        assert_eq!(t.rope_rows_hash(4096), u.rope_rows_hash(4096));
        assert_eq!(t.rope_rows_hash(4096), ROPE_HASH_4096, "rope rows 0..4096: {:016x}", t.rope_rows_hash(4096));
        // the threaded hash is the hash of the rows in position order
        let n = 3 * 8192 + 77;
        let mut b = Vec::new();
        for p in 0..n {
            for v in u.rope_at(p) {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(u.rope_rows_hash(n), crate::hash_bytes(&b));
    }

    /// `rope_rows_hash(4096)` (the full range, `ROPE_HASH`, is checked by `tn check rope`).
    const ROPE_HASH_4096: u64 = 0x5ec7_3f25_18c5_4700;
}
