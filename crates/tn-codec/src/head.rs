//! Optional adaptive head (off by default): a per-stream bias on the logits, learned online
//! by gradient descent on the coded distribution. Integer-only; normative text in
//! docs/NUMERICS.md, appendix A (draft).
//!
//! State: `acc[j]` (i64, 0 at the start of every stream), in units of 2^-(24+k) nat.
//! Per token, with L the model's Q.16 logits and k the header parameter
//! `adaptive_head_shift` (learning rate 2^-k):
//!   1. `L'[j] = clamp_i32(L[j] + rnd_shift(acc[j], 8 + k))`
//!   2. `count = cdf_counts(L')`; the token is coded with `count`
//!   3. `acc[j] += 2^24 * [j == token] - count[j]`   (exact, no rounding)
//! Step 3 is the gradient step `bias += lr * (onehot - p)` with `p = count / 2^24`.

pub struct AdaptiveHead {
    acc: Vec<i64>,
    shift: u32,
    biased: Vec<i32>,
    active: bool,
}

impl AdaptiveHead {
    /// `k` = log2 of the inverse learning rate (1..=24).
    pub fn new(vocab: usize, k: u32) -> AdaptiveHead {
        assert!((1..=24).contains(&k));
        AdaptiveHead { acc: vec![0; vocab], shift: 8 + k, biased: vec![0; vocab], active: false }
    }

    /// Logits with the bias added (step 1).
    pub fn apply(&mut self, logits: &[i32]) -> &[i32] {
        if !self.active {
            // all-zero state: nothing to add (first token of a stream)
            self.biased.copy_from_slice(logits);
            return &self.biased;
        }
        let s = self.shift;
        let half = 1i64 << (s - 1);
        for ((o, &l), &a) in self.biased.iter_mut().zip(logits).zip(&self.acc) {
            let v = l as i64 + ((a + half) >> s);
            *o = v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        &self.biased
    }

    /// Gradient step after coding `token` with `counts` (step 3).
    pub fn update(&mut self, counts: &[u32], token: usize) {
        for (a, &c) in self.acc.iter_mut().zip(counts) {
            *a -= c as i64;
        }
        self.acc[token] += 1 << 24;
        self.active = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_update() {
        let mut h = AdaptiveHead::new(4, 10);
        let l = [100, -5, 0, 70000];
        assert_eq!(h.apply(&l), &l);
        // counts sum to 2^24; token 1 observed
        let c = [1 << 23, 1 << 22, 1 << 22, 0];
        h.update(&c, 1);
        assert_eq!(h.acc, vec![-(1 << 23), (1 << 24) - (1 << 22), -(1 << 22), 0]);
        assert_eq!(h.acc.iter().sum::<i64>(), 0);
        // bias = rnd_shift(acc, 18): -32, +48, -16, 0
        assert_eq!(h.apply(&l), &[68, 43, -16, 70000]);
        // rounding is half up for negative values too: -(2^17) >> 18 rounds to 0, -(2^17)-1 to -1
        h.acc = vec![-(1 << 17), -(1 << 17) - 1, (1 << 17) - 1, 1 << 17];
        assert_eq!(h.apply(&[0, 0, 0, 0]), &[0, -1, 0, 1]);
        // saturation
        h.acc = vec![i64::MAX / 2, i64::MIN / 2, 0, 0];
        assert_eq!(h.apply(&[i32::MAX, i32::MIN, 0, 0])[..2], [i32::MAX, i32::MIN]);
    }
}
