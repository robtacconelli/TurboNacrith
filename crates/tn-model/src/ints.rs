//! Integer numerics primitives: the bit-exact definition shared by all backends.
//!
//! Rules (see docs/DESIGN.md, docs/PROVISIONAL_NUMERICS.md):
//! - only integer operations; every rounding is spelled out;
//! - `u64` is used here for clarity; the WGSL mirror emulates it with `vec2<u32>`;
//! - every function must give the same bits as its WGSL twin for *all* inputs
//!   (tested by `tn check --prims` on random and edge-case inputs).

/// Dyadic scale: value = m * 2^e, with m == 0 (zero) or m in [2^31, 2^32).
/// This is a tiny software float with truncating multiply; it carries all
/// per-row / per-channel scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Dy {
    pub m: u32,
    pub e: i32,
}

/// Round-half-up right shift of an unsigned value: floor(x / 2^k + 1/2), k in 0..=63.
#[inline(always)]
pub fn rsr32(x: u32, k: u32) -> u32 {
    if k == 0 {
        x
    } else if k >= 33 {
        0
    } else if k == 32 {
        x >> 31
    } else {
        (x >> k) + ((x >> (k - 1)) & 1)
    }
}

#[inline(always)]
pub fn rsr64(x: u64, k: u32) -> u64 {
    if k == 0 {
        x
    } else if k >= 65 {
        0
    } else if k == 64 {
        x >> 63
    } else {
        (x >> k) + ((x >> (k - 1)) & 1)
    }
}

#[inline(always)]
pub fn bitlen32(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// Signed round-half-away-from-zero shift: sign(x) * rsr(|x|, k).
#[inline(always)]
pub fn srs32(x: i32, k: u32) -> i32 {
    let m = rsr32(x.unsigned_abs(), k) as i32;
    if x < 0 { -m } else { m }
}

pub const I32_SAT: u32 = 0x7fff_ffff;

#[inline(always)]
pub fn sat_add(a: i32, b: i32) -> i32 {
    let s = a as i64 + b as i64;
    s.clamp(-(I32_SAT as i64), I32_SAT as i64) as i32
}

impl Dy {
    pub const ZERO: Dy = Dy { m: 0, e: 0 };

    #[inline(always)]
    pub fn from_u32(x: u32) -> Dy {
        if x == 0 {
            return Dy::ZERO;
        }
        let lz = x.leading_zeros();
        Dy { m: x << lz, e: -(lz as i32) }
    }

    /// Truncating normalization of a u64.
    #[inline(always)]
    pub fn from_u64(x: u64) -> Dy {
        if x == 0 {
            return Dy::ZERO;
        }
        let lz = x.leading_zeros();
        let n = x << lz;
        Dy { m: (n >> 32) as u32, e: 32 - lz as i32 }
    }

    /// Exact decomposition of a non-negative finite f64, truncated to 32 bits of mantissa.
    /// Used only on the CPU at load time (constants, weight scales).
    pub fn from_f64(v: f64) -> Dy {
        assert!(v >= 0.0 && v.is_finite());
        if v == 0.0 {
            return Dy::ZERO;
        }
        let b = v.to_bits();
        let ex = ((b >> 52) & 0x7ff) as i32;
        let (mant, e) = if ex == 0 { (b & ((1 << 52) - 1), -1074) } else { ((b & ((1 << 52) - 1)) | (1 << 52), ex - 1075) };
        // value = mant * 2^e ; normalize mant into u64 then truncate.
        let d = Dy::from_u64(mant);
        Dy { m: d.m, e: d.e + e }
    }

    pub fn to_f64(self) -> f64 {
        self.m as f64 * (2.0f64).powi(self.e)
    }

    #[inline(always)]
    pub fn mul(self, o: Dy) -> Dy {
        if self.m == 0 || o.m == 0 {
            return Dy::ZERO;
        }
        let p = self.m as u64 * o.m as u64; // >= 2^62
        if p >> 63 != 0 {
            Dy { m: (p >> 32) as u32, e: self.e + o.e + 32 }
        } else {
            Dy { m: (p >> 31) as u32, e: self.e + o.e + 31 }
        }
    }

    /// Multiply by 2^k.
    #[inline(always)]
    pub fn shl(self, k: i32) -> Dy {
        if self.m == 0 { Dy::ZERO } else { Dy { m: self.m, e: self.e + k } }
    }

    /// Sum of two non-negative values (truncating alignment).
    pub fn add(self, o: Dy) -> Dy {
        if self.m == 0 {
            return o;
        }
        if o.m == 0 {
            return self;
        }
        let (big, small) = if self.e >= o.e { (self, o) } else { (o, self) };
        let d = (big.e - small.e) as u32;
        let s = if d >= 32 { 0 } else { small.m >> d };
        let r = Dy::from_u64(big.m as u64 + s as u64);
        Dy { m: r.m, e: r.e + big.e }
    }

    /// 1/sqrt(self), self > 0. Newton iterations in Q29.
    pub fn rsqrt(self) -> Dy {
        debug_assert!(self.m != 0);
        let (m2, e2) = if self.e & 1 != 0 { (self.m >> 1, self.e + 1) } else { (self.m, self.e) };
        // x = m2 / 2^32 in [0.25, 1); value = x * 2^(e2 + 32), (e2 + 32) even.
        let mut y: u32 = 3 << 28; // 1.5 in Q29
        for _ in 0..6 {
            let y2 = ((y as u64 * y as u64) >> 29) as u32; // Q29 (<= 2^31)
            let xy2 = ((m2 as u64 * y2 as u64) >> 32) as u32; // Q29
            let t = (3u32 << 29).saturating_sub(xy2); // Q29 of (3 - x y^2)
            y = ((y as u64 * t as u64) >> 30) as u32; // y * t / 2, Q29
        }
        Dy::from_u32(y).shl(-29 - (e2 + 32) / 2)
    }

    /// 1/self, self > 0. Newton iterations in Q29.
    pub fn recip(self) -> Dy {
        debug_assert!(self.m != 0);
        // x = m / 2^32 in [0.5, 1); value = x * 2^(e + 32)
        let mut y: u32 = 3 << 28; // 1.5 in Q29
        for _ in 0..6 {
            let xy = ((self.m as u64 * y as u64) >> 32) as u32; // Q29
            let t = (1u32 << 30).saturating_sub(xy); // Q29 of (2 - x y)
            y = ((y as u64 * t as u64) >> 29) as u32;
        }
        Dy::from_u32(y).shl(-29 - 32 - self.e)
    }
}

/// round(sign * mag * d * 2^f), half away from zero, saturated to +-(2^31-1).
/// mag <= 2^31.
#[inline(always)]
pub fn apply_mag(neg: bool, mag: u32, d: Dy, f: i32) -> i32 {
    if mag == 0 || d.m == 0 {
        return 0;
    }
    let p = mag as u64 * d.m as u64; // < 2^63 + 2^32
    let s = -(d.e + f);
    let r: u64 = if s <= 0 {
        let l = (-s) as u32;
        if l >= 32 || (p >> (63 - l)) != 0 { I32_SAT as u64 } else { p << l }
    } else {
        rsr64(p, s as u32)
    };
    let r = r.min(I32_SAT as u64) as i32;
    if neg { -r } else { r }
}

/// round(acc * d * 2^f) for an i32 accumulator.
#[inline(always)]
pub fn apply(acc: i32, d: Dy, f: i32) -> i32 {
    apply_mag(acc < 0, acc.unsigned_abs(), d, f)
}

/// Same for an exact 64-bit accumulator: first rounded to < 2^31 (+1) of magnitude.
#[inline(always)]
pub fn apply64(acc: i64, d: Dy, f: i32) -> i32 {
    let neg = acc < 0;
    let mag = acc.unsigned_abs();
    if mag >> 31 == 0 {
        return apply_mag(neg, mag as u32, d, f);
    }
    let sh = 33 - mag.leading_zeros(); // mag >> sh < 2^31
    let m32 = rsr64(mag, sh) as u32; // <= 2^31
    apply_mag(neg, m32, d.shl(sh as i32), f)
}

// ---------------------------------------------------------------------------
// Constants of the provisional scheme (docs/PROVISIONAL_NUMERICS.md)
// ---------------------------------------------------------------------------

/// Residual stream fixed point: value = R / 2^FR.
pub const FR: i32 = 14;
/// q/k/v, gate/up and attention outputs: value = x / 2^16.
pub const FX: i32 = 16;
/// Attention scores in log2 units, Q10.
pub const FS: i32 = 10;
/// Logits and log-probs: log2 units, Q16.
pub const FL: i32 = 16;

pub fn inv127() -> Dy { Dy::from_f64(1.0 / 127.0) }
pub fn inv32767() -> Dy { Dy::from_f64(1.0 / 32767.0) }
pub fn log2e() -> Dy { Dy::from_f64(std::f64::consts::LOG2_E) }
/// log2(e) / sqrt(head_dim) for head_dim 64.
pub fn att_c() -> Dy { Dy::from_f64(std::f64::consts::LOG2_E / 8.0) }
pub fn inv_hidden(h: usize) -> Dy { Dy::from_f64(1.0 / h as f64) }

// ---------------------------------------------------------------------------
// Row operations (the provisional element-wise scheme)
// ---------------------------------------------------------------------------

/// Symmetric per-row int8 quantization of i32 values whose unit is `base`.
/// Returns the scale of one int8 step.
pub fn row_quant(t: &[i32], base: Dy, inv127: Dy, out: &mut [i8]) -> Dy {
    let amax = t.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    if amax == 0 {
        out.iter_mut().for_each(|o| *o = 0);
        return Dy::ZERO;
    }
    let k = bitlen32(amax).saturating_sub(24);
    let am = rsr32(amax, k);
    for (o, &x) in out.iter_mut().zip(t) {
        let a = rsr32(x.unsigned_abs(), k);
        let q = ((254 * a + am) / (2 * am)) as i32;
        *o = (if x < 0 { -q } else { q }) as i8;
    }
    base.mul(Dy::from_u32(am)).shl(k as i32).mul(inv127)
}

/// Symmetric per-row int16 quantization (GEMM activations, W8A16):
/// q = round(32767 * a / am) with a, am = |t|, max|t| rounded to <= 2^16 first.
pub fn row_quant16(t: &[i32], base: Dy, inv32767: Dy, out: &mut [i16]) -> Dy {
    let amax = t.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    if amax == 0 {
        out.iter_mut().for_each(|o| *o = 0);
        return Dy::ZERO;
    }
    let k = bitlen32(amax).saturating_sub(16);
    let am = rsr32(amax, k);
    for (o, &x) in out.iter_mut().zip(t) {
        let a = rsr32(x.unsigned_abs(), k);
        let q = ((65534 * a + am) / (2 * am)) as i32;
        *o = (if x < 0 { -q } else { q }) as i16;
    }
    base.mul(Dy::from_u32(am)).shl(k as i32).mul(inv32767)
}

/// Shift so that max |x| <= 2^bits; returns the shift.
#[inline]
pub fn fit_shift(amax: u32, bits: u32) -> u32 {
    bitlen32(amax).saturating_sub(bits)
}

pub struct RowConsts {
    pub inv127: Dy,
    pub inv32767: Dy,
    pub inv_hidden: Dy,
    pub eps: Dy,
}

/// RMSNorm (with integer gamma) followed by per-row int8 quantization.
/// `r`: residual (unit 2^-FR); `g`: gamma ints (|g| < 2^15) with scale `sg`.
/// The 1/rms factor only enters the returned scale.
pub fn rmsnorm_quant(r: &[i32], g: &[i32], sg: Dy, c: &RowConsts, tmp: &mut [i32], out: &mut [i16]) -> Dy {
    let amax = r.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    if amax == 0 {
        out.iter_mut().for_each(|o| *o = 0);
        return Dy::ZERO;
    }
    let k1 = fit_shift(amax, 15);
    let mut ss: u64 = 0;
    for i in 0..r.len() {
        let a = srs32(r[i], k1);
        ss += (a as i64 * a as i64) as u64;
        tmp[i] = a * g[i];
    }
    // mean square = ss * 2^(2 k1 - 2 FR) / hidden ; + eps
    let ms = Dy::from_u64(ss).mul(c.inv_hidden).shl(2 * k1 as i32 - 2 * FR).add(c.eps);
    let base = sg.mul(ms.rsqrt()).shl(k1 as i32 - FR);
    row_quant16(tmp, base, c.inv32767, out)
}

/// SiLU from the LUT (input/output Q16, LUT step 2^-6 on [-16, 16]).
#[inline]
pub fn silu_q16(g: i32, lut: &[i32]) -> i32 {
    const LIM: i32 = 16 << 16;
    if g >= LIM {
        return g;
    }
    if g <= -LIM {
        return 0;
    }
    let u = (g + LIM) as u32;
    let idx = (u >> 10) as usize;
    let fr = (u & 1023) as i32;
    let a = lut[idx];
    let b = lut[idx + 1];
    a + (((b - a) * fr) >> 10)
}

/// silu(gate) * up, then per-row int8 quantization. gate/up are Q16.
pub fn swiglu_quant(gate: &[i32], up: &[i32], lut: &[i32], inv32767: Dy, tmp: &mut [i32], out: &mut [i16]) -> Dy {
    let mut amax_s = 0u32;
    let mut amax_u = 0u32;
    for i in 0..gate.len() {
        let s = silu_q16(gate[i], lut);
        tmp[i] = s;
        amax_s = amax_s.max(s.unsigned_abs());
        amax_u = amax_u.max(up[i].unsigned_abs());
    }
    let ks = fit_shift(amax_s, 15);
    let ku = fit_shift(amax_u, 15);
    for i in 0..gate.len() {
        tmp[i] = srs32(tmp[i], ks) * srs32(up[i], ku);
    }
    let base = Dy::from_u32(1).shl(ks as i32 + ku as i32 - 2 * FX);
    row_quant16(tmp, base, inv32767, out)
}

/// One 64-wide head vector (Q16): optional RoPE with a Q15 (cos, sin) row, then int8 quant.
pub fn head_quant(x: &[i32], rope: Option<&[i32]>, inv127: Dy, out: &mut [i8]) -> Dy {
    let amax = x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let mut t = [0i32; 64];
    match rope {
        None => {
            t.copy_from_slice(x);
            row_quant(&t, Dy::from_u32(1).shl(-FX), inv127, out)
        }
        Some(cs) => {
            let k = fit_shift(amax, 15);
            let mut a = [0i32; 64];
            for i in 0..64 {
                a[i] = srs32(x[i], k);
            }
            for i in 0..32 {
                let (c, s) = (cs[2 * i], cs[2 * i + 1]);
                t[i] = a[i] * c - a[i + 32] * s;
                t[i + 32] = a[i + 32] * c + a[i] * s;
            }
            row_quant(&t, Dy::from_u32(1).shl(k as i32 - FX - 15), inv127, out)
        }
    }
}

/// exp2 for attention: d = (max - score) >= 0 in Q10 log2 units -> weight Q16.
#[inline]
pub fn att_exp2(d: u32, lut: &[u32]) -> u32 {
    let ip = d >> 10;
    if ip >= 32 { 0 } else { lut[(d & 1023) as usize] >> ip }
}

/// exp2 for the vocab softmax: d >= 0 in Q16 log2 units -> Q30.
#[inline]
pub fn voc_exp2(d: u32, lut: &[u32]) -> u32 {
    let ip = d >> 16;
    if ip >= 32 { 0 } else { lut[((d >> 4) & 4095) as usize] >> ip }
}

/// log2(s) - 30 in Q16 for s >= 1 (s is a sum of Q30 weights).
pub fn log2_q16_minus30(s: u64, lut: &[i32]) -> i32 {
    let n = 63 - s.leading_zeros(); // s >= 1
    let m = s << (63 - n); // top bit set
    let idx = ((m >> 51) & 4095) as usize;
    let fr = ((m >> 35) & 0xffff) as i64;
    let a = lut[idx] as i64;
    let b = lut[idx + 1] as i64;
    let l = a + (((b - a) * fr) >> 16);
    ((n as i32 - 30) << 16) + l as i32
}

/// In-place log-softmax of Q16 log2 logits -> Q16 log2 probabilities.
pub fn log_softmax_q16(l: &mut [i32], exp_lut: &[u32], log_lut: &[i32]) {
    let lmax = *l.iter().max().unwrap();
    let mut s: u64 = 0;
    for &x in l.iter() {
        s += voc_exp2(lmax.wrapping_sub(x) as u32, exp_lut) as u64;
    }
    let ls = log2_q16_minus30(s, log_lut);
    for x in l.iter_mut() {
        *x = x.wrapping_sub(lmax).wrapping_sub(ls);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dy_basic() {
        let a = Dy::from_f64(3.0);
        assert!((a.to_f64() - 3.0).abs() < 1e-9);
        let r = Dy::from_f64(4.0).rsqrt();
        assert!((r.to_f64() - 0.5).abs() < 1e-8, "{}", r.to_f64());
        let r = Dy::from_f64(1e-5).rsqrt();
        assert!((r.to_f64() / (1.0 / 1e-5f64.sqrt()) - 1.0).abs() < 1e-8);
        let r = Dy::from_f64(7.0).recip();
        assert!((r.to_f64() * 7.0 - 1.0).abs() < 1e-8);
        assert_eq!(apply(-5, Dy::from_f64(0.5), 0), -3);
        assert_eq!(apply(5, Dy::from_f64(0.5), 0), 3);
        assert_eq!(apply64(-(1i64 << 40), Dy::from_f64(1.0), -20), -(1 << 20));
        let s = Dy::from_f64(1.5).add(Dy::from_f64(0.25));
        assert!((s.to_f64() - 1.75).abs() < 1e-9);
    }
}

/// Exact split of an int16 activation into two signed int8 halves for int8 dot-product hardware:
/// x = 256*hi + lo + 128, hi = x >> 8, lo = (x & 255) - 128 (both in [-128, 127]).
/// sum_k w*x = 256*sum(w*hi) + sum(w*lo) + 128*sum(w).
#[inline]
pub fn split16(x: i16) -> (i8, i8) {
    ((x >> 8) as i8, ((x as u16 & 255) as i32 - 128) as i8)
}

/// Score accumulator of a query against an attention-sink key stored *unrotated* (int8):
/// the key is rotated at query time to its effective position (Q15 table row `cs`) in i32,
/// rounded to Q7 extra bits (|k'| < 2^15), then dotted with q. Result unit: qs * ks * 2^-7.
pub fn sink_score_acc(q: &[i8], k: &[i8], cs: &[i32]) -> i32 {
    let mut acc = 0i32;
    for i in 0..32 {
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        let (a, b) = (k[i] as i32, k[i + 32] as i32);
        let k0 = srs32(a * c - b * s, 8);
        let k1 = srs32(b * c + a * s, 8);
        acc += q[i] as i32 * k0 + q[i + 32] as i32 * k1;
    }
    acc
}
