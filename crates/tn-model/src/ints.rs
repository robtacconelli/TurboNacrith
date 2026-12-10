//! Integer numerics primitives: the bit-exact definition shared by all backends.
//!
//! This file, with the forward pass in crates/tn-cpu/src/lib.rs, is the normative definition of
//! numerics-1; docs/NUMERICS.md, section "numerics-1 (frozen)", writes it out.
//! Rules:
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

/// Round |v| / 2^k where v = (neg ? -x : x), so that the signed result is rounded half up
/// (toward +inf): half up on the magnitude for v >= 0, half down for v < 0.
#[inline(always)]
pub fn rnd_mag(x: u64, k: u32, neg: bool) -> u64 {
    if k == 0 {
        return x;
    }
    if k >= 65 {
        return 0;
    }
    let (q, rem) = if k == 64 { (0, x) } else { (x >> k, x & ((1u64 << k) - 1)) };
    let half = 1u64 << (k - 1);
    q + (if neg { rem > half } else { rem >= half }) as u64
}

/// rnd(sign * mag * d * 2^f) (round half up), saturated to +-(2^31-1). mag <= 2^31.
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
        rnd_mag(p, s as u32, neg)
    };
    let r = r.min(I32_SAT as u64) as i32;
    if neg { -r } else { r }
}

/// rnd(acc * d * 2^f) for an i32 accumulator.
#[inline(always)]
pub fn apply(acc: i32, d: Dy, f: i32) -> i32 {
    apply_mag(acc < 0, acc.unsigned_abs(), d, f)
}

/// Same for an exact 64-bit accumulator. Pinned order: if |acc| >= 2^31 it is first rounded
/// (same signed half-up rule) to 31 bits by a shift `sh`, which is moved into the exponent.
#[inline(always)]
pub fn apply64(acc: i64, d: Dy, f: i32) -> i32 {
    let neg = acc < 0;
    let mag = acc.unsigned_abs();
    if mag >> 31 == 0 {
        return apply_mag(neg, mag as u32, d, f);
    }
    let sh = 33 - mag.leading_zeros(); // mag >> sh < 2^31
    let m32 = rnd_mag(mag, sh, neg) as u32; // <= 2^31
    apply_mag(neg, m32, d.shl(sh as i32), f)
}

// ---------------------------------------------------------------------------
// numerics-1 constants (docs/NUMERICS.md)
// ---------------------------------------------------------------------------

/// Residual stream grid: X / 2^12 (R).
pub const FR: i32 = 12;
/// Linear outputs q/k/v/gate/up and attention output: Q.16 (F).
pub const FX: i32 = 16;
/// Attention scores Q.12 (Z), natural-log units.
pub const FS: i32 = 12;
/// Logits Q.16, natural-log units.
pub const FL: i32 = 16;
/// RMSNorm gamma grid Q.12 (G).
pub const FG: i32 = 12;
/// RoPE table grid Q.14.
pub const FROPE: u32 = 14;
/// Residual clamp after every add.
pub const RES_LIM: i64 = 1 << 27;
/// round(1e-5 * 2^(2R))
pub const EPS_INT: u64 = 168;
/// round(log2(e) * 2^16)
pub const L2E_Q16: u64 = 94548;
/// CDF total 2^24 (min count 1)
pub const CDF_TOTAL: u64 = 1 << 24;

/// Round a positive f64 to a 24-bit mantissa (half up), returned as a Dy. Load time only.
pub fn fx24(v: f64) -> Dy {
    if v == 0.0 {
        return Dy::ZERO;
    }
    let d = Dy::from_f64(v); // exact top 32 bits (truncated) ...
    // ... but rounding must use the exact value: redo from the f64 bits.
    let b = v.to_bits();
    let ex = ((b >> 52) & 0x7ff) as i32;
    assert!(ex != 0, "subnormal scale");
    let mant = (b & ((1 << 52) - 1)) | (1 << 52); // 53 bits
    let m24 = (mant + (1 << 28)) >> 29; // 24 bits, may become 2^24
    let (m24, e) = if m24 == 1 << 24 { (1 << 23, ex - 1075 + 30) } else { (m24, ex - 1075 + 29) };
    let r = Dy { m: (m24 as u32) << 8, e: e - 8 };
    debug_assert!((r.to_f64() / d.to_f64() - 1.0).abs() < 1e-6);
    r
}

/// 1/127 truncated to a 32-bit mantissa: floor(2^38 / 127) * 2^-38 (the int8 row scale factor).
pub const INV127: Dy = Dy { m: 0x8102_0408, e: -38 };
/// 1/32767 truncated to a 32-bit mantissa: floor(2^46 / 32767) * 2^-46 (the int16 row scale factor).
pub const INV32767: Dy = Dy { m: 0x8001_0002, e: -46 };

pub fn inv127() -> Dy {
    INV127
}
pub fn inv32767() -> Dy {
    INV32767
}

/// Residual add with the clamp to +-2^27.
#[inline(always)]
pub fn res_add(a: i32, b: i32) -> i32 {
    (a as i64 + b as i64).clamp(-RES_LIM, RES_LIM) as i32
}

#[inline(always)]
pub fn bitlen64(x: u64) -> u32 {
    64 - x.leading_zeros()
}

/// Exact floor(sqrt(x)).
pub fn isqrt64(x: u64) -> u32 {
    let mut r: u64 = 0;
    let mut rem = x;
    let mut bit: u64 = 1 << 62;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if rem >= r + bit {
            rem -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    r as u32
}

/// Quantization of one element: sign * floor((qmax2 * a + am - [neg]) / (2 am)), i.e.
/// rnd(v * qmax / am) rounded half up, with a = |v| and am already reduced by the row shift.
#[inline(always)]
pub fn qdiv(a: u32, am: u32, qmax2: u32, neg: bool) -> i32 {
    let q = ((qmax2 as u64 * a as u64 + am as u64 - neg as u64) / (2 * am as u64)) as i32;
    if neg { -q } else { q }
}

/// Row quantization parameters: (am, k) with am = rsr(amax, k) < 2^bits (+1).
#[inline(always)]
pub fn row_shift(amax: u64, bits: u32) -> (u32, u32) {
    let k = bitlen64(amax).saturating_sub(bits);
    (rsr64(amax, k) as u32, k)
}

/// Scale of a quantized row: base * am * 2^k * inv (Dy ops in this order).
#[inline(always)]
pub fn row_scale(base: Dy, am: u32, k: u32, inv: Dy) -> Dy {
    if am == 0 {
        return Dy::ZERO;
    }
    base.mul(Dy::from_u32(am)).shl(k as i32).mul(inv)
}

/// Symmetric dynamic int16 quantization of an i64 row (values reduced to 16 bits first).
/// Returns (am, k); am == 0 for an all-zero row.
pub fn quant16(t: &[i64], out: &mut [i16]) -> (u32, u32) {
    let amax = t.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    if amax == 0 {
        out.iter_mut().for_each(|o| *o = 0);
        return (0, 0);
    }
    let (am, k) = row_shift(amax, 16);
    for (o, &x) in out.iter_mut().zip(t) {
        *o = qdiv(rsr64(x.unsigned_abs(), k) as u32, am, 65534, x < 0) as i16;
    }
    (am, k)
}

/// Symmetric dynamic int8 quantization of an i32 row (values reduced to 24 bits first).
pub fn quant8(t: &[i32], out: &mut [i8]) -> (u32, u32) {
    let amax = t.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0) as u64;
    if amax == 0 {
        out.iter_mut().for_each(|o| *o = 0);
        return (0, 0);
    }
    let (am, k) = row_shift(amax, 24);
    for (o, &x) in out.iter_mut().zip(t) {
        *o = qdiv(rsr64(x.unsigned_abs() as u64, k) as u32, am, 254, x < 0) as i8;
    }
    (am, k)
}

/// Same as `quant16` for an i32 row (used for 16-bit attention Q/K).
pub fn quant16_i32(t: &[i32], out: &mut [i16]) -> (u32, u32) {
    let w: Vec<i64> = t.iter().map(|&x| x as i64).collect();
    quant16(&w, out)
}

pub struct RowConsts {
    pub inv127: Dy,
    pub inv32767: Dy,
}

/// RMSNorm folded into the int16 quantization of the next linear input.
/// x: residual (Q.12), g: gamma (Q.12). Returns the token scale.
/// ss = sum x^2 (u64), rms = isqrt(ss / n + 168), Y = x * g (i64), q = quant16(Y),
/// scale = recip(rms) * 2^-12 * am * 2^k * inv32767.
pub fn rmsnorm_quant(x: &[i32], g: &[i32], c: &RowConsts, tmp: &mut [i64], out: &mut [i16]) -> Dy {
    let mut ss: u64 = 0;
    for i in 0..x.len() {
        ss += (x[i] as i64 * x[i] as i64) as u64;
        tmp[i] = x[i] as i64 * g[i] as i64;
    }
    let rms = isqrt64(ss / x.len() as u64 + EPS_INT);
    let (am, k) = quant16(tmp, out);
    row_scale(Dy::from_u32(rms).recip().shl(-FG), am, k, c.inv32767)
}

/// RoPE on the Q.16 grid with a Q.14 (cos, sin) row: rnd_shift(a*c -+ b*s, 14), saturated.
#[inline(always)]
pub fn rope_pair(a: i32, b: i32, c: i32, s: i32) -> (i32, i32) {
    let h = 1i64 << (FROPE - 1);
    let sat = |v: i64| v.clamp(-(I32_SAT as i64), I32_SAT as i64) as i32;
    let r0 = (a as i64 * c as i64 - b as i64 * s as i64 + h) >> FROPE;
    let r1 = (b as i64 * c as i64 + a as i64 * s as i64 + h) >> FROPE;
    (sat(r0), sat(r1))
}

pub fn rope64(x: &[i32], cs: &[i32], t: &mut [i32; 64]) {
    for i in 0..32 {
        let (r0, r1) = rope_pair(x[i], x[i + 32], cs[2 * i], cs[2 * i + 1]);
        t[i] = r0;
        t[i + 32] = r1;
    }
}

/// Attention Q or K head vector (Q.16): RoPE then int8 quantization. Returns the scale.
pub fn head_quant8(x: &[i32], cs: &[i32], inv127: Dy, out: &mut [i8]) -> Dy {
    let mut t = [0i32; 64];
    rope64(x, cs, &mut t);
    let (am, k) = quant8(&t, out);
    row_scale(Dy::from_u32(1).shl(-FX), am, k, inv127)
}

/// 16-bit attention variant: RoPE then int16 quantization.
pub fn head_quant16(x: &[i32], cs: &[i32], inv32767: Dy, out: &mut [i16]) -> Dy {
    let mut t = [0i32; 64];
    rope64(x, cs, &mut t);
    let (am, k) = quant16_i32(&t, out);
    row_scale(Dy::from_u32(1).shl(-FX), am, k, inv32767)
}

/// V with a static per-channel scale: clamp(rnd(x * inv), -qmax, qmax).
#[inline(always)]
pub fn v_quant(x: i32, inv: Dy, qmax: i32) -> i32 {
    apply(x, inv, 0).clamp(-qmax, qmax)
}

/// Unnormalized attention weight from d = max(S) - S (Q.12 natural-log units):
/// t = d * L2E >> 18 (units 2^-10 of log2), e = LUT[t & 1023] >> (t >> 10); 0 for d >= 2^24.
#[inline(always)]
pub fn att_weight(d: u32, lut: &[u32]) -> u32 {
    if d >= 1 << 24 {
        return 0;
    }
    let t = ((d as u64 * L2E_Q16) >> 18) as u32;
    let ip = t >> 10;
    if ip >= 17 { 0 } else { lut[(t & 1023) as usize] >> ip }
}

/// Attention probability with `pb` bits: floor((e * 2^pb + floor(sum / 2)) / sum).
#[inline(always)]
pub fn att_prob(e: u32, sum: u32, pb: u32) -> u32 {
    ((((e as u64) << pb) + (sum / 2) as u64) / sum as u64) as u32
}

/// SiLU from the LUT (Q.16 in and out, step 1/64 on [-16, 16], linear interpolation).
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
    a + (((b - a) * fr + 512) >> 10)
}

/// H = silu(gate) * up (i64, Q.32), then int16 quantization; returns the token scale.
pub fn swiglu_quant(gate: &[i32], up: &[i32], lut: &[i32], inv32767: Dy, tmp: &mut [i64], out: &mut [i16]) -> Dy {
    for i in 0..gate.len() {
        tmp[i] = silu_q16(gate[i], lut) as i64 * up[i] as i64;
    }
    let (am, k) = quant16(tmp, out);
    row_scale(Dy::from_u32(1).shl(-2 * FX), am, k, inv32767)
}

/// Attention output (Q.16) quantized to int16 for o_proj; returns the token scale.
pub fn att_out_quant(t: &[i32], inv32767: Dy, out: &mut [i16]) -> Dy {
    let w: Vec<i64> = t.iter().map(|&x| x as i64).collect();
    let (am, k) = quant16(&w, out);
    row_scale(Dy::from_u32(1).shl(-FX), am, k, inv32767)
}

/// Final softmax to the coded CDF: counts with total 2^24, min 1, remainder to the first token
/// with the largest count.
/// l: logits Q.16 (natural-log units); lut: round(2^30 * 2^(-i/4096)).
pub fn cdf_counts(l: &[i32], lut: &[u32], out: &mut [u32]) {
    let mx = *l.iter().max().unwrap() as i64;
    let mut sum: u64 = 0;
    for (o, &x) in out.iter_mut().zip(l) {
        let d = (mx - x as i64) as u64; // < 2^32
        let t = (d * L2E_Q16) >> 20;
        let ip = t >> 12;
        let e = if ip >= 31 { 0 } else { lut[(t & 4095) as usize] >> ip };
        *o = e;
        sum += e as u64;
    }
    let free = CDF_TOTAL - l.len() as u64;
    let mut tot: u64 = 0;
    let mut best = 0usize;
    for i in 0..out.len() {
        let c = (out[i] as u64 * free / sum) as u32 + 1;
        out[i] = c;
        tot += c as u64;
        if c > out[best] {
            best = i;
        }
    }
    out[best] += (CDF_TOTAL - tot) as u32;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basics() {
        let r = Dy::from_f64(4.0).rsqrt();
        assert!((r.to_f64() - 0.5).abs() < 1e-8, "{}", r.to_f64());
        let r = Dy::from_f64(7.0).recip();
        assert!((r.to_f64() * 7.0 - 1.0).abs() < 1e-8);
        // half up for both signs
        assert_eq!(apply(-5, Dy::from_f64(0.5), 0), -2);
        assert_eq!(apply(5, Dy::from_f64(0.5), 0), 3);
        assert_eq!(apply(-7, Dy::from_f64(0.5), 0), -3);
        assert_eq!(apply64(-(1i64 << 40), Dy::from_f64(1.0), -20), -(1 << 20));
        assert_eq!(isqrt64(u64::MAX), u32::MAX);
        assert_eq!(isqrt64(168), 12);
        for x in [0u64, 1, 2, 3, 4, 99, 1 << 40, (1 << 52) + 12345] {
            let r = isqrt64(x) as u64;
            assert!(r * r <= x && (r + 1) * (r + 1) > x);
        }
        let f = fx24(1.0 / 127.0);
        assert!((f.to_f64() * 127.0 - 1.0).abs() < 1e-7);
        assert_eq!(f.m & 0xff, 0);
        assert_eq!(qdiv(1, 2, 254, false), 64); // 63.5 -> 64
        assert_eq!(qdiv(1, 2, 254, true), -63); // -63.5 -> -63
    }
    #[test]
    fn row_scale_constants() {
        // the literals are what the earlier load-time computation gave: the f64 quotient,
        // truncated to 32 bits
        assert_eq!(INV127, Dy::from_f64(1.0 / 127.0));
        assert_eq!(INV32767, Dy::from_f64(1.0 / 32767.0));
        // and they are floor(2^-e / q), the exact truncation of 1/q
        assert_eq!(INV127.m as u64, (1u64 << 38) / 127);
        assert_eq!(INV32767.m as u64, (1u64 << 46) / 32767);
    }
    #[test]
    fn cdf() {
        let lut: Vec<u32> = (0..4096).map(|i| (1073741824.0 * 2f64.powf(-(i as f64) / 4096.0)).round() as u32).collect();
        let l = vec![0, 65536, -1 << 30, 65536, 12345];
        let mut c = vec![0u32; 5];
        cdf_counts(&l, &lut, &mut c);
        assert_eq!(c.iter().map(|&x| x as u64).sum::<u64>(), CDF_TOTAL);
        assert!(c.iter().all(|&x| x >= 1));
        assert!(c[1] > c[3]); // remainder to the first largest count
    }
}

/// Exact split of an int16 activation into two signed int8 halves for int8 dot-product hardware:
/// x = 256*hi + lo + 128, hi = x >> 8, lo = (x & 255) - 128 (both in [-128, 127]).
/// sum_k w*x = 256*sum(w*hi) + sum(w*lo) + 128*sum(w).
#[inline]
pub fn split16(x: i16) -> (i8, i8) {
    ((x >> 8) as i8, ((x as u16 & 255) as i32 - 128) as i8)
}

/// What the arithmetic coder needs from one predicted distribution.
/// `Encode(token)`: the interval of a known token; `Decode(target)`: the token whose interval
/// contains `target` (< 2^24), and its interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdfQuery {
    Encode(u32),
    Decode(u32),
}

/// Answer to a `CdfQuery`: token and its CDF interval [lo, hi) out of 2^24.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct CdfAnswer {
    pub token: u32,
    pub lo: u32,
    pub hi: u32,
}

/// Reference answer (host): counts from `cdf_counts`, intervals in token order.
pub fn cdf_query(l: &[i32], lut: &[u32], q: CdfQuery, scratch: &mut Vec<u32>) -> CdfAnswer {
    scratch.resize(l.len(), 0);
    cdf_counts(l, lut, scratch);
    let mut lo: u32 = 0;
    match q {
        CdfQuery::Encode(t) => {
            let t = t as usize;
            for &c in &scratch[..t] {
                lo += c;
            }
            CdfAnswer { token: t as u32, lo, hi: lo + scratch[t] }
        }
        CdfQuery::Decode(target) => {
            for (i, &c) in scratch.iter().enumerate() {
                if target < lo + c {
                    return CdfAnswer { token: i as u32, lo, hi: lo + c };
                }
                lo += c;
            }
            panic!("CDF target {target} out of range");
        }
    }
}
