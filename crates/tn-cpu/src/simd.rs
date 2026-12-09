//! Vector kernels for attention with runtime dispatch. The portable versions are the reference;
//! the AVX2 versions (x86_64, detected at run time) give identical integers.
//!
//! Layout: every kernel is a public function that picks an implementation and a portable
//! `*_ref` function (or inline loop) that is the definition. The x86_64 implementations live
//! in `mod x86`. An aarch64 NEON version sits beside it as `mod neon` behind
//! `cfg(target_arch = "aarch64")`, with one more `if vec { return neon::... }` in each public
//! function (NEON is always present on aarch64, so no run-time test). The 64-bit lane kernels
//! (`scores`, `probs`) map to two lanes per step: `vmull_u32` for the u32 x u32 products,
//! `vshlq_u64` with negative counts for the variable right shifts, `vcvtq_f64_u64` for the
//! quotient estimate. A new implementation is accepted when `cargo test -p tn-cpu` and
//! `tn check forward` give the reference results on that machine.
//!
//! The per-score work of attention (`scores`, `weights`, `probs`): for each key, the scale
//! product and rounding of the raw Q.K sum, the exp-table weight, and the probability.

use tn_model::ints::{self, Dy};

/// One attention key: quantized K (64 values), its scale, and V (64 values). Values are i8
/// (int8 attention) or native-endian i16 (int16 attention, `wide`).
#[derive(Clone, Copy)]
pub struct KeyPtr {
    pub k: *const u8,
    pub ks: Dy,
    pub v: *const u8,
}

/// Element i of a 64-value vector of width 1 (i8) or 2 (i16).
#[inline(always)]
unsafe fn el(p: *const u8, i: usize, wide: bool) -> i32 {
    if wide { (p as *const i16).add(i).read_unaligned() as i32 } else { *(p as *const i8).add(i) as i32 }
}
unsafe impl Send for KeyPtr {}
unsafe impl Sync for KeyPtr {}

fn avx2() -> bool {
    crate::gemm::have_avx2()
}

/// `vec`: use the vector kernel when the CPU has one (false = portable reference).
/// raw[h * nk + j] = sum_i q[h][i] k_j[i] (exact). `wide`: int16 values (pairs summed in i64).
pub fn qk_raw(q: &[i16], g: usize, keys: &[KeyPtr], wide: bool, raw: &mut [i64], vec: bool) {
    #[cfg(target_arch = "x86_64")]
    if vec && g == 3 && avx2() {
        unsafe { if wide { x86::qk3::<true>(q, keys, raw) } else { x86::qk3::<false>(q, keys, raw) } };
        return;
    }
    let nk = keys.len();
    for (j, kp) in keys.iter().enumerate() {
        let k: [i32; 64] = std::array::from_fn(|i| unsafe { el(kp.k, i, wide) });
        for h in 0..g {
            let qh = &q[h * 64..h * 64 + 64];
            raw[h * nk + j] = if !wide {
                let mut s = [0i32; 16];
                for i in 0..64 {
                    s[i % 16] += qh[i] as i32 * k[i];
                }
                s.iter().sum::<i32>() as i64
            } else {
                let mut s = [0i64; 8];
                for i in 0..32 {
                    s[i % 8] += (qh[2 * i] as i32 * k[2 * i] + qh[2 * i + 1] as i32 * k[2 * i + 1]) as i64;
                }
                s.iter().sum()
            };
        }
    }
}

/// acc[h][c] = sum_j p[h * nk + j] v_j[c] in i32 (the caller guarantees no overflow).
pub fn pv(p: &[i32], g: usize, keys: &[KeyPtr], wide: bool, acc: &mut [[i32; 64]], vec: bool) {
    #[cfg(target_arch = "x86_64")]
    if vec && g == 3 && avx2() {
        unsafe { if wide { x86::pv3::<true>(p, keys, acc) } else { x86::pv3::<false>(p, keys, acc) } };
        return;
    }
    let nk = keys.len();
    for (j, kp) in keys.iter().enumerate() {
        let v: [i32; 64] = std::array::from_fn(|i| unsafe { el(kp.v, i, wide) });
        for h in 0..g {
            let pj = p[h * nk + j];
            if pj == 0 {
                continue;
            }
            for c in 0..64 {
                acc[h][c] += pj * v[c];
            }
        }
    }
}

/// Scores of one query head over nk keys: sc[j] = apply64(raw[j], qs * (ksm[j], kse[j]), f),
/// with the key scales given as two arrays (mantissas, exponents). Returns the maximum.
/// `wide`: int16 attention (|raw| can exceed 2^31).
#[allow(clippy::too_many_arguments)]
pub fn scores(raw: &[i64], qs: Dy, ksm: &[u32], kse: &[i32], f: i32, wide: bool, sc: &mut [i32], vec: bool) -> i32 {
    let nk = raw.len();
    assert!(ksm.len() >= nk && kse.len() >= nk && sc.len() >= nk);
    #[cfg(target_arch = "x86_64")]
    if vec && avx2() {
        return unsafe { if wide { x86::scores::<true>(raw, qs, ksm, kse, f, sc) } else { x86::scores::<false>(raw, qs, ksm, kse, f, sc) } };
    }
    let _ = (wide, vec);
    scores_ref(raw, qs, ksm, kse, f, sc)
}

/// Portable reference of `scores` (the definition: ints::apply64 on the truncating Dy product).
#[inline(always)]
pub fn scores_ref(raw: &[i64], qs: Dy, ksm: &[u32], kse: &[i32], f: i32, sc: &mut [i32]) -> i32 {
    let mut mx = i32::MIN;
    for j in 0..raw.len() {
        let s = ints::apply64(raw[j], qs.mul(Dy { m: ksm[j], e: kse[j] }), f);
        sc[j] = s;
        mx = mx.max(s);
    }
    mx
}

/// Softmax weights in place: sc[j] = att_weight(mx - sc[j]) (`mx` = maximum of the whole row,
/// which may span several calls). Returns the sum of the weights written.
pub fn weights(sc: &mut [i32], mx: i32, lut: &[u32], vec: bool) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if vec && avx2() && lut.len() >= 1024 {
        return unsafe { x86::weights(sc, mx, lut) };
    }
    let _ = vec;
    weights_ref(sc, mx, lut)
}

/// Portable reference of `weights`.
#[inline(always)]
pub fn weights_ref(sc: &mut [i32], mx: i32, lut: &[u32]) -> u32 {
    let mut sum = 0u32;
    for x in sc.iter_mut() {
        let e = ints::att_weight(mx.wrapping_sub(*x) as u32, lut);
        sum += e;
        *x = e as i32;
    }
    sum
}

/// = ints::att_prob(e, d, pb) (floor((e 2^pb + floor(d/2)) / d)) via an f64 quotient estimate
/// and an exact integer fix-up (numerator < 2^34 and the estimate is within 1 of the quotient).
#[inline(always)]
pub fn att_prob_fast(e: u32, d: u64, inv: f64, pb: u32) -> u32 {
    let n = ((e as u64) << pb) + d / 2;
    let mut q = (n as f64 * inv) as u64;
    if q * d > n {
        q -= 1;
    } else if (q + 1) * d <= n {
        q += 1;
    }
    q as u32
}

/// Probabilities in place: sc[j] = att_prob(sc[j], sum, pb), for weights sc[j] <= sum < 2^28
/// and pb <= 16 (sum = the sum of the whole row, so every weight is at most sum).
pub fn probs(sc: &mut [i32], sum: u32, pb: u32, vec: bool) {
    #[cfg(target_arch = "x86_64")]
    if vec && avx2() && pb <= 16 && sum < (1 << 28) {
        unsafe { x86::probs(sc, sum, pb) };
        return;
    }
    let _ = vec;
    probs_ref(sc, sum, pb)
}

/// Portable version of `probs` (bit-identical to ints::att_prob, see `att_prob_fast`).
#[inline(always)]
pub fn probs_ref(sc: &mut [i32], sum: u32, pb: u32) {
    let d = sum as u64;
    let inv = 1.0 / d as f64;
    for x in sc.iter_mut() {
        *x = att_prob_fast(*x as u32, d, inv, pb) as i32;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::KeyPtr;
    use std::arch::x86_64::*;
    use tn_model::ints::{self, Dy};

    #[inline(always)]
    unsafe fn hsum32(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }

    #[inline(always)]
    unsafe fn wide64(v: __m256i) -> __m256i {
        _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)))
    }

    #[inline(always)]
    unsafe fn hsum64(v: __m256i) -> i64 {
        let s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn qk3<const WIDE: bool>(q: &[i16], keys: &[KeyPtr], raw: &mut [i64]) {
        let wide = WIDE;
        let nk = keys.len();
        let qp = q.as_ptr() as *const __m256i;
        let qv: [__m256i; 12] = std::array::from_fn(|i| _mm256_loadu_si256(qp.add(i)));
        for (j, kp) in keys.iter().enumerate() {
            let (k0, k1, k2, k3) = if WIDE {
                let k = kp.k as *const __m256i;
                (_mm256_loadu_si256(k), _mm256_loadu_si256(k.add(1)), _mm256_loadu_si256(k.add(2)), _mm256_loadu_si256(k.add(3)))
            } else {
                let k = kp.k as *const __m128i;
                (
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(k)),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(k.add(1))),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(k.add(2))),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(k.add(3))),
                )
            };
            for h in 0..3 {
                let m0 = _mm256_madd_epi16(qv[4 * h], k0);
                let m1 = _mm256_madd_epi16(qv[4 * h + 1], k1);
                let m2 = _mm256_madd_epi16(qv[4 * h + 2], k2);
                let m3 = _mm256_madd_epi16(qv[4 * h + 3], k3);
                raw[h * nk + j] = if !wide {
                    // int8 values: every partial sum < 2^20
                    hsum32(_mm256_add_epi32(_mm256_add_epi32(m0, m1), _mm256_add_epi32(m2, m3))) as i64
                } else {
                    // int16 values: each madd lane < 2^31, summed in i64
                    hsum64(_mm256_add_epi64(_mm256_add_epi64(wide64(m0), wide64(m1)), _mm256_add_epi64(wide64(m2), wide64(m3))))
                };
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn pv3<const WIDE: bool>(p: &[i32], keys: &[KeyPtr], acc: &mut [[i32; 64]]) {
        let nk = keys.len();
        for half in 0..2 {
            let mut a = [_mm256_setzero_si256(); 12];
            for (j, kp) in keys.iter().enumerate() {
                let (p0, p1, p2) = (p[j], p[nk + j], p[2 * nk + j]);
                if (p0 | p1 | p2) == 0 {
                    continue;
                }
                let v: [__m256i; 4] = if WIDE {
                    let vp = (kp.v as *const i16).add(half * 32) as *const __m128i;
                    std::array::from_fn(|i| _mm256_cvtepi16_epi32(_mm_loadu_si128(vp.add(i))))
                } else {
                    let vp = kp.v.add(half * 32);
                    std::array::from_fn(|i| _mm256_cvtepi8_epi32(_mm_loadl_epi64(vp.add(8 * i) as *const __m128i)))
                };
                for (h, ph) in [p0, p1, p2].into_iter().enumerate() {
                    let pb = _mm256_set1_epi32(ph);
                    for i in 0..4 {
                        a[4 * h + i] = _mm256_add_epi32(a[4 * h + i], _mm256_mullo_epi32(v[i], pb));
                    }
                }
            }
            for h in 0..3 {
                for i in 0..4 {
                    let o = acc[h].as_mut_ptr().add(half * 32 + i * 8) as *mut __m256i;
                    _mm256_storeu_si256(o, _mm256_add_epi32(_mm256_loadu_si256(o), a[4 * h + i]));
                }
            }
        }
    }
    /// Low 32 bits of the four 64-bit lanes.
    #[inline(always)]
    unsafe fn narrow(v: __m256i) -> __m128i {
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)))
    }

    /// = super::scores_ref, four keys per step in 64-bit lanes. Every step of ints::Dy::mul,
    /// ints::apply64 and ints::apply_mag is evaluated exactly for the usual case (a rounding
    /// right shift by 1..=63 bits of a product below 2^63 + 2^32); a group of four keys with
    /// any other case (left shift, shift of 64 or more, |raw| beyond the stated range) is
    /// computed by the reference code, so the result is the same for all inputs.
    #[target_feature(enable = "avx2")]
    pub unsafe fn scores<const WIDE: bool>(raw: &[i64], qs: Dy, ksm: &[u32], kse: &[i32], f: i32, sc: &mut [i32]) -> i32 {
        let n = raw.len();
        let n4 = n & !3;
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi64x(1);
        let c31 = _mm256_set1_epi64x(31);
        let c63 = _mm256_set1_epi64x(63);
        let sat = _mm256_set1_epi64x(ints::I32_SAT as i64);
        let qm = _mm256_set1_epi64x(qs.m as i64);
        // exponent of (qs * ks) plus f, without the key exponent and the normalization bit
        let base = _mm256_set1_epi64x(qs.e as i64 + 31 + f as i64);
        // largest |raw| the vector path takes: below 2^31 (no pre-rounding), or below 2^37
        let lim = _mm256_set1_epi64x(if WIDE { (1i64 << 37) - 1 } else { (1i64 << 31) - 1 });
        let mut mxv = _mm_set1_epi32(i32::MIN);
        let mut j = 0;
        while j < n4 {
            let a = _mm256_loadu_si256(raw.as_ptr().add(j) as *const __m256i);
            let km = _mm256_cvtepu32_epi64(_mm_loadu_si128(ksm.as_ptr().add(j) as *const __m128i));
            let ke = _mm256_cvtepi32_epi64(_mm_loadu_si128(kse.as_ptr().add(j) as *const __m128i));
            // d = qs * ks (Dy::mul): p >= 2^62; mantissa = p >> (31 + top bit), exponent + 31 + top
            let p = _mm256_mul_epu32(qm, km);
            let top = _mm256_srli_epi64(p, 63);
            let dm = _mm256_srlv_epi64(p, _mm256_add_epi64(c31, top));
            let mut de = _mm256_add_epi64(_mm256_add_epi64(ke, top), base);
            // sign and magnitude of the accumulator
            let neg = _mm256_cmpgt_epi64(zero, a);
            let negbit = _mm256_srli_epi64(neg, 63);
            let mag = _mm256_sub_epi64(_mm256_xor_si256(a, neg), neg);
            // outside the range (the second test catches i64::MIN, whose magnitude wraps)
            let mut bad = _mm256_or_si256(_mm256_cmpgt_epi64(mag, lim), _mm256_cmpgt_epi64(zero, mag));
            let mut m32 = mag;
            if WIDE {
                // apply64: |acc| >= 2^31 is first rounded to 31 bits by sh = bitlen - 31 (1..=6)
                let mut shn = zero; // -sh
                for b in 31..37 {
                    shn = _mm256_add_epi64(shn, _mm256_cmpgt_epi64(mag, _mm256_set1_epi64x((1i64 << b) - 1)));
                }
                let sh = _mm256_sub_epi64(zero, shn);
                let half = _mm256_sllv_epi64(one, _mm256_sub_epi64(sh, one));
                let rounded = _mm256_srlv_epi64(_mm256_sub_epi64(_mm256_add_epi64(mag, half), negbit), sh);
                m32 = _mm256_blendv_epi8(rounded, mag, _mm256_cmpeq_epi64(sh, zero));
                de = _mm256_add_epi64(de, sh);
            }
            // apply_mag: r = rnd_mag(m32 * dm, s, neg) = (m32 * dm + 2^(s-1) - [neg]) >> s
            let pp = _mm256_mul_epu32(m32, dm);
            let s = _mm256_sub_epi64(zero, de);
            bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi64(one, s), _mm256_cmpgt_epi64(s, c63)));
            if _mm256_movemask_epi8(bad) != 0 {
                for i in j..j + 4 {
                    let v = ints::apply64(raw[i], qs.mul(Dy { m: ksm[i], e: kse[i] }), f);
                    sc[i] = v;
                    mxv = _mm_max_epi32(mxv, _mm_set1_epi32(v));
                }
                j += 4;
                continue;
            }
            let half = _mm256_sllv_epi64(one, _mm256_sub_epi64(s, one));
            let r = _mm256_srlv_epi64(_mm256_sub_epi64(_mm256_add_epi64(pp, half), negbit), s);
            let r = _mm256_blendv_epi8(r, sat, _mm256_cmpgt_epi64(r, sat));
            let v = narrow(_mm256_sub_epi64(_mm256_xor_si256(r, neg), neg));
            _mm_storeu_si128(sc.as_mut_ptr().add(j) as *mut __m128i, v);
            mxv = _mm_max_epi32(mxv, v);
            j += 4;
        }
        let mut t = [0i32; 4];
        _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, mxv);
        let mut mx = t[0].max(t[1]).max(t[2]).max(t[3]);
        for i in n4..n {
            let v = ints::apply64(raw[i], qs.mul(Dy { m: ksm[i], e: kse[i] }), f);
            sc[i] = v;
            mx = mx.max(v);
        }
        mx
    }

    /// = super::weights_ref, eight keys per step. `lut` has at least 1024 entries.
    #[target_feature(enable = "avx2")]
    pub unsafe fn weights(sc: &mut [i32], mx: i32, lut: &[u32]) -> u32 {
        let n = sc.len();
        let n8 = n & !7;
        let mxv = _mm256_set1_epi32(mx);
        let l2e = _mm256_set1_epi64x(ints::L2E_Q16 as i64);
        let c1023 = _mm256_set1_epi32(1023);
        let c16 = _mm256_set1_epi32(16);
        let zero = _mm256_setzero_si256();
        let mut sumv = zero;
        let mut j = 0;
        while j < n8 {
            let p = sc.as_mut_ptr().add(j) as *mut __m256i;
            let d = _mm256_sub_epi32(mxv, _mm256_loadu_si256(p));
            // d >= 2^24 -> 0
            let small = _mm256_cmpeq_epi32(_mm256_srli_epi32(d, 24), zero);
            // t = (d * L2E) >> 18 per 32-bit lane (u64 products of the even and the odd lanes);
            // for d < 2^24 the product is below 2^41 and t below 2^23
            let te = _mm256_srli_epi64(_mm256_mul_epu32(d, l2e), 18);
            let to = _mm256_srli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(d, 32), l2e), 18);
            let t = _mm256_blend_epi32(te, _mm256_slli_epi64(to, 32), 0b1010_1010);
            let ip = _mm256_srli_epi32(t, 10);
            let l = _mm256_i32gather_epi32(lut.as_ptr() as *const i32, _mm256_and_si256(t, c1023), 4);
            // e = lut >> ip, 0 for ip >= 17 (ip < 2^22 here, so the signed compare is exact)
            let keep = _mm256_andnot_si256(_mm256_cmpgt_epi32(ip, c16), small);
            let e = _mm256_and_si256(_mm256_srlv_epi32(l, ip), keep);
            _mm256_storeu_si256(p, e);
            sumv = _mm256_add_epi32(sumv, e);
            j += 8;
        }
        let mut sum = hsum32(sumv) as u32;
        for x in sc[n8..].iter_mut() {
            let e = ints::att_weight(mx.wrapping_sub(*x) as u32, lut);
            sum = sum.wrapping_add(e);
            *x = e as i32;
        }
        sum
    }

    /// = super::probs_ref, four keys per step: exact f64 numerator (e 2^pb + sum/2 < 2^53), one
    /// f64 multiply by 1/sum for a quotient estimate within 1, then the exact integer fix-up.
    /// Requires sc[j] <= sum < 2^28 and pb <= 16 (then the quotient is at most 2^pb).
    #[target_feature(enable = "avx2")]
    pub unsafe fn probs(sc: &mut [i32], sum: u32, pb: u32) {
        let n = sc.len();
        let n4 = n & !3;
        let d = sum as u64;
        let inv = 1.0 / d as f64;
        let dv = _mm256_set1_epi64x(d as i64);
        let halfv = _mm256_set1_epi64x((d / 2) as i64);
        let invv = _mm256_set1_pd(inv);
        let scale = _mm256_set1_pd((1u64 << pb) as f64);
        let halff = _mm256_set1_pd((d / 2) as f64);
        let sh = _mm_cvtsi32_si128(pb as i32);
        let mut j = 0;
        while j < n4 {
            let p = sc.as_mut_ptr().add(j) as *mut __m128i;
            let e = _mm_loadu_si128(p);
            let nn = _mm256_add_epi64(_mm256_sll_epi64(_mm256_cvtepu32_epi64(e), sh), halfv);
            let nf = _mm256_add_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(e), scale), halff);
            let q = _mm256_cvtepu32_epi64(_mm256_cvttpd_epi32(_mm256_mul_pd(nf, invv)));
            let qd = _mm256_mul_epu32(q, dv);
            // q * d > n: one too large; (q + 1) * d <= n: one too small
            let hi = _mm256_cmpgt_epi64(qd, nn);
            let lo = _mm256_cmpgt_epi64(_mm256_add_epi64(qd, dv), nn);
            let q = _mm256_add_epi64(_mm256_add_epi64(q, hi), _mm256_add_epi64(_mm256_set1_epi64x(1), lo));
            _mm_storeu_si128(p, narrow(q));
            j += 4;
        }
        for x in sc[n4..].iter_mut() {
            *x = super::att_prob_fast(*x as u32, d, inv, pb) as i32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn dy(&mut self, emin: i32, espan: u64) -> Dy {
            match self.below(40) {
                0 => Dy::ZERO,
                1 => Dy { m: 0x8000_0000, e: emin + self.below(espan) as i32 },
                2 => Dy { m: 0xffff_ffff, e: emin + self.below(espan) as i32 },
                _ => Dy { m: (self.next() >> 32) as u32 | 0x8000_0000, e: emin + self.below(espan) as i32 },
            }
        }
        /// accumulator with a magnitude below 2^bits, with the edge values
        fn acc(&mut self, bits: u32) -> i64 {
            let lim = 1i64 << bits;
            let m = match self.below(16) {
                0 => 0,
                1 => 1,
                2 => lim - 1,
                3 => (1i64 << self.below(bits as u64)) - self.below(2) as i64,
                4 => self.below(1 << 12) as i64,
                _ => (self.next() >> 1) as i64 % lim,
            };
            if self.below(2) == 0 { m } else { -m }
        }
    }

    /// The definition, written out per element.
    fn scores_def(raw: &[i64], qs: Dy, ksm: &[u32], kse: &[i32], f: i32) -> (Vec<i32>, i32) {
        let v: Vec<i32> = (0..raw.len()).map(|j| ints::apply64(raw[j], qs.mul(Dy { m: ksm[j], e: kse[j] }), f)).collect();
        let mx = v.iter().copied().max().unwrap_or(i32::MIN);
        (v, mx)
    }

    #[test]
    fn scores_match_definition() {
        let mut r = Rng(1);
        let mut cases = 0usize;
        // (accumulator bits, exponent range of the two scales): the engine's ranges first, then
        // ranges that reach every special case (left shifts, shifts >= 64, saturation, |acc| at
        // and beyond the vector kernel's limits)
        for &(bits, emin, espan, wide) in &[
            (20u32, -50i32, 12u64, false),
            (31, -50, 12, false),
            (36, -58, 12, true),
            (37, -58, 12, true),
            (31, -80, 80, false),
            (36, -80, 80, true),
            (40, -70, 40, true),
            (62, -90, 60, true),
            (62, -90, 60, false),
        ] {
            for rep in 0..400 {
                let n = [0usize, 1, 3, 4, 5, 8, 31, 64, 257][rep % 9];
                let mut raw: Vec<i64> = (0..n).map(|_| r.acc(bits)).collect();
                if rep % 50 == 7 && n > 0 {
                    raw[0] = i64::MIN;
                }
                if rep % 50 == 8 && n > 1 {
                    raw[1] = i64::MAX;
                }
                let qs = r.dy(emin, espan);
                let ks: Vec<Dy> = (0..n).map(|_| r.dy(emin, espan)).collect();
                let ksm: Vec<u32> = ks.iter().map(|d| d.m).collect();
                let kse: Vec<i32> = ks.iter().map(|d| d.e).collect();
                for f in [9, 0, 16] {
                    let (want, wmx) = scores_def(&raw, qs, &ksm, &kse, f);
                    for vec in [false, true] {
                        let mut got = vec![0i32; n];
                        let mx = scores(&raw, qs, &ksm, &kse, f, wide, &mut got, vec);
                        assert_eq!(got, want, "bits {bits} wide {wide} vec {vec} f {f} qs {qs:?}");
                        assert_eq!(mx, wmx);
                        cases += n;
                    }
                }
            }
        }
        assert!(cases > 500_000);
    }

    #[test]
    fn weights_and_probs_match_definition() {
        let t = tn_model::tables::Tables::new(10000.0, 64, 1);
        let lut = &t.att_exp2;
        assert!(lut.len() >= 1024);
        let mut r = Rng(2);
        for rep in 0..3000 {
            let n = [1usize, 2, 7, 8, 9, 16, 100, 2048][rep % 8];
            // score spreads from all-equal to far beyond the 2^24 cut-off
            let spread = 1u64 << [1u64, 8, 12, 14, 16, 20, 24, 25, 31][rep % 9];
            let sc: Vec<i32> = (0..n).map(|_| (r.below(spread) as i64 - (spread / 2) as i64) as i32).collect();
            // the row maximum (the engine's case), or any other value (differences wrap)
            let mx = if rep % 5 == 4 { r.next() as i32 } else { *sc.iter().max().unwrap() };
            let want: Vec<u32> = sc.iter().map(|&x| ints::att_weight(mx.wrapping_sub(x) as u32, lut)).collect();
            let wsum = want.iter().fold(0u32, |a, &b| a.wrapping_add(b));
            let mut e = vec![Vec::new(); 2];
            for (i, vec) in [false, true].into_iter().enumerate() {
                let mut got = sc.clone();
                let sum = weights(&mut got, mx, lut, vec);
                assert_eq!(got.iter().map(|&x| x as u32).collect::<Vec<_>>(), want, "weights vec {vec} rep {rep}");
                assert_eq!(sum, wsum);
                e[i] = got;
            }
            if wsum == 0 || wsum >= 1 << 28 {
                continue;
            }
            for pb in [16u32, 15] {
                let pw: Vec<u32> = want.iter().map(|&x| ints::att_prob(x, wsum, pb)).collect();
                for (i, vec) in [false, true].into_iter().enumerate() {
                    let mut got = e[i].clone();
                    probs(&mut got, wsum, pb, vec);
                    assert_eq!(got.iter().map(|&x| x as u32).collect::<Vec<_>>(), pw, "probs vec {vec} pb {pb} rep {rep}");
                }
            }
        }
        // probabilities on arbitrary (weight, sum) pairs with weight <= sum < 2^28, including the
        // quotients next to a rounding boundary
        for rep in 0..20000 {
            let sum = match rep % 4 {
                0 => 1 + r.below((1 << 28) - 1) as u32,
                1 => 1 + r.below(1 << 17) as u32,
                2 => (1u32 << (1 + r.below(27))) - r.below(2) as u32,
                _ => 65536 + r.below(1 << 20) as u32,
            };
            let w: Vec<u32> = (0..9)
                .map(|i| match i {
                    0 => 0,
                    1 => sum.min(65536),
                    2 => (sum / 2).min(65536),
                    3 => (sum / 2 + 1).min(65536).min(sum),
                    _ => r.below(sum.min(65536) as u64 + 1) as u32,
                })
                .collect();
            for pb in [16u32, 15, 12] {
                let pw: Vec<u32> = w.iter().map(|&x| ints::att_prob(x, sum, pb)).collect();
                for vec in [false, true] {
                    let mut got: Vec<i32> = w.iter().map(|&x| x as i32).collect();
                    probs(&mut got, sum, pb, vec);
                    assert_eq!(got.iter().map(|&x| x as u32).collect::<Vec<_>>(), pw, "probs vec {vec} pb {pb} sum {sum} w {w:?}");
                }
            }
        }
    }

    /// Weights whose numerator e 2^pb + floor(sum / 2) is an exact multiple of the sum, or one
    /// below a multiple: the cases where the f64 quotient estimate can be one off.
    #[test]
    fn probs_at_exact_quotients() {
        let mut fixed = 0usize;
        for pb in [16u32, 15] {
            let mut w: Vec<u32> = Vec::new();
            for sum in (3u32..1 << 17).step_by(2) {
                // e with e 2^pb = -floor(sum / 2) (mod sum): sum is odd, so 2^pb is invertible
                let d = sum as u64;
                let mut inv2 = 1u64; // 2^-pb mod sum, as ((sum + 1) / 2)^pb
                for _ in 0..pb {
                    inv2 = inv2 * ((d + 1) / 2) % d;
                }
                let e = ((d - d / 2) * inv2 % d) as u32;
                w.clear();
                for cand in [e, e.wrapping_sub(1), e + 1] {
                    if cand <= sum && cand <= 65536 {
                        w.push(cand);
                    }
                }
                if e <= 65536 {
                    assert_eq!(((e as u64) << pb) + d / 2, ints::att_prob(e, sum, pb) as u64 * d, "exact quotient");
                    // the estimate alone would be one too small here
                    let n = ((e as u64) << pb) + d / 2;
                    fixed += (((n as f64 * (1.0 / d as f64)) as u64) < n / d) as usize;
                }
                while w.len() % 4 != 0 {
                    w.push(0);
                }
                let pw: Vec<u32> = w.iter().map(|&x| ints::att_prob(x, sum, pb)).collect();
                for vec in [false, true] {
                    let mut got: Vec<i32> = w.iter().map(|&x| x as i32).collect();
                    probs(&mut got, sum, pb, vec);
                    assert_eq!(got.iter().map(|&x| x as u32).collect::<Vec<_>>(), pw, "probs vec {vec} pb {pb} sum {sum} w {w:?}");
                }
            }
        }
        // the fix-up is exercised, not only present
        assert!(fixed > 0, "no case needed the fix-up");
    }
}
