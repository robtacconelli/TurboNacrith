//! Vector kernels for attention with runtime dispatch. The portable versions are the reference;
//! the AVX2 versions (x86_64, detected at run time) give identical integers. An aarch64 NEON
//! version can be added beside them behind `cfg(target_arch = "aarch64")`.

use tn_model::ints::Dy;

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

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::KeyPtr;
    use std::arch::x86_64::*;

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
}
