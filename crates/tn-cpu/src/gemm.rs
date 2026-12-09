//! Exact integer matrix products acc[r][j] = sum_k x[r][k] * w[j][k] (i64 result).
//! Activations are int16 (W8A16, the production path) or int8 (W8A8, kept for tests).
//! All variants give identical results (exact integer sums).

use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// plain scalar loops on i8 (the reference)
    Scalar,
    /// i16-widened data, AVX2 vpmaddwd micro-kernel when available, else auto-vectorized
    Simd,
}

struct SendPtr(*mut i64);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// 64-element int8 dot product (fixed size so it vectorizes)
#[inline]
pub fn dot64(a: &[i8; 64], b: &[i8; 64]) -> i32 {
    let mut s = [0i32; 16];
    for i in 0..64 {
        s[i % 16] += a[i] as i32 * b[i] as i32;
    }
    s.iter().sum()
}

pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..a.len() {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

/// Scalar reference: x [n,k] (i8 or i16), w [m,k] i8 -> acc [n,m] (exact i64)
pub fn gemm_scalar<X: Copy + Into<i64> + Sync>(x: &[X], w: &[i8], n: usize, m: usize, k: usize, acc: &mut [i64]) {
    acc[..n * m].par_chunks_mut(m).enumerate().for_each(|(r, out)| {
        let xr = &x[r * k..(r + 1) * k];
        for j in 0..m {
            let wr = &w[j * k..(j + 1) * k];
            let mut s = 0i64;
            for i in 0..k {
                s += xr[i].into() * wr[i] as i64;
            }
            out[j] = s;
        }
    });
}

#[inline]
fn dot_i16_portable(a: &[i16], b: &[i8]) -> i64 {
    // written so LLVM vectorizes it to pmaddwd / smlal; lanes stay exact in i32 for k <= 4096
    let mut s = [0i32; 8];
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for l in 0..8 {
            s[l] += ca[l] as i32 * cb[l] as i32;
        }
    }
    s.iter().map(|&v| v as i64).sum()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum(v: __m256i) -> i64 {
        // widen the 8 exact i32 lanes to i64 before adding them
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1));
        let s = _mm256_add_epi64(lo, hi);
        let s2 = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        _mm_cvtsi128_si64(s2) + _mm_extract_epi64(s2, 1)
    }

    /// 2 activation rows x 4 weight rows; k multiple of 16.
    #[target_feature(enable = "avx2")]
    pub unsafe fn tile_2x4(x0: *const i16, x1: *const i16, w: *const i8, k: usize, out: &mut [[i64; 4]; 2]) {
        let mut a = [_mm256_setzero_si256(); 8];
        let mut i = 0;
        while i < k {
            let xa = _mm256_loadu_si256(x0.add(i) as *const __m256i);
            let xb = _mm256_loadu_si256(x1.add(i) as *const __m256i);
            for c in 0..4 {
                let wv = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(c * k + i) as *const __m128i));
                a[c] = _mm256_add_epi32(a[c], _mm256_madd_epi16(xa, wv));
                a[4 + c] = _mm256_add_epi32(a[4 + c], _mm256_madd_epi16(xb, wv));
            }
            i += 16;
        }
        for c in 0..4 {
            out[0][c] = hsum(a[c]);
            out[1][c] = hsum(a[4 + c]);
        }
    }

    /// 6 activation rows (stride k) x 2 weight rows; 12 accumulators, k multiple of 16.
    #[target_feature(enable = "avx2")]
    pub unsafe fn tile_6x2(x: *const i16, w: *const i8, k: usize, out: &mut [[i64; 2]; 6]) {
        let mut a = [_mm256_setzero_si256(); 12];
        let mut i = 0;
        while i < k {
            let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(i) as *const __m128i));
            let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(k + i) as *const __m128i));
            for r in 0..6 {
                let xv = _mm256_loadu_si256(x.add(r * k + i) as *const __m256i);
                a[2 * r] = _mm256_add_epi32(a[2 * r], _mm256_madd_epi16(xv, w0));
                a[2 * r + 1] = _mm256_add_epi32(a[2 * r + 1], _mm256_madd_epi16(xv, w1));
            }
            i += 16;
        }
        for r in 0..6 {
            out[r][0] = hsum(a[2 * r]);
            out[r][1] = hsum(a[2 * r + 1]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn tile_1x4(x0: *const i16, w: *const i8, k: usize, out: &mut [i64; 4]) {
        let mut a = [_mm256_setzero_si256(); 4];
        let mut i = 0;
        while i < k {
            let xa = _mm256_loadu_si256(x0.add(i) as *const __m256i);
            for c in 0..4 {
                let wv = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(c * k + i) as *const __m128i));
                a[c] = _mm256_add_epi32(a[c], _mm256_madd_epi16(xa, wv));
            }
            i += 16;
        }
        for c in 0..4 {
            out[c] = hsum(a[c]);
        }
    }
}

fn no6() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TN_NO_TILE6").is_some())
}

pub fn have_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// SIMD path: x16 [n,k] i16, w8 [m,k] i8 (sign-extended on the fly) (k % 16 == 0, k <= 2048,
/// m % 4 == 0) -> acc [n,m]. Each i32 lane sums k/16 vpmaddwd pairs (|pair| <= 2^23): exact.
pub fn gemm_simd(x16: &[i16], w16: &[i8], n: usize, m: usize, k: usize, acc: &mut [i64]) {
    let p = SendPtr(acc.as_mut_ptr());
    let p = &p;
    // SAFETY: every (r, j) is written by exactly one task
    gemm_simd_sink(x16, w16, n, m, k, &|r, j, v| unsafe { *p.0.add(r * m + j) = v });
}

/// `gemm_simd` handing each exact sum to `sink(r, j, acc)` (called once per output, from the
/// worker that computed it), so an epilogue can be fused without an n x m i64 buffer.
pub fn gemm_simd_sink<S: Fn(usize, usize, i64) + Sync>(x16: &[i16], w16: &[i8], n: usize, m: usize, k: usize, sink: &S) {
    assert!(k % 16 == 0 && m % 4 == 0 && k <= 2048);
    let avx2 = have_avx2();
    // blocks: rows of 64, columns of 64 (weights block = 64*k*2 bytes, stays in L2)
    let rb = 64usize;
    let cb = if n <= 8 { 16 } else { 64 };
    let nrb = n.div_ceil(rb);
    let ncb = m.div_ceil(cb);
    (0..nrb * ncb).into_par_iter().for_each(|t| {
        let (bi, bj) = (t % nrb, t / nrb);
        let (r0, r1) = (bi * rb, ((bi + 1) * rb).min(n));
        let (c0, c1) = (bj * cb, ((bj + 1) * cb).min(m));
        let mut j = c0;
        while j < c1 {
            let wj = &w16[j * k..(j + 4) * k];
            let mut r = r0;
            while r < r1 {
                if avx2 && r + 6 <= r1 && !no6() {
                    for jj in [j, j + 2] {
                        let mut o = [[0i64; 2]; 6];
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            avx2::tile_6x2(x16.as_ptr().add(r * k), w16.as_ptr().add(jj * k), k, &mut o)
                        };
                        for rr in 0..6 {
                            sink(r + rr, jj, o[rr][0]);
                            sink(r + rr, jj + 1, o[rr][1]);
                        }
                    }
                    r += 6;
                } else if avx2 && r + 1 < r1 {
                    let mut o = [[0i64; 4]; 2];
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        avx2::tile_2x4(x16.as_ptr().add(r * k), x16.as_ptr().add((r + 1) * k), wj.as_ptr(), k, &mut o)
                    };
                    for rr in 0..2 {
                        for c in 0..4 {
                            sink(r + rr, j + c, o[rr][c]);
                        }
                    }
                    r += 2;
                } else {
                    let mut o = [0i64; 4];
                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            avx2::tile_1x4(x16.as_ptr().add(r * k), wj.as_ptr(), k, &mut o)
                        };
                    } else {
                        let xr = &x16[r * k..(r + 1) * k];
                        for c in 0..4 {
                            o[c] = dot_i16_portable(xr, &wj[c * k..(c + 1) * k]);
                        }
                    }
                    for c in 0..4 {
                        sink(r, j + c, o[c]);
                    }
                    r += 1;
                }
            }
            j += 4;
        }
    });
}

pub fn widen(x: &[i8]) -> Vec<i16> {
    x.iter().map(|&v| v as i16).collect()
}
