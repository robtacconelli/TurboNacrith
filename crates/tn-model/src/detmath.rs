//! Deterministic transcendental functions for table generation.
//!
//! Only IEEE-754 basic operations (+ - * /, comparisons, exact bit
//! manipulation) are used, in a fixed order, so the results are identical on
//! every conforming platform (Rust does not contract a*b+c into FMA and uses
//! SSE2/NEON, never x87). Platform libm (exp, sin, ...) is *not* used because
//! its last-bit behaviour differs between glibc, macOS and MSVC.
//! Accuracy is a few ulp, far more than the integer tables need.

const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const TWO_PI_HI: f64 = 6.283185307179586;
const TWO_PI_LO: f64 = 2.4492935982947064e-16;

/// 2^k for integer k in the normal range, built exactly from bits.
pub fn pow2i(k: i32) -> f64 {
    assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Round half away from zero, via exact operations.
pub fn round_ha(x: f64) -> f64 {
    let t = x.abs().floor();
    let r = if x.abs() - t >= 0.5 { t + 1.0 } else { t };
    if x < 0.0 { -r } else { r }
}

pub fn exp(x: f64) -> f64 {
    if x < -700.0 {
        return 0.0;
    }
    assert!(x < 700.0);
    let k = round_ha(x / (LN2_HI + LN2_LO));
    let r = (x - k * LN2_HI) - k * LN2_LO; // |r| <= ~0.35
    // Taylor, Horner, 22 terms (r^22/22! < 1e-30)
    let mut s = 1.0;
    let mut i = 22;
    while i >= 1 {
        s = 1.0 + s * r / (i as f64);
        i -= 1;
    }
    s * pow2i(k as i32)
}

pub fn ln(x: f64) -> f64 {
    assert!(x > 0.0 && x.is_finite());
    let b = x.to_bits();
    let mut e = ((b >> 52) & 0x7ff) as i32 - 1023;
    assert!(e > -1023, "subnormal");
    let mut m = f64::from_bits((b & ((1u64 << 52) - 1)) | (1023u64 << 52)); // [1,2)
    if m > 1.4142135623730951 {
        m *= 0.5;
        e += 1;
    }
    // ln(m) = 2 atanh(z), z = (m-1)/(m+1), |z| < 0.172
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let mut s = 0.0;
    let mut i = 41; // odd terms down to 1
    while i >= 1 {
        s = 1.0 / (i as f64) + z2 * s;
        i -= 2;
    }
    2.0 * z * s + (e as f64) * LN2_HI + (e as f64) * LN2_LO
}

/// (sin x, cos x)
pub fn sincos(x: f64) -> (f64, f64) {
    let k = round_ha(x / TWO_PI_HI);
    let r = (x - k * TWO_PI_HI) - k * TWO_PI_LO; // [-pi, pi]
    let r2 = r * r;
    // sin: r - r^3/3! + ... ; cos: 1 - r^2/2! + ... (terms up to r^40)
    let mut s = 0.0;
    let mut c = 0.0;
    let mut n = 40i32;
    while n >= 2 {
        // cos accumulates even terms, sin odd: Horner with factor -r2/((n)(n-1)) etc.
        c = 1.0 - r2 / ((n * (n - 1)) as f64) * c;
        n -= 2;
    }
    let mut n = 41i32;
    while n >= 3 {
        s = 1.0 - r2 / ((n * (n - 1)) as f64) * s;
        n -= 2;
    }
    (r * s, c)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accuracy() {
        for i in -200..200 {
            let x = i as f64 * 0.173;
            assert!((exp(x) / x.exp() - 1.0).abs() < 1e-14, "exp {x}");
            let (s, c) = sincos(x * 37.0);
            assert!((s - (x * 37.0).sin()).abs() < 1e-12, "sin {x}");
            assert!((c - (x * 37.0).cos()).abs() < 1e-12, "cos {x}");
            if x > 0.0 {
                assert!((ln(x) - x.ln()).abs() < 1e-14, "ln {x}");
            }
        }
    }
}
