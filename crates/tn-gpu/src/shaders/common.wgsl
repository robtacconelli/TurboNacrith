// Integer numerics library (numerics-1): line-by-line mirror of crates/tn-model/src/ints.rs.
// u64 values are vec2<u32>(lo, hi). Shifts by >= 32 are always avoided
// explicitly (WGSL masks runtime shift amounts, Rust forbids them).
// The constants FR, FX, FS, FL, FG, INV127, INV32767, ATT16, KW, ... and the function dot4 are
// prepended by the host (see gpu.rs: shader_header).

struct Dy { m: u32, e: i32 }

const SAT: u32 = 0x7fffffffu;

fn dy_zero() -> Dy { return Dy(0u, 0); }
fn dy_load(v: vec2<u32>) -> Dy { return Dy(v.x, bitcast<i32>(v.y)); }
fn dy_pack(d: Dy) -> vec2<u32> { return vec2<u32>(d.m, bitcast<u32>(d.e)); }

fn uabs(x: i32) -> u32 {
    return select(bitcast<u32>(x), 0u - bitcast<u32>(x), x < 0);
}

fn mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let c = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + c);
}

// x >> k for k in 0..=63, 0 for k >= 64
fn shr64(x: vec2<u32>, k: u32) -> vec2<u32> {
    if (k == 0u) { return x; }
    if (k < 32u) { return vec2<u32>((x.x >> k) | (x.y << (32u - k)), x.y >> k); }
    if (k < 64u) { return vec2<u32>(x.y >> (k - 32u), 0u); }
    return vec2<u32>(0u, 0u);
}

// x << k for k in 0..=31
fn shl64(x: vec2<u32>, k: u32) -> vec2<u32> {
    if (k == 0u) { return x; }
    return vec2<u32>(x.x << k, (x.y << k) | (x.x >> (32u - k)));
}

fn bit64(x: vec2<u32>, k: u32) -> u32 {
    if (k < 32u) { return (x.x >> k) & 1u; }
    if (k < 64u) { return (x.y >> (k - 32u)) & 1u; }
    return 0u;
}

fn rsr64(x: vec2<u32>, k: u32) -> vec2<u32> {
    if (k == 0u) { return x; }
    if (k >= 65u) { return vec2<u32>(0u, 0u); }
    return add64(shr64(x, k), vec2<u32>(bit64(x, k - 1u), 0u));
}

// mirror of ints::rnd_mag: signed half-up rounding of (neg ? -x : x) / 2^k, on the magnitude
fn rnd_mag64(x: vec2<u32>, k: u32, neg: bool) -> vec2<u32> {
    if (k == 0u) { return x; }
    if (k >= 65u) { return vec2<u32>(0u, 0u); }
    let q = shr64(x, k);
    var rem = x;
    if (k < 64u) {
        if (k < 32u) { rem = vec2<u32>(x.x & ((1u << k) - 1u), 0u); }
        else if (k == 32u) { rem = vec2<u32>(x.x, 0u); }
        else { rem = vec2<u32>(x.x, x.y & ((1u << (k - 32u)) - 1u)); }
    }
    var half = vec2<u32>(0u, 0u);
    if (k - 1u < 32u) { half = vec2<u32>(1u << (k - 1u), 0u); } else { half = vec2<u32>(0u, 1u << (k - 33u)); }
    var up: bool;
    if (neg) { up = gt64(rem, half); } else { up = !gt64(half, rem); }
    return add64(q, vec2<u32>(select(0u, 1u, up), 0u));
}

fn gt64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x > b.x);
}

fn max64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return select(a, b, gt64(b, a));
}

fn neg64(a: vec2<u32>) -> vec2<u32> {
    return add64(vec2<u32>(~a.x, ~a.y), vec2<u32>(1u, 0u));
}

// signed i32 * i32 -> two's complement i64
fn mul_i64(a: i32, b: i32) -> vec2<u32> {
    let p = mul_wide(uabs(a), uabs(b));
    return select(p, neg64(p), (a < 0) != (b < 0));
}

fn is_neg64(a: vec2<u32>) -> bool { return (a.y >> 31u) != 0u; }

fn abs64(a: vec2<u32>) -> vec2<u32> { return select(a, neg64(a), is_neg64(a)); }

// i64 -> i32 with saturation to +-(2^31-1)
fn sat64_i32(a: vec2<u32>) -> i32 {
    let m = abs64(a);
    var r = SAT;
    if (m.y == 0u && m.x <= SAT) { r = m.x; }
    let ri = bitcast<i32>(r);
    return select(ri, -ri, is_neg64(a));
}

// floor((v + 2^(k-1)) / 2^k) for a two's complement i64, 1 <= k < 32 (arithmetic shift)
fn rshift_rnd64(v: vec2<u32>, k: u32) -> vec2<u32> {
    let t = add64(v, vec2<u32>(1u << (k - 1u), 0u));
    return vec2<u32>((t.x >> k) | (t.y << (32u - k)), bitcast<u32>(bitcast<i32>(t.y) >> k));
}

// mirror of ints::rope_pair
fn rope_pair(a: i32, b: i32, c: i32, s: i32) -> vec2<i32> {
    let r0 = rshift_rnd64(add64(mul_i64(a, c), neg64(mul_i64(b, s))), FROPE);
    let r1 = rshift_rnd64(add64(mul_i64(b, c), mul_i64(a, s)), FROPE);
    return vec2<i32>(sat64_i32(r0), sat64_i32(r1));
}

// floor(n / d) for u64 n and 0 < d < 2^31 (bitwise long division)
fn div64_32(n: vec2<u32>, d: u32) -> vec2<u32> {
    let qh = n.y / d;
    var r = n.y % d;
    var ql = 0u;
    for (var i = 31; i >= 0; i--) {
        r = (r << 1u) | ((n.x >> bitcast<u32>(i)) & 1u);
        if (r >= d) { r -= d; ql |= 1u << bitcast<u32>(i); }
    }
    return vec2<u32>(ql, qh);
}

// exact floor(sqrt(x)) (mirror of ints::isqrt64)
fn isqrt64(x: vec2<u32>) -> u32 {
    var r = vec2<u32>(0u, 0u);
    var rem = x;
    var bitpos = 62u;
    while (bitpos > 0u && gt64(shl64_any(vec2<u32>(1u, 0u), bitpos), x)) { bitpos -= 2u; }
    var go = !gt64(shl64_any(vec2<u32>(1u, 0u), bitpos), x);
    loop {
        if (!go) { break; }
        let bit = shl64_any(vec2<u32>(1u, 0u), bitpos);
        let rb = add64(r, bit);
        if (!gt64(rb, rem)) {
            rem = add64(rem, neg64(rb));
            r = add64(shr64(r, 1u), bit);
        } else {
            r = shr64(r, 1u);
        }
        if (bitpos == 0u) { break; }
        bitpos -= 2u;
    }
    return r.x;
}

fn shl64_any(x: vec2<u32>, k: u32) -> vec2<u32> {
    if (k < 32u) { return shl64(x, k); }
    if (k < 64u) { return vec2<u32>(0u, x.x << (k - 32u)); }
    return vec2<u32>(0u, 0u);
}

fn bitlen64(x: vec2<u32>) -> u32 { return 64u - clz64(x); }

// residual add with the +-2^27 clamp (b pre-clamped to +-2^28: same result, no i32 overflow)
fn res_add(a: i32, b: i32) -> i32 {
    return clamp(a + clamp(b, -(1 << 28u), 1 << 28u), -(1 << 27u), 1 << 27u);
}

// mirror of ints::qdiv (u32 arithmetic is exact for the two uses: qmax2 = 254 with am <= 2^24,
// qmax2 = 65534 with am <= 2^16)
fn qdiv(a: u32, am: u32, qmax2: u32, neg: bool) -> i32 {
    let q = bitcast<i32>((qmax2 * a + am - select(0u, 1u, neg)) / (2u * am));
    return select(q, -q, neg);
}

fn clz64(x: vec2<u32>) -> u32 {
    if (x.y != 0u) { return countLeadingZeros(x.y); }
    return 32u + countLeadingZeros(x.x);
}

fn rsr32(x: u32, k: u32) -> u32 {
    if (k == 0u) { return x; }
    if (k >= 33u) { return 0u; }
    if (k == 32u) { return x >> 31u; }
    return (x >> k) + ((x >> (k - 1u)) & 1u);
}

fn bitlen32(x: u32) -> u32 { return 32u - countLeadingZeros(x); }

fn srs32(x: i32, k: u32) -> i32 {
    let m = bitcast<i32>(rsr32(uabs(x), k));
    return select(m, -m, x < 0);
}

fn sat_add(a: i32, b: i32) -> i32 {
    let s = a + b; // wraps
    if (a > 0 && b > 0 && s < 0) { return bitcast<i32>(SAT); }
    if (a < 0 && b < 0 && s >= 0) { return -bitcast<i32>(SAT); }
    return max(s, -bitcast<i32>(SAT));
}

fn dy_from_u32(x: u32) -> Dy {
    if (x == 0u) { return dy_zero(); }
    let lz = countLeadingZeros(x);
    return Dy(x << lz, -bitcast<i32>(lz));
}

fn dy_from_u64(x: vec2<u32>) -> Dy {
    if (x.y == 0u) { return dy_from_u32(x.x); }
    let lz = countLeadingZeros(x.y);
    var m = x.y;
    if (lz > 0u) { m = (x.y << lz) | (x.x >> (32u - lz)); }
    return Dy(m, 32 - bitcast<i32>(lz));
}

fn dy_mul(a: Dy, b: Dy) -> Dy {
    if (a.m == 0u || b.m == 0u) { return dy_zero(); }
    let p = mul_wide(a.m, b.m);
    if ((p.y >> 31u) != 0u) { return Dy(p.y, a.e + b.e + 32); }
    return Dy((p.y << 1u) | (p.x >> 31u), a.e + b.e + 31);
}

fn dy_shl(a: Dy, k: i32) -> Dy {
    if (a.m == 0u) { return dy_zero(); }
    return Dy(a.m, a.e + k);
}

fn dy_add(a: Dy, b: Dy) -> Dy {
    if (a.m == 0u) { return b; }
    if (b.m == 0u) { return a; }
    var big = a;
    var small = b;
    if (a.e < b.e) { big = b; small = a; }
    let d = bitcast<u32>(big.e - small.e);
    var s = 0u;
    if (d < 32u) { s = small.m >> d; }
    let r = dy_from_u64(add64(vec2<u32>(big.m, 0u), vec2<u32>(s, 0u)));
    return Dy(r.m, r.e + big.e);
}

fn sat_sub_u32(a: u32, b: u32) -> u32 { return select(0u, a - b, a > b); }

fn dy_rsqrt(a: Dy) -> Dy {
    var m2 = a.m;
    var e2 = a.e;
    if ((a.e & 1) != 0) { m2 = a.m >> 1u; e2 = a.e + 1; }
    var y: u32 = 3u << 28u;
    for (var i = 0; i < 6; i++) {
        let p = mul_wide(y, y);
        let y2 = (p.x >> 29u) | (p.y << 3u);
        let xy2 = mul_wide(m2, y2).y;
        let t = sat_sub_u32(3u << 29u, xy2);
        let q = mul_wide(y, t);
        y = (q.x >> 30u) | (q.y << 2u);
    }
    return dy_shl(dy_from_u32(y), -29 - (e2 + 32) / 2);
}

fn dy_recip(a: Dy) -> Dy {
    var y: u32 = 3u << 28u;
    for (var i = 0; i < 6; i++) {
        let xy = mul_wide(a.m, y).y;
        let t = sat_sub_u32(1u << 30u, xy);
        let q = mul_wide(y, t);
        y = (q.x >> 29u) | (q.y << 3u);
    }
    return dy_shl(dy_from_u32(y), -29 - 32 - a.e);
}

fn apply_mag(neg: bool, mag: u32, d: Dy, f: i32) -> i32 {
    if (mag == 0u || d.m == 0u) { return 0; }
    let p = mul_wide(mag, d.m);
    let s = -(d.e + f);
    var r: u32;
    if (s <= 0) {
        let l = bitcast<u32>(-s);
        if (l >= 32u) {
            r = SAT;
        } else {
            let t = shr64(p, 63u - l);
            if (t.x != 0u || t.y != 0u) {
                r = SAT;
            } else {
                let v = shl64(p, l);
                r = select(v.x, SAT, v.y != 0u || v.x > SAT);
            }
        }
    } else {
        let v = rnd_mag64(p, bitcast<u32>(s), neg);
        r = select(v.x, SAT, v.y != 0u || v.x > SAT);
    }
    let ri = bitcast<i32>(r);
    return select(ri, -ri, neg);
}

fn apply(acc: i32, d: Dy, f: i32) -> i32 {
    return apply_mag(acc < 0, uabs(acc), d, f);
}

// two's complement i64 in vec2
fn apply64(acc: vec2<u32>, d: Dy, f: i32) -> i32 {
    let neg = (acc.y >> 31u) != 0u;
    var mag = acc;
    if (neg) { mag = add64(vec2<u32>(~acc.x, ~acc.y), vec2<u32>(1u, 0u)); }
    if (mag.y == 0u && (mag.x >> 31u) == 0u) { return apply_mag(neg, mag.x, d, f); }
    let sh = 33u - clz64(mag);
    let m32 = rnd_mag64(mag, sh, neg).x;
    return apply_mag(neg, m32, dy_shl(d, bitcast<i32>(sh)), f);
}

fn i64_from_i32(x: i32) -> vec2<u32> {
    return vec2<u32>(bitcast<u32>(x), select(0u, 0xffffffffu, x < 0));
}

fn sext8(w: u32, b: u32) -> i32 {
    return (bitcast<i32>(w) << (24u - 8u * b)) >> 24u;
}

fn pack4(a: i32, b: i32, c: i32, d: i32) -> u32 {
    return (bitcast<u32>(a) & 0xffu) | ((bitcast<u32>(b) & 0xffu) << 8u) | ((bitcast<u32>(c) & 0xffu) << 16u) | (bitcast<u32>(d) << 24u);
}

fn quant1(x: i32, k: u32, am: u32) -> i32 {
    if (am == 0u) { return 0; } // all-zero row (Rust: quant8 early return)
    return qdiv(rsr32(uabs(x), k), am, 254u, x < 0);
}

// ---- int16 activations (W8A16), stored as two packed int8 planes ----
// x = 256*hi + lo' + 128 with hi = x >> 8 in [-128,127], lo' = (x & 255) - 128 in [-128,127].
// Then sum w*x = 256*sum(w*hi) + sum(w*lo') + 128*sum(w): two dot4I8Packed per 4 elements, exact.
fn quant16(x: i32, k: u32, am: u32) -> i32 {
    if (am == 0u) { return 0; }
    return qdiv(rsr32(uabs(x), k), am, 65534u, x < 0);
}

// int16 quantization of an i64 value given as (magnitude, sign)
fn quant16_64(mag: vec2<u32>, neg: bool, k: u32, am: u32) -> i32 {
    if (am == 0u) { return 0; }
    return qdiv(rsr64(mag, k).x, am, 65534u, neg);
}

fn row_scale(base: Dy, am: u32, k: u32, inv: Dy) -> Dy {
    if (am == 0u) { return dy_zero(); }
    return dy_mul(dy_shl(dy_mul(base, dy_from_u32(am)), bitcast<i32>(k)), inv);
}

fn hi_byte(x: i32) -> u32 { return bitcast<u32>(x >> 8u) & 0xffu; }
fn lo_byte(x: i32) -> u32 { return (bitcast<u32>(x) & 0xffu) ^ 0x80u; }

fn pack_hi(a: i32, b: i32, c: i32, d: i32) -> u32 {
    return hi_byte(a) | (hi_byte(b) << 8u) | (hi_byte(c) << 16u) | (hi_byte(d) << 24u);
}
fn pack_lo(a: i32, b: i32, c: i32, d: i32) -> u32 {
    return lo_byte(a) | (lo_byte(b) << 8u) | (lo_byte(c) << 16u) | (lo_byte(d) << 24u);
}

fn quant_scale16(base: Dy, amax: u32) -> Dy {
    let k = sat_sub_u32(bitlen32(amax), 16u);
    let am = rsr32(amax, k);
    return dy_mul(dy_shl(dy_mul(base, dy_from_u32(am)), bitcast<i32>(k)), INV32767);
}

// exact GEMM total: 256*acc_h + acc_l + 128*wsum (a8: acc_h only), as two's complement i64
fn gemm_total(acc_h: i32, acc_l: i32, wsum: i32, a8: bool) -> vec2<u32> {
    if (a8) { return i64_from_i32(acc_h); }
    let t = add64(shl64(i64_from_i32(acc_h), 8u), i64_from_i32(acc_l));
    return add64(t, shl64(i64_from_i32(wsum), 7u));
}
