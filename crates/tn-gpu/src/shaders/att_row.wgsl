// Whole attention of one row in one workgroup (for few rows, e.g. single-stream decode):
// score, softmax weights, probabilities, P.V and the int16 output quantization of
// att_score / att_exp / att_pv / att_out, with workgroup barriers in place of dispatch
// boundaries. Same integer operations, so the same bits.
@group(0) @binding(16) var<storage, read_write> xh: array<u32>;
@group(0) @binding(17) var<storage, read_write> xs: array<vec2<u32>>;
@group(0) @binding(18) var<storage, read_write> xl: array<u32>;

const NT: u32 = 256u;
var<workgroup> qe: array<i32, 192>;     // [GROUP][64] query elements
var<workgroup> qw: array<u32, 96>;      // [GROUP][KW] packed query words
var<workgroup> red3: array<i32, 768>;   // [GROUP][256]
var<workgroup> part: array<i32, 3072>;  // [256 threads][GROUP][4]
var<workgroup> osh: array<i32, 576>;    // [NH][64] attention output, Q16
var<workgroup> bc3: array<u32, 3>;

// exact (floor(n / s), n mod s) for n < 2^32, 0 < s < 2^28, given inv = floor((2^32 - 1) / s):
// the multiply-high estimate is at most 2 below the quotient.
fn divmod(n: u32, s: u32, inv: u32) -> vec2<u32> {
    var q = mul_wide(n, inv).y;
    var r = n - q * s;
    while (r >= s) { q += 1u; r -= s; }
    return vec2<u32>(q, r);
}

// floor((e * 2^PB + floor(sum / 2)) / sum), exact, for e <= 2^16 and sum < 2^28 (= ints::att_prob)
fn att_prob(e: u32, sum: u32, inv: u32) -> u32 {
    var d = divmod(e, sum, inv);
    var q = d.x;
    var rm = d.y;
    var bits = PB;
    while (bits >= 4u) {
        d = divmod(rm << 4u, sum, inv);
        q = (q << 4u) + d.x;
        rm = d.y;
        bits -= 4u;
    }
    if (bits > 0u) {
        d = divmod(rm << bits, sum, inv);
        q = (q << bits) + d.x;
        rm = d.y;
    }
    return q + divmod(rm + sum / 2u, sum, inv).x;
}

fn att_weight(d: u32) -> u32 {
    if (d >= (1u << 24u)) { return 0u; }
    let tt = shr64(mul_wide(d, L2E_Q16), 18u).x;
    let ip = tt >> 10u;
    if (ip >= 17u) { return 0u; }
    return lut[tt & 1023u] >> ip;
}


fn score3(r: u32, row: Row, ks: Keys, g: u32, j: u32, qsd: array<Dy, 3>) -> array<i32, 3> {
    var s3: array<i32, 3>;
    if (j < ks.nsk) {
        // sink: rotate the pre-RoPE K to position lo - nsk + j and quantize (= a fresh key)
        let sb = ((row.seq * p.sinks + j) * NKV + g) * 64u;
        let ro = (r * (1u + p.sinks) + 1u + j) * 64u;   // RoPE row of position lo - nsk + j
        var kt: array<i32, 64>;
        var amax = 0u;
        for (var i = 0u; i < 32u; i++) {
            let rr = rope_pair(ksink[sb + i], ksink[sb + i + 32u], rope[ro + 2u * i], rope[ro + 2u * i + 1u]);
            kt[i] = rr.x;
            kt[i + 32u] = rr.y;
            amax = max(amax, max(uabs(rr.x), uabs(rr.y)));
        }
        var kscale = dy_zero();
        var acc = array<vec2<u32>, 3>(vec2<u32>(0u, 0u), vec2<u32>(0u, 0u), vec2<u32>(0u, 0u));
        if (amax != 0u) {
            var bits = 24u;
            var inv = INV127;
            if (ATT16) { bits = 16u; inv = INV32767; }
            let k = sat_sub_u32(bitlen32(amax), bits);
            let am = rsr32(amax, k);
            kscale = row_scale(dy_shl(dy_from_u32(1u), -FX), am, k, inv);
            for (var c = 0u; c < 64u; c++) {
                var kq: i32;
                if (ATT16) { kq = quant16(kt[c], k, am); } else { kq = quant1(kt[c], k, am); }
                for (var i = 0u; i < GROUP; i++) { acc[i] = add64(acc[i], i64_from_i32(qe[i * 64u + c] * kq)); }
            }
        }
        for (var i = 0u; i < GROUP; i++) { s3[i] = apply64(acc[i], dy_mul(qsd[i], kscale), FS - 3); }
    } else {
        let idx = kv_index(row, ks, g, j);
        let kd = dy_load(ksc[idx]);
        if (ATT16) {
            var acc = array<vec2<u32>, 3>(vec2<u32>(0u, 0u), vec2<u32>(0u, 0u), vec2<u32>(0u, 0u));
            for (var w = 0u; w < 32u; w++) {
                let kw = kc[idx * KW + w];
                let k0 = sext16(kw, false);
                let k1 = sext16(kw, true);
                for (var i = 0u; i < GROUP; i++) {
                    let q = qw[i * KW + w];
                    // |a0 b0 + a1 b1| <= 2 * 32767^2 < 2^31
                    acc[i] = add64(acc[i], i64_from_i32(sext16(q, false) * k0 + sext16(q, true) * k1));
                }
            }
            for (var i = 0u; i < GROUP; i++) { s3[i] = apply64(acc[i], dy_mul(qsd[i], kd), FS - 3); }
        } else {
            var acc = array<i32, 3>(0, 0, 0);
            for (var w = 0u; w < 16u; w++) {
                let kw = kc[idx * KW + w];
                for (var i = 0u; i < GROUP; i++) { acc[i] += dot4(qw[i * KW + w], kw); }
            }
            for (var i = 0u; i < GROUP; i++) { s3[i] = apply(acc[i], dy_mul(qsd[i], kd), FS - 3); }
        }
    }
    return s3;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    let row = rows[r];
    let ks = keys_of(row);
    for (var g = 0u; g < NKV; g++) {
        if (t < 64u) {
            for (var i = 0u; i < GROUP; i++) {
                let h = g * GROUP + i;
                let qb = (r * NH + h) * KW;
                if (ATT16) { qe[i * 64u + t] = sext16(qq[qb + t / 2u], (t & 1u) != 0u); }
                else { qe[i * 64u + t] = sext8(qq[qb + t / 4u], t % 4u); }
                if (t < KW) { qw[i * KW + t] = qq[qb + t]; }
            }
        }
        workgroupBarrier();
        var qsd: array<Dy, 3>;
        for (var i = 0u; i < GROUP; i++) { qsd[i] = dy_load(qs[r * NH + g * GROUP + i]); }
        // 1. scores and their maxima
        var mx = array<i32, 3>(I32_MIN, I32_MIN, I32_MIN);
        for (var j = t; j < ks.nk; j += NT) {
            let s3 = score3(r, row, ks, g, j, qsd);
            for (var i = 0u; i < GROUP; i++) {
                sc[sc_base(r, g * GROUP + i) + j] = bitcast<u32>(s3[i]);
                mx[i] = max(mx[i], s3[i]);
            }
        }
        for (var i = 0u; i < GROUP; i++) { red3[i * NT + t] = mx[i]; }
        workgroupBarrier();
        for (var s = NT / 2u; s > 0u; s >>= 1u) {
            if (t < s) {
                for (var i = 0u; i < GROUP; i++) { red3[i * NT + t] = max(red3[i * NT + t], red3[i * NT + t + s]); }
            }
            workgroupBarrier();
        }
        let m0 = red3[0];
        let m1 = red3[NT];
        let m2 = red3[2u * NT];
        let mxa = array<i32, 3>(m0, m1, m2);
        workgroupBarrier();
        // 2. weights (each thread rewrites its own keys) and sums
        var sm = array<i32, 3>(0, 0, 0);
        for (var j = t; j < ks.nk; j += NT) {
            for (var i = 0u; i < GROUP; i++) {
                let o = sc_base(r, g * GROUP + i) + j;
                let e = att_weight(bitcast<u32>(mxa[i]) - sc[o]);
                sc[o] = e;
                sm[i] += bitcast<i32>(e);
            }
        }
        for (var i = 0u; i < GROUP; i++) { red3[i * NT + t] = sm[i]; }
        workgroupBarrier();
        for (var s = NT / 2u; s > 0u; s >>= 1u) {
            if (t < s) {
                for (var i = 0u; i < GROUP; i++) { red3[i * NT + t] += red3[i * NT + t + s]; }
            }
            workgroupBarrier();
        }
        if (t < GROUP) { bc3[t] = bitcast<u32>(red3[t * NT]); }
        workgroupBarrier();
        // 3. probabilities (own keys again), then P.V
        for (var i = 0u; i < GROUP; i++) {
            let sum = bc3[i];
            let inv = 0xffffffffu / sum;
            for (var j = t; j < ks.nk; j += NT) {
                let o = sc_base(r, g * GROUP + i) + j;
                sc[o] = att_prob(sc[o], sum, inv);
            }
        }
        storageBarrier();
        workgroupBarrier();
        let nkg = NT / KW;
        let w = t % KW;
        let kg = t / KW;
        var a0 = 0; var a1 = 0; var a2 = 0; var a3 = 0;
        var b0 = 0; var b1 = 0; var b2 = 0; var b3 = 0;
        var c0 = 0; var c1 = 0; var c2 = 0; var c3 = 0;
        for (var j = kg; j < ks.nk; j += nkg) {
            let vw = vc[kv_index(row, ks, g, j) * KW + w];
            let p0 = bitcast<i32>(sc[sc_base(r, g * GROUP) + j]);
            let p1 = bitcast<i32>(sc[sc_base(r, g * GROUP + 1u) + j]);
            let p2 = bitcast<i32>(sc[sc_base(r, g * GROUP + 2u) + j]);
            var v0: i32; var v1: i32; var v2 = 0; var v3 = 0;
            if (ATT16) {
                v0 = sext16(vw, false);
                v1 = sext16(vw, true);
            } else {
                v0 = sext8(vw, 0u);
                v1 = sext8(vw, 1u);
                v2 = sext8(vw, 2u);
                v3 = sext8(vw, 3u);
            }
            a0 += p0 * v0; a1 += p0 * v1; a2 += p0 * v2; a3 += p0 * v3;
            b0 += p1 * v0; b1 += p1 * v1; b2 += p1 * v2; b3 += p1 * v3;
            c0 += p2 * v0; c1 += p2 * v1; c2 += p2 * v2; c3 += p2 * v3;
        }
        let o = t * 12u;
        part[o] = a0; part[o + 1u] = a1; part[o + 2u] = a2; part[o + 3u] = a3;
        part[o + 4u] = b0; part[o + 5u] = b1; part[o + 6u] = b2; part[o + 7u] = b3;
        part[o + 8u] = c0; part[o + 9u] = c1; part[o + 10u] = c2; part[o + 11u] = c3;
        workgroupBarrier();
        if (t < 64u) {
            var cpw = 4u;
            if (ATT16) { cpw = 2u; }
            let wc = t / cpw;
            let bcn = t % cpw;
            for (var i = 0u; i < GROUP; i++) {
                var s = 0;
                for (var k = 0u; k < nkg; k++) { s += part[(k * KW + wc) * 12u + i * 4u + bcn]; }
                let sv = vscale[(p.layer * NKV + g) * 64u + t].xy;
                osh[(g * GROUP + i) * 64u + t] = apply(s, dy_load(sv), FX - bitcast<i32>(PB));
            }
        }
        workgroupBarrier();
    }
    // 4. int16 quantization of the row (= att_out)
    var amax = 0u;
    for (var e = t; e < QD; e += NT) { amax = max(amax, uabs(osh[e])); }
    amax = wg256_max_u(t, amax);
    let k = sat_sub_u32(bitlen32(amax), 16u);
    let am = rsr32(amax, k);
    let NG = QD / 4u;
    for (var gq = t; gq < NG; gq += NT) {
        let q0 = quant16(osh[4u * gq], k, am);
        let q1 = quant16(osh[4u * gq + 1u], k, am);
        let q2 = quant16(osh[4u * gq + 2u], k, am);
        let q3 = quant16(osh[4u * gq + 3u], k, am);
        xh[r * NG + gq] = pack_hi(q0, q1, q2, q3);
        xl[r * NG + gq] = pack_lo(q0, q1, q2, q3);
    }
    if (t == 0u) { xs[r] = dy_pack(row_scale(dy_shl(dy_from_u32(1u), -FX), am, k, INV32767)); }
}
