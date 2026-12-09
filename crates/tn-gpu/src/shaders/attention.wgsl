// Causal windowed attention with sinks, one workgroup per (row, query head). Mirrors tn_cpu::attend.
// ATT16 = false: int8 Q/K/V, 16-bit P; true: int16 Q/K/V, 15-bit P, i64 QK accumulation.
@group(0) @binding(2) var<storage, read> rows: array<Row>;
@group(0) @binding(3) var<storage, read> qq: array<u32>;
@group(0) @binding(4) var<storage, read> qs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> kc: array<u32>;
@group(0) @binding(6) var<storage, read> ksc: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> vc: array<u32>;
@group(0) @binding(8) var<storage, read> ksink: array<i32>;   // sink K before RoPE, Q16
@group(0) @binding(9) var<storage, read> lut: array<u32>;     // exp LUT (1024, Q16)
@group(0) @binding(10) var<storage, read_write> att: array<i32>;
@group(0) @binding(11) var<storage, read> rope: array<i32>;   // [pos][32][cos, sin] Q14
@group(0) @binding(12) var<storage, read> vscale: array<vec4<u32>>; // [layer][kv][64]: (s, inv)

var<workgroup> sh: array<u32, W_MAX>;
var<workgroup> qsh: array<i32, 64>;
var<workgroup> part: array<i32, 256>;

const I32_MIN: i32 = -2147483647 - 1;

fn sext16(w: u32, hi: bool) -> i32 {
    if (hi) { return bitcast<i32>(w) >> 16u; }
    return (bitcast<i32>(w) << 16u) >> 16u;
}

// element c of a packed head vector starting at word `base`
fn elem(buf_word: u32, c: u32) -> i32 {
    if (ATT16) { return sext16(buf_word, (c & 1u) != 0u); }
    return sext8(buf_word, c % 4u);
}
fn word_of(c: u32) -> u32 {
    if (ATT16) { return c / 2u; }
    return c / 4u;
}

fn att_weight(d: u32) -> u32 {
    if (d >= (1u << 24u)) { return 0u; }
    let t = shr64(mul_wide(d, L2E_Q16), 18u).x;
    let ip = t >> 10u;
    if (ip >= 17u) { return 0u; }
    return lut[t & 1023u] >> ip;
}

fn att_prob(e: u32, sum: u32) -> u32 {
    let n = add64(shl64(vec2<u32>(e, 0u), PB), vec2<u32>(sum / 2u, 0u));
    return div64_32(n, sum).x;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    let h = wid.y;
    if (r >= call.n) { return; }
    let row = rows[r];
    let g = h / GROUP;
    var lo = 0u;
    var nsk = 0u;
    if (row.pos >= p.window) {
        if (p.sinks > 0u) { nsk = p.sinks; lo = row.pos + 1u - (p.window - p.sinks); } else { lo = row.pos + 1u - p.window; }
    }
    let nk = nsk + row.pos - lo + 1u;
    let kbase = (p.layer * p.seqs + row.seq) * p.cap;
    let qbase = (r * NH + h) * KW;
    qsh[t] = elem(qq[qbase + word_of(t)], t);
    workgroupBarrier();
    let qsd = dy_load(qs[r * NH + h]);

    var mx = I32_MIN;
    for (var j = t; j < nk; j += 64u) {
        var sc: i32;
        if (j < nsk) {
            // sink: rotate the pre-RoPE K to position lo - nsk + j and quantize (= a fresh key)
            let sb = (((p.layer * p.seqs + row.seq) * p.sinks + j) * NKV + g) * 64u;
            let e = lo - nsk + j;
            var kt: array<i32, 64>;
            var amax = 0u;
            for (var i = 0u; i < 32u; i++) {
                let rr = rope_pair(ksink[sb + i], ksink[sb + i + 32u], rope[e * 64u + 2u * i], rope[e * 64u + 2u * i + 1u]);
                kt[i] = rr.x;
                kt[i + 32u] = rr.y;
                amax = max(amax, max(uabs(rr.x), uabs(rr.y)));
            }
            var ks = dy_zero();
            var acc = vec2<u32>(0u, 0u);
            if (amax != 0u) {
                var bits = 24u;
                var inv = INV127;
                if (ATT16) { bits = 16u; inv = INV32767; }
                let k = sat_sub_u32(bitlen32(amax), bits);
                let am = rsr32(amax, k);
                ks = row_scale(dy_shl(dy_from_u32(1u), -FX), am, k, inv);
                for (var i = 0u; i < 64u; i++) {
                    var kq: i32;
                    if (ATT16) { kq = quant16(kt[i], k, am); } else { kq = quant1(kt[i], k, am); }
                    acc = add64(acc, i64_from_i32(qsh[i] * kq));
                }
            }
            sc = apply64(acc, dy_mul(qsd, ks), FS - 3);
        } else {
            let idx = (kbase + (lo + j - nsk) % p.cap) * NKV + g;
            if (ATT16) {
                var acc = vec2<u32>(0u, 0u);
                for (var i = 0u; i < 32u; i++) {
                    let kw = kc[idx * KW + i];
                    let qw = qq[qbase + i];
                    // |a0 b0 + a1 b1| <= 2 * 32767^2 < 2^31
                    acc = add64(acc, i64_from_i32(sext16(qw, false) * sext16(kw, false) + sext16(qw, true) * sext16(kw, true)));
                }
                sc = apply64(acc, dy_mul(qsd, dy_load(ksc[idx])), FS - 3);
            } else {
                var acc = 0;
                for (var i = 0u; i < 16u; i++) { acc += dot4(qq[qbase + i], kc[idx * KW + i]); }
                sc = apply(acc, dy_mul(qsd, dy_load(ksc[idx])), FS - 3);
            }
        }
        sh[j] = bitcast<u32>(sc);
        mx = max(mx, sc);
    }
    mx = wg_max_i(t, mx);

    var sum = 0u;
    for (var j = t; j < nk; j += 64u) {
        let e = att_weight(bitcast<u32>(mx) - sh[j]);
        sum += e;
        sh[j] = e;
    }
    sum = wg_add_u(t, sum);
    for (var j = t; j < nk; j += 64u) {
        sh[j] = att_prob(sh[j], sum);
    }
    workgroupBarrier();

    // P.V: thread t owns word w = t % KW of the V head vector (4 or 2 channels) and keys
    // j = kg mod (64 / KW). Every partial sum is exact in i32: |sum| <= (2^PB + nk/2) * QMAXV < 2^31.
    let nkg = 64u / KW;
    let w = t % KW;
    let kg = t / KW;
    var a4: array<i32, 4>;
    for (var b = 0u; b < 4u; b++) { a4[b] = 0; }
    for (var j = kg; j < nk; j += nkg) {
        let pj = bitcast<i32>(sh[j]);
        if (pj == 0) { continue; }
        var idx: u32;
        if (j < nsk) {
            idx = NLAYERS * p.seqs * p.cap * NKV + ((p.layer * p.seqs + row.seq) * p.sinks + j) * NKV + g;
        } else {
            idx = (kbase + (lo + j - nsk) % p.cap) * NKV + g;
        }
        let vw = vc[idx * KW + w];
        if (ATT16) {
            a4[0] += pj * sext16(vw, false);
            a4[1] += pj * sext16(vw, true);
        } else {
            a4[0] += pj * sext8(vw, 0u);
            a4[1] += pj * sext8(vw, 1u);
            a4[2] += pj * sext8(vw, 2u);
            a4[3] += pj * sext8(vw, 3u);
        }
    }
    for (var b = 0u; b < 4u; b++) { part[t * 4u + b] = a4[b]; }
    workgroupBarrier();
    let c = t;
    var cpw = 4u;
    if (ATT16) { cpw = 2u; }
    let wc = c / cpw;
    let bc = c % cpw;
    var acc = 0;
    for (var k = 0u; k < nkg; k++) { acc += part[(k * KW + wc) * 4u + bc]; }
    let sv = vscale[(p.layer * NKV + g) * 64u + c].xy;
    att[r * QD + h * 64u + c] = apply(acc, dy_load(sv), FX - bitcast<i32>(PB));
}
