var<workgroup> psh: array<i32, 384>;    // [GROUP][CH] probabilities
var<workgroup> kix: array<u32, 128>;    // [CH] head-vector index of each key
var<workgroup> part: array<i32, 3072>;  // [256 threads][GROUP][4]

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

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    let g = wid.y;
    let ch = wid.z;
    if (r >= call.n) { return; }
    let row = rows[r];
    let ks = keys_of(row);
    if (ch * CH >= ks.nk) { return; }
    let nch = (ks.nk + CH - 1u) / CH;
    let jn = min(CH, ks.nk - ch * CH);
    for (var jj = t; jj < jn; jj += 256u) { kix[jj] = kv_index(row, ks, g, ch * CH + jj); }
    for (var i = 0u; i < GROUP; i++) {
        let h = g * GROUP + i;
        var sum = 0u;
        for (var c = 0u; c < nch; c++) { sum += csum[ch_base(r, h) + c]; }
        let inv = 0xffffffffu / sum;
        for (var jj = t; jj < CH; jj += 256u) {
            var pv = 0;
            if (jj < jn) { pv = bitcast<i32>(att_prob(sc[sc_base(r, h) + ch * CH + jj], sum, inv)); }
            psh[i * CH + jj] = pv;
        }
    }
    workgroupBarrier();
    // thread: word w of the V vector (4 or 2 channels), keys jj = kg mod (64 / KW)
    let nkg = 256u / KW;
    let w = t % KW;
    let kg = t / KW;
    var a0 = 0; var a1 = 0; var a2 = 0; var a3 = 0;
    var b0 = 0; var b1 = 0; var b2 = 0; var b3 = 0;
    var c0 = 0; var c1 = 0; var c2 = 0; var c3 = 0;
    for (var jj = kg; jj < jn; jj += nkg) {
        let vw = vc[kix[jj] * KW + w];
        let p0 = psh[jj];
        let p1 = psh[CH + jj];
        let p2 = psh[2u * CH + jj];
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
    // thread t = channel c: sum the nkg key groups (exact i32: every partial is bounded by the total bound)
    var cpw = 4u;
    if (ATT16) { cpw = 2u; }
    let wc = t / cpw;
    let bc = t % cpw;
    if (t < 64u) {
        for (var i = 0u; i < GROUP; i++) {
            var s = 0;
            for (var k = 0u; k < nkg; k++) { s += part[(k * KW + wc) * 12u + i * 4u + bc]; }
            pacc[(ch_base(r, g * GROUP + i) + ch) * 64u + t] = s;
        }
    }
}
