var<workgroup> psh: array<i32, 384>;    // [GROUP][CH] probabilities
var<workgroup> kix: array<u32, 128>;    // [CH] head-vector index of each key
var<workgroup> part: array<i32, 768>;   // [64 threads][GROUP][4]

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

@compute @workgroup_size(64)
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
    for (var jj = t; jj < jn; jj += 64u) { kix[jj] = kv_index(row, ks, g, ch * CH + jj); }
    for (var i = 0u; i < GROUP; i++) {
        let h = g * GROUP + i;
        var sum = 0u;
        for (var c = 0u; c < nch; c++) { sum += csum[ch_base(r, h) + c]; }
        let inv = 0xffffffffu / sum;
        for (var jj = t; jj < CH; jj += 64u) {
            var pv = 0;
            if (jj < jn) { pv = bitcast<i32>(att_prob(sc[sc_base(r, h) + ch * CH + jj], sum, inv)); }
            psh[i * CH + jj] = pv;
        }
    }
    workgroupBarrier();
    // thread: word w of the V vector (4 or 2 channels), keys jj = kg mod (64 / KW)
    let nkg = 64u / KW;
    let w = t % KW;
    let kg = t / KW;
    var a: array<i32, 12>;
    for (var i = 0u; i < 12u; i++) { a[i] = 0; }
    for (var jj = kg; jj < jn; jj += nkg) {
        let vw = vc[kix[jj] * KW + w];
        for (var i = 0u; i < GROUP; i++) {
            let pj = psh[i * CH + jj];
            if (ATT16) {
                a[i * 4u] += pj * sext16(vw, false);
                a[i * 4u + 1u] += pj * sext16(vw, true);
            } else {
                a[i * 4u] += pj * sext8(vw, 0u);
                a[i * 4u + 1u] += pj * sext8(vw, 1u);
                a[i * 4u + 2u] += pj * sext8(vw, 2u);
                a[i * 4u + 3u] += pj * sext8(vw, 3u);
            }
        }
    }
    for (var i = 0u; i < 12u; i++) { part[t * 12u + i] = a[i]; }
    workgroupBarrier();
    // thread t = channel c: sum the nkg key groups (exact i32: every partial is bounded by the total bound)
    var cpw = 4u;
    if (ATT16) { cpw = 2u; }
    let wc = t / cpw;
    let bc = t % cpw;
    for (var i = 0u; i < GROUP; i++) {
        var s = 0;
        for (var k = 0u; k < nkg; k++) { s += part[(k * KW + wc) * 12u + i * 4u + bc]; }
        pacc[(ch_base(r, g * GROUP + i) + ch) * 64u + t] = s;
    }
}
