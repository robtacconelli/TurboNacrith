var<workgroup> psh: array<i32, 384>;    // [GROUP][CH] probabilities
var<workgroup> part: array<i32, 768>;   // [64 threads][GROUP][4]

// floor((e * 2^PB + floor(sum / 2)) / sum), exact, for e <= 2^16 and sum < 2^28 (= ints::att_prob)
fn att_prob(e: u32, sum: u32) -> u32 {
    var q = e / sum;
    var rm = e % sum;
    var bits = PB;
    while (bits >= 4u) {
        rm = rm << 4u;
        q = (q << 4u) + rm / sum;
        rm = rm % sum;
        bits -= 4u;
    }
    if (bits > 0u) {
        rm = rm << bits;
        q = (q << bits) + rm / sum;
        rm = rm % sum;
    }
    return q + (rm + sum / 2u) / sum;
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
    for (var i = 0u; i < GROUP; i++) {
        let h = g * GROUP + i;
        var sum = 0u;
        for (var c = 0u; c < nch; c++) { sum += csum[ch_base(r, h) + c]; }
        for (var jj = t; jj < CH; jj += 64u) {
            var pv = 0;
            if (jj < jn) { pv = bitcast<i32>(att_prob(sc[sc_base(r, h) + ch * CH + jj], sum)); }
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
        let vw = vc[kv_index(row, ks, g, ch * CH + jj) * KW + w];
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
