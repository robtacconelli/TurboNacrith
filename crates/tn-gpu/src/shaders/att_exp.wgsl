var<workgroup> red3u: array<u32, 384>;

fn att_weight(d: u32) -> u32 {
    if (d >= (1u << 24u)) { return 0u; }
    let tt = shr64(mul_wide(d, L2E_Q16), 18u).x;
    let ip = tt >> 10u;
    if (ip >= 17u) { return 0u; }
    return lut[tt & 1023u] >> ip;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    let g = wid.y;
    let ch = wid.z;
    if (r >= call.n) { return; }
    let row = rows[r];
    let ks = keys_of(row);
    if (ch * CH >= ks.nk) { return; }
    let nch = (ks.nk + CH - 1u) / CH;
    var sm = array<u32, 3>(0u, 0u, 0u);
    for (var i = 0u; i < GROUP; i++) {
        let h = g * GROUP + i;
        var mx = I32_MIN;
        for (var c = 0u; c < nch; c++) { mx = max(mx, cmax[ch_base(r, h) + c]); }
        for (var jj = t; jj < CH; jj += 128u) {
            let j = ch * CH + jj;
            if (j >= ks.nk) { break; }
            let e = att_weight(bitcast<u32>(mx) - sc[sc_base(r, h) + j]);
            sc[sc_base(r, h) + j] = e;
            sm[i] += e;
        }
    }
    for (var i = 0u; i < GROUP; i++) { red3u[i * 128u + t] = sm[i]; }
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
        if (t < s) {
            for (var i = 0u; i < GROUP; i++) { red3u[i * 128u + t] += red3u[i * 128u + t + s]; }
        }
        workgroupBarrier();
    }
    if (t < GROUP) { csum[ch_base(r, g * GROUP + t) + ch] = red3u[t * 128u]; }
}
