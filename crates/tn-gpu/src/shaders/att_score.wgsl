var<workgroup> qe: array<i32, 192>;     // [GROUP][64] query elements
var<workgroup> qw: array<u32, 96>;      // [GROUP][KW] packed query words
var<workgroup> red3: array<i32, 384>;   // [GROUP][128]

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    let g = wid.y;
    let ch = wid.z;
    if (r >= call.n) { return; }
    let row = rows[r];
    let ks = keys_of(row);
    if (ch * CH >= ks.nk) { return; }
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
    var mx = array<i32, 3>(I32_MIN, I32_MIN, I32_MIN);
    for (var jj = t; jj < CH; jj += 128u) {
        let j = ch * CH + jj;
        if (j >= ks.nk) { break; }
        var s3: array<i32, 3>;
        if (j < ks.nsk) {
            // sink: rotate the pre-RoPE K to position lo - nsk + j and quantize (= a fresh key)
            let sb = (((p.layer * p.seqs + row.seq) * p.sinks + j) * NKV + g) * 64u;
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
        for (var i = 0u; i < GROUP; i++) {
            sc[sc_base(r, g * GROUP + i) + j] = bitcast<u32>(s3[i]);
            mx[i] = max(mx[i], s3[i]);
        }
    }
    for (var i = 0u; i < GROUP; i++) { red3[i * 128u + t] = mx[i]; }
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
        if (t < s) {
            for (var i = 0u; i < GROUP; i++) { red3[i * 128u + t] = max(red3[i * 128u + t], red3[i * 128u + t + s]); }
        }
        workgroupBarrier();
    }
    if (t < GROUP) { cmax[ch_base(r, g * GROUP + t) + ch] = red3[t * 128u]; }
}
