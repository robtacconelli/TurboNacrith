// Causal windowed attention, one workgroup per (row, query head). Mirrors tn_cpu::attend.
@group(0) @binding(2) var<storage, read> rows: array<Row>;
@group(0) @binding(3) var<storage, read> qq: array<u32>;
@group(0) @binding(4) var<storage, read> qs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> kc: array<u32>;
@group(0) @binding(6) var<storage, read> ksc: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> vc: array<u32>;
@group(0) @binding(8) var<storage, read> vsc: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read> lut: array<u32>;     // att_exp2 (1024)
@group(0) @binding(10) var<storage, read_write> att: array<i32>;
@group(0) @binding(11) var<storage, read> rope: array<i32>;   // [pos][32][cos, sin] Q15

var<workgroup> sh: array<u32, W_MAX>;
var<workgroup> pacc: array<vec2<u32>, 256>;
var<workgroup> scale_b: vec2<u32>;

const I32_MIN: i32 = -2147483647 - 1;

fn key_idx(j: u32, nsk: u32, lo: u32, kbase: u32, sbase: u32, g: u32) -> u32 {
    if (j < nsk) { return (sbase + j) * NKV + g; }
    return (kbase + (lo + j - nsk) % p.cap) * NKV + g;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    let h = wid.y;
    if (r >= call.n) { return; }
    let row = rows[r];
    let g = h / GROUP;
    // keys: nsk sinks (unrotated K, rotated here to positions lo-nsk..lo-1), then positions lo..pos
    var lo = 0u;
    var nsk = 0u;
    if (row.pos >= p.window) {
        if (p.sinks > 0u) { nsk = p.sinks; lo = row.pos + 1u - (p.window - p.sinks); } else { lo = row.pos + 1u - p.window; }
    }
    let nk = nsk + row.pos - lo + 1u;
    let kbase = (p.layer * p.seqs + row.seq) * p.cap;
    let sbase = NLAYERS * p.seqs * p.cap + (p.layer * p.seqs + row.seq) * p.sinks;
    var q: array<u32, 16>;
    for (var i = 0u; i < 16u; i++) { q[i] = qq[r * (QD / 4u) + h * 16u + i]; }
    let qsd = dy_load(qs[r * NH + h]);

    var mx = I32_MIN;
    for (var j = t; j < nk; j += 64u) {
        var sc: i32;
        if (j < nsk) {
            // mirrors ints::sink_score_acc
            let idx = (sbase + j) * NKV + g;
            let e = lo - nsk + j;
            var acc = 0;
            for (var i = 0u; i < 32u; i++) {
                let cs = rope[e * 64u + 2u * i];
                let sn = rope[e * 64u + 2u * i + 1u];
                let ka = sext8(kc[idx * 16u + i / 4u], i % 4u);
                let kb = sext8(kc[idx * 16u + (i + 32u) / 4u], i % 4u);
                let k0 = srs32(ka * cs - kb * sn, 8u);
                let k1 = srs32(kb * cs + ka * sn, 8u);
                acc += sext8(q[i / 4u], i % 4u) * k0 + sext8(q[(i + 32u) / 4u], i % 4u) * k1;
            }
            sc = apply(acc, dy_shl(dy_mul(qsd, dy_load(ksc[idx])), -7), FS);
        } else {
            let idx = (kbase + (lo + j - nsk) % p.cap) * NKV + g;
            var acc = 0;
            for (var i = 0u; i < 16u; i++) { acc += dot4(q[i], kc[idx * 16u + i]); }
            sc = apply(acc, dy_mul(qsd, dy_load(ksc[idx])), FS);
        }
        sh[j] = bitcast<u32>(sc);
        mx = max(mx, sc);
    }
    mx = wg_max_i(t, mx);

    var psum = 0u;
    var emax = I32_MIN;
    for (var j = t; j < nk; j += 64u) {
        let idx = key_idx(j, nsk, lo, kbase, sbase, g);
        let d = bitcast<u32>(mx) - sh[j];
        let ip = d >> 10u;
        var pw = 0u;
        if (ip < 32u) { pw = lut[d & 1023u] >> ip; }
        psum += pw;
        sh[j] = pw;
        let vd = dy_load(vsc[idx]);
        if (vd.m != 0u) { emax = max(emax, vd.e); }
    }
    psum = wg_add_u(t, psum);
    emax = wg_max_i(t, emax);

    if (emax != I32_MIN) {
        for (var j = t; j < nk; j += 64u) {
            let idx = key_idx(j, nsk, lo, kbase, sbase, g);
            let vd = dy_load(vsc[idx]);
            var w = 0u;
            if (vd.m != 0u) { w = rsr64(mul_wide(sh[j], vd.m), bitcast<u32>(32 + emax - vd.e)).x; }
            sh[j] = w;
        }
    }
    workgroupBarrier();

    // P.V: thread t owns channel group cg (4 channels), keys j = kg mod 4
    let cg = t % 16u;
    let kg = t / 16u;
    var a0 = vec2<u32>(0u, 0u);
    var a1 = vec2<u32>(0u, 0u);
    var a2 = vec2<u32>(0u, 0u);
    var a3 = vec2<u32>(0u, 0u);
    if (emax != I32_MIN) {
        // |w * v| <= 2^16 * 128 = 2^23: up to 255 terms fit an i32 partial sum exactly
        var j = kg;
        while (j < nk) {
            var s0 = 0;
            var s1 = 0;
            var s2 = 0;
            var s3 = 0;
            let jend = min(nk, j + 4u * 255u);
            for (; j < jend; j += 4u) {
                let w = bitcast<i32>(sh[j]);
                let idx = key_idx(j, nsk, lo, kbase, sbase, g);
                let vw = vc[idx * 16u + cg];
                s0 += w * sext8(vw, 0u);
                s1 += w * sext8(vw, 1u);
                s2 += w * sext8(vw, 2u);
                s3 += w * sext8(vw, 3u);
            }
            a0 = add64(a0, i64_from_i32(s0));
            a1 = add64(a1, i64_from_i32(s1));
            a2 = add64(a2, i64_from_i32(s2));
            a3 = add64(a3, i64_from_i32(s3));
        }
    }
    pacc[t * 4u] = a0;
    pacc[t * 4u + 1u] = a1;
    pacc[t * 4u + 2u] = a2;
    pacc[t * 4u + 3u] = a3;
    if (t == 0u) {
        var sc = dy_zero();
        if (emax != I32_MIN) { sc = dy_shl(dy_recip(dy_from_u32(psum)), emax + 32); }
        scale_b = dy_pack(sc);
    }
    workgroupBarrier();
    // thread t (< 64) finalizes channel c = t: group cg = c / 4, byte b = c % 4
    let c = t;
    let cgc = c / 4u;
    let b = c % 4u;
    var acc = vec2<u32>(0u, 0u);
    for (var k = 0u; k < 4u; k++) { acc = add64(acc, pacc[(k * 16u + cgc) * 4u + b]); }
    att[r * QD + h * 64u + c] = apply64(acc, dy_load(scale_b), FX);
}
