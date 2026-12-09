// RMSNorm (integer gamma) + per-row int8 quantization. One workgroup per row.
// Mirrors ints::rmsnorm_quant. Thread lid owns element groups g = lid + 64 i (4 elements each).
@group(0) @binding(2) var<storage, read> res: array<i32>;
@group(0) @binding(3) var<storage, read> gamma: array<i32>;
@group(0) @binding(4) var<storage, read_write> xh: array<u32>;
@group(0) @binding(5) var<storage, read_write> xs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> xl: array<u32>;

const NG: u32 = HIDDEN / 4u;
const GPT: u32 = (NG + 63u) / 64u;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    var v: array<i32, 4 * GPT>;
    var amax = 0u;
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 64u * i;
        for (var b = 0u; b < 4u; b++) {
            var x = 0;
            if (g < NG) { x = res[r * HIDDEN + 4u * g + b]; }
            v[4u * i + b] = x;
            amax = max(amax, uabs(x));
        }
    }
    amax = wg_max_u(lid, amax);
    if (amax == 0u) {
        for (var i = 0u; i < GPT; i++) {
            let g = lid + 64u * i;
            if (g < NG) { xh[r * NG + g] = 0u; xl[r * NG + g] = 0x80808080u; }
        }
        if (lid == 0u) { xs[r] = dy_pack(dy_zero()); }
        return;
    }
    let k1 = sat_sub_u32(bitlen32(amax), 15u);
    var ss = vec2<u32>(0u, 0u);
    var tmax = 0u;
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 64u * i;
        for (var b = 0u; b < 4u; b++) {
            if (g < NG) {
                let a = srs32(v[4u * i + b], k1);
                ss = add64(ss, vec2<u32>(bitcast<u32>(a * a), 0u));
                let t = a * gamma[4u * g + b];
                v[4u * i + b] = t;
                tmax = max(tmax, uabs(t));
            }
        }
    }
    ss = wg_add_64(lid, ss);
    tmax = wg_max_u(lid, tmax);
    let ms = dy_add(dy_shl(dy_mul(dy_from_u64(ss), INV_HIDDEN), 2 * bitcast<i32>(k1) - 2 * FR), EPS);
    let base = dy_shl(dy_mul(dy_load(p.dy0), dy_rsqrt(ms)), bitcast<i32>(k1) - FR);
    let k = sat_sub_u32(bitlen32(tmax), 16u);
    let am = rsr32(tmax, k);
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 64u * i;
        if (g < NG) {
            let q0 = quant16(v[4u * i], k, am);
            let q1 = quant16(v[4u * i + 1u], k, am);
            let q2 = quant16(v[4u * i + 2u], k, am);
            let q3 = quant16(v[4u * i + 3u], k, am);
            xh[r * NG + g] = pack_hi(q0, q1, q2, q3);
            xl[r * NG + g] = pack_lo(q0, q1, q2, q3);
        }
    }
    if (lid == 0u) { xs[r] = dy_pack(quant_scale16(base, tmax)); }
}
