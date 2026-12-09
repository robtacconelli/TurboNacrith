// silu(gate) * up + per-row int8 quantization. Mirrors ints::swiglu_quant.
@group(0) @binding(2) var<storage, read> y: array<i32>;      // [n][2*MLP]: gate | up (Q16)
@group(0) @binding(3) var<storage, read> silu_lut: array<i32>;
@group(0) @binding(4) var<storage, read_write> xh: array<u32>;
@group(0) @binding(5) var<storage, read_write> xs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> xl: array<u32>;

const L: u32 = MLP;
const NG: u32 = L / 4u;
const GPT: u32 = (NG + 63u) / 64u;

fn silu_q16(g: i32) -> i32 {
    let LIM = 16 << 16u;
    if (g >= LIM) { return g; }
    if (g <= -LIM) { return 0; }
    let u = bitcast<u32>(g + LIM);
    let idx = u >> 10u;
    let fr = bitcast<i32>(u & 1023u);
    let a = silu_lut[idx];
    let b = silu_lut[idx + 1u];
    return a + (((b - a) * fr) >> 10u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    var sv: array<i32, 4 * GPT>;
    var uv: array<i32, 4 * GPT>;
    var amax_s = 0u;
    var amax_u = 0u;
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 64u * i;
        for (var b = 0u; b < 4u; b++) {
            var s = 0;
            var u = 0;
            if (g < NG) {
                s = silu_q16(y[r * 2u * L + 4u * g + b]);
                u = y[r * 2u * L + L + 4u * g + b];
            }
            sv[4u * i + b] = s;
            uv[4u * i + b] = u;
            amax_s = max(amax_s, uabs(s));
            amax_u = max(amax_u, uabs(u));
        }
    }
    amax_s = wg_max_u(lid, amax_s);
    amax_u = wg_max_u(lid, amax_u);
    let ks = sat_sub_u32(bitlen32(amax_s), 15u);
    let ku = sat_sub_u32(bitlen32(amax_u), 15u);
    var amax = 0u;
    for (var i = 0u; i < 4u * GPT; i++) {
        let t = srs32(sv[i], ks) * srs32(uv[i], ku);
        sv[i] = t;
        amax = max(amax, uabs(t));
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
    let k = sat_sub_u32(bitlen32(amax), 16u);
    let am = rsr32(amax, k);
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 64u * i;
        if (g < NG) {
            let q0 = quant16(sv[4u * i], k, am);
            let q1 = quant16(sv[4u * i + 1u], k, am);
            let q2 = quant16(sv[4u * i + 2u], k, am);
            let q3 = quant16(sv[4u * i + 3u], k, am);
            xh[r * NG + g] = pack_hi(q0, q1, q2, q3);
            xl[r * NG + g] = pack_lo(q0, q1, q2, q3);
        }
    }
    let base = dy_shl(dy_from_u32(1u), bitcast<i32>(ks + ku) - 2 * FX);
    if (lid == 0u) { xs[r] = dy_pack(quant_scale16(base, amax)); }
}
