// H = silu(gate) * up (i64, Q.32) + int16 quantization. Mirrors ints::swiglu_quant.
@group(0) @binding(2) var<storage, read> y: array<i32>;      // [n][2*MLP]: gate | up (Q16)
@group(0) @binding(3) var<storage, read> silu_lut: array<i32>;
@group(0) @binding(4) var<storage, read_write> xh: array<u32>;
@group(0) @binding(5) var<storage, read_write> xs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> xl: array<u32>;

const L: u32 = MLP;
const NG: u32 = L / 4u;
const GPT: u32 = (NG + 255u) / 256u;

fn silu_q16(g: i32) -> i32 {
    let LIM = 16 << 16u;
    if (g >= LIM) { return g; }
    if (g <= -LIM) { return 0; }
    let u = bitcast<u32>(g + LIM);
    let idx = u >> 10u;
    let fr = bitcast<i32>(u & 1023u);
    let a = silu_lut[idx];
    let b = silu_lut[idx + 1u];
    return a + (((b - a) * fr + 512) >> 10u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    var hm: array<vec2<u32>, 4 * GPT>;
    var hn: array<bool, 4 * GPT>;
    var amax = vec2<u32>(0u, 0u);
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 256u * i;
        for (var b = 0u; b < 4u; b++) {
            var m = vec2<u32>(0u, 0u);
            var ng = false;
            if (g < NG) {
                let s = silu_q16(y[r * 2u * L + 4u * g + b]);
                let u = y[r * 2u * L + L + 4u * g + b];
                m = mul_wide(uabs(s), uabs(u));
                ng = (s < 0) != (u < 0);
            }
            hm[4u * i + b] = m;
            hn[4u * i + b] = ng;
            amax = max64(amax, m);
        }
    }
    amax = wg256_max_64(lid, amax);
    let k = sat_sub_u32(bitlen64(amax), 16u);
    let am = rsr64(amax, k).x;
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 256u * i;
        if (g < NG) {
            let q0 = quant16_64(hm[4u * i], hn[4u * i], k, am);
            let q1 = quant16_64(hm[4u * i + 1u], hn[4u * i + 1u], k, am);
            let q2 = quant16_64(hm[4u * i + 2u], hn[4u * i + 2u], k, am);
            let q3 = quant16_64(hm[4u * i + 3u], hn[4u * i + 3u], k, am);
            xh[r * NG + g] = pack_hi(q0, q1, q2, q3);
            xl[r * NG + g] = pack_lo(q0, q1, q2, q3);
        }
    }
    if (lid == 0u) { xs[r] = dy_pack(row_scale(dy_shl(dy_from_u32(1u), -2 * FX), am, k, INV32767)); }
}
