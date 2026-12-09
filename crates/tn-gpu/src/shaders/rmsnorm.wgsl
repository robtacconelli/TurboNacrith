// RMSNorm folded into the int16 quantization of the next linear input. One workgroup per row.
// Mirrors ints::rmsnorm_quant: ss = sum x^2 (u64), rms = isqrt(ss / HIDDEN + EPS_INT),
// Y = x * gamma (i64), int16 quantization of Y, scale = recip(rms) 2^-12 * am 2^k / 32767.
@group(0) @binding(2) var<storage, read> res: array<i32>;
@group(0) @binding(3) var<storage, read> gamma: array<i32>;
@group(0) @binding(4) var<storage, read_write> xh: array<u32>;
@group(0) @binding(5) var<storage, read_write> xs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> xl: array<u32>;

const NG: u32 = HIDDEN / 4u;
const GPT: u32 = (NG + 255u) / 256u;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    var ym: array<vec2<u32>, 4 * GPT>;   // |Y|
    var yn: array<bool, 4 * GPT>;        // Y < 0
    var ss = vec2<u32>(0u, 0u);
    var amax = vec2<u32>(0u, 0u);
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 256u * i;
        for (var b = 0u; b < 4u; b++) {
            var m = vec2<u32>(0u, 0u);
            var ng = false;
            if (g < NG) {
                let x = res[r * HIDDEN + 4u * g + b];
                let gm = gamma[4u * g + b];
                ss = add64(ss, mul_wide(uabs(x), uabs(x)));
                m = mul_wide(uabs(x), uabs(gm));
                ng = (x < 0) != (gm < 0);
            }
            ym[4u * i + b] = m;
            yn[4u * i + b] = ng;
            amax = max64(amax, m);
        }
    }
    ss = wg256_add_64(lid, ss);
    amax = wg256_max_64(lid, amax);
    let rms = isqrt64(add64(div64_32(ss, HIDDEN), vec2<u32>(EPS_INT, 0u)));
    let k = sat_sub_u32(bitlen64(amax), 16u);
    let am = rsr64(amax, k).x;
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 256u * i;
        if (g < NG) {
            let q0 = quant16_64(ym[4u * i], yn[4u * i], k, am);
            let q1 = quant16_64(ym[4u * i + 1u], yn[4u * i + 1u], k, am);
            let q2 = quant16_64(ym[4u * i + 2u], yn[4u * i + 2u], k, am);
            let q3 = quant16_64(ym[4u * i + 3u], yn[4u * i + 3u], k, am);
            xh[r * NG + g] = pack_hi(q0, q1, q2, q3);
            xl[r * NG + g] = pack_lo(q0, q1, q2, q3);
        }
    }
    if (lid == 0u) { xs[r] = dy_pack(row_scale(dy_shl(dy_recip(dy_from_u32(rms)), -FG), am, k, INV32767)); }
}
