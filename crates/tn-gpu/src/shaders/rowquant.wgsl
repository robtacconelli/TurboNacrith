// Per-row int8 quantization of the attention output (Q16). Mirrors ints::row_quant.
@group(0) @binding(2) var<storage, read> src: array<i32>;
@group(0) @binding(4) var<storage, read_write> xq: array<u32>;
@group(0) @binding(5) var<storage, read_write> xs: array<vec2<u32>>;

const L: u32 = QD;
const NG: u32 = L / 4u;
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
            if (g < NG) { x = src[r * L + 4u * g + b]; }
            v[4u * i + b] = x;
            amax = max(amax, uabs(x));
        }
    }
    amax = wg_max_u(lid, amax);
    if (amax == 0u) {
        for (var i = 0u; i < GPT; i++) {
            let g = lid + 64u * i;
            if (g < NG) { xq[r * NG + g] = 0u; }
        }
        if (lid == 0u) { xs[r] = dy_pack(dy_zero()); }
        return;
    }
    let k = sat_sub_u32(bitlen32(amax), 24u);
    let am = rsr32(amax, k);
    for (var i = 0u; i < GPT; i++) {
        let g = lid + 64u * i;
        if (g < NG) {
            xq[r * NG + g] = pack4(quant1(v[4u * i], k, am), quant1(v[4u * i + 1u], k, am),
                                   quant1(v[4u * i + 2u], k, am), quant1(v[4u * i + 3u], k, am));
        }
    }
    if (lid == 0u) { xs[r] = dy_pack(quant_scale(dy_shl(dy_from_u32(1u), -FX), amax)); }
}
