// Sum the per-chunk P.V partials, apply the static V scale (-> Q16), then per-row int16
// quantization for o_proj (mirrors attend's output + ints::att_out_quant). One workgroup per row.
@group(0) @binding(16) var<storage, read_write> xh: array<u32>;
@group(0) @binding(17) var<storage, read_write> xs: array<vec2<u32>>;
@group(0) @binding(18) var<storage, read_write> xl: array<u32>;

const NG: u32 = QD / 4u;
const GPT: u32 = (NG + 255u) / 256u;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    let row = rows[r];
    let nch = (keys_of(row).nk + CH - 1u) / CH;
    var v: array<i32, 4 * GPT>;
    var amax = 0u;
    for (var i = 0u; i < GPT; i++) {
        let gq = lid + 256u * i;
        for (var b = 0u; b < 4u; b++) {
            var x = 0;
            if (gq < NG) {
                let e = 4u * gq + b;
                let h = e / 64u;
                let c = e % 64u;
                var acc = 0;
                for (var k = 0u; k < nch; k++) { acc += pacc[(ch_base(r, h) + k) * 64u + c]; }
                let sv = vscale[(p.layer * NKV + h / GROUP) * 64u + c].xy;
                x = apply(acc, dy_load(sv), FX - bitcast<i32>(PB));
            }
            v[4u * i + b] = x;
            amax = max(amax, uabs(x));
        }
    }
    amax = wg256_max_u(lid, amax);
    let k = sat_sub_u32(bitlen32(amax), 16u);
    let am = rsr32(amax, k);
    for (var i = 0u; i < GPT; i++) {
        let gq = lid + 256u * i;
        if (gq < NG) {
            let q0 = quant16(v[4u * i], k, am);
            let q1 = quant16(v[4u * i + 1u], k, am);
            let q2 = quant16(v[4u * i + 2u], k, am);
            let q3 = quant16(v[4u * i + 3u], k, am);
            xh[r * NG + gq] = pack_hi(q0, q1, q2, q3);
            xl[r * NG + gq] = pack_lo(q0, q1, q2, q3);
        }
    }
    if (lid == 0u) { xs[r] = dy_pack(row_scale(dy_shl(dy_from_u32(1u), -FX), am, k, INV32767)); }
}
