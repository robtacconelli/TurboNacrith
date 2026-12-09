// Per (row, head slot): RoPE (q, k) + int8 quantization; q -> qq/qs, k/v -> KV cache.
// Slots 0..NH-1 = q heads, NH..NH+NKV-1 = k heads, then v heads. Mirrors ints::head_quant.
@group(0) @binding(2) var<storage, read> rows: array<Row>;
@group(0) @binding(3) var<storage, read> y: array<i32>;       // [n][QKVD] Q16
@group(0) @binding(4) var<storage, read> rope: array<i32>;    // [pos][32][cos, sin] Q15
@group(0) @binding(5) var<storage, read_write> qq: array<u32>;
@group(0) @binding(6) var<storage, read_write> qs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> kc: array<u32>;
@group(0) @binding(8) var<storage, read_write> ksc: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> vc: array<u32>;
@group(0) @binding(10) var<storage, read_write> vsc: array<vec2<u32>>;

var<workgroup> sa: array<i32, 64>;
var<workgroup> sq: array<i32, 64>;
var<workgroup> sq0: array<i32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) c: u32) {
    let r = wid.x;
    let slot = wid.y;
    if (r >= call.n) { return; }
    let row = rows[r];
    let x = y[r * QKVD + slot * 64u + c];
    let amax = wg_max_u(c, uabs(x));
    var t = x;
    var base = dy_shl(dy_from_u32(1u), -FX);
    if (slot < NH + NKV) {
        let k = sat_sub_u32(bitlen32(amax), 15u);
        sa[c] = srs32(x, k);
        workgroupBarrier();
        let i = c % 32u;
        let cs = rope[row.pos * 64u + 2u * i];
        let sn = rope[row.pos * 64u + 2u * i + 1u];
        if (c < 32u) {
            t = sa[c] * cs - sa[c + 32u] * sn;
        } else {
            t = sa[c] * cs + sa[c - 32u] * sn;
        }
        base = dy_shl(dy_from_u32(1u), bitcast<i32>(k) - FX - 15);
    }
    let tmax = wg_max_u(c, uabs(t));
    var q = 0;
    var s = dy_zero();
    if (tmax != 0u) {
        let k = sat_sub_u32(bitlen32(tmax), 24u);
        let am = rsr32(tmax, k);
        q = quant1(t, k, am);
        s = quant_scale(base, tmax);
    }
    sq[c] = q;
    // unrotated quantization (attention-sink copy of K), same rule as the V path
    var s0 = dy_zero();
    var q0 = 0;
    if (amax != 0u) {
        let k0 = sat_sub_u32(bitlen32(amax), 24u);
        q0 = quant1(x, k0, rsr32(amax, k0));
        s0 = quant_scale(dy_shl(dy_from_u32(1u), -FX), amax);
    }
    sq0[c] = q0;
    workgroupBarrier();
    if (slot < NH) {
        if (c < 16u) { qq[r * (QD / 4u) + slot * 16u + c] = pack4(sq[4u * c], sq[4u * c + 1u], sq[4u * c + 2u], sq[4u * c + 3u]); }
        if (c == 0u) { qs[r * NH + slot] = dy_pack(dy_mul(s, ATT_C)); }
    } else {
        var g = slot - NH;
        let is_v = g >= NKV;
        if (is_v) { g -= NKV; }
        let cslot = row.pos % p.cap;
        let idx = ((p.layer * p.seqs + row.seq) * p.cap + cslot) * NKV + g;
        let w = pack4(sq[4u * (c % 16u)], sq[4u * (c % 16u) + 1u], sq[4u * (c % 16u) + 2u], sq[4u * (c % 16u) + 3u]);
        let sidx = NLAYERS * p.seqs * p.cap * NKV + ((p.layer * p.seqs + row.seq) * p.sinks + row.pos) * NKV + g;
        let is_sink = row.pos < p.sinks;
        if (is_v) {
            if (c < 16u) { vc[idx * 16u + c] = w; }
            if (c == 0u) { vsc[idx] = dy_pack(s); }
            if (is_sink) {
                if (c < 16u) { vc[sidx * 16u + c] = w; }
                if (c == 0u) { vsc[sidx] = dy_pack(s); }
            }
        } else {
            if (c < 16u) { kc[idx * 16u + c] = w; }
            if (c == 0u) { ksc[idx] = dy_pack(s); }
            if (is_sink) {
                let w0 = pack4(sq0[4u * (c % 16u)], sq0[4u * (c % 16u) + 1u], sq0[4u * (c % 16u) + 2u], sq0[4u * (c % 16u) + 3u]);
                if (c < 16u) { kc[sidx * 16u + c] = w0; }
                if (c == 0u) { ksc[sidx] = dy_pack(s0); }
            }
        }
    }
}
