// Per (row, head slot): q/k: RoPE (Q.14 table, i64) + dynamic int8 (or int16 if ATT16)
// quantization; v: static per-channel quantization. Writes qq/qs and the KV cache; sink
// positions also keep their pre-RoPE K (Q.16, i32) and a copy of V.
// Slots 0..NH-1 = q heads, NH..NH+NKV-1 = k heads, then v heads. Mirrors tn_cpu (key_from_q16).
@group(0) @binding(2) var<storage, read> rows: array<Row>;
@group(0) @binding(3) var<storage, read> y: array<i32>;       // [n][QKVD] Q16
@group(0) @binding(4) var<storage, read> rope: array<i32>;    // [pos][32][cos, sin] Q14
@group(0) @binding(5) var<storage, read_write> qq: array<u32>;
@group(0) @binding(6) var<storage, read_write> qs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> kc: array<u32>;
@group(0) @binding(8) var<storage, read_write> ksc: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> vc: array<u32>;
@group(0) @binding(10) var<storage, read_write> ksink: array<i32>;
@group(0) @binding(11) var<storage, read> vscale: array<vec4<u32>>; // [layer][kv][64]: (s, inv)

var<workgroup> sa: array<i32, 64>;
var<workgroup> sq: array<i32, 64>;

fn pack_word(w: u32) -> u32 {
    if (ATT16) {
        return (bitcast<u32>(sq[2u * w]) & 0xffffu) | (bitcast<u32>(sq[2u * w + 1u]) << 16u);
    }
    return pack4(sq[4u * w], sq[4u * w + 1u], sq[4u * w + 2u], sq[4u * w + 3u]);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) c: u32) {
    let r = wid.x;
    let slot = wid.y;
    if (r >= call.n) { return; }
    let row = rows[r];
    let x = y[r * QKVD + slot * 64u + c];
    var s = dy_zero();
    if (slot < NH + NKV) {
        sa[c] = x;
        workgroupBarrier();
        let i = c % 32u;
        let rr = rope_pair(sa[i], sa[i + 32u], rope[r * (1u + p.sinks) * 64u + 2u * i], rope[r * (1u + p.sinks) * 64u + 2u * i + 1u]);
        let t = select(rr.x, rr.y, c >= 32u);
        let tmax = wg_max_u(c, uabs(t));
        var q = 0;
        if (tmax != 0u) {
            if (ATT16) {
                let k = sat_sub_u32(bitlen32(tmax), 16u);
                let am = rsr32(tmax, k);
                q = quant16(t, k, am);
                s = row_scale(dy_shl(dy_from_u32(1u), -FX), am, k, INV32767);
            } else {
                let k = sat_sub_u32(bitlen32(tmax), 24u);
                let am = rsr32(tmax, k);
                q = quant1(t, k, am);
                s = row_scale(dy_shl(dy_from_u32(1u), -FX), am, k, INV127);
            }
        }
        sq[c] = q;
    } else {
        let g = slot - NH - NKV;
        let inv = vscale[(p.layer * NKV + g) * 64u + c].zw;
        sq[c] = clamp(apply(x, dy_load(inv), 0), -QMAXV, QMAXV);
    }
    workgroupBarrier();
    if (slot < NH) {
        if (c < KW) { qq[(r * NH + slot) * KW + c] = pack_word(c); }
        if (c == 0u) { qs[r * NH + slot] = dy_pack(s); }
        return;
    }
    var g = slot - NH;
    let is_v = g >= NKV;
    if (is_v) { g -= NKV; }
    let idx = ((p.layer * p.seqs + row.seq) * p.cap + row.pos % p.cap) * NKV + g;
    let is_sink = row.pos < p.sinks;
    let sidx = NLAYERS * p.seqs * p.cap * NKV + ((p.layer * p.seqs + row.seq) * p.sinks + row.pos) * NKV + g;
    if (is_v) {
        if (c < KW) {
            let w = pack_word(c);
            vc[idx * KW + c] = w;
            if (is_sink) { vc[sidx * KW + c] = w; }
        }
    } else {
        if (c < KW) { kc[idx * KW + c] = pack_word(c); }
        if (c == 0u) { ksc[idx] = dy_pack(s); }
        if (is_sink) {
            ksink[(((p.layer * p.seqs + row.seq) * p.sinks + row.pos) * NKV + g) * 64u + c] = x;
        }
    }
}
