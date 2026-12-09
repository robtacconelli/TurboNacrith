// Split attention (shared by att_score / att_exp / att_pv / att_out). Mirrors tn_cpu::attend.
// Keys of a row are cut into chunks of CH; one workgroup per (row, KV group, chunk) handles the
// GROUP query heads of the KV group, so each K/V vector is loaded once for the 3 heads.
// All steps are exact integer operations, so the split does not change any bit.
@group(0) @binding(2) var<storage, read> rows: array<Row>;
@group(0) @binding(3) var<storage, read> qq: array<u32>;
@group(0) @binding(4) var<storage, read> qs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> kc: array<u32>;
@group(0) @binding(6) var<storage, read> ksc: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> vc: array<u32>;
@group(0) @binding(8) var<storage, read> ksink: array<i32>;   // sink K before RoPE, Q16
@group(0) @binding(9) var<storage, read> lut: array<u32>;     // exp LUT (1024, Q16)
@group(0) @binding(10) var<storage, read_write> sc: array<u32>;   // [n][NH][W_MAX] score, then e
@group(0) @binding(11) var<storage, read> rope: array<i32>;   // [pos][32][cos, sin] Q14
@group(0) @binding(12) var<storage, read> vscale: array<vec4<u32>>; // [layer][kv][64]: (s, inv)
@group(0) @binding(13) var<storage, read_write> cmax: array<i32>;   // [n][NH][MAXCH]
@group(0) @binding(14) var<storage, read_write> csum: array<u32>;   // [n][NH][MAXCH]
@group(0) @binding(15) var<storage, read_write> pacc: array<i32>;   // [n][NH][MAXCH][64]

const CH: u32 = 128u;
const MAXCH: u32 = W_MAX / CH;
const I32_MIN: i32 = -2147483647 - 1;

struct Keys { lo: u32, nsk: u32, nk: u32 }

fn keys_of(row: Row) -> Keys {
    var lo = 0u;
    var nsk = 0u;
    if (row.pos >= p.window) {
        if (p.sinks > 0u) { nsk = p.sinks; lo = row.pos + 1u - (p.window - p.sinks); } else { lo = row.pos + 1u - p.window; }
    }
    return Keys(lo, nsk, nsk + row.pos - lo + 1u);
}

// head-vector index (in units of KW words) of key j
fn kv_index(row: Row, ks: Keys, g: u32, j: u32) -> u32 {
    if (j < ks.nsk) {
        return NLAYERS * p.seqs * p.cap * NKV + ((p.layer * p.seqs + row.seq) * p.sinks + j) * NKV + g;
    }
    return ((p.layer * p.seqs + row.seq) * p.cap + (ks.lo + j - ks.nsk) % p.cap) * NKV + g;
}

fn sext16(w: u32, hi: bool) -> i32 {
    if (hi) { return bitcast<i32>(w) >> 16u; }
    return (bitcast<i32>(w) << 16u) >> 16u;
}

fn sc_base(r: u32, h: u32) -> u32 { return (r * NH + h) * W_MAX; }
fn ch_base(r: u32, h: u32) -> u32 { return (r * NH + h) * MAXCH; }
