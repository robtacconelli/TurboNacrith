// Small-batch GEMM / GEMV: workgroup = 4 output columns x 8 rows, 16 threads split K per column.
// W8A16: the int16 activation is two int8 planes (hi, lo'); two dot4I8Packed per word.
// Per-thread and per-column partial sums are exact i32 (|sum w*hi| <= K*127*128 < 2^31).
@group(0) @binding(2) var<storage, read> xh: array<u32>;      // [n][k4] high bytes (or int8 activations if a8)
@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> w: array<u32>;       // [ncols][k4]
@group(0) @binding(5) var<storage, read> ws: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out: array<i32>;
@group(0) @binding(7) var<storage, read> xl: array<u32>;      // [n][k4] low bytes ^ 0x80
@group(0) @binding(8) var<storage, read> wsum: array<i32>;    // sum_k w[col][k]

var<workgroup> part_h: array<i32, 512>;  // [64 threads][8 rows]
var<workgroup> part_l: array<i32, 512>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let c0 = wid.x * 4u;
    let r0 = wid.y * 8u;
    let col = c0 + t / 16u;
    let lane = t % 16u;
    let nr = min(8u, call.n - r0);
    let a8 = p.a8 != 0u;
    var ah: array<i32, 8>;
    var al: array<i32, 8>;
    for (var i = 0u; i < 8u; i++) { ah[i] = 0; al[i] = 0; }
    for (var kw = lane; kw < p.k4; kw += 16u) {
        let wv = w[col * p.k4 + kw];
        for (var i = 0u; i < 8u; i++) {
            if (i < nr) {
                let o = (r0 + i) * p.k4 + kw;
                ah[i] += dot4(xh[o], wv);
                if (!a8) { al[i] += dot4(xl[o], wv); }
            }
        }
    }
    for (var i = 0u; i < 8u; i++) { part_h[t * 8u + i] = ah[i]; part_l[t * 8u + i] = al[i]; }
    workgroupBarrier();
    if (t < 32u) {
        let cl = t / 8u;
        let i = t % 8u;
        if (i < nr) {
            var sh = 0;
            var sl = 0;
            for (var l = 0u; l < 16u; l++) {
                sh += part_h[(cl * 16u + l) * 8u + i];
                sl += part_l[(cl * 16u + l) * 8u + i];
            }
            let rr = r0 + i;
            let cc = c0 + cl;
            let tot = gemm_total(sh, sl, wsum[cc], a8);
            let d = dy_mul(dy_load(xs[rr]), dy_load(ws[cc]));
            let o = rr * p.ncols + cc;
            if (p.mode == 0u) {
                out[o] = apply64(tot, d, p.f);
            } else {
                out[o] = sat_add(out[o], apply64(tot, d, FR));
            }
        }
    }
}
