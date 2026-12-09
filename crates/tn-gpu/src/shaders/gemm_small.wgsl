// Small-batch GEMM / GEMV: workgroup = 4 output columns x 8 rows, 16 threads split K per column.
// Integer partial sums: any split of K gives the same result.
@group(0) @binding(2) var<storage, read> x: array<u32>;       // [n][k4] packed int8
@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> w: array<u32>;       // [ncols][k4]
@group(0) @binding(5) var<storage, read> ws: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out: array<i32>;

var<workgroup> part: array<i32, 512>;  // [64 threads][8 rows]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let c0 = wid.x * 4u;
    let r0 = wid.y * 8u;
    let col = c0 + t / 16u;
    let lane = t % 16u;
    let nr = min(8u, call.n - r0);
    var acc: array<i32, 8>;
    for (var i = 0u; i < 8u; i++) { acc[i] = 0; }
    for (var kw = lane; kw < p.k4; kw += 16u) {
        let wv = w[col * p.k4 + kw];
        for (var i = 0u; i < 8u; i++) {
            if (i < nr) { acc[i] += dot4(x[(r0 + i) * p.k4 + kw], wv); }
        }
    }
    for (var i = 0u; i < 8u; i++) { part[t * 8u + i] = acc[i]; }
    workgroupBarrier();
    if (t < 32u) {
        let cl = t / 8u;
        let i = t % 8u;
        if (i < nr) {
            var s = 0;
            for (var l = 0u; l < 16u; l++) { s += part[(cl * 16u + l) * 8u + i]; }
            let rr = r0 + i;
            let cc = c0 + cl;
            let d = dy_mul(dy_load(xs[rr]), dy_load(ws[cc]));
            let o = rr * p.ncols + cc;
            if (p.mode == 0u) {
                out[o] = apply(s, d, p.f);
            } else {
                out[o] = sat_add(out[o], apply(s, d, FR));
            }
        }
    }
}
