// Tiled GEMM for large batches: 64x64 output tile, 256 threads, 4x4 outputs per thread,
// K staged through workgroup memory 64 int8 (16 words) at a time.
@group(0) @binding(2) var<storage, read> x: array<u32>;
@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> w: array<u32>;
@group(0) @binding(5) var<storage, read> ws: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out: array<i32>;

const BK: u32 = 16u;
const LD: u32 = 17u;
var<workgroup> As: array<u32, 1088>;  // 64 * 17
var<workgroup> Bs: array<u32, 1088>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let c0 = wid.x * 64u;
    let r0 = wid.y * 64u;
    let tx = t % 16u;
    let ty = t / 16u;
    var acc: array<i32, 16>;
    for (var i = 0u; i < 16u; i++) { acc[i] = 0; }
    for (var kb = 0u; kb < p.k4; kb += BK) {
        for (var e = 0u; e < 4u; e++) {
            let idx = t + 256u * e;
            let rr = idx / BK;
            let kw = idx % BK;
            var av = 0u;
            if (r0 + rr < call.n) { av = x[(r0 + rr) * p.k4 + kb + kw]; }
            As[rr * LD + kw] = av;
            Bs[rr * LD + kw] = w[(c0 + rr) * p.k4 + kb + kw];
        }
        workgroupBarrier();
        for (var kw = 0u; kw < BK; kw++) {
            var a: array<u32, 4>;
            var b: array<u32, 4>;
            for (var i = 0u; i < 4u; i++) {
                a[i] = As[(ty + 16u * i) * LD + kw];
                b[i] = Bs[(tx + 16u * i) * LD + kw];
            }
            for (var i = 0u; i < 4u; i++) {
                for (var j = 0u; j < 4u; j++) {
                    acc[i * 4u + j] += dot4(a[i], b[j]);
                }
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let rr = r0 + ty + 16u * i;
        if (rr < call.n) {
            let xd = dy_load(xs[rr]);
            for (var j = 0u; j < 4u; j++) {
                let cc = c0 + tx + 16u * j;
                let d = dy_mul(xd, dy_load(ws[cc]));
                let o = rr * p.ncols + cc;
                if (p.mode == 0u) {
                    out[o] = apply(acc[i * 4u + j], d, p.f);
                } else {
                    out[o] = sat_add(out[o], apply(acc[i * 4u + j], d, FR));
                }
            }
        }
    }
}
