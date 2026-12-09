// Tiled GEMM for large batches: 64x64 output tile, 256 threads, 4x4 outputs per thread,
// K staged through workgroup memory 64 elements (16 words per plane) at a time.
// W8A16 as two int8 planes (see gemm_small.wgsl); exact i32 partial sums, exact i64 total.
@group(0) @binding(2) var<storage, read> xh: array<u32>;
@group(0) @binding(3) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> w: array<u32>;
@group(0) @binding(5) var<storage, read> ws: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out: array<i32>;
@group(0) @binding(7) var<storage, read> xl: array<u32>;
@group(0) @binding(8) var<storage, read> wsum: array<i32>;

const BK: u32 = 16u;
const LD: u32 = 17u;
var<workgroup> Ah: array<u32, 1088>;  // 64 * 17
var<workgroup> Al: array<u32, 1088>;
var<workgroup> Bs: array<u32, 1088>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let c0 = wid.x * 64u;
    let r0 = wid.y * 64u;
    let tx = t % 16u;
    let ty = t / 16u;
    let a8 = p.a8 != 0u;
    var acch: array<i32, 16>;
    var accl: array<i32, 16>;
    for (var i = 0u; i < 16u; i++) { acch[i] = 0; accl[i] = 0; }
    for (var kb = 0u; kb < p.k4; kb += BK) {
        for (var e = 0u; e < 4u; e++) {
            let idx = t + 256u * e;
            let rr = idx / BK;
            let kw = idx % BK;
            var hv = 0u;
            var lv = 0u;
            if (r0 + rr < call.n) {
                let o = (r0 + rr) * p.k4 + kb + kw;
                hv = xh[o];
                if (!a8) { lv = xl[o]; }
            }
            Ah[rr * LD + kw] = hv;
            Al[rr * LD + kw] = lv;
            Bs[rr * LD + kw] = w[(c0 + rr) * p.k4 + kb + kw];
        }
        workgroupBarrier();
        for (var kw = 0u; kw < BK; kw++) {
            var a: array<u32, 4>;
            var l: array<u32, 4>;
            var b: array<u32, 4>;
            for (var i = 0u; i < 4u; i++) {
                a[i] = Ah[(ty + 16u * i) * LD + kw];
                l[i] = Al[(ty + 16u * i) * LD + kw];
                b[i] = Bs[(tx + 16u * i) * LD + kw];
            }
            for (var i = 0u; i < 4u; i++) {
                for (var j = 0u; j < 4u; j++) {
                    acch[i * 4u + j] += dot4(a[i], b[j]);
                    accl[i * 4u + j] += dot4(l[i], b[j]);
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
                let tot = gemm_total(acch[i * 4u + j], accl[i * 4u + j], wsum[cc], a8);
                let d = dy_mul(xd, dy_load(ws[cc]));
                let o = rr * p.ncols + cc;
                if (p.mode == 0u) {
                    out[o] = apply64(tot, d, p.f);
                } else {
                    out[o] = res_add(out[o], apply64(tot, d, FR));
                }
            }
        }
    }
}
