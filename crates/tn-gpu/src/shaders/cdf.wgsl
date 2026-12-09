// Coded CDF on the GPU (mirrors ints::cdf_counts + ints::cdf_query). One workgroup of 256 threads
// per row; thread t owns the contiguous token segment [t*SEG, (t+1)*SEG). The counts overwrite
// the logits in place; only (token, lo, hi) per row is read back.
@group(0) @binding(2) var<storage, read_write> lg: array<i32>;     // [n][VOCAB] logits -> counts
@group(0) @binding(3) var<storage, read> lut: array<u32>;          // 4096, Q30
@group(0) @binding(4) var<storage, read> qry: array<vec2<u32>>;    // (kind 0 = encode / 1 = decode, value)
@group(0) @binding(5) var<storage, read_write> ans: array<vec4<u32>>; // (token, lo, hi, 0)

const NT: u32 = 256u;
const SEG: u32 = (VOCAB + NT - 1u) / NT;
const CDF_TOTAL: u32 = 1u << 24u;
const I32_MIN: i32 = -2147483647 - 1;

var<workgroup> ri: array<i32, 256>;
var<workgroup> ru: array<u32, 256>;
var<workgroup> rw: array<vec2<u32>, 256>;
var<workgroup> pre: array<u32, 256>;
var<workgroup> found: vec4<u32>;

// floor(n / d) for u64 n < 2^55 and d > 0 with the quotient < 2^25: f32 estimate, exact fix-up
fn div_small(n: vec2<u32>, d: vec2<u32>) -> u32 {
    let nf = f32(n.y) * 4294967296.0 + f32(n.x);
    let df = f32(d.y) * 4294967296.0 + f32(d.x);
    var q = u32(clamp(floor(nf / df), 0.0, 33554432.0));
    loop {
        // r = n - q d (as i64)
        let hp = mul_wide(d.y, q);
        let qd = add64(mul_wide(d.x, q), vec2<u32>(0u, hp.x));
        if (hp.y != 0u || qd.y < hp.x || gt64(qd, n)) { q -= 1u; continue; }
        let r = add64(n, neg64(qd));
        if (!gt64(d, r)) { q += 1u; continue; }
        break;
    }
    return q;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    let base = r * VOCAB;
    let i0 = min(t * SEG, VOCAB);
    let i1 = min(i0 + SEG, VOCAB);
    // 1. max logit
    var mx = I32_MIN;
    for (var i = i0; i < i1; i++) { mx = max(mx, lg[base + i]); }
    ri[t] = mx;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (t < s) { ri[t] = max(ri[t], ri[t + s]); }
        workgroupBarrier();
    }
    mx = ri[0];
    workgroupBarrier();
    // 2. weights e (Q30) and their u64 sum; e is stored temporarily in place of the logit
    var sm = vec2<u32>(0u, 0u);
    for (var i = i0; i < i1; i++) {
        let d = bitcast<u32>(mx) - bitcast<u32>(lg[base + i]);   // max - L < 2^32
        let tt = shr64(mul_wide(d, L2E_Q16), 20u).x;          // < 2^32: d * 94548 < 2^49
        let ip = tt >> 12u;
        var e = 0u;
        if (ip < 31u) { e = lut[tt & 4095u] >> ip; }
        lg[base + i] = bitcast<i32>(e);
        sm = add64(sm, vec2<u32>(e, 0u));
    }
    rw[t] = sm;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (t < s) { rw[t] = add64(rw[t], rw[t + s]); }
        workgroupBarrier();
    }
    let sum = rw[0];
    workgroupBarrier();
    // 3. counts = floor(e * free / sum) + 1; segment sums; first argmax
    let free = CDF_TOTAL - VOCAB;
    var seg = 0u;
    var bestc = 0u;
    var besti = 0xffffffffu;
    for (var i = i0; i < i1; i++) {
        let e = bitcast<u32>(lg[base + i]);
        let c = div_small(mul_wide(e, free), sum) + 1u;
        lg[base + i] = bitcast<i32>(c);
        seg += c;
        if (c > bestc) { bestc = c; besti = i; }
    }
    ru[t] = seg;
    pre[t] = seg;
    rw[t] = vec2<u32>(bestc, besti);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (t < s) {
            ru[t] += ru[t + s];
            let a = rw[t];
            let b = rw[t + s];
            if (b.x > a.x || (b.x == a.x && b.y < a.y)) { rw[t] = b; }
        }
        workgroupBarrier();
    }
    let tot = ru[0];
    let best = rw[0].y;
    workgroupBarrier();
    // remainder to the first argmax
    if (best >= i0 && best < i1) {
        lg[base + best] = bitcast<i32>(bitcast<u32>(lg[base + best]) + (CDF_TOTAL - tot));
        pre[t] = seg + (CDF_TOTAL - tot);
    }
    workgroupBarrier();
    // 4. exclusive prefix over segments (thread 0, 256 adds)
    if (t == 0u) {
        var acc = 0u;
        for (var k = 0u; k < NT; k++) { let v = pre[k]; pre[k] = acc; acc += v; }
    }
    workgroupBarrier();
    // 5. query
    let q = qry[r];
    var lo = pre[t];
    var hit = false;
    if (q.x == 0u) {
        if (q.y >= i0 && q.y < i1) {
            for (var i = i0; i < q.y; i++) { lo += bitcast<u32>(lg[base + i]); }
            found = vec4<u32>(q.y, lo, lo + bitcast<u32>(lg[base + q.y]), 0u);
        }
    } else {
        let segend = select(CDF_TOTAL, pre[t + 1u], t + 1u < NT);
        if (i0 < i1 && q.y >= lo && q.y < segend) {
            for (var i = i0; i < i1; i++) {
                let c = bitcast<u32>(lg[base + i]);
                if (q.y < lo + c) { found = vec4<u32>(i, lo, lo + c, 0u); break; }
                lo += c;
            }
        }
    }
    workgroupBarrier();
    if (t == 0u) { ans[r] = found; }
}
