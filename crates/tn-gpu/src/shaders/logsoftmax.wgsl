// In-place log-softmax over the vocab, Q16 log2 units. Mirrors ints::log_softmax_q16.
// 64 threads per row (the reductions are order-free integer max / u64 add).
@group(0) @binding(2) var<storage, read_write> lp: array<i32>;
@group(0) @binding(3) var<storage, read> exp_lut: array<u32>;  // 4096, Q30
@group(0) @binding(4) var<storage, read> log_lut: array<i32>;  // 4097, Q16

const I32_MIN: i32 = -2147483647 - 1;

fn shl64_any(x: vec2<u32>, k: u32) -> vec2<u32> {
    if (k < 32u) { return shl64(x, k); }
    return vec2<u32>(0u, x.x << (k - 32u));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    let base = r * VOCAB;
    var mx = I32_MIN;
    for (var i = t; i < VOCAB; i += 64u) { mx = max(mx, lp[base + i]); }
    mx = wg_max_i(t, mx);
    var s = vec2<u32>(0u, 0u);
    for (var i = t; i < VOCAB; i += 64u) {
        let d = bitcast<u32>(mx) - bitcast<u32>(lp[base + i]);
        let ip = d >> 16u;
        if (ip < 32u) { s = add64(s, vec2<u32>(exp_lut[(d >> 4u) & 4095u] >> ip, 0u)); }
    }
    s = wg_add_64(t, s);
    let n = 63u - clz64(s);
    let m = shl64_any(s, 63u - n);
    let idx = (m.y >> 19u) & 4095u;
    let fr = bitcast<i32>((m.y >> 3u) & 0xffffu);
    let a = log_lut[idx];
    let b = log_lut[idx + 1u];
    let ls = ((bitcast<i32>(n) - 30) << 16u) + a + (((b - a) * fr) >> 16u);
    for (var i = t; i < VOCAB; i += 64u) {
        lp[base + i] = lp[base + i] - mx - ls;
    }
}
