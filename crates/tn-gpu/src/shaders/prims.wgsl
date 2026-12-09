// Test kernel: evaluates the integer primitives on random inputs (compared with ints.rs).
@group(0) @binding(2) var<storage, read> inp: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> outp: array<u32>;

fn mk_dy(m: u32, e: u32) -> Dy {
    if ((e & 0x3fu) == 0u) { return dy_zero(); }
    return Dy(m | 0x80000000u, bitcast<i32>(e & 0x7fu) - 100);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= call.n) { return; }
    let v = inp[i];
    let a = v.x;
    let b = v.y;
    let c = v.z;
    let d = v.w;
    let d1 = mk_dy(b, c);
    let d2 = mk_dy(d, c >> 8u);
    let f = bitcast<i32>((c >> 16u) % 48u) - 8;
    var o: array<u32, 24>;
    o[0] = bitcast<u32>(apply(bitcast<i32>(a), d1, f));
    let m = dy_mul(d1, d2);
    o[1] = m.m; o[2] = bitcast<u32>(m.e);
    var r = dy_zero();
    if (d1.m != 0u) { r = dy_rsqrt(d1); }
    o[3] = r.m; o[4] = bitcast<u32>(r.e);
    var q = dy_zero();
    if (d1.m != 0u) { q = dy_recip(d1); }
    o[5] = q.m; o[6] = bitcast<u32>(q.e);
    let s = dy_add(d1, d2);
    o[7] = s.m; o[8] = bitcast<u32>(s.e);
    o[9] = bitcast<u32>(apply64(vec2<u32>(a, d), d1, f));
    let w = rsr64(mul_wide(a, b), c % 70u);
    o[10] = w.x; o[11] = w.y;
    let u = dy_from_u64(vec2<u32>(a, select(0u, d, (c & 1u) != 0u)));
    o[12] = u.m; o[13] = bitcast<u32>(u.e);
    o[14] = bitcast<u32>(srs32(bitcast<i32>(a), (c >> 4u) % 34u));
    o[15] = rsr32(b, (c >> 4u) % 34u);
    o[16] = bitcast<u32>(sat_add(bitcast<i32>(a), bitcast<i32>(d)));
    o[17] = bitcast<u32>(dot4(a, b));
    o[18] = bitcast<u32>(quant1(bitcast<i32>(a) >> 8u, (c >> 8u) % 9u, (d >> 7u) | 1u));
    let mw = mul_wide(a, b);
    o[19] = mw.x; o[20] = mw.y;
    o[21] = bitcast<u32>(apply(bitcast<i32>(a) >> (c % 32u), d1, f));
    o[22] = bitlen32(a >> (b % 32u));
    o[23] = clz64(vec2<u32>(a >> (b % 32u), select(0u, d >> (c % 32u), (c & 2u) != 0u)));
    for (var k = 0u; k < 24u; k++) { outp[i * 24u + k] = o[k]; }
}
