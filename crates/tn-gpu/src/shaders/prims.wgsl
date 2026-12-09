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
    var o: array<u32, 33>;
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
    let x18 = bitcast<i32>(a) >> 8u;
    let k18 = (c >> 8u) % 9u;
    o[18] = bitcast<u32>(quant1(x18, k18, max((d >> 7u) | 1u, rsr32(uabs(x18), k18))));
    let mw = mul_wide(a, b);
    o[19] = mw.x; o[20] = mw.y;
    o[21] = bitcast<u32>(apply(bitcast<i32>(a) >> (c % 32u), d1, f));
    o[22] = bitlen32(a >> (b % 32u));
    o[23] = clz64(vec2<u32>(a >> (b % 32u), select(0u, d >> (c % 32u), (c & 2u) != 0u)));
    let w64 = vec2<u32>(a, d);
    o[24] = isqrt64(w64);
    let qd = div64_32(w64, (b >> 1u) | 1u);
    o[25] = qd.x; o[26] = qd.y;
    let rp = rope_pair(bitcast<i32>(a), bitcast<i32>(d), bitcast<i32>(b) >> 17u, bitcast<i32>(c) >> 17u);
    o[27] = bitcast<u32>(rp.x); o[28] = bitcast<u32>(rp.y);
    o[29] = bitcast<u32>(res_add(bitcast<i32>(a) >> 4u, bitcast<i32>(d)));
    let am = (b >> 16u) | 1u;
    o[30] = bitcast<u32>(qdiv(min(a >> 16u, am), am, 65534u, (c & 4u) != 0u));
    let rm = rnd_mag64(w64, c % 70u, (c & 8u) != 0u);
    o[31] = rm.x; o[32] = rm.y;
    for (var k = 0u; k < 33u; k++) { outp[i * 33u + k] = o[k]; }
}
