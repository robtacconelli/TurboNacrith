// Workgroup reductions (64 threads). Integer max/add: any order gives the same result.
var<workgroup> red_u: array<u32, 64>;
var<workgroup> red_i: array<i32, 64>;
var<workgroup> red_w: array<vec2<u32>, 64>;

fn wg_max_u(lid: u32, v: u32) -> u32 {
    red_u[lid] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) { red_u[lid] = max(red_u[lid], red_u[lid + s]); }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&red_u[0]);
    workgroupBarrier();
    return r;
}

fn wg_add_u(lid: u32, v: u32) -> u32 {
    red_u[lid] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) { red_u[lid] = red_u[lid] + red_u[lid + s]; }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&red_u[0]);
    workgroupBarrier();
    return r;
}

fn wg_max_i(lid: u32, v: i32) -> i32 {
    red_i[lid] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) { red_i[lid] = max(red_i[lid], red_i[lid + s]); }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&red_i[0]);
    workgroupBarrier();
    return r;
}

fn wg_max_64(lid: u32, v: vec2<u32>) -> vec2<u32> {
    red_w[lid] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) { red_w[lid] = max64(red_w[lid], red_w[lid + s]); }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&red_w[0]);
    workgroupBarrier();
    return r;
}

fn wg_add_64(lid: u32, v: vec2<u32>) -> vec2<u32> {
    red_w[lid] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) { red_w[lid] = add64(red_w[lid], red_w[lid + s]); }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&red_w[0]);
    workgroupBarrier();
    return r;
}

// Shared tail of every row quantizer: given my values t[0..n) (n multiple of 4, groups of 4
// consecutive elements), the row max and the base scale, returns the row scale.
fn quant_scale(base: Dy, amax: u32) -> Dy {
    let k = sat_sub_u32(bitlen32(amax), 24u);
    let am = rsr32(amax, k);
    return dy_mul(dy_shl(dy_mul(base, dy_from_u32(am)), bitcast<i32>(k)), INV127);
}

// 256-thread versions (row kernels)
var<workgroup> r256_u: array<u32, 256>;
var<workgroup> r256_w: array<vec2<u32>, 256>;

fn wg256_max_u(lid: u32, v: u32) -> u32 {
    r256_u[lid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) { r256_u[lid] = max(r256_u[lid], r256_u[lid + s]); }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&r256_u[0]);
    workgroupBarrier();
    return r;
}

fn wg256_max_64(lid: u32, v: vec2<u32>) -> vec2<u32> {
    r256_w[lid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) { r256_w[lid] = max64(r256_w[lid], r256_w[lid + s]); }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&r256_w[0]);
    workgroupBarrier();
    return r;
}

fn wg256_add_64(lid: u32, v: vec2<u32>) -> vec2<u32> {
    r256_w[lid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) { r256_w[lid] = add64(r256_w[lid], r256_w[lid + s]); }
        workgroupBarrier();
    }
    let r = workgroupUniformLoad(&r256_w[0]);
    workgroupBarrier();
    return r;
}
