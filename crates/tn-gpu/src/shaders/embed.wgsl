@group(0) @binding(2) var<storage, read> rows: array<Row>;
@group(0) @binding(3) var<storage, read> emb: array<u32>;
@group(0) @binding(4) var<storage, read> emb_s: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> res: array<i32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (r >= call.n) { return; }
    let t = rows[r].token;
    let s = dy_load(emb_s[t]);
    for (var c = lid; c < HIDDEN; c += 64u) {
        let q = sext8(emb[t * (HIDDEN / 4u) + c / 4u], c % 4u);
        res[r * HIDDEN + c] = res_add(0, apply(q, s, FR));
    }
}
