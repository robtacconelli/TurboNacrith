//! `tn check`: bitwise comparisons between backends.
use anyhow::{bail, Result};
use clap::Subcommand;
use std::path::Path;
use tn_cpu::gemm;
use tn_gpu::tests::{prims_gpu, prims_ref, Acts, MatmulTester, PRIM_OUTS};
use tn_gpu::Gpu;
use tn_model::ints::{self, Dy};
use tn_model::{BackendOpts, Row};

#[derive(Subcommand)]
pub enum CheckCmd {
    /// coder queries on the 2^24 CDF (forward_cdf) on every backend vs the host reference
    Cdf {
        file: std::path::PathBuf,
        #[arg(long, default_value_t = 300)]
        n: usize,
        #[arg(long, default_value = "cpu-simd,gpu")]
        backends: String,
        #[arg(long, default_value_t = 64)]
        batch: usize,
        #[arg(long)]
        att16: bool,
    },
    /// integer primitives (Dy, wide multiply, rounding shifts, dot4) on random inputs
    Prims {
        #[arg(long, default_value_t = 1 << 20)]
        n: usize,
        /// adapters (name substrings), comma separated
        #[arg(long, default_value = "nvidia,llvmpipe")]
        gpus: String,
    },
    /// int8 GEMM: CPU scalar vs CPU SIMD vs GPU small/tiled, native and manual dot4
    Matmul {
        #[arg(long, default_value = "nvidia,llvmpipe")]
        gpus: String,
        /// also test the real weight matrices of these layers
        #[arg(long, default_value = "0,15,29")]
        layers: String,
    },
    /// RoPE rows of every position below 2^24 against the pinned hash (no model needed)
    Rope {
        /// positions 0..N (the pinned hash covers 2^24; other values only print the hash)
        #[arg(long, default_value_t = tn_model::tables::ROPE_HASH_POSITIONS)]
        positions: usize,
    },
    /// full forward pass: backends x batch splits on the first n positions of a file
    Forward {
        file: std::path::PathBuf,
        #[arg(long, default_value_t = 300)]
        n: usize,
        /// backends, comma separated
        #[arg(long, default_value = "cpu-scalar,cpu-simd,gpu:nvidia,gpu:nvidia:manual,gpu:llvmpipe")]
        backends: String,
        /// batch splits to try (tokens per call), comma separated
        #[arg(long, default_value = "1,7,64,300")]
        splits: String,
        #[arg(long, default_value_t = 2048, value_parser = crate::parse_window)]
        window: usize,
        /// attention sinks kept when the window slides
        #[arg(long, default_value_t = 4)]
        sinks: usize,
        /// numerics-1 attention variant: int16 Q/K/V + 15-bit P (default: int8 + 16-bit P)
        #[arg(long)]
        att16: bool,
    },
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn u32(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }
    fn i8(&mut self) -> i8 {
        // full range incl. -128 to stress the kernels (production data is in [-127, 127])
        (self.next() >> 56) as u8 as i8
    }
}

fn special(r: &mut Rng) -> u32 {
    const S: [u32; 12] = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0xffff_ffff, 0xffff_fffe, 0x0000_ffff, 0x0001_0000, 0x4000_0000, 0xc000_0000];
    match r.next() % 4 {
        0 => S[(r.next() % 12) as usize],
        1 => r.u32() >> (r.next() % 32),
        _ => r.u32(),
    }
}

fn gpu_list(s: &str) -> Vec<&str> {
    s.split(',').filter(|x| !x.is_empty()).collect()
}

/// `tn check rope`: hash the RoPE rows of positions 0..n (`Tables::rope_rows_hash`, rows from
/// `rope_at` with 65536 precomputed, as the engine loads them by default) and compare the full
/// range with the pinned `ROPE_HASH`.
pub fn rope(n: usize) -> Result<()> {
    use tn_model::tables::{Tables, ROPE_HASH, ROPE_HASH_POSITIONS, ROPE_THETA};
    let t0 = std::time::Instant::now();
    let t = Tables::new(ROPE_THETA, 64, 65536);
    let h = t.rope_rows_hash(n);
    let secs = t0.elapsed().as_secs_f64();
    if n != ROPE_HASH_POSITIONS {
        println!("rope rows of positions 0..{n}: hash {h:016x} ({secs:.1} s; not the pinned range)");
        return Ok(());
    }
    if h != ROPE_HASH {
        bail!("rope rows of positions 0..{n}: hash {h:016x}, pinned {ROPE_HASH:016x} ({secs:.1} s)");
    }
    println!("rope rows of positions 0..{n}: hash {h:016x} = pinned ({secs:.1} s)");
    Ok(())
}

pub fn run(model: &Path, cmd: CheckCmd) -> Result<()> {
    match cmd {
        CheckCmd::Rope { positions } => rope(positions)?,
        CheckCmd::Prims { n, gpus } => {
            let mut r = Rng(12345);
            let inputs: Vec<[u32; 4]> = (0..n).map(|_| [special(&mut r), special(&mut r), r.u32(), special(&mut r)]).collect();
            let want: Vec<u32> = inputs.iter().flat_map(|&v| prims_ref(v)).collect();
            let mut bad_total = 0;
            for g in gpu_list(&gpus) {
                for manual in [false, true] {
                    let gpu = Gpu::new(g, manual)?;
                    let mut got = Vec::with_capacity(n * PRIM_OUTS);
                    for ch in inputs.chunks(1 << 18) {
                        got.extend(prims_gpu(&gpu, ch)?);
                    }
                    let mut bad = vec![0usize; PRIM_OUTS];
                    let mut first = None;
                    for i in 0..n {
                        for k in 0..PRIM_OUTS {
                            if got[i * PRIM_OUTS + k] != want[i * PRIM_OUTS + k] {
                                bad[k] += 1;
                                first.get_or_insert((i, k));
                            }
                        }
                    }
                    let tot: usize = bad.iter().sum();
                    bad_total += tot;
                    println!("prims {:>8} inputs on {:<50} mismatches {} {:?}", n, gpu.name(), tot, if tot > 0 { Some((&bad, first)) } else { None });
                    if let Some((i, k)) = first {
                        println!("  first: input {:08x?} out[{k}] gpu {:08x} cpu {:08x}", inputs[i], got[i * PRIM_OUTS + k], want[i * PRIM_OUTS + k]);
                    }
                }
            }
            if bad_total > 0 {
                bail!("primitive mismatches");
            }
        }
        CheckCmd::Matmul { gpus, layers } => matmul(model, &gpus, &layers)?,
        CheckCmd::Cdf { file, n, backends, batch, att16 } => {
            use tn_model::ints::{self, CdfQuery};
            let ids = crate::tokenize(model, &file)?;
            let mut rows = crate::rows_for(&ids, 0);
            rows.truncate(n);
            let n = rows.len();
            let m = crate::load_model(model, 65536)?;
            let voc = m.cfg.vocab;
            let opts = BackendOpts { window: 2048, sinks: 4, att16, max_batch: batch, max_seqs: 1 };
            // reference: logits from cpu-scalar, answers from ints::cdf_query
            let mut r = Rng(777);
            let queries: Vec<CdfQuery> = (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        CdfQuery::Encode(rows.get(i + 1).map(|x| x.token).unwrap_or(0))
                    } else {
                        CdfQuery::Decode(r.u32() >> 8)
                    }
                })
                .collect();
            let mut be = crate::make_backend("cpu-scalar", m.clone(), opts)?;
            let mut want = Vec::with_capacity(n);
            let mut lg = vec![0i32; batch * voc];
            let mut scratch = Vec::new();
            for (ci, ch) in rows.chunks(batch).enumerate() {
                be.forward(ch, Some(&mut lg))?;
                for i in 0..ch.len() {
                    want.push(ints::cdf_query(&lg[i * voc..(i + 1) * voc], &m.tables.voc_exp2, queries[ci * batch + i], &mut scratch));
                }
            }
            let mut bad = 0;
            for name in backends.split(',') {
                let mut be = crate::make_backend(name, m.clone(), opts)?;
                let mut got = vec![ints::CdfAnswer::default(); n];
                for (ci, ch) in rows.chunks(batch).enumerate() {
                    be.forward_cdf(ch, &queries[ci * batch..ci * batch + ch.len()], &mut got[ci * batch..])?;
                }
                let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                let first = got.iter().zip(&want).position(|(a, b)| a != b);
                println!("cdf {:<56} {n} queries, mismatches {diff} {:?}", be.name(), first.map(|i| (i, got[i], want[i])));
                bad += diff;
            }
            if bad > 0 {
                bail!("{bad} CDF answers differ");
            }
            println!("all CDF answers identical");
        }
        CheckCmd::Forward { file, n, backends, splits, window, sinks, att16 } => {
            let ids = crate::tokenize(model, &file)?;
            let mut rows = crate::rows_for(&ids, 0);
            rows.truncate(n);
            let n = rows.len();
            let m = crate::load_model(model, 65536)?;
            let voc = m.cfg.vocab;
            let splits: Vec<usize> = splits.split(',').map(|s| s.parse().unwrap()).collect();
            let maxb = *splits.iter().max().unwrap();
            let mut reference: Option<(String, Vec<i32>)> = None;
            let mut bad = 0;
            for be_name in backends.split(',') {
                let mut be = crate::make_backend(be_name, m.clone(), BackendOpts { window, sinks, att16, max_batch: maxb, max_seqs: 2 })?;
                for &sp in &splits {
                    be.reset();
                    let mut out = vec![0i32; n * voc];
                    // irregular split: alternate sp and sp/2+1 to vary composition
                    let mut i = 0;
                    let mut alt = false;
                    while i < n {
                        let len = if alt { (sp / 2 + 1).min(n - i) } else { sp.min(n - i) };
                        be.forward(&rows[i..i + len], Some(&mut out[i * voc..(i + len) * voc]))?;
                        i += len;
                        alt = !alt;
                    }
                    let h = crate::hash_i32(0, &out);
                    let status = match &reference {
                        None => {
                            reference = Some((format!("{} split {}", be.name(), sp), out));
                            "reference".to_string()
                        }
                        Some((rn, rv)) => {
                            let diff = rv.iter().zip(&out).filter(|(a, b)| a != b).count();
                            if diff > 0 {
                                bad += 1;
                                let first = rv.iter().zip(&out).position(|(a, b)| a != b).unwrap();
                                format!("DIFFERS from {rn}: {diff} values, first at row {} col {}", first / voc, first % voc)
                            } else {
                                "identical".to_string()
                            }
                        }
                    };
                    println!("{:<55} split {:>4}: hash {:016x} {}", be.name(), sp, h, status);
                }
                // multi-sequence batch: the same tokens as sequence 1, interleaved with another
                // sequence 0 shifted by one token, one row each per call (decode-style)
                if be_name.starts_with("gpu") || be_name == "cpu-simd" {
                    be.reset();
                    let other: Vec<Row> = rows.iter().map(|r| Row { seq: 0, pos: r.pos, token: (r.token + 1) % voc as u32 }).collect();
                    let mut out = vec![0i32; n * voc];
                    let mut buf = vec![0i32; 2 * voc];
                    for i in 0..n {
                        let call = [other[i], Row { seq: 1, ..rows[i] }];
                        be.forward(&call, Some(&mut buf))?;
                        out[i * voc..(i + 1) * voc].copy_from_slice(&buf[voc..2 * voc]);
                    }
                    let (rn, rv) = reference.as_ref().unwrap();
                    let diff = rv.iter().zip(&out).filter(|(a, b)| a != b).count();
                    if diff > 0 {
                        bad += 1;
                    }
                    println!(
                        "{:<55} 2-seq decode: hash {:016x} {}",
                        be.name(),
                        crate::hash_i32(0, &out),
                        if diff == 0 { "identical".to_string() } else { format!("DIFFERS from {rn}: {diff}") }
                    );
                }
            }
            if bad > 0 {
                bail!("{bad} forward comparisons differ");
            }
            println!("all forward outputs bit-identical");
        }
    }
    Ok(())
}

enum X {
    A8(Vec<i8>),
    A16(Vec<i16>),
}

fn ref_gemm(x: &X, xs: &[Dy], w: &[i8], ws: &[Dy], n: usize, m: usize, k: usize, f: i32, simd: bool) -> Vec<i32> {
    let mut acc = vec![0i64; n * m];
    match (x, simd) {
        (X::A8(v), false) => gemm::gemm_scalar(v, w, n, m, k, &mut acc),
        (X::A16(v), false) => gemm::gemm_scalar(v, w, n, m, k, &mut acc),
        (X::A8(v), true) => gemm::gemm_simd(&gemm::widen(v), w, n, m, k, &mut acc),
        (X::A16(v), true) => gemm::gemm_simd(v, w, n, m, k, &mut acc),
    }
    (0..n * m).map(|i| ints::apply64(acc[i], xs[i / m].mul(ws[i % m]), f)).collect()
}

type Case = (String, usize, usize, usize, X, Vec<Dy>, Vec<i8>, Vec<Dy>);

fn matmul(model: &Path, gpus: &str, layers: &str) -> Result<()> {
    let mut r = Rng(777);
    let mut cases: Vec<Case> = Vec::new();
    let rand_dy = |r: &mut Rng| Dy { m: r.u32() | 0x8000_0000, e: -(40 + (r.next() % 20) as i32) };
    let batches = [1usize, 2, 3, 5, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 100, 128, 255, 513, 1024];
    for &(m, k) in &[(64usize, 64usize), (960, 576), (576, 576), (3072, 576), (576, 1536), (128, 1536)] {
        for &n in &batches {
            if n > 128 && (m, k) != (576, 1536) && (m, k) != (3072, 576) {
                continue;
            }
            for a16 in [true, false] {
                if !a16 && n > 64 {
                    continue;
                }
                // full ranges (incl. -128 / -32768) to stress the kernels
                let x = if a16 { X::A16((0..n * k).map(|_| (r.next() >> 48) as u16 as i16).collect()) } else { X::A8((0..n * k).map(|_| r.i8()).collect()) };
                let w: Vec<i8> = (0..m * k).map(|_| r.i8()).collect();
                let xs = (0..n).map(|_| rand_dy(&mut r)).collect();
                let ws = (0..m).map(|_| rand_dy(&mut r)).collect();
                cases.push((format!("rand {} {n}x{k}*{m}", if a16 { "A16" } else { "A8" }), n, m, k, x, xs, w, ws));
            }
        }
    }
    // real weight matrices (with their scales), random int16 activations with realistic scales
    let qm = tn_model::QModel::load(model, 16)?;
    let act16 = |r: &mut Rng, len: usize| X::A16((0..len).map(|_| ((r.next() >> 48) as u16 as i16).max(-32767)).collect());
    for l in layers.split(',').filter(|s| !s.is_empty()) {
        let l: usize = l.parse()?;
        let lw = &qm.layers[l];
        for (nm, mat) in [("qkv", &lw.wqkv), ("o", &lw.wo), ("gate_up", &lw.wgu), ("down", &lw.wd)] {
            for &n in &[1usize, 8, 32, 512] {
                let x = act16(&mut r, n * mat.k);
                let xs = (0..n).map(|_| Dy { m: r.u32() | 0x8000_0000, e: -41 - (r.next() % 6) as i32 }).collect();
                cases.push((format!("layer {l} {nm} A16 n={n}"), n, mat.n, mat.k, x, xs, mat.q.clone(), mat.s.clone()));
            }
        }
    }
    let head_n = 64;
    cases.push((
        format!("head A16 n={head_n}"),
        head_n,
        qm.emb.n,
        qm.emb.k,
        act16(&mut r, head_n * qm.emb.k),
        (0..head_n).map(|_| Dy { m: r.u32() | 0x8000_0000, e: -41 }).collect(),
        qm.emb.q.clone(),
        qm.head_s.clone(),
    ));

    let mut gpus_t: Vec<(Gpu, MatmulTester)> = Vec::new();
    for g in gpu_list(gpus) {
        for manual in [false, true] {
            let gpu = Gpu::new(g, manual)?;
            let t = MatmulTester::new(&gpu);
            gpus_t.push((gpu, t));
        }
    }
    let mut bad = 0;
    let mut total = 0;
    for (name, n, m, k, x, xs, w, ws) in &cases {
        let f = if name.contains("layer") || name.contains("head") { 16 } else { 30 };
        let want = ref_gemm(x, xs, w, ws, *n, *m, *k, f, false);
        let mut line = format!("{name:<30}");
        let simd = ref_gemm(x, xs, w, ws, *n, *m, *k, f, true);
        let ok = simd == want;
        bad += !ok as usize;
        total += 1;
        line += if ok { " cpu-simd ok" } else { " cpu-simd DIFF" };
        for (gpu, t) in &gpus_t {
            for (variant, vtag) in tn_gpu::tests::GEMM_VARIANTS {
                let acts = match x {
                    X::A8(v) => Acts::A8(v),
                    X::A16(v) => Acts::A16(v),
                };
                let got = t.run(gpu, acts, xs, w, ws, *n, *m, *k, f, variant)?;
                let ok = got == want;
                bad += !ok as usize;
                total += 1;
                let tag = format!(
                    " {}{}-{}",
                    if gpu.info.name.to_lowercase().contains("llvmpipe") { "lvp" } else { "nv" },
                    if gpu.native_dot { "-dp4" } else { "-man" },
                    vtag
                );
                line += &tag;
                line += if ok { ":ok" } else { ":DIFF" };
            }
        }
        println!("{line}");
    }
    for (gpu, _) in &gpus_t {
        println!("adapter: {}", gpu.name());
    }
    println!("{} comparisons, {} mismatches", total, bad);
    if bad > 0 {
        bail!("matmul mismatches");
    }
    Ok(())
}
