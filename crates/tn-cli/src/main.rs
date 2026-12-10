//! tn: prototype CLI for the portable integer SmolLM2 engine.

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tn_model::{Backend, BackendOpts, QModel, Row};

mod bench;
mod check;
mod codec_cmd;
use tn_runtime::model_store;
use tn_runtime::provider as engine;
mod ui;

#[derive(Parser)]
#[command(name = "tn", version = tn_runtime::VERSION_LINE, long_version = tn_runtime::long_version(), about ="TurboNacrith: lossless text compression with an integer SmolLM2-135M that is bit-identical on CPU and any GPU")]
struct Cli {
    /// model folder (config.json, model.safetensors, tokenizer.json). Default: $TURBONACRITH_MODEL_DIR,
    /// else the per-user cache, where the model is downloaded on first use
    #[arg(long = "model-dir", alias = "model", global = true, env = "TURBONACRITH_MODEL_DIR")]
    model_dir: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compress a file to .tnc
    Compress(codec_cmd::CompressArgs),
    /// Decompress a .tnc file (verifies every block and the whole-file BLAKE3)
    Decompress(codec_cmd::DecompressArgs),
    /// Model registry, location and download
    Model {
        #[command(subcommand)]
        what: codec_cmd::ModelCmd,
    },
    /// Golden files: decode / re-encode reference .tnc files on every backend
    Golden {
        #[command(subcommand)]
        what: codec_cmd::GoldenCmd,
    },
    /// Tokenize a file (bytes, CRLF kept) and print the token count / hash
    Tokens {
        file: PathBuf,
        /// write the ids as little-endian u32
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Log2-probabilities (Q16) for every position of a file: BOS + tokens
    Logits {
        file: PathBuf,
        /// backend: cpu-scalar | cpu-simd | gpu[:adapter-substring][:manual]
        #[arg(long, default_value = "cpu-simd")]
        backend: String,
        /// only the first n positions
        #[arg(long)]
        n: Option<usize>,
        /// tokens per forward call
        #[arg(long, default_value_t = 512)]
        batch: usize,
        #[arg(long, default_value_t = 2048, value_parser = crate::parse_window)]
        window: usize,
        /// attention sinks kept when the window slides
        #[arg(long, default_value_t = 4)]
        sinks: usize,
        /// numerics-1 attention variant: int16 Q/K/V + 15-bit P (default: int8 + 16-bit P)
        #[arg(long)]
        att16: bool,
        /// write the full [n, vocab] i32 rows here
        #[arg(long)]
        out: Option<PathBuf>,
        /// write per-position (target CDF count, argmax) as u32 pairs here
        #[arg(long)]
        summary: Option<PathBuf>,
    },
    /// Compare backends bitwise
    Check {
        #[command(subcommand)]
        what: check::CheckCmd,
    },
    /// Speed measurements
    Bench {
        #[command(subcommand)]
        what: bench::BenchCmd,
    },
    /// Devices a run can use: the values of --device
    Devices {
        /// measure each device for a few seconds (compression rate, decoding step time)
        #[arg(long)]
        speed: bool,
        /// print each stage of the GPU setup with its elapsed time on stderr (adapter, device,
        /// every kernel pipeline, buffers, first forward pass): shows where a device stops
        #[arg(long)]
        verbose: bool,
    },
    /// List wgpu adapters
    Adapters,
    /// With a FILE: print the header and summary of a .tnc file. Without: the numerics version
    /// and the model fingerprint (every integer of the quantized model and its tables)
    Info {
        /// a .tnc file
        file: Option<PathBuf>,
        /// list every block
        #[arg(long)]
        blocks: bool,
        #[arg(long, default_value_t = 65536)]
        rope_max_pos: usize,
    },
}

struct LegacyCli {
    model: PathBuf,
}

/// An attention window for the model commands: 2 to 2048 keys. The integer bounds of the
/// numerics hold up to 2048 (docs/NUMERICS.md); no file format version allows more.
pub fn parse_window(s: &str) -> Result<usize, String> {
    match s.trim().parse::<usize>() {
        Ok(w) if (2..=tn_model::NUMERICS_1_WINDOW).contains(&w) => Ok(w),
        Ok(w) => Err(format!("window {w} is outside 2..={}", tn_model::NUMERICS_1_WINDOW)),
        Err(_) => Err(format!("'{s}' is not a number")),
    }
}

pub fn tokenize(model: &Path, file: &Path) -> Result<Vec<u32>> {
    let tok = tokenizers::Tokenizer::from_file(model.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    let bytes = std::fs::read(file).with_context(|| format!("read {}", file.display()))?;
    let text = String::from_utf8(bytes).context("file is not UTF-8")?;
    let enc = tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(enc.get_ids().to_vec())
}

pub fn load_model(dir: &Path, rope_max_pos: usize) -> Result<Arc<QModel>> {
    let t = Instant::now();
    // TN_ROPE_TABLE overrides the precomputed RoPE positions (rows beyond are computed on demand)
    let rope_max_pos = std::env::var("TN_ROPE_TABLE").ok().and_then(|v| v.parse().ok()).unwrap_or(rope_max_pos);
    let m = QModel::load(dir, rope_max_pos)?;
    eprintln!("model loaded + quantized in {:.2} s", t.elapsed().as_secs_f64());
    Ok(Arc::new(m))
}

pub fn make_backend(spec: &str, m: Arc<QModel>, opts: BackendOpts) -> Result<Box<dyn Backend>> {
    tn_cpu::check_opts(&opts)?;
    if spec == "cpu-scalar" {
        return Ok(Box::new(tn_cpu::CpuBackend::new(m, tn_cpu::gemm::Kernel::Scalar, opts)));
    }
    if spec == "cpu-simd" || spec == "cpu" {
        return Ok(Box::new(tn_cpu::CpuBackend::new(m, tn_cpu::gemm::Kernel::Simd, opts)));
    }
    if let Some(rest) = spec.strip_prefix("gpu") {
        let mut parts = rest.split(':').filter(|s| !s.is_empty());
        let name = parts.next().unwrap_or("");
        let manual = parts.any(|p| p == "manual");
        let g = tn_gpu::GpuBackend::new(m, opts, name, manual)?;
        return Ok(Box::new(g));
    }
    bail!("unknown backend {spec}")
}

/// BOS + tokens -> rows of sequence `seq`, positions 0..
pub fn rows_for(tokens: &[u32], seq: u32) -> Vec<Row> {
    std::iter::once(0u32).chain(tokens.iter().copied()).enumerate().map(|(p, t)| Row { seq, pos: p as u32, token: t }).collect()
}

pub fn hash_i32(h: u64, x: &[i32]) -> u64 {
    let mut b = Vec::with_capacity(8 + x.len() * 4);
    b.extend_from_slice(&h.to_le_bytes());
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    tn_model::hash_bytes(&b)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}{}", hint(&e));
        std::process::exit(1);
    }
}

/// What to do about an error, in command-line terms (the library's messages are neutral).
fn hint(e: &anyhow::Error) -> String {
    use tn_runtime::codec::CodecError;
    use tn_runtime::{ErrorKind, GpuError, ModelError};
    match tn_runtime::error_kind(e) {
        ErrorKind::Codec(CodecError::OutputExists { .. }) => " (use --force to overwrite)".into(),
        ErrorKind::Codec(CodecError::IsArchive { .. }) => ": `tn decompress FILE -o FOLDER`".into(),
        ErrorKind::Model(ModelError::Missing { dir, .. }) => format!(". Run `tn model download --model-dir {}` or point to a complete folder", dir.display()),
        ErrorKind::Model(ModelError::Mismatch { .. }) => ". Restore the files with `tn model download`".into(),
        ErrorKind::Gpu(GpuError::OutOfMemory) => ". Close other programs that use the GPU, or use --device cpu".into(),
        ErrorKind::Gpu(GpuError::DeviceLost(_)) => ". Run the command again, or use --device cpu".into(),
        ErrorKind::Gpu(GpuError::NoAdapter(_)) => " (`tn devices` lists the choices)".into(),
        ErrorKind::Gpu(GpuError::WrongResults { .. }) => " (--device cpu)".into(),
        ErrorKind::Gpu(GpuError::WrongResultsLater { .. }) => " (--device cpu)".into(),
        _ => String::new(),
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    // the codec commands resolve (and verify) the model themselves
    let cmd = match cli.cmd {
        Cmd::Compress(a) => return codec_cmd::compress(cli.model_dir, a),
        Cmd::Decompress(a) => return codec_cmd::decompress(cli.model_dir, a),
        Cmd::Model { what } => return codec_cmd::model(cli.model_dir, what),
        Cmd::Golden { what } => return codec_cmd::golden(cli.model_dir, what),
        Cmd::Info { file: Some(f), blocks, .. } => return codec_cmd::info(&f, blocks),
        Cmd::Bench { what: bench::BenchCmd::Codec { file, stream_counts, device, decode_device, codec, no_decode, save } } => {
            return codec_cmd::bench(cli.model_dir, &file, &stream_counts, &device, decode_device.as_deref(), &codec, no_decode, save.as_deref())
        }
        Cmd::Devices { speed, verbose } => {
            tn_gpu::set_verbose(verbose);
            for d in tn_runtime::devices() {
                println!("{:<34} {:<8} {:<13} {}", d.id, d.backend, format!("{:?}", d.kind), d.detail);
                if speed && d.id != "auto" {
                    let mut prov = engine::LocalProvider::new(cli.model_dir.clone(), &d.id, true);
                    match tn_runtime::benchmark(&mut prov, &tn_runtime::codec::Progress::new()) {
                        Ok(s) => {
                            let steps: Vec<String> = s
                                .decode_step_secs
                                .iter()
                                .zip(&s.decode_step_secs_start)
                                .map(|((n, full), (_, start))| format!("{n} stream(s) {:.1} ms/step = {:.0} tok/s ({:.1} ms at the start of a stream)", full * 1e3, *n as f64 / full, start * 1e3))
                                .collect();
                            println!("    compress {:.0} tok/s ({:.0} at the start of a stream); decode {}; load {:.1} s{}; device memory {} MB", s.compress_tokens_per_sec, s.compress_tokens_per_sec_start, steps.join(", "), s.load_secs, if s.load_included_download { " including the download" } else { "" }, s.engine.device_bytes >> 20);
                            println!("    estimate for a 150 KB text (42,000 tokens): extract {:.0} s as written by default (10 streams), {:.0} s with 1 stream", s.decode_secs(10, 4200), s.decode_secs(1, 42_000));
                            if s.engine.is_gpu {
                                println!("    {}", s.engine.self_test);
                            }
                        }
                        Err(e) => println!("    not usable: {e:#}"),
                    }
                }
            }
            return Ok(());
        }
        // needs no model
        Cmd::Check { what: check::CheckCmd::Rope { positions } } => return check::rope(positions),
        Cmd::Adapters => {
            for a in tn_gpu::list_adapters() {
                println!("{a}");
            }
            return Ok(());
        }
        c => c,
    };
    // research subcommands: any complete model folder
    let model = engine::model_dir(cli.model_dir.as_deref(), model_store::by_name(model_store::DEFAULT_MODEL)?, &model_store::Hooks::stderr())?;
    let cli = LegacyCli { model };
    match cmd {
        Cmd::Compress(_) | Cmd::Decompress(_) | Cmd::Model { .. } | Cmd::Golden { .. } | Cmd::Devices { .. } => unreachable!(),
        Cmd::Tokens { file, out } => {
            let ids = tokenize(&cli.model, &file)?;
            let bytes: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
            println!(
                "{} tokens, first {:?}, sum {}, hash {:016x}",
                ids.len(),
                &ids[..ids.len().min(10)],
                ids.iter().map(|&x| x as u64).sum::<u64>(),
                tn_model::hash_bytes(&bytes)
            );
            if let Some(o) = out {
                std::fs::write(o, bytes)?;
            }
        }
        Cmd::Logits { file, backend, n, batch, window, sinks, att16, out, summary } => {
            let ids = tokenize(&cli.model, &file)?;
            let mut rows = rows_for(&ids, 0);
            if let Some(n) = n {
                rows.truncate(n);
            }
            let m = load_model(&cli.model, (rows.len() + 1).next_power_of_two().max(4096))?;
            let voc = m.cfg.vocab;
            let mut be = make_backend(&backend, m.clone(), BackendOpts { window, sinks, att16, max_batch: batch, max_seqs: 1 })?;
            eprintln!("backend {}", be.name());
            let mut outf = match &out {
                Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
                None => None,
            };
            let mut sum: Vec<u32> = Vec::new();
            let mut buf = vec![0i32; batch * voc];
            let mut h = 0u64;
            let (mut cost_cdf, mut cost_raw) = (0f64, 0f64);
            let mut cnt = 0usize;
            let mut t_cdf = 0f64;
            let t = Instant::now();
            for (ci, chunk) in rows.chunks(batch).enumerate() {
                be.forward(chunk, Some(&mut buf))?;
                let tc = Instant::now();
                use rayon::prelude::*;
                // per position: (target count, argmax, raw float cost of the integer logits)
                let res: Vec<(u32, u32, f64)> = buf[..chunk.len() * voc]
                    .par_chunks(voc)
                    .enumerate()
                    .map(|(i, row)| {
                        let p = ci * batch + i;
                        let mut c = vec![0u32; voc];
                        tn_model::ints::cdf_counts(row, &m.tables.voc_exp2, &mut c);
                        let am = (0..voc).fold(0, |a, j| if c[j] > c[a] { j } else { a });
                        match rows.get(p + 1).map(|x| x.token as usize) {
                            Some(tg) => {
                                // report-only float softmax of the integer logits (natural log, Q.16)
                                let mx = *row.iter().max().unwrap() as f64;
                                let z: f64 = row.iter().map(|&x| ((x as f64 - mx) / 65536.0).exp()).sum();
                                let raw = -((row[tg] as f64 - mx) / 65536.0 - z.ln()) / std::f64::consts::LN_2;
                                (c[tg], am as u32, raw)
                            }
                            None => (0, am as u32, f64::NAN),
                        }
                    })
                    .collect();
                for (tc_, am, raw) in res {
                    if tc_ > 0 {
                        cost_cdf -= (tc_ as f64 / (1u64 << 24) as f64).log2();
                        cost_raw += raw;
                        cnt += 1;
                    }
                    sum.push(tc_);
                    sum.push(am);
                }
                t_cdf += tc.elapsed().as_secs_f64();
                h = hash_i32(h, &buf[..chunk.len() * voc]);
                if let Some(f) = outf.as_mut() {
                    use std::io::Write;
                    let bytes: Vec<u8> = buf[..chunk.len() * voc].iter().flat_map(|x| x.to_le_bytes()).collect();
                    f.write_all(&bytes)?;
                }
            }
            let dt = t.elapsed().as_secs_f64();
            let nbytes = std::fs::metadata(&file)?.len() as f64;
            println!(
                "{} positions, {:.1} tok/s (CDF+stats {:.1} s), {} targets: cdf {:.4} bits/token = {:.5} bpb (2^24 CDF), raw {:.4} bits/token = {:.5} bpb, logits hash {:016x}",
                rows.len(),
                rows.len() as f64 / dt,
                t_cdf,
                cnt,
                cost_cdf / cnt.max(1) as f64,
                cost_cdf / nbytes,
                cost_raw / cnt.max(1) as f64,
                cost_raw / nbytes,
                h
            );
            if let Some(p) = summary {
                std::fs::write(p, sum.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            }
        }
        Cmd::Check { what } => check::run(&cli.model, what)?,
        Cmd::Bench { what } => bench::run(&cli.model, what)?,
        Cmd::Adapters => unreachable!(),
        Cmd::Info { rope_max_pos, .. } => {
            let m = load_model(&cli.model, rope_max_pos)?;
            println!("numerics {}  model fingerprint {:016x}", tn_model::NUMERICS_VERSION, m.fingerprint());
        }
    }
    Ok(())
}
