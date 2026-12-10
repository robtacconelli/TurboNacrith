//! `tn compress`, `tn decompress`, `tn info <file>`, `tn bench codec`, `tn model`.

use crate::model_store;
use crate::ui::{commas, fmt_size, fmt_time, ProgressUi};
use anyhow::{bail, Context, Result};
use clap::{Args, Subcommand};
use std::fs::File;
use std::io::{BufReader, Cursor, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tn_codec::container::{self, hex};
use tn_codec::files;
use tn_codec::pipeline::{self, DecodeOptions, Params};
use tn_runtime::provider::CliProvider;
use tn_codec::Progress;

/// A block size: a size of at most 64 MiB (the largest block of format version 1).
fn parse_block_size(s: &str) -> Result<usize, String> {
    let v = parse_size(s)?;
    if v as u64 > container::MAX_BLOCK_SIZE {
        return Err(format!("'{s}' is above 64M, the largest block the format allows"));
    }
    Ok(v)
}

/// "4M", "512k", "1048576" -> bytes
fn parse_size(s: &str) -> Result<usize, String> {
    let t = s.trim();
    let (num, mult) = match t.chars().last().map(|c| c.to_ascii_lowercase()) {
        Some('k') => (&t[..t.len() - 1], 1usize << 10),
        Some('m') => (&t[..t.len() - 1], 1 << 20),
        Some('g') => (&t[..t.len() - 1], 1 << 30),
        _ => (t, 1),
    };
    let v: usize = num.trim().parse().map_err(|_| format!("'{s}' is not a size (examples: 1048576, 512k, 4M)"))?;
    v.checked_mul(mult).ok_or_else(|| format!("'{s}' is too large"))
}

#[derive(Args, Clone)]
pub struct CodecOpts {
    /// streams per block (upper bound); more streams decode faster and compress slightly worse
    #[arg(long, default_value_t = pipeline::DEFAULT_MAX_STREAMS)]
    pub streams: usize,
    /// a block gets one stream per this many tokens (up to --streams)
    #[arg(long, default_value_t = pipeline::DEFAULT_MIN_STREAM_TOKENS)]
    pub min_stream_tokens: usize,
    /// original bytes per block, e.g. 4M (at most 64M)
    #[arg(long, default_value = "4M", value_parser = parse_block_size)]
    pub block_size: usize,
    /// longest stream in tokens (bounds the model's position table)
    #[arg(long, default_value_t = pipeline::DEFAULT_STREAM_TOKEN_CAP)]
    pub max_stream_tokens: usize,
    /// int16 attention (default: int8). Not in format version 1: writes a draft file
    /// (format version 0, no compatibility promise)
    #[arg(long)]
    pub att16: bool,
    /// adaptive head (per-stream logit bias learned online); optional value K = learning rate
    /// 2^-K. Not in format version 1: writes a draft file (format version 0, no compatibility
    /// promise)
    #[arg(long, value_name = "K", num_args = 0..=1, default_missing_value = "10")]
    pub adaptive_head: Option<u32>,
    /// Brotli quality for binary data (0-11)
    #[arg(long, default_value_t = tn_codec::blob::DEFAULT_QUALITY)]
    pub binary_quality: u32,
}

impl CodecOpts {
    pub fn params(&self) -> Params {
        Params {
            block_size: self.block_size,
            max_streams: self.streams,
            min_stream_tokens: self.min_stream_tokens,
            stream_token_cap: self.max_stream_tokens,
            att16: self.att16,
            adaptive_head: self.adaptive_head,
            blob_quality: self.binary_quality,
            ..Default::default()
        }
    }
}

#[derive(Args)]
pub struct CompressArgs {
    /// one file, or several files and folders (they become an archive)
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,
    /// output file (default: INPUT.tnc for a single input)
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    #[command(flatten)]
    pub codec: CodecOpts,
    /// auto | cpu | gpu | gpu:<adapter name substring>
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// overwrite the output file
    #[arg(short, long)]
    pub force: bool,
    /// decode the result again and compare before keeping it (costs a full decompression)
    #[arg(long)]
    pub verify: bool,
    /// archives: store no modification times, permission bits or attributes, so the same
    /// folder gives the same bytes on every system
    #[arg(long)]
    pub no_meta: bool,
    /// also write the result (sizes, times, engine) as one JSON object to this file
    #[arg(long, value_name = "FILE")]
    pub stats_json: Option<PathBuf>,
    /// no progress line
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Args)]
pub struct DecompressArgs {
    pub input: PathBuf,
    /// output file (default: INPUT without .tnc); for an archive: the folder to extract into (default: the current folder)
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// auto | cpu | gpu | gpu:<adapter name substring>
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// decode at most this many streams in one model call (0 = all the device can hold)
    #[arg(long, default_value_t = 0)]
    pub max_batch_streams: usize,
    /// overwrite the output file
    #[arg(short, long)]
    pub force: bool,
    /// also write the result (sizes, times, engine) as one JSON object to this file
    #[arg(long, value_name = "FILE")]
    pub stats_json: Option<PathBuf>,
    /// no progress line
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Subcommand)]
pub enum GoldenCmd {
    /// decode every golden file on every device and re-encode its original: all bytes must match
    Check {
        /// folder with MANIFEST, NAME.orig and NAME.tnc files, or a folder of such folders
        /// (tests/golden: v1 and draft)
        dir: PathBuf,
        /// comma-separated devices (default: cpu and every wgpu adapter)
        #[arg(long)]
        devices: Option<String>,
        /// only decode
        #[arg(long)]
        no_encode: bool,
    },
    /// (re)create the .tnc files of a folder from its MANIFEST and .orig files (hand-built
    /// entries are made by `cargo test -p tn-codec --test golden_v1`)
    Make {
        dir: PathBuf,
        #[arg(long, default_value = "cpu")]
        device: String,
    },
}

#[derive(clap::Parser)]
#[command(no_binary_name = true)]
struct ManifestFlags {
    #[command(flatten)]
    codec: CodecOpts,
    /// write format version 0 (the draft goldens) also with settings that give version 1
    #[arg(long)]
    draft_format: bool,
    /// a file built by a test (`cargo test -p tn-codec --test golden_v1`), not by the
    /// writer: only decoded here, and NAME.orig is its content (for an archive: the files'
    /// bytes one after the other)
    #[arg(long)]
    hand_built: bool,
}

/// One MANIFEST entry.
struct GoldenEntry {
    name: String,
    params: Params,
    hand_built: bool,
}

/// MANIFEST lines: `name: compress flags`; `#` starts a comment.
fn read_manifest(dir: &Path) -> Result<Vec<GoldenEntry>> {
    use clap::Parser;
    let path = dir.join("MANIFEST");
    let text = std::fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let (name, flags) = line.split_once(':').with_context(|| format!("MANIFEST line without ':': {line}"))?;
        let f = ManifestFlags::try_parse_from(flags.split_whitespace()).map_err(|e| anyhow::anyhow!("MANIFEST entry {name}: {e}"))?;
        let mut p = f.codec.params();
        p.draft = f.draft_format;
        // golden bytes must not depend on the tool version
        p.creator = Some("tn golden".to_string());
        out.push(GoldenEntry { name: name.trim().to_string(), params: p, hand_built: f.hand_built });
    }
    Ok(out)
}

/// The golden folders below `dir`: `dir` itself if it has a MANIFEST, else its subfolders
/// that have one (tests/golden: `draft`, `v1`), each with the prefix its names get.
fn golden_sets(dir: &Path) -> Result<Vec<(PathBuf, String)>> {
    if dir.join("MANIFEST").is_file() {
        return Ok(vec![(dir.to_path_buf(), String::new())]);
    }
    let mut sets = Vec::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("cannot list {}", dir.display()))? {
        let p = e?.path();
        if p.join("MANIFEST").is_file() {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            sets.push((p, format!("{name}/")));
        }
    }
    sets.sort();
    if sets.is_empty() {
        bail!("{} has no MANIFEST, and no folder in it has one", dir.display());
    }
    Ok(sets)
}

/// cpu + one `gpu:<name>` per wgpu adapter
fn all_devices() -> Vec<String> {
    let mut d = vec!["cpu".to_string(), "cpu-scalar".to_string()];
    for a in tn_gpu::list_adapters() {
        let name = a.split(" | ").next().unwrap_or("");
        let short = name.split(['(', ':']).next().unwrap_or("").trim();
        if !short.is_empty() {
            d.push(format!("gpu:{short}"));
        }
    }
    d
}

/// A golden original: `NAME.orig` (one file) or `NAME.dir` (a folder, stored as an archive
/// without times and modes so that its bytes do not depend on the checkout).
enum GoldenOrig {
    File(Vec<u8>),
    Dir(PathBuf),
}

fn golden_orig(dir: &Path, name: &str) -> Result<GoldenOrig> {
    let d = dir.join(format!("{name}.dir"));
    if d.is_dir() {
        return Ok(GoldenOrig::Dir(d));
    }
    Ok(GoldenOrig::File(std::fs::read(dir.join(format!("{name}.orig"))).with_context(|| format!("{name}.orig"))?))
}

fn golden_encode(orig: &GoldenOrig, p: &Params, prov: &mut CliProvider) -> Result<(Vec<u8>, pipeline::CompressStats)> {
    let mut tnc = Vec::new();
    let st = match orig {
        GoldenOrig::File(data) => pipeline::compress(&mut &data[..], Some(data.len() as u64), &mut tnc, p, prov, &Progress::new())?,
        GoldenOrig::Dir(d) => {
            let mut found = tn_codec::archive::collect(std::slice::from_ref(d))?;
            found.strip_metadata();
            let mut src = tn_codec::archive::ArchiveSource::new(found.items);
            pipeline::compress_content(&mut src, None, &mut tnc, p, prov, &Progress::new())?
        }
    };
    Ok((tnc, st))
}

/// Decode `tnc` and compare with the original. Returns (identical, engine name).
fn golden_decode(orig: &GoldenOrig, tnc: &[u8], prov: &mut CliProvider) -> Result<(bool, Option<String>)> {
    match orig {
        GoldenOrig::File(data) => {
            let mut back = Vec::new();
            let st = pipeline::decompress(&mut Cursor::new(tnc), &mut back, prov, &DecodeOptions::default(), &Progress::new())?;
            Ok((&back == data, st.engine))
        }
        GoldenOrig::Dir(d) => {
            let idx = pipeline::scan(&mut Cursor::new(tnc), true)?;
            let entries = idx.trailer.entries.context("the golden file is not an archive")?;
            let tmp = std::env::temp_dir().join(format!("tn-golden-{}-{}", std::process::id(), d.file_name().unwrap().to_string_lossy()));
            let _ = std::fs::remove_dir_all(&tmp);
            let mut sink = tn_codec::archive::ArchiveSink::new(&tmp, entries.clone(), Default::default())?;
            let st = pipeline::decompress(&mut Cursor::new(tnc), &mut sink, prov, &DecodeOptions::default(), &Progress::new())?;
            sink.finish()?;
            // every entry equals the committed tree, and the tree has nothing else
            let parent = d.parent().unwrap_or(Path::new("."));
            let mut same = true;
            for e in entries.iter().filter(|e| e.kind == tn_codec::container::EntryKind::File) {
                same &= std::fs::read(tmp.join(&e.path)).ok() == std::fs::read(parent.join(&e.path)).ok();
            }
            let on_disk = tn_codec::archive::collect(std::slice::from_ref(d))?.items.len();
            same &= on_disk == entries.len();
            let _ = std::fs::remove_dir_all(&tmp);
            Ok((same, st.engine))
        }
    }
}

pub fn golden(model_dir: Option<PathBuf>, cmd: GoldenCmd) -> Result<()> {
    match cmd {
        GoldenCmd::Make { dir, device } => {
            let mut prov = CliProvider::new(model_dir, &device, true);
            for (set, prefix) in golden_sets(&dir)? {
                for g in read_manifest(&set)? {
                    if g.hand_built {
                        println!("{prefix}{:<12} hand-built: made by `cargo test -p tn-codec --test golden_v1` with TN_WRITE_GOLDEN=1", g.name);
                        continue;
                    }
                    let orig = golden_orig(&set, &g.name)?;
                    let (tnc, st) = golden_encode(&orig, &g.params, &mut prov)?;
                    std::fs::write(set.join(format!("{}.tnc", g.name)), &tnc)?;
                    println!("{prefix}{:<12} {:>6} B -> {:>5} B  {:>4} tokens, {} block(s), up to {} stream(s)", g.name, st.original, tnc.len(), st.tokens, st.blocks, st.max_streams);
                }
            }
            Ok(())
        }
        GoldenCmd::Check { dir, devices, no_encode } => {
            let mut sets = Vec::new();
            for (set, prefix) in golden_sets(&dir)? {
                sets.push((read_manifest(&set)?, set, prefix));
            }
            let devices: Vec<String> = match devices {
                Some(d) => d.split(',').map(|s| s.trim().to_string()).collect(),
                None => all_devices(),
            };
            let mut failures = 0;
            for dev in &devices {
                let mut prov = CliProvider::new(model_dir.clone(), dev, true);
                let t_dev = Instant::now();
                let mut engine = String::new();
                for (entries, set, prefix) in &sets {
                    for g in entries {
                        let name = format!("{prefix}{}", g.name);
                        let orig = if g.hand_built { GoldenOrig::File(std::fs::read(set.join(format!("{}.orig", g.name))).with_context(|| format!("{name}.orig"))?) } else { golden_orig(set, &g.name)? };
                        let tnc = std::fs::read(set.join(format!("{}.tnc", g.name))).with_context(|| format!("{name}.tnc"))?;
                        let t = Instant::now();
                        let dec = match golden_decode(&orig, &tnc, &mut prov) {
                            Ok((same, eng)) => {
                                if let Some(e) = eng {
                                    engine = e;
                                }
                                if same {
                                    "decode OK".to_string()
                                } else {
                                    failures += 1;
                                    "decode DIFFERS".to_string()
                                }
                            }
                            Err(e) => {
                                failures += 1;
                                format!("decode FAILED ({e:#})")
                            }
                        };
                        let td = t.elapsed().as_secs_f64();
                        let enc = if no_encode {
                            "encode skipped".to_string()
                        } else if g.hand_built {
                            "encode: hand-built (cargo test)".to_string()
                        } else {
                            match golden_encode(&orig, &g.params, &mut prov) {
                                Ok((again, _)) if again == tnc => "encode identical".to_string(),
                                Ok(_) => {
                                    failures += 1;
                                    "encode DIFFERS".to_string()
                                }
                                Err(e) => {
                                    failures += 1;
                                    format!("encode FAILED ({e:#})")
                                }
                            }
                        };
                        println!("{dev:<22} {name:<18} {dec:<10} {td:>6.1}s  {enc} {:>6.1}s", t.elapsed().as_secs_f64() - td);
                    }
                }
                println!("{dev:<22} done in {:.1}s on [{}]", t_dev.elapsed().as_secs_f64(), if engine.is_empty() { "no model needed" } else { &engine });
            }
            if failures > 0 {
                bail!("{failures} golden check(s) failed");
            }
            println!("all golden files decode and re-encode identically on {} device(s)", devices.len());
            Ok(())
        }
    }
}

#[derive(Subcommand)]
pub enum ModelCmd {
    /// models this build knows
    List,
    /// print the model directory that would be used
    Path,
    /// download the model files (all, or one with --only) and verify them
    Download {
        /// fetch only this file (config.json | tokenizer.json | model.safetensors)
        #[arg(long)]
        only: Option<String>,
    },
    /// check the files of the model directory against the pinned SHA-256
    Verify,
}

fn bpb(compressed: u64, original: u64) -> f64 {
    if original == 0 {
        0.0
    } else {
        compressed as f64 * 8.0 / original as f64
    }
}

fn size_line(original: u64, compressed: u64) -> String {
    if original == 0 {
        return format!("  compressed  {:>12} B", commas(compressed));
    }
    format!(
        "  compressed  {:>12} B   ratio {:.3}  ({:.2}%)  {:.4} bpb",
        commas(compressed),
        original as f64 / compressed.max(1) as f64,
        100.0 * compressed as f64 / original as f64,
        bpb(compressed, original)
    )
}

pub fn compress(model_dir: Option<PathBuf>, a: CompressArgs) -> Result<()> {
    let t0 = Instant::now();
    let output = match (&a.output, a.inputs.len()) {
        (Some(o), _) => o.clone(),
        (None, 1) => {
            // `dir/` -> `dir.tnc`
            let abs = std::path::absolute(&a.inputs[0]).unwrap_or_else(|_| a.inputs[0].clone());
            let name = abs.file_name().context("cannot name the output after this input; use -o")?;
            files::default_compressed_name(&a.inputs[0].with_file_name(name))
        }
        _ => bail!("several inputs make an archive: name it with -o FILE.tnc"),
    };
    let archive = files::needs_archive(&a.inputs);
    let params = a.codec.params();
    if params.format().0 == container::FORMAT_DRAFT {
        eprintln!("warning: --att16 and --adaptive-head are not part of format version 1: the output is a draft file (format version 0) with no compatibility promise");
    }
    let mut prov = CliProvider::new(model_dir, &a.device, a.quiet);
    let prog = Arc::new(Progress::new());
    let ui = ProgressUi::start("Compressing", prog.clone(), !a.quiet);
    let w = files::WriteOptions { overwrite: a.force, verify: a.verify, no_metadata: a.no_meta };
    let res = files::compress_paths_with(&a.inputs, &output, w, &params, &mut prov, &prog);
    ui.finish(res.is_ok());
    let (st, skipped) = res?;
    let wall = t0.elapsed().as_secs_f64();
    for s in &skipped {
        eprintln!("warning: not stored: {s}");
    }
    println!("{} -> {}", a.inputs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "), output.display());
    if archive {
        println!("  archive     {:>12} entries", commas(st.entries));
    }
    println!("  original    {:>12} B", commas(st.original));
    println!("{}", size_line(st.original, st.compressed));
    println!(
        "  content     {} tokens in {} block(s), up to {} stream(s); text {} B -> {} B, binary {} B -> {} B",
        commas(st.tokens),
        st.blocks,
        st.max_streams,
        commas(st.text_bytes),
        commas(st.stream_bytes),
        commas(st.binary_bytes),
        commas(st.blob_bytes)
    );
    println!(
        "  time        {} (model setup {}, coding {}, {} tok/s){}",
        fmt_time(wall),
        fmt_time(st.setup_secs),
        fmt_time(st.code_secs),
        commas((st.tokens as f64 / st.code_secs.max(1e-9)).round() as u64),
        st.engine.as_ref().map(|e| format!(" on {e}")).unwrap_or_default()
    );
    if a.verify {
        println!("  verified    the file was decoded again and matches the input");
    }
    let snap = prog.snapshot();
    println!("{}", split_line(&snap));
    if let Some(path) = &a.stats_json {
        let mut j = stats_json("compress", st.original, st.compressed, st.tokens, st.blocks, st.max_streams, st.engine.as_deref(), wall, st.setup_secs, st.code_secs, &snap);
        j["text_bytes"] = st.text_bytes.into();
        j["binary_bytes"] = st.binary_bytes.into();
        j["stream_bytes"] = st.stream_bytes.into();
        j["blob_bytes"] = st.blob_bytes.into();
        j["entries"] = st.entries.into();
        j["verified"] = a.verify.into();
        j["blake3"] = hex(&st.blake3).into();
        std::fs::write(path, format!("{j}\n")).with_context(|| format!("cannot write {}", path.display()))?;
    }
    Ok(())
}

/// The machine-readable result of a run (`--stats-json`). Times in seconds; the `*_secs`
/// buckets are those of `Progress` (with `--verify` they include the second pass).
#[allow(clippy::too_many_arguments)]
fn stats_json(op: &str, original: u64, compressed: u64, tokens: u64, blocks: u64, max_streams: usize, engine: Option<&str>, wall: f64, setup: f64, code: f64, s: &tn_codec::Snapshot) -> serde_json::Value {
    serde_json::json!({
        "op": op,
        "tn_version": env!("CARGO_PKG_VERSION"),
        "original_bytes": original,
        "compressed_bytes": compressed,
        "bpb": bpb(compressed, original),
        "tokens": tokens,
        "blocks": blocks,
        "max_streams": max_streams,
        "engine": engine,
        "wall_secs": wall,
        "setup_secs": setup,
        "code_secs": code,
        "tokens_per_sec": if code > 0.0 { tokens as f64 / code } else { 0.0 },
        "model_secs": s.model_ns as f64 / 1e9,
        "coder_secs": s.coder_ns as f64 / 1e9,
        "host_secs": s.host_ns as f64 / 1e9,
        "load_secs": s.load_ns as f64 / 1e9,
        "model_calls": s.steps,
    })
}

/// Where the time went (the buckets of `Progress`).
fn split_line(s: &tn_codec::Snapshot) -> String {
    let run = (s.model_ns + s.coder_ns + s.host_ns).max(1) as f64;
    let pct = |ns: u64| 100.0 * ns as f64 / run;
    format!(
        "  where       model {:.1}%, range coder {:.2}%, host (reading, tokenizer, Brotli, checksums, writing) {:.1}%; {} model call(s)",
        pct(s.model_ns),
        pct(s.coder_ns),
        pct(s.host_ns),
        commas(s.steps)
    )
}

pub fn decompress(model_dir: Option<PathBuf>, a: DecompressArgs) -> Result<()> {
    let t0 = Instant::now();
    let named = |e: anyhow::Error| e.context(a.input.display().to_string());
    let h = files::read_header(&a.input).map_err(named)?;
    let archive = h.content_kind == container::CONTENT_ARCHIVE;
    let output = match (&a.output, archive) {
        (Some(o), _) => o.clone(),
        (None, true) => PathBuf::from("."),
        (None, false) => files::default_decompressed_name(&a.input),
    };
    let mut prov = CliProvider::new(model_dir, &a.device, a.quiet);
    let prog = Arc::new(Progress::new());
    let ui = ProgressUi::start("Decompressing", prog.clone(), !a.quiet);
    let dopts = DecodeOptions { max_group: a.max_batch_streams };
    let res = if archive {
        let x = tn_codec::archive::ExtractOptions { overwrite: a.force, ..Default::default() };
        files::extract_archive(&a.input, &output, x, &dopts, &mut prov, &prog).map(|(st, rep)| (st, Some(rep)))
    } else {
        files::decompress_file(&a.input, &output, a.force, &dopts, &mut prov, &prog).map(|st| (st, None))
    };
    ui.finish(res.is_ok());
    let (st, report) = res.map_err(named)?;
    let wall = t0.elapsed().as_secs_f64();
    println!("{} -> {}", a.input.display(), output.display());
    if let Some(r) = &report {
        for s in &r.skipped {
            eprintln!("warning: {s}");
        }
        println!("  extracted   {} file(s), {} folder(s), {} link(s); every file checksum verified", commas(r.files), commas(r.dirs), commas(r.links));
    }
    println!("  original    {:>12} B   block checksums and BLAKE3 verified", commas(st.original));
    println!("{}", size_line(st.original, st.compressed));
    println!(
        "  time        {} (model setup {}, decoding {}, {} tok/s){}",
        fmt_time(wall),
        fmt_time(st.setup_secs),
        fmt_time(st.code_secs),
        commas((st.tokens as f64 / st.code_secs.max(1e-9)).round() as u64),
        st.engine.as_ref().map(|e| format!(" on {e}")).unwrap_or_default()
    );
    let snap = prog.snapshot();
    println!("{}", split_line(&snap));
    if let Some(path) = &a.stats_json {
        let mut j = stats_json("decompress", st.original, st.compressed, st.tokens, st.blocks, st.max_streams, st.engine.as_deref(), wall, st.setup_secs, st.code_secs, &snap);
        j["checksums_verified"] = true.into();
        std::fs::write(path, format!("{j}\n")).with_context(|| format!("cannot write {}", path.display()))?;
    }
    Ok(())
}

pub fn info(path: &Path, list_blocks: bool) -> Result<()> {
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let file_len = f.metadata()?.len();
    let mut r = BufReader::new(f);
    let h = container::Header::read(&mut r).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    let header_len = r.stream_position()?;
    println!("{}: TurboNacrith container, {} B", path.display(), commas(file_len));
    println!("  format version   {}{}", h.format_version, if h.is_frozen() { " (frozen format: readable by every later release)" } else { " (draft: no compatibility promise)" });
    println!("  numerics         {}", h.numerics);
    println!("  model            {} @ {}", h.model.repo, h.model.revision);
    println!("  weights sha256   {}", hex(&h.model.weights_sha256));
    println!("  tokenizer sha256 {}", hex(&h.tokenizer_sha256));
    println!("  context          window {} + {} attention sinks, int{} attention", h.window, h.sinks, h.attention_bits);
    let pred = if h.predictor.is_empty() { "LLM only".to_string() } else { h.predictor.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ") };
    println!("  predictor        {pred}");
    println!("  coder            id {} (rc56), CDF total 2^{}, min count {}", h.coder_id, h.cdf_bits, h.min_count);
    println!("  layout bounds    block <= {} B, <= {} streams per block, <= {} tokens per stream", commas(h.block_size), h.max_streams, commas(h.max_stream_tokens));
    if let Some(c) = &h.creator {
        println!("  creator          {c}");
    }
    for u in &h.unknown {
        println!("  unknown optional section {:#06x} ({} bytes)", u.tag, u.data.len());
    }
    println!("  header           {header_len} B");
    match pipeline::scan(&mut r, true) {
        Ok(idx) => {
            let t = &idx.trailer;
            println!("  original size    {} B", commas(t.original_size));
            println!("  BLAKE3           {}", hex(&t.checksum));
            if t.original_size > 0 {
                println!("  ratio            {:.3}  ({:.2}%)  {:.4} bpb (whole file)", t.original_size as f64 / file_len as f64, 100.0 * file_len as f64 / t.original_size as f64, bpb(file_len, t.original_size));
            }
            let (mut text, mut bin, mut sb, mut bb) = (0u64, 0u64, 0u64, 0u64);
            for b in &idx.blocks {
                text += b.meta.text_len();
                bin += b.meta.blob_raw_len;
                sb += b.meta.streams.iter().map(|s| s.1).sum::<u64>();
                bb += b.meta.blob_stored_len;
            }
            println!("  blocks           {} ({} tokens; streams per block up to {}; longest stream {} tokens)", idx.blocks.len(), commas(t.token_count), idx.max_streams(), commas(idx.max_stream_tokens()));
            println!("  text             {} B -> {} B in token streams{}", commas(text), commas(sb), if text > 0 { format!(" ({:.4} bpb)", bpb(sb, text)) } else { String::new() });
            println!("  binary           {} B -> {} B stored", commas(bin), commas(bb));
            println!("  integrity        structure and all payload checksums OK");
            if let Some(entries) = &t.entries {
                use tn_codec::container::EntryKind;
                let n = |k: EntryKind| entries.iter().filter(|e| e.kind == k).count();
                println!("  content          archive: {} file(s), {} folder(s), {} link(s)", n(EntryKind::File), n(EntryKind::Dir), n(EntryKind::Symlink));
                if list_blocks {
                    let mut off = 0u64;
                    for e in entries {
                        match e.kind {
                            EntryKind::File => println!("    file  {:>12} B at {:<12} {}", commas(e.size), off, e.path),
                            EntryKind::Dir => println!("    dir   {:>14}    {:<12} {}/", "", "", e.path),
                            EntryKind::Symlink => println!("    link  {:>14}    {:<12} {} -> {}", "", "", e.path, e.target),
                        }
                        off += e.size;
                    }
                }
            } else {
                println!("  content          single file");
            }
            if list_blocks {
                for b in &idx.blocks {
                    let m = &b.meta;
                    println!(
                        "    block {:>4}  original {:>10}..{:<10}  payload {:>9} B at {:<10}  {:>7} tokens / {} streams  {} segments  binary {} B ({})",
                        m.index,
                        m.original_offset,
                        m.original_offset + m.original_len,
                        m.payload_len(),
                        b.payload_pos,
                        m.token_count(),
                        m.streams.len(),
                        m.segments.len(),
                        m.blob_raw_len,
                        if m.blob_raw_len == 0 { "-" } else if m.blob_method == container::BLOB_BROTLI { "brotli" } else { "raw" }
                    );
                }
            }
            Ok(())
        }
        Err(e) => bail!("{}: {e:#}", path.display()),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bench(model_dir: Option<PathBuf>, file: &Path, streams: &str, device: &str, decode_device: Option<&str>, codec: &CodecOpts, no_decode: bool, save: Option<&Path>) -> Result<()> {
    let data = std::fs::read(file).with_context(|| format!("cannot read {}", file.display()))?;
    println!("{}: {} B; compress on {device}, decompress on {}", file.display(), commas(data.len() as u64), decode_device.unwrap_or(device));
    println!("{:>7} {:>10} {:>8} {:>10} {:>8} {:>9} {:>10} {:>10} {:>10}  round trip", "streams", "file B", "bpb", "streams B", "tokens", "comp s", "comp tok/s", "decomp s", "dec tok/s");
    let mut enc = CliProvider::new(model_dir.clone(), device, true);
    let mut dec = CliProvider::new(model_dir, decode_device.unwrap_or(device), true);
    for n in streams.split(',').map(|s| s.trim().parse::<usize>()) {
        let n = n.context("--stream-counts takes a comma-separated list of counts")?;
        let mut p = codec.params();
        p.max_streams = n;
        // exactly n streams per block (when the block has that many tokens)
        p.min_stream_tokens = 1;
        let mut tnc = Vec::new();
        let t = Instant::now();
        let st = pipeline::compress(&mut &data[..], Some(data.len() as u64), &mut tnc, &p, &mut enc, &Progress::new())?;
        let tc = t.elapsed().as_secs_f64();
        if let Some(dir) = save {
            std::fs::create_dir_all(dir)?;
            let name = format!("{}.n{n}.tnc", file.file_name().unwrap().to_string_lossy());
            std::fs::write(dir.join(name), &tnc)?;
        }
        let (td, drate, verdict) = if no_decode {
            (f64::NAN, f64::NAN, "skipped".to_string())
        } else {
            let mut back = Vec::new();
            let t = Instant::now();
            let ds = pipeline::decompress(&mut Cursor::new(&tnc), &mut back, &mut dec, &DecodeOptions::default(), &Progress::new())?;
            let td = t.elapsed().as_secs_f64();
            (td, ds.tokens as f64 / ds.code_secs.max(1e-9), if back == data { "OK".to_string() } else { "FAILED".to_string() })
        };
        println!(
            "{:>7} {:>10} {:>8.5} {:>10} {:>8} {:>9.2} {:>10.0} {:>10.2} {:>10.0}  {verdict}",
            st.max_streams,
            tnc.len(),
            bpb(tnc.len() as u64, data.len() as u64),
            st.stream_bytes,
            st.tokens,
            tc,
            st.tokens as f64 / st.code_secs.max(1e-9),
            td,
            drate
        );
        if verdict == "FAILED" {
            bail!("round trip failed with {n} streams");
        }
    }
    Ok(())
}

pub fn model(model_dir: Option<PathBuf>, cmd: ModelCmd) -> Result<()> {
    let spec = model_store::by_name(model_store::DEFAULT_MODEL)?;
    let (dir, source) = model_store::resolve_dir(model_dir.as_deref(), spec)?;
    match cmd {
        ModelCmd::List => {
            for m in model_store::REGISTRY {
                println!("{}{}", m.name, if m.name == model_store::DEFAULT_MODEL { "  (default)" } else { "" });
                println!("  repository  {} @ {}", m.repo, m.revision);
                for f in m.files {
                    println!("  {:<18} {:>11} B  sha256 {}", f.name, commas(f.size), f.sha256);
                }
            }
        }
        ModelCmd::Path => {
            let missing = model_store::missing_files(&dir, spec);
            println!("{}", dir.display());
            eprintln!("source: {source:?}; {}", if missing.is_empty() { "complete".to_string() } else { format!("missing: {}", missing.join(", ")) });
        }
        ModelCmd::Download { only } => {
            let names: Vec<&str> = match &only {
                Some(o) => vec![spec.files.iter().find(|f| f.name == o).with_context(|| format!("'{o}' is not a file of {}", spec.name))?.name],
                None => spec.files.iter().map(|f| f.name).collect(),
            };
            eprintln!("Downloading {} @ {} to {}", spec.repo, &spec.revision[..8], dir.display());
            for n in names {
                if dir.join(n).is_file() && model_store::verify_file(&dir, spec, n).is_ok() {
                    eprintln!("  {n}: already present and verified");
                    continue;
                }
                model_store::download_file(spec, &dir, n, &model_store::Hooks::stderr())?;
                eprintln!("  {n}: downloaded, sha256 verified ({})", fmt_size(spec.file(n).size));
            }
        }
        ModelCmd::Verify => {
            for f in spec.files {
                model_store::verify_file(&dir, spec, f.name)?;
                println!("{}: OK", dir.join(f.name).display());
            }
        }
    }
    Ok(())
}
