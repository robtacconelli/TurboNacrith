//! `tn compress`, `tn decompress`, `tn info <file>`, `tn bench codec`, `tn model`.

use crate::engine::CliProvider;
use crate::model_store;
use crate::ui::{commas, fmt_size, fmt_time, ProgressUi};
use anyhow::{bail, Context, Result};
use clap::{Args, Subcommand};
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tn_codec::container::{self, hex};
use tn_codec::pipeline::{self, DecodeOptions, Params};
use tn_codec::Progress;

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
    /// original bytes per block, e.g. 4M
    #[arg(long, default_value = "4M", value_parser = parse_size)]
    pub block_size: usize,
    /// longest stream in tokens (bounds the model's position table)
    #[arg(long, default_value_t = pipeline::DEFAULT_STREAM_TOKEN_CAP)]
    pub max_stream_tokens: usize,
    /// numerics-1 attention variant int16 (default: int8)
    #[arg(long)]
    pub att16: bool,
    /// adaptive head (per-stream logit bias learned online); optional value K = learning rate 2^-K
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
            creator: Some(concat!("tn ", env!("CARGO_PKG_VERSION")).to_string()),
            ..Default::default()
        }
    }
}

#[derive(Args)]
pub struct CompressArgs {
    pub input: PathBuf,
    /// output file (default: INPUT.tnc)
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
    /// no progress line
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Args)]
pub struct DecompressArgs {
    pub input: PathBuf,
    /// output file (default: INPUT without .tnc)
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
    /// no progress line
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Subcommand)]
pub enum GoldenCmd {
    /// decode every golden file on every device and re-encode its original: all bytes must match
    Check {
        /// folder with MANIFEST, NAME.orig and NAME.tnc files
        dir: PathBuf,
        /// comma-separated devices (default: cpu and every wgpu adapter)
        #[arg(long)]
        devices: Option<String>,
        /// only decode
        #[arg(long)]
        no_encode: bool,
    },
    /// (re)create the .tnc files of a folder from its MANIFEST and .orig files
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
}

/// MANIFEST lines: `name: compress flags`; `#` starts a comment.
fn read_manifest(dir: &Path) -> Result<Vec<(String, Params)>> {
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
        // golden bytes must not depend on the tool version
        p.creator = Some("tn golden".to_string());
        out.push((name.trim().to_string(), p));
    }
    Ok(out)
}

/// cpu + one `gpu:<name>` per wgpu adapter
fn all_devices() -> Vec<String> {
    let mut d = vec!["cpu".to_string()];
    for a in tn_gpu::list_adapters() {
        let name = a.split(" | ").next().unwrap_or("");
        let short = name.split(['(', ':']).next().unwrap_or("").trim();
        if !short.is_empty() {
            d.push(format!("gpu:{short}"));
        }
    }
    d
}

pub fn golden(model_dir: Option<PathBuf>, cmd: GoldenCmd) -> Result<()> {
    match cmd {
        GoldenCmd::Make { dir, device } => {
            let mut prov = CliProvider::new(model_dir, &device, true);
            for (name, p) in read_manifest(&dir)? {
                let orig = std::fs::read(dir.join(format!("{name}.orig")))?;
                let mut tnc = Vec::new();
                let st = pipeline::compress(&mut &orig[..], Some(orig.len() as u64), &mut tnc, &p, &mut prov, &Progress::new())?;
                std::fs::write(dir.join(format!("{name}.tnc")), &tnc)?;
                println!("{name:<12} {:>6} B -> {:>5} B  {:>4} tokens, {} block(s), up to {} stream(s)", orig.len(), tnc.len(), st.tokens, st.blocks, st.max_streams);
            }
            Ok(())
        }
        GoldenCmd::Check { dir, devices, no_encode } => {
            let entries = read_manifest(&dir)?;
            let devices: Vec<String> = match devices {
                Some(d) => d.split(',').map(|s| s.trim().to_string()).collect(),
                None => all_devices(),
            };
            let mut failures = 0;
            for dev in &devices {
                let mut prov = CliProvider::new(model_dir.clone(), dev, true);
                let t_dev = Instant::now();
                let mut engine = String::new();
                for (name, p) in &entries {
                    let orig = std::fs::read(dir.join(format!("{name}.orig"))).with_context(|| format!("{name}.orig"))?;
                    let tnc = std::fs::read(dir.join(format!("{name}.tnc"))).with_context(|| format!("{name}.tnc"))?;
                    let t = Instant::now();
                    let mut back = Vec::new();
                    let dec = match pipeline::decompress(&mut Cursor::new(&tnc), &mut back, &mut prov, &DecodeOptions::default(), &Progress::new()) {
                        Ok(st) => {
                            if let Some(e) = st.engine {
                                engine = e;
                            }
                            if back == orig {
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
                    } else {
                        let mut again = Vec::new();
                        match pipeline::compress(&mut &orig[..], Some(orig.len() as u64), &mut again, p, &mut prov, &Progress::new()) {
                            Ok(_) if again == tnc => "encode identical".to_string(),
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
                    println!("{dev:<22} {name:<12} {dec:<10} {td:>6.1}s  {enc} {:>6.1}s", t.elapsed().as_secs_f64() - td);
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

/// Output is written to `<name>.part` and renamed when complete.
struct PartFile {
    final_path: PathBuf,
    part_path: PathBuf,
    file: Option<BufWriter<File>>,
}

impl PartFile {
    fn create(path: &Path, force: bool) -> Result<PartFile> {
        if path.exists() && !force {
            bail!("{} exists (use --force to overwrite)", path.display());
        }
        let mut name = path.file_name().context("output path has no file name")?.to_os_string();
        name.push(".part");
        let part_path = path.with_file_name(name);
        let file = File::create(&part_path).with_context(|| format!("cannot create {}", part_path.display()))?;
        Ok(PartFile { final_path: path.to_path_buf(), part_path, file: Some(BufWriter::with_capacity(1 << 20, file)) })
    }
    fn writer(&mut self) -> &mut BufWriter<File> {
        self.file.as_mut().unwrap()
    }
    fn commit(mut self) -> Result<()> {
        let mut f = self.file.take().unwrap();
        f.flush()?;
        drop(f);
        std::fs::rename(&self.part_path, &self.final_path).with_context(|| format!("cannot rename to {}", self.final_path.display()))
    }
}

impl Drop for PartFile {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.part_path);
        }
    }
}

pub fn compress(model_dir: Option<PathBuf>, a: CompressArgs) -> Result<()> {
    let t0 = Instant::now();
    let output = a.output.clone().unwrap_or_else(|| {
        let mut n = a.input.as_os_str().to_os_string();
        n.push(".tnc");
        PathBuf::from(n)
    });
    let f = File::open(&a.input).with_context(|| format!("cannot open {}", a.input.display()))?;
    let len = f.metadata()?.len();
    let mut input = BufReader::with_capacity(1 << 20, f);
    let mut out = PartFile::create(&output, a.force)?;
    let mut prov = CliProvider::new(model_dir, &a.device, a.quiet);
    let prog = Arc::new(Progress::new());
    let ui = ProgressUi::start("Compressing", prog.clone(), !a.quiet);
    let res = pipeline::compress(&mut input, Some(len), out.writer(), &a.codec.params(), &mut prov, &prog);
    ui.finish(res.is_ok());
    let st = res?;
    out.commit()?;
    let wall = t0.elapsed().as_secs_f64();
    println!("{} -> {}", a.input.display(), output.display());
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
        st.engine.map(|e| format!(" on {e}")).unwrap_or_default()
    );
    Ok(())
}

pub fn decompress(model_dir: Option<PathBuf>, a: DecompressArgs) -> Result<()> {
    let t0 = Instant::now();
    let output = match &a.output {
        Some(o) => o.clone(),
        None => match a.input.extension() {
            Some(e) if e == "tnc" => a.input.with_extension(""),
            _ => {
                let mut n = a.input.as_os_str().to_os_string();
                n.push(".out");
                PathBuf::from(n)
            }
        },
    };
    let f = File::open(&a.input).with_context(|| format!("cannot open {}", a.input.display()))?;
    let mut input = BufReader::with_capacity(1 << 20, f);
    // check the file before touching the output path
    container::Header::read(&mut input).map_err(|e| anyhow::anyhow!("{}: {e}", a.input.display()))?;
    let mut out = PartFile::create(&output, a.force)?;
    let mut prov = CliProvider::new(model_dir, &a.device, a.quiet);
    let prog = Arc::new(Progress::new());
    let ui = ProgressUi::start("Decompressing", prog.clone(), !a.quiet);
    let res = pipeline::decompress(&mut input, out.writer(), &mut prov, &DecodeOptions { max_group: a.max_batch_streams }, &prog);
    ui.finish(res.is_ok());
    let st = res.map_err(|e| anyhow::anyhow!("{}: {e:#}", a.input.display()))?;
    out.commit()?;
    let wall = t0.elapsed().as_secs_f64();
    println!("{} -> {}", a.input.display(), output.display());
    println!("  original    {:>12} B   block checksums and BLAKE3 verified", commas(st.original));
    println!("{}", size_line(st.original, st.compressed));
    println!(
        "  time        {} (model setup {}, decoding {}, {} tok/s){}",
        fmt_time(wall),
        fmt_time(st.setup_secs),
        fmt_time(st.code_secs),
        commas((st.tokens as f64 / st.code_secs.max(1e-9)).round() as u64),
        st.engine.map(|e| format!(" on {e}")).unwrap_or_default()
    );
    Ok(())
}

/// `tn info FILE`: print the header, the end record and a block summary.
pub fn info(path: &Path, list_blocks: bool) -> Result<()> {
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let file_len = f.metadata()?.len();
    let mut r = BufReader::new(f);
    let h = container::Header::read(&mut r).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    let header_len = r.stream_position()?;
    println!("{}: TurboNacrith container, {} B", path.display(), commas(file_len));
    println!("  format version   {}{}", h.format_version, if h.format_version == 0 { " (draft: no compatibility promise)" } else { "" });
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
                model_store::download_file(spec, &dir, n, false)?;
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
