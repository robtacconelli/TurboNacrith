//! compress / scan / decompress.
//!
//! compress:   input -> blocks -> (segments, tokens, blob) -> streams -> model in large
//!             batches, one stream at a time -> range coder -> container
//! decompress: scan (structure + payload checksums) -> per block, all streams stepped
//!             together, one model call per step -> bytes -> block checksum -> output,
//!             whole-file BLAKE3 at the end
//!
//! Memory is bounded by the block size (plus the model): input and output are streamed.

use crate::container::{self, BlockMeta, FormatError, Header, Item, ModelId, Segment, Trailer};
use crate::head::AdaptiveHead;
use crate::progress::{is_cancelled, Bucket, Phase, Progress};
use crate::rc::{Decoder, Encoder};
use crate::tokens::{plan_block, rebuild_block, TextTokenizer, TokenTable};
use crate::{blob, segment};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use tn_model::ints::{self, CdfAnswer, CdfQuery};
use tn_model::{Backend, Row};

/// Encoder settings. `block_size`, the stream bounds, window, sinks, attention variant and
/// the adaptive head go into the header; the rest is encoder policy.
#[derive(Clone, Debug)]
pub struct Params {
    /// original bytes per block (upper bound)
    pub block_size: usize,
    /// streams per block (upper bound, unless `stream_token_cap` forces more)
    pub max_streams: usize,
    /// a block gets one stream per this many tokens, up to `max_streams`
    pub min_stream_tokens: usize,
    /// no stream is longer than this (bounds the position table of the model)
    pub stream_token_cap: usize,
    pub window: usize,
    pub sinks: usize,
    /// numerics-1 attention variant: false = int8 (default), true = int16
    pub att16: bool,
    /// adaptive head: Some(k) = on with learning rate 2^-k
    pub adaptive_head: Option<u32>,
    /// Brotli quality for binary segments (0..=11)
    pub blob_quality: u32,
    /// CREATOR section (informational): which encoder wrote the file. The default is
    /// [`CREATOR`], the name and version of this library; front ends should leave it so that
    /// the same input gives the same bytes whichever program called the library. `None`
    /// omits the section.
    pub creator: Option<String>,
    /// Write a draft file (format version 0, numerics `numerics-1-draft`) even when the
    /// settings are the frozen subset. Only for re-creating the draft golden files; a file
    /// written with a draft-only setting (16-bit attention, the adaptive head, another window
    /// or sink count) is a draft file anyway.
    pub draft: bool,
}

impl Params {
    /// The format version and numerics a file written with these settings gets: version 1
    /// (`numerics-1`, frozen) for the frozen subset, else the draft version 0.
    pub fn format(&self) -> (u64, &'static str) {
        if self.draft {
            return (container::FORMAT_DRAFT, container::NUMERICS_DRAFT);
        }
        container::format_for(self.window as u64, self.sinks as u64, if self.att16 { 16 } else { 8 }, self.adaptive_head.is_none())
    }
}

/// The default CREATOR string: this library's name and version, not the front end's.
pub const CREATOR: &str = concat!("tn ", env!("CARGO_PKG_VERSION"));

pub const DEFAULT_BLOCK_SIZE: usize = 4 << 20;
pub const DEFAULT_MAX_STREAMS: usize = 32;
pub const DEFAULT_MIN_STREAM_TOKENS: usize = 4096;

/// The recommended upper bound of streams per block (the default of `Params::max_streams`).
///
/// Streams are what makes decoding fast: all streams of a block are decoded together, one
/// batched model call per token position. Each stream starts from an empty context, which
/// costs about 30 bytes on English prose plus 4 bytes of metadata.
///
/// Measured on alice29.txt (152,089 bytes, 41,933 tokens), 2026-12-09, kernels of commit
/// 1feff5a, whole-file sizes, decoding speed on an RTX 5060 (Vulkan) / Ryzen 7 5700 (16
/// threads, machine shared with other jobs, so the CPU figures are lower bounds):
///
/// | streams | file bytes | vs 1 stream | GPU decode | CPU decode |
/// |---|---|---|---|---|
/// | 1  | 17,943 |        |   183 tok/s |  43 tok/s |
/// | 8  | 18,163 | +1.2 % | 1,094 tok/s |  92 tok/s |
/// | 32 | 19,028 | +6.0 % | 2,771 tok/s | 174 tok/s |
/// | 64 | 19,938 | +11.1 % | (0.25 ms per token in the kernel benchmark, 1.6 times the rate of 32) | |
///
/// The size cost is per stream, not per byte, so the defaults bound it relative to the
/// text: one stream per `DEFAULT_MIN_STREAM_TOKENS` (4096) tokens, at most 32 per block.
/// A stream of 4096 tokens of prose is about 1.7 KB compressed, so the loss stays below
/// about 2 % (alice29 gets 10 streams: 18,257 bytes, +1.7 %), and a full 4 MiB block with 32 streams
/// loses 0.1 %. Above 32 the decoding speed still grows on a GPU, but the memory of the
/// key/value cache grows with it (about 27 MB of device memory per stream at window 2048).
/// On 1 MB of enwik8 (one block): 32 streams 105,873 bytes, 64: +1.1 %, decoding 35 % faster;
/// 128: +3.3 %, 256: +7.4 % with ever smaller gains in time.
///
/// The CPU column is from the kernels of that day's morning. With the CPU kernels of commit
/// 1caec35 (AVX2 attention, int8 KV cache) the same 32-stream file decodes at about 515
/// tok/s on the same loaded machine; the kernel benchmark finds the CPU rate flat above
/// about 32 streams, so 32 is the right cap for the CPU as well. All speeds here are
/// indicative (shared machine); sizes are exact.
pub const RECOMMENDED_STREAMS: usize = DEFAULT_MAX_STREAMS;
pub const DEFAULT_STREAM_TOKEN_CAP: usize = 1 << 18;
pub const DEFAULT_HEAD_SHIFT: u32 = 10;

impl Default for Params {
    fn default() -> Self {
        Params {
            block_size: DEFAULT_BLOCK_SIZE,
            max_streams: DEFAULT_MAX_STREAMS,
            min_stream_tokens: DEFAULT_MIN_STREAM_TOKENS,
            stream_token_cap: DEFAULT_STREAM_TOKEN_CAP,
            window: 2048,
            sinks: 4,
            att16: false,
            adaptive_head: None,
            blob_quality: blob::DEFAULT_QUALITY,
            creator: Some(CREATOR.to_string()),
            draft: false,
        }
    }
}

/// Identity of the model a file is written with.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub id: ModelId,
    pub tokenizer_sha256: [u8; 32],
    /// token fed at position 0 of every stream
    pub bos: u32,
}

/// What the pipeline needs from the model backend.
#[derive(Clone, Debug)]
pub struct EngineReq {
    pub window: usize,
    pub sinks: usize,
    pub att16: bool,
    /// sequences stepped together (decode); the engine may offer fewer
    pub max_seqs: usize,
    /// rows of one sequence per call (encode); the engine may offer fewer
    pub max_batch: usize,
    /// positions 0..max_pos are used
    pub max_pos: usize,
}

pub struct Engine {
    /// `Send`, so that a provider and its engines can be built on one thread and used on another
    pub backend: Box<dyn Backend + Send>,
    pub name: String,
    pub max_seqs: usize,
    pub max_batch: usize,
    pub vocab: usize,
    /// `Tables::voc_exp2` of the numerics version
    pub cdf_lut: Arc<Vec<u32>>,
    /// use `Backend::forward_cdf` (CDF on the device) when no adaptive head is active
    pub device_cdf: bool,
}

/// Where models come from (model directory, device selection). Implemented by the CLI and
/// by tests.
pub trait ModelProvider {
    /// `None`: the model new files are written with. `Some(header)`: the model that
    /// header names, or an error that says why it is not available.
    fn select(&mut self, want: Option<&Header>) -> Result<ModelInfo>;
    fn tokenizer(&mut self) -> Result<Arc<TextTokenizer>>;
    fn engine(&mut self, req: &EngineReq) -> Result<Engine>;
    /// Hand an engine back after use so that it can serve a later request (creating a GPU
    /// device is slow, and drivers limit how many a process may create). Default: drop it.
    fn recycle(&mut self, engine: Engine) {
        drop(engine);
    }
    /// Check that `engine` still computes correctly after it produced coded data (the GPU
    /// self-test run again). Called by `compress` after the last block and before the end
    /// record is written, and by `decompress` when a decoded block fails its checksum. An
    /// error means the data must not be kept. Default: nothing to check.
    fn closing_check(&mut self, engine: &mut Engine) -> Result<()> {
        let _ = engine;
        Ok(())
    }
    /// After a run failed: whether the provider now hands out engines of another device (the
    /// CPU, after a GPU it may give up on its own failed the closing check), so that the
    /// caller can do the whole job again. A `true` is returned once per failure. Default:
    /// `false`.
    fn redo_elsewhere(&mut self) -> bool {
        false
    }
}

// ---- stream layout ------------------------------------------------------------------------

/// Number of streams for a block of `tokens` tokens.
pub fn stream_count(tokens: usize, max_streams: usize, min_stream_tokens: usize, max_stream_tokens: usize) -> usize {
    if tokens == 0 {
        return 0;
    }
    let n = (tokens / min_stream_tokens.max(1)).clamp(1, max_streams.max(1));
    n.max(tokens.div_ceil(max_stream_tokens.max(1)))
}

/// Token range of stream `i` of `n`: contiguous, sizes differ by at most one.
pub fn stream_range(tokens: usize, n: usize, i: usize) -> Range<usize> {
    let at = |k: usize| (tokens as u128 * k as u128 / n as u128) as usize;
    at(i)..at(i + 1)
}

/// Header bounds (max streams per block, max tokens per stream) implied by the parameters.
/// A token is at least one byte, so a block has at most `block_size` tokens.
pub fn layout_bounds(p: &Params, input_len: Option<u64>) -> Result<(u64, u64)> {
    if p.block_size < 16 || p.block_size as u64 > container::MAX_BLOCK_SIZE {
        bail!("block size {} is outside 16..={} (64 MiB is the largest block the format allows)", p.block_size, container::MAX_BLOCK_SIZE);
    }
    if p.max_streams == 0 || p.min_stream_tokens == 0 || p.stream_token_cap == 0 {
        bail!("stream settings must be positive");
    }
    let bytes = (p.block_size as u64).min(input_len.unwrap_or(u64::MAX)).max(1);
    let by_rule = bytes.div_ceil(p.max_streams as u64).max(2 * p.min_stream_tokens as u64);
    let mst = (p.stream_token_cap as u64).min(bytes).min(by_rule).min(container::MAX_STREAM_TOKENS);
    let ms = (p.max_streams as u64).max(bytes.div_ceil(mst));
    if ms > container::MAX_STREAMS {
        bail!("these settings need up to {ms} streams per block; the format allows {}", container::MAX_STREAMS);
    }
    Ok((ms, mst))
}

// ---- compress -----------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct CompressStats {
    pub original: u64,
    pub compressed: u64,
    pub blocks: u64,
    pub tokens: u64,
    pub text_bytes: u64,
    pub binary_bytes: u64,
    /// bytes of all token streams / of all stored blobs
    pub stream_bytes: u64,
    pub blob_bytes: u64,
    /// largest stream count of a block
    pub max_streams: usize,
    pub engine: Option<String>,
    /// seconds spent getting the model ready / coding (model + coder)
    pub setup_secs: f64,
    pub code_secs: f64,
    pub blake3: Vec<u8>,
    /// entries of the file table (archives; 0 for a single file)
    pub entries: u64,
}

/// What `compress_content` codes: a byte stream and, for an archive, the file table that
/// describes it (asked for once the stream has been read to its end).
pub trait ContentSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize>;
    /// `None`: a single file. `Some`: an archive with these entries (their sizes add up to the
    /// bytes that were read).
    fn entries(&mut self) -> Result<Option<Vec<container::Entry>>> {
        Ok(None)
    }
    fn is_archive(&self) -> bool {
        false
    }
}

/// A plain reader as single-file content.
pub struct PlainSource<'a>(pub &'a mut dyn Read);

impl ContentSource for PlainSource<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buf)
    }
}

/// Reads the input in blocks that end at a newline or character boundary when possible.
struct BlockReader<'a> {
    r: &'a mut dyn ContentSource,
    carry: Vec<u8>,
    block_size: usize,
    eof: bool,
}

impl<'a> BlockReader<'a> {
    fn fill(&mut self, buf: &mut Vec<u8>, upto: usize) -> Result<()> {
        while buf.len() < upto && !self.eof {
            let old = buf.len();
            buf.resize(upto, 0);
            let n = loop {
                match self.r.read(&mut buf[old..]) {
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    x => break x.context("reading the input")?,
                }
            };
            buf.truncate(old + n);
            if n == 0 {
                self.eof = true;
            }
        }
        Ok(())
    }

    fn next(&mut self) -> Result<Option<Vec<u8>>> {
        let mut buf = std::mem::take(&mut self.carry);
        buf.reserve(self.block_size.saturating_sub(buf.len()) + 1);
        // one byte more than a block tells whether input follows
        self.fill(&mut buf, self.block_size + 1)?;
        if buf.is_empty() {
            return Ok(None);
        }
        if buf.len() > self.block_size {
            let cut = segment::block_cut(&buf[..self.block_size]);
            self.carry = buf[cut..].to_vec();
            buf.truncate(cut);
        }
        Ok(Some(buf))
    }
}

/// Code the token streams of one block. Returns one byte string per stream.
#[allow(clippy::too_many_arguments)]
fn encode_streams(eng: &mut Engine, tokens: &[u32], nstreams: usize, bos: u32, head_shift: Option<u32>, table: &TokenTable, prog: &Progress, buf: &mut Vec<i32>) -> Result<Vec<Vec<u8>>> {
    let voc = eng.vocab;
    let b = eng.max_batch.max(1);
    let device_cdf = eng.device_cdf && head_shift.is_none();
    let lut = eng.cdf_lut.clone();
    let mut out = Vec::with_capacity(nstreams);
    let mut rows: Vec<Row> = Vec::with_capacity(b);
    let mut queries: Vec<CdfQuery> = Vec::with_capacity(b);
    let mut answers: Vec<CdfAnswer> = vec![CdfAnswer::default(); b];
    let mut counts = vec![0u32; if head_shift.is_some() { voc } else { 0 }];
    for s in 0..nstreams {
        let t = &tokens[stream_range(tokens.len(), nstreams, s)];
        let mut enc = Encoder::new();
        let mut head = head_shift.map(|k| AdaptiveHead::new(voc, k));
        let mut c0 = 0;
        while c0 < t.len() {
            let c1 = (c0 + b).min(t.len());
            let n = c1 - c0;
            rows.clear();
            rows.extend((c0..c1).map(|p| Row { seq: 0, pos: p as u32, token: if p == 0 { bos } else { t[p - 1] } }));
            let targets = &t[c0..c1];
            if let Some(&bad) = targets.iter().find(|&&x| x as usize >= voc) {
                bail!("token id {bad} is outside the model vocabulary ({voc})");
            }
            prog.check()?;
            let t = Instant::now();
            if device_cdf {
                queries.clear();
                queries.extend(targets.iter().map(|&x| CdfQuery::Encode(x)));
                eng.backend.forward_cdf(&rows, &queries, &mut answers[..n])?;
                let t = prog.lap(Bucket::Model, t);
                for a in &answers[..n] {
                    enc.encode(a.lo, a.hi - a.lo);
                }
                prog.lap(Bucket::Coder, t);
            } else {
                buf.resize(b * voc, 0);
                eng.backend.forward(&rows, Some(&mut buf[..n * voc]))?;
                let t = prog.lap(Bucket::Model, t);
                match head.as_mut() {
                    None => {
                        let cf: Vec<(u32, u32)> = buf[..n * voc]
                            .par_chunks(voc)
                            .zip(targets.par_iter())
                            .map_init(
                                || vec![0u32; voc],
                                |cnt, (row, &tg)| {
                                    ints::cdf_counts(row, &lut, cnt);
                                    (cnt[..tg as usize].iter().sum::<u32>(), cnt[tg as usize])
                                },
                            )
                            .collect();
                        for (cum, f) in cf {
                            enc.encode(cum, f);
                        }
                    }
                    Some(h) => {
                        // the bias changes after every token: rows are processed in order
                        for (row, &tg) in buf[..n * voc].chunks(voc).zip(targets) {
                            ints::cdf_counts(h.apply(row), &lut, &mut counts);
                            enc.encode(counts[..tg as usize].iter().sum::<u32>(), counts[tg as usize]);
                            h.update(&counts, tg as usize);
                        }
                    }
                }
                prog.lap(Bucket::Coder, t);
            }
            let bytes: usize = targets.iter().map(|&x| table.len_of(x)).sum();
            prog.step(bytes as u64, n as u64);
            c0 = c1;
        }
        out.push(enc.finish());
    }
    Ok(out)
}

fn build_header(p: &Params, info: &ModelInfo, input_len: Option<u64>) -> Result<Header> {
    let (max_streams, max_stream_tokens) = layout_bounds(p, input_len)?;
    let mut predictor = Vec::new();
    if let Some(k) = p.adaptive_head {
        predictor.push((container::KEY_ADAPTIVE_HEAD.to_string(), k as i64));
    }
    let attention_bits = if p.att16 { 16 } else { 8 };
    let (format_version, numerics) = p.format();
    let h = Header {
        format_version,
        numerics: numerics.to_string(),
        model: info.id.clone(),
        tokenizer_sha256: info.tokenizer_sha256,
        block_size: p.block_size as u64,
        max_streams,
        max_stream_tokens,
        window: p.window as u64,
        sinks: p.sinks as u64,
        attention_bits,
        predictor,
        coder_id: container::CODER_RC56,
        cdf_bits: 24,
        min_count: 1,
        creator: p.creator.clone(),
        content_kind: container::CONTENT_FILE,
        unknown: Vec::new(),
    };
    h.validate().map_err(|e| anyhow::anyhow!("invalid settings: {e}"))?;
    // magic, length, sections, checksum: the reader takes at most MAX_HEADER_LEN of sections
    if h.encode().len() - 16 > container::MAX_HEADER_LEN {
        bail!("invalid settings: the header would be longer than {} bytes", container::MAX_HEADER_LEN);
    }
    Ok(h)
}

/// Compress `input` to `out`. `input_len` (if known) only tightens header bounds and feeds
/// the progress display.
pub fn compress(input: &mut dyn Read, input_len: Option<u64>, out: &mut dyn Write, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<CompressStats> {
    compress_content(&mut PlainSource(input), input_len, out, p, prov, prog)
}

/// Compress a content stream: a single file (`PlainSource`) or an archive
/// (`archive::ArchiveSource`). `input_len` must be exact if given (it tightens the header
/// bounds); pass `None` when the length is not certain.
pub fn compress_content(input: &mut dyn ContentSource, input_len: Option<u64>, out: &mut dyn Write, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<CompressStats> {
    let mut engine: Option<Engine> = None;
    let res = compress_inner(input, input_len, out, p, prov, prog, &mut engine);
    if let Some(e) = engine {
        // a cancelled or finished run leaves a usable engine; after another error it is dropped
        if res.as_ref().map(|_| true).unwrap_or_else(is_cancelled) {
            prov.recycle(e);
        }
    }
    if res.is_ok() {
        prog.set_phase(Phase::Done);
    }
    res
}

fn compress_inner(input: &mut dyn ContentSource, input_len: Option<u64>, out: &mut dyn Write, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress, engine: &mut Option<Engine>) -> Result<CompressStats> {
    let t_start = Instant::now();
    if let Some(n) = input_len {
        prog.set_total(n);
    }
    prog.set_phase(Phase::LoadingModel);
    prog.check()?;
    let info = prov.select(None)?;
    let mut header = build_header(p, &info, input_len)?;
    if input.is_archive() {
        header.content_kind = container::CONTENT_ARCHIVE;
    }
    let tk = prov.tokenizer()?;
    let mut st = CompressStats::default();
    st.setup_secs += t_start.elapsed().as_secs_f64();
    let mut t = prog.lap(Bucket::Load, t_start);
    prog.set_phase(Phase::Compressing);

    let hb = header.encode();
    out.write_all(&hb)?;
    st.compressed += hb.len() as u64;

    let mut hasher = blake3::Hasher::new();
    let mut reader = BlockReader { r: &mut *input, carry: Vec::new(), block_size: p.block_size, eof: false };
    let mut logits: Vec<i32> = Vec::new();
    let mut offset = 0u64;
    loop {
        prog.check()?;
        let Some(data) = reader.next()? else { break };
        hasher.update(&data);
        let plan = plan_block(&data, &tk)?;
        prog.add_total_tokens(plan.tokens.len() as u64);
        let n = stream_count(plan.tokens.len(), p.max_streams, p.min_stream_tokens, header.max_stream_tokens as usize);
        if n as u64 > header.max_streams || data.len() as u64 > header.block_size {
            bail!("the input is longer than announced (it changed while it was being read)");
        }
        t = prog.lap(Bucket::Host, t);
        let streams = if n > 0 {
            if engine.is_none() {
                prog.set_phase(Phase::LoadingModel);
                let e = prov.engine(&EngineReq { window: p.window, sinks: p.sinks, att16: p.att16, max_seqs: 1, max_batch: 1024, max_pos: header.max_stream_tokens as usize })?;
                if e.vocab != tk.vocab() {
                    bail!("the model has {} tokens but the tokenizer has {}", e.vocab, tk.vocab());
                }
                prog.set_engine(&e.name);
                st.engine = Some(e.name.clone());
                st.setup_secs += t.elapsed().as_secs_f64();
                *engine = Some(e);
                prog.lap(Bucket::Load, t);
                prog.set_phase(Phase::Compressing);
            }
            encode_streams(engine.as_mut().unwrap(), &plan.tokens, n, info.bos, p.adaptive_head, tk.table(), prog, &mut logits)?
        } else {
            Vec::new()
        };
        t = Instant::now();
        let (blob_method, blob_stored) = blob::pack(&plan.blob, p.blob_quality);
        prog.add(plan.blob.len() as u64, 0);

        let mut payload = blob_stored;
        let blob_stored_len = payload.len() as u64;
        for s in &streams {
            payload.extend_from_slice(s);
        }
        let meta = BlockMeta {
            index: st.blocks,
            original_offset: offset,
            original_len: data.len() as u64,
            original_xxh3: container::xxh3(&data),
            payload_xxh3: container::xxh3(&payload),
            segments: plan.segments.iter().map(|&(binary, len)| Segment { binary, len: len as u64 }).collect(),
            blob_method,
            blob_raw_len: plan.blob.len() as u64,
            blob_stored_len,
            streams: (0..n).map(|i| (stream_range(plan.tokens.len(), n, i).len() as u64, streams[i].len() as u64)).collect(),
            ext: Vec::new(),
        };
        let mb = meta.encode();
        out.write_all(&mb)?;
        out.write_all(&payload)?;
        st.compressed += (mb.len() + payload.len()) as u64;
        st.blocks += 1;
        st.tokens += plan.tokens.len() as u64;
        st.binary_bytes += plan.blob.len() as u64;
        st.text_bytes += (data.len() - plan.blob.len()) as u64;
        st.stream_bytes += payload.len() as u64 - blob_stored_len;
        st.blob_bytes += blob_stored_len;
        st.max_streams = st.max_streams.max(n);
        offset += data.len() as u64;
        prog.block_done();
    }
    prog.set_phase(Phase::Verifying);
    // the coded data is kept only if the device still computes correctly now
    if let Some(e) = engine.as_mut() {
        prov.closing_check(e)?;
    }
    st.original = offset;
    st.blake3 = hasher.finalize().as_bytes().to_vec();
    drop(reader);
    let entries = input.entries()?;
    if entries.is_some() != (header.content_kind == container::CONTENT_ARCHIVE) {
        bail!("internal error: content kind and file table disagree");
    }
    if let Some(e) = &entries {
        container::validate_entries(e, offset).map_err(|e| anyhow::anyhow!("cannot write the archive: {e}"))?;
        st.entries = e.len() as u64;
    }
    let tr = Trailer { original_size: offset, checksum_alg: container::CHECKSUM_BLAKE3_256, checksum: st.blake3.clone(), block_count: st.blocks, token_count: st.tokens, entries, unknown: Vec::new() };
    let tb = tr.encode_checked(header.content_kind).map_err(anyhow::Error::msg)?;
    out.write_all(&tb)?;
    out.flush()?;
    st.compressed += tb.len() as u64;
    st.code_secs = (t_start.elapsed().as_secs_f64() - st.setup_secs).max(0.0);
    prog.lap(Bucket::Host, t);
    Ok(st)
}

// ---- scan ---------------------------------------------------------------------------------

pub struct BlockEntry {
    pub meta: BlockMeta,
    /// file offset of the block's payload
    pub payload_pos: u64,
}

/// Structure of a `.tnc` file, as found by walking it once.
pub struct FileIndex {
    pub header: Header,
    pub blocks: Vec<BlockEntry>,
    pub trailer: Trailer,
    pub file_len: u64,
}

impl FileIndex {
    pub fn max_streams(&self) -> usize {
        self.blocks.iter().map(|b| b.meta.streams.len()).max().unwrap_or(0)
    }
    pub fn max_stream_tokens(&self) -> u64 {
        self.blocks.iter().flat_map(|b| b.meta.streams.iter().map(|s| s.0)).max().unwrap_or(0)
    }
    pub fn tokens(&self) -> u64 {
        self.blocks.iter().map(|b| b.meta.token_count()).sum()
    }
}

fn block_span(m: &BlockMeta) -> String {
    format!("block {} (original bytes {}..{})", m.index, m.original_offset, m.original_offset + m.original_len)
}

/// Walk the whole file: header, every block's metadata, the end record. With
/// `verify_payloads` every payload is read and checked against its checksum, so damage is
/// reported (with the block it is in) before any model work.
pub fn scan<R: Read + Seek>(r: &mut R, verify_payloads: bool) -> Result<FileIndex> {
    let file_len = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    let header = Header::read(r)?;
    let mut blocks: Vec<BlockEntry> = Vec::new();
    let mut offset = 0u64;
    let mut buf = Vec::new();
    let trailer = loop {
        match container::read_item(r, &header, blocks.len() as u64)? {
            Item::Block(meta) => {
                let pos = r.stream_position()?;
                let plen = meta.payload_len();
                if meta.original_offset != offset {
                    return Err(FormatError::Corrupt(format!("block {}: original offset {} but the previous blocks end at {offset}", meta.index, meta.original_offset)).into());
                }
                if pos + plen > file_len {
                    return Err(FormatError::Truncated(format!("the file ends inside the payload of {} ({} of {plen} bytes present)", block_span(&meta), file_len - pos)).into());
                }
                if verify_payloads {
                    buf.resize(plen as usize, 0);
                    container::read_exact(r, &mut buf, &format!("the file ends inside the payload of {}", block_span(&meta)))?;
                    if container::xxh3(&buf) != meta.payload_xxh3 {
                        return Err(FormatError::Corrupt(format!("{}: payload checksum mismatch", block_span(&meta))).into());
                    }
                } else {
                    r.seek(SeekFrom::Start(pos + plen))?;
                }
                offset += meta.original_len;
                blocks.push(BlockEntry { meta, payload_pos: pos });
            }
            Item::End(t) => break t,
        }
    };
    let tokens: u64 = blocks.iter().map(|b| b.meta.token_count()).sum();
    if trailer.block_count != blocks.len() as u64 || trailer.original_size != offset || trailer.token_count != tokens {
        return Err(FormatError::Corrupt(format!(
            "the end record does not match the blocks ({} blocks / {} bytes / {} tokens recorded, {} / {offset} / {tokens} found)",
            trailer.block_count,
            trailer.original_size,
            trailer.token_count,
            blocks.len()
        ))
        .into());
    }
    if trailer.entries.is_some() != (header.content_kind == container::CONTENT_ARCHIVE) {
        return Err(FormatError::Corrupt("the header's content kind and the end record's file table disagree".into()).into());
    }
    let pos = r.stream_position()?;
    if pos != file_len {
        return Err(FormatError::Corrupt(format!("{} unexpected bytes after the end record", file_len - pos)).into());
    }
    Ok(FileIndex { header, blocks, trailer, file_len })
}

// ---- decompress ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct DecodeOptions {
    /// decode at most this many streams together (0 = as many as the engine offers)
    pub max_group: usize,
}

#[derive(Clone, Debug, Default)]
pub struct DecompressStats {
    pub original: u64,
    pub compressed: u64,
    pub blocks: u64,
    pub tokens: u64,
    pub max_streams: usize,
    pub engine: Option<String>,
    pub setup_secs: f64,
    pub code_secs: f64,
}

struct StreamState<'a> {
    dec: Decoder<'a>,
    len: usize,
    out: Vec<u32>,
    head: Option<AdaptiveHead>,
    counts: Vec<u32>,
}

/// Decode the token streams of one block, `group` streams at a time, all streams of a
/// group in one model call per step. Returns the block's tokens in stream order, and the
/// first stream whose bytes were not all read.
#[allow(clippy::too_many_arguments)]
fn decode_streams(eng: &mut Engine, meta: &BlockMeta, payload: &[u8], bos: u32, head_shift: Option<u32>, table: &TokenTable, group: usize, prog: &Progress, buf: &mut Vec<i32>) -> Result<(Vec<u32>, Option<usize>)> {
    let voc = eng.vocab;
    let device_cdf = eng.device_cdf && head_shift.is_none();
    let lut = eng.cdf_lut.clone();
    let mut off = meta.blob_stored_len as usize;
    let mut states: Vec<StreamState> = Vec::with_capacity(meta.streams.len());
    for &(t, l) in &meta.streams {
        let data = &payload[off..off + l as usize];
        off += l as usize;
        states.push(StreamState {
            dec: Decoder::new(data),
            len: t as usize,
            // grows with the tokens actually decoded, not with the count the metadata claims
            out: Vec::with_capacity((t as usize).min(1 << 16)),
            head: head_shift.map(|k| AdaptiveHead::new(voc, k)),
            counts: vec![0u32; if device_cdf { 0 } else { voc }],
        });
    }
    let g = group.max(1);
    let mut rows: Vec<Row> = Vec::with_capacity(g);
    let mut queries: Vec<CdfQuery> = Vec::with_capacity(g);
    let mut answers: Vec<CdfAnswer> = vec![CdfAnswer::default(); g];
    for chunk in states.chunks_mut(g) {
        let steps = chunk.iter().map(|s| s.len).max().unwrap_or(0);
        for t in 0..steps {
            rows.clear();
            for (i, s) in chunk.iter().enumerate() {
                if t < s.len {
                    rows.push(Row { seq: i as u32, pos: t as u32, token: if t == 0 { bos } else { s.out[t - 1] } });
                }
            }
            let n = rows.len();
            let mut bytes = 0usize;
            prog.check()?;
            let clock = Instant::now();
            if device_cdf {
                queries.clear();
                queries.extend(chunk.iter().filter(|s| t < s.len).map(|s| CdfQuery::Decode(s.dec.target())));
                let clock = prog.lap(Bucket::Coder, clock);
                eng.backend.forward_cdf(&rows, &queries, &mut answers[..n])?;
                let clock = prog.lap(Bucket::Model, clock);
                for (s, a) in chunk.iter_mut().filter(|s| t < s.len).zip(&answers[..n]) {
                    if a.hi <= a.lo || a.token as usize >= voc {
                        bail!("the model backend returned an invalid CDF interval");
                    }
                    s.dec.consume(a.lo, a.hi - a.lo);
                    s.out.push(a.token);
                    bytes += table.len_of(a.token);
                }
                prog.lap(Bucket::Coder, clock);
            } else {
                buf.resize(g * voc, 0);
                eng.backend.forward(&rows, Some(&mut buf[..n * voc]))?;
                let clock = prog.lap(Bucket::Model, clock);
                let mut active: Vec<&mut StreamState> = chunk.iter_mut().filter(|s| t < s.len).collect();
                active.par_iter_mut().zip(buf[..n * voc].par_chunks(voc)).for_each(|(s, row)| {
                    let sym = match s.head.as_mut() {
                        None => {
                            ints::cdf_counts(row, &lut, &mut s.counts);
                            s.dec.decode_symbol(&s.counts)
                        }
                        Some(h) => {
                            ints::cdf_counts(h.apply(row), &lut, &mut s.counts);
                            let sym = s.dec.decode_symbol(&s.counts);
                            h.update(&s.counts, sym);
                            sym
                        }
                    };
                    s.out.push(sym as u32);
                });
                bytes += active.iter().map(|s| table.len_of(*s.out.last().unwrap())).sum::<usize>();
                prog.lap(Bucket::Coder, clock);
            }
            prog.step(bytes as u64, n as u64);
        }
    }
    let mut tokens = Vec::with_capacity(meta.token_count() as usize);
    for s in &states {
        tokens.extend_from_slice(&s.out);
    }
    // After its last symbol the decoder has read 7 + (renormalization shifts) byte positions,
    // and a stream written by the encoder is never longer than the shifts + 1 (CODER.md
    // section 4): bytes left unread are not the encoder's.
    let unread = states.iter().position(|s| !s.dec.exhausted());
    Ok((tokens, unread))
}

/// Decompress a `.tnc` file to `out`. Every block is checked against its checksum and the
/// whole output against the BLAKE3 of the original. Errors say which block is affected.
pub fn decompress<R: Read + Seek>(r: &mut R, out: &mut dyn Write, prov: &mut dyn ModelProvider, opts: &DecodeOptions, prog: &Progress) -> Result<DecompressStats> {
    decompress_some(r, out, prov, opts, prog, None)
}

/// Decompress only the blocks with `keep[block index] == true` (blocks are independent, so
/// the others are skipped without model work) and write their bytes to `out`, in file order.
/// `keep` must have one entry per block. Every block of the file is still checked against
/// its payload checksum before anything is decoded, and every decoded block against its
/// block checksum; the BLAKE3 of the whole content is checked only when every block is kept.
/// The statistics and the progress totals count the kept blocks only. Used to extract some
/// entries of an archive (`files::extract_archive_selected`).
pub fn decompress_blocks<R: Read + Seek>(r: &mut R, out: &mut dyn Write, prov: &mut dyn ModelProvider, opts: &DecodeOptions, prog: &Progress, keep: &[bool]) -> Result<DecompressStats> {
    decompress_some(r, out, prov, opts, prog, Some(keep))
}

fn decompress_some<R: Read + Seek>(r: &mut R, out: &mut dyn Write, prov: &mut dyn ModelProvider, opts: &DecodeOptions, prog: &Progress, keep: Option<&[bool]>) -> Result<DecompressStats> {
    let mut model: Option<(ModelInfo, Arc<TextTokenizer>, Engine)> = None;
    let res = decompress_inner(r, out, prov, opts, prog, &mut model, keep);
    if let Some((_, _, e)) = model {
        if res.as_ref().map(|_| true).unwrap_or_else(is_cancelled) {
            prov.recycle(e);
        }
    }
    if res.is_ok() {
        prog.set_phase(Phase::Done);
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn decompress_inner<R: Read + Seek>(r: &mut R, out: &mut dyn Write, prov: &mut dyn ModelProvider, opts: &DecodeOptions, prog: &Progress, model: &mut Option<(ModelInfo, Arc<TextTokenizer>, Engine)>, keep: Option<&[bool]>) -> Result<DecompressStats> {
    let t_start = Instant::now();
    prog.set_phase(Phase::Scanning);
    let mut idx = scan(r, true)?;
    let mut whole = true;
    if let Some(keep) = keep {
        if keep.len() != idx.blocks.len() {
            bail!("internal error: a selection of {} blocks for a file of {} blocks", keep.len(), idx.blocks.len());
        }
        whole = keep.iter().all(|k| *k);
        let mut i = 0;
        idx.blocks.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
    let h = &idx.header;
    let original: u64 = if whole { idx.trailer.original_size } else { idx.blocks.iter().map(|b| b.meta.original_len).sum() };
    prog.set_total(original);
    let mut st = DecompressStats { original, compressed: idx.file_len, blocks: idx.blocks.len() as u64, tokens: idx.tokens(), max_streams: idx.max_streams(), ..Default::default() };
    prog.set_total_tokens(st.tokens);
    prog.set_total_blocks(st.blocks);
    let head_shift = h.predictor_value(container::KEY_ADAPTIVE_HEAD).map(|k| k as u32);
    let t_load = prog.lap(Bucket::Host, t_start);
    prog.check()?;

    let mut group = 1;
    if st.tokens > 0 {
        prog.set_phase(Phase::LoadingModel);
        let info = prov.select(Some(h))?;
        let tk = prov.tokenizer()?;
        let want = if opts.max_group > 0 { st.max_streams.min(opts.max_group) } else { st.max_streams };
        let e = prov.engine(&EngineReq {
            window: h.window as usize,
            sinks: h.sinks as usize,
            att16: h.attention_bits == 16,
            max_seqs: want,
            max_batch: 1,
            max_pos: idx.max_stream_tokens() as usize,
        })?;
        if e.vocab != tk.vocab() {
            bail!("the model has {} tokens but the tokenizer has {}", e.vocab, tk.vocab());
        }
        group = e.max_seqs.min(want).max(1);
        prog.set_engine(&e.name);
        st.engine = Some(e.name.clone());
        *model = Some((info, tk, e));
        prog.lap(Bucket::Load, t_load);
    }
    st.setup_secs = t_start.elapsed().as_secs_f64();
    prog.set_phase(Phase::Decoding);

    let t_code = Instant::now();
    let mut hasher = blake3::Hasher::new();
    let mut payload = Vec::new();
    let mut logits: Vec<i32> = Vec::new();
    for b in &idx.blocks {
        prog.check()?;
        let t = Instant::now();
        let m = &b.meta;
        let span = block_span(m);
        r.seek(SeekFrom::Start(b.payload_pos))?;
        payload.resize(m.payload_len() as usize, 0);
        container::read_exact(r, &mut payload, &format!("the file ends inside the payload of {span}"))?;
        if container::xxh3(&payload) != m.payload_xxh3 {
            return Err(FormatError::Corrupt(format!("{span}: payload checksum mismatch")).into());
        }
        let blob_raw = blob::unpack_with(m.blob_method, &payload[..m.blob_stored_len as usize], m.blob_raw_len as usize, h.is_frozen()).map_err(|e| FormatError::Corrupt(format!("{span}: {e}")))?;
        prog.add(blob_raw.len() as u64, 0);
        let segs: Vec<(bool, usize)> = m.segments.iter().map(|s| (s.binary, s.len as usize)).collect();
        prog.lap(Bucket::Host, t);
        let (data, t, unread) = if m.streams.is_empty() {
            let t = Instant::now();
            (rebuild_block(&segs, &[], &blob_raw, &TokenTable::from_strings(std::iter::empty())), t, None)
        } else {
            let (info, tk, eng) = model.as_mut().expect("model is loaded when there are tokens");
            let (tokens, unread) = decode_streams(eng, m, &payload, info.bos, head_shift, tk.table(), group, prog, &mut logits)?;
            let t = Instant::now();
            (rebuild_block(&segs, &tokens, &blob_raw, tk.table()), t, unread)
        };
        let mismatch = |why: String| {
            FormatError::Corrupt(format!(
                "{span}: {why}. The payload checksum is intact, so the file was either damaged before it was written or this decoder's model / numerics differ from the encoder's"
            ))
        };
        let data = match data {
            Ok(d) if d.len() as u64 == m.original_len && container::xxh3(&d) == m.original_xxh3 => d,
            bad => {
                // a device that stopped computing correctly is a likelier cause than damage
                // the payload checksum missed: its error is the better report
                if let Some((_, _, eng)) = model.as_mut() {
                    prov.closing_check(eng)?;
                }
                return Err(match bad {
                    Err(e) => mismatch(format!("decoded tokens do not rebuild the block ({e})")),
                    Ok(_) => mismatch("decoded bytes fail the block checksum".into()),
                }
                .into());
            }
        };
        // format version 1: every byte of every stream is read (draft files: not checked)
        if let (true, Some(i)) = (h.is_frozen(), unread) {
            return Err(FormatError::Corrupt(format!("{span}: stream {i} has bytes after its last symbol (format version 1 allows none)")).into());
        }
        hasher.update(&data);
        out.write_all(&data).context("writing the output")?;
        prog.lap(Bucket::Host, t);
        prog.block_done();
    }
    prog.set_phase(Phase::Verifying);
    let t = Instant::now();
    out.flush().context("writing the output")?;
    if whole && hasher.finalize().as_bytes()[..] != idx.trailer.checksum[..] {
        return Err(FormatError::Corrupt("whole-file BLAKE3 mismatch although every block passed its checksum".into()).into());
    }
    prog.lap(Bucket::Host, t);
    st.code_secs = t_code.elapsed().as_secs_f64();
    Ok(st)
}
