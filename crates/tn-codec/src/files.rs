//! File-level entry points: compress / decompress a path into a path without ever leaving
//! a partial output behind. The data is written to `<output>.part` and renamed when the run
//! has succeeded; on an error or a cancellation the `.part` file is removed. A job whose GPU
//! failed its closing check is done again once when the provider offers another device
//! (`ModelProvider::redo_elsewhere`).

use crate::archive::{self, ArchiveSink, ArchiveSource, ExtractOptions, ExtractReport, VerifySink};
use crate::error::CodecError;
use crate::container::{self, Header, Trailer};
use crate::pipeline::{self, CompressStats, DecodeOptions, DecompressStats, FileIndex, ModelProvider, Params};
use crate::progress::Progress;
use anyhow::{Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The file extension of compressed files (without the dot).
pub const EXTENSION: &str = "tnc";

/// Output that appears under its final name only when complete.
pub struct PartFile {
    final_path: PathBuf,
    pub(crate) part_path: PathBuf,
    file: Option<BufWriter<File>>,
}

impl PartFile {
    /// Refuses to replace an existing file unless `overwrite` is set.
    pub fn create(path: &Path, overwrite: bool) -> Result<PartFile> {
        if path.exists() && !overwrite {
            return Err(CodecError::OutputExists { path: path.to_path_buf() }.into());
        }
        let mut name = path.file_name().context("output path has no file name")?.to_os_string();
        name.push(".part");
        let part_path = path.with_file_name(name);
        let file = File::create(&part_path).with_context(|| format!("cannot create {}", part_path.display()))?;
        Ok(PartFile { final_path: path.to_path_buf(), part_path, file: Some(BufWriter::with_capacity(1 << 20, file)) })
    }
    pub fn writer(&mut self) -> &mut BufWriter<File> {
        self.file.as_mut().unwrap()
    }
    /// Where the data is while the run is in progress (`<output>.part`). After
    /// `writer().flush()` the file can be read back before `commit`.
    pub fn part_path(&self) -> &Path {
        &self.part_path
    }
    /// Flush and move the file to its final name.
    pub fn commit(mut self) -> Result<()> {
        let mut f = self.file.take().unwrap();
        let moved = f.flush().context("writing the output").and_then(|_| {
            drop(f);
            std::fs::rename(&self.part_path, &self.final_path).with_context(|| format!("cannot rename to {}", self.final_path.display()))
        });
        if moved.is_err() {
            let _ = std::fs::remove_file(&self.part_path);
        }
        moved
    }
}

impl Drop for PartFile {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.part_path);
        }
    }
}

/// `book.txt` -> `book.txt.tnc`
pub fn default_compressed_name(input: &Path) -> PathBuf {
    let mut n = input.as_os_str().to_os_string();
    n.push(".");
    n.push(EXTENSION);
    PathBuf::from(n)
}

/// `book.txt.tnc` -> `book.txt`; any other name gets `.out` appended.
pub fn default_decompressed_name(input: &Path) -> PathBuf {
    match input.extension() {
        Some(e) if e.eq_ignore_ascii_case(EXTENSION) => input.with_extension(""),
        _ => {
            let mut n = input.as_os_str().to_os_string();
            n.push(".out");
            PathBuf::from(n)
        }
    }
}

/// How the compressing entry points treat their output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteOptions {
    /// replace an existing output
    pub overwrite: bool,
    /// Before the output gets its name, decode it again and compare: every block checksum,
    /// the BLAKE3 of the whole content as it was read from the input, and for an archive
    /// the checksum of every file. Costs a full decompression (several times the
    /// compression time). A failure removes the output and is returned as the error.
    /// `Snapshot::pass` is 1 during this second pass.
    pub verify: bool,
    /// Archives only: store no modification times, permission bits or file attributes
    /// (`Collected::strip_metadata`). The archive then depends only on the names and the
    /// contents, so the same folder gives the same bytes on every operating system and after
    /// every copy or checkout; extraction leaves times and permissions to the system.
    pub no_metadata: bool,
}

/// Decode the unfinished output again without writing anything (see `WriteOptions::verify`).
fn verify_part(out: &mut PartFile, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<()> {
    out.writer().flush().context("writing the output")?;
    prog.begin_pass();
    let f = File::open(out.part_path()).with_context(|| format!("cannot reopen {}", out.part_path().display()))?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let idx = pipeline::scan(&mut r, false).context("the file just written does not read back")?;
    r.seek(SeekFrom::Start(0))?;
    let checked = match &idx.trailer.entries {
        None => pipeline::decompress(&mut r, &mut std::io::sink(), prov, &DecodeOptions::default(), prog).map(|_| ()),
        Some(entries) => {
            let mut sink = VerifySink::new(entries);
            pipeline::decompress(&mut r, &mut sink, prov, &DecodeOptions::default(), prog).and_then(|_| sink.finish())
        }
    };
    checked.map_err(|e| if crate::is_cancelled(&e) { e } else { e.context("the file just written does not decode back to the input; it was not kept") })
}

/// Run a whole job, and once more from the start when it failed and the provider now offers
/// another device (`ModelProvider::redo_elsewhere`: a GPU picked automatically failed its
/// closing check, so the job is done again on the CPU). The failed attempt left nothing
/// behind: its `.part` file or extracted files were removed when it returned.
fn with_redo<T>(prov: &mut dyn ModelProvider, prog: &Progress, mut job: impl FnMut(&mut dyn ModelProvider) -> Result<T>) -> Result<T> {
    match job(prov) {
        Err(e) if !crate::is_cancelled(&e) && prov.redo_elsewhere() => {
            prog.restart();
            job(prov)
        }
        r => r,
    }
}

/// Compress the file `input` into `output`. `output` exists afterwards only if the run
/// succeeded; a cancelled run (`Progress::cancel`) returns the error `Cancelled`.
pub fn compress_file(input: &Path, output: &Path, overwrite: bool, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<CompressStats> {
    compress_file_with(input, output, WriteOptions { overwrite, ..Default::default() }, p, prov, prog)
}

/// `compress_file` with all output options.
pub fn compress_file_with(input: &Path, output: &Path, w: WriteOptions, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<CompressStats> {
    with_redo(prov, prog, |prov| compress_file_once(input, output, w, p, prov, prog))
}

fn compress_file_once(input: &Path, output: &Path, w: WriteOptions, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<CompressStats> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let len = f.metadata().with_context(|| format!("cannot read {}", input.display()))?.len();
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut out = PartFile::create(output, w.overwrite)?;
    let st = pipeline::compress(&mut reader, Some(len), out.writer(), p, prov, prog)?;
    if w.verify {
        verify_part(&mut out, prov, prog)?;
    }
    out.commit()?;
    Ok(st)
}

/// Decompress the `.tnc` file `input` into `output`, verifying every checksum. `output`
/// exists afterwards only if the run succeeded.
pub fn decompress_file(input: &Path, output: &Path, overwrite: bool, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<DecompressStats> {
    with_redo(prov, prog, |prov| decompress_file_once(input, output, overwrite, opts, prov, prog))
}

fn decompress_file_once(input: &Path, output: &Path, overwrite: bool, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<DecompressStats> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    // look at the input before touching the output path
    let h = Header::read(&mut reader)?;
    if h.content_kind == container::CONTENT_ARCHIVE {
        return Err(CodecError::IsArchive { path: input.to_path_buf() }.into());
    }
    let mut out = PartFile::create(output, overwrite)?;
    let st = pipeline::decompress(&mut reader, out.writer(), prov, opts, prog)?;
    out.commit()?;
    Ok(st)
}

/// Header, block list and end record of a `.tnc` file, with the structure (and, with
/// `verify_payloads`, every payload checksum) checked. No model is needed.
pub fn inspect_file(input: &Path, verify_payloads: bool) -> Result<FileIndex> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    pipeline::scan(&mut BufReader::with_capacity(1 << 20, f), verify_payloads)
}

/// Whether `inputs` make an archive (several inputs, or a folder) rather than a single file.
pub fn needs_archive(inputs: &[PathBuf]) -> bool {
    inputs.len() != 1 || std::fs::metadata(&inputs[0]).map(|m| m.is_dir()).unwrap_or(false)
}

/// Compress one file, or several files and folders into an archive (FORMAT.md section 5).
/// Returns the statistics and, for an archive, what was left out and why (unreadable
/// names, special files).
pub fn compress_paths(inputs: &[PathBuf], output: &Path, overwrite: bool, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(CompressStats, Vec<String>)> {
    compress_paths_with(inputs, output, WriteOptions { overwrite, ..Default::default() }, p, prov, prog)
}

/// `compress_paths` with all output options.
pub fn compress_paths_with(inputs: &[PathBuf], output: &Path, w: WriteOptions, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(CompressStats, Vec<String>)> {
    if inputs.is_empty() {
        return Err(CodecError::NoInput.into());
    }
    if !needs_archive(inputs) {
        return Ok((compress_file_with(&inputs[0], output, w, p, prov, prog)?, Vec::new()));
    }
    with_redo(prov, prog, |prov| compress_archive_once(inputs, output, w, p, prov, prog))
}

fn compress_archive_once(inputs: &[PathBuf], output: &Path, w: WriteOptions, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(CompressStats, Vec<String>)> {
    let mut out = PartFile::create(output, w.overwrite)?;
    let mut found = archive::collect(inputs)?;
    if w.no_metadata {
        found.strip_metadata();
    }
    // never pack the archive into itself
    let own: Vec<PathBuf> = [output, out.part_path.as_path()].iter().filter_map(|p| std::path::absolute(p).ok()).collect();
    found.items.retain(|it| match std::path::absolute(&it.source) {
        Ok(a) if own.contains(&a) => {
            found.total_bytes = found.total_bytes.saturating_sub(it.entry.size);
            false
        }
        _ => true,
    });
    prog.set_total(found.total_bytes);
    archive::announce(prog, found.items.iter().map(|it| &it.entry));
    let mut src = ArchiveSource::new(found.items);
    // sizes are measured while reading, so no exact length is announced
    let st = pipeline::compress_content(&mut src, None, out.writer(), p, prov, prog)?;
    if w.verify {
        verify_part(&mut out, prov, prog)?;
    }
    out.commit()?;
    Ok((st, found.skipped))
}

/// Header and end record (with the file table of an archive) without walking the blocks:
/// lists a complete archive at once. A truncated file is reported more precisely by
/// `inspect_file`.
pub fn read_ends(input: &Path) -> Result<(Header, Trailer)> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let mut r = BufReader::new(f);
    let h = Header::read(&mut r)?;
    let t = Trailer::read_from_end_for(&mut r, &h)?;
    if t.entries.is_some() != (h.content_kind == container::CONTENT_ARCHIVE) {
        return Err(container::FormatError::Corrupt("the header's content kind and the end record's file table disagree".into()).into());
    }
    Ok((h, t))
}

/// Extract an archive below `dest` (created if needed) with the safety rules of FORMAT.md
/// section 5. On an error or a cancellation everything this call created is removed.
pub fn extract_archive(input: &Path, dest: &Path, xopts: ExtractOptions, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(DecompressStats, ExtractReport)> {
    with_redo(prov, prog, |prov| extract_archive_once(input, dest, xopts, opts, prov, prog))
}

fn extract_archive_once(input: &Path, dest: &Path, xopts: ExtractOptions, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(DecompressStats, ExtractReport)> {
    // the full scan names the damaged or missing part of a broken file before anything is created
    let idx = inspect_file(input, true)?;
    let Some(entries) = idx.trailer.entries else { return Err(CodecError::NotArchive { path: input.to_path_buf() }.into()) };
    archive::announce(prog, &entries);
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut sink = ArchiveSink::new(dest, entries, xopts)?;
    let st = pipeline::decompress(&mut reader, &mut sink, prov, opts, prog)?;
    let report = sink.finish()?;
    Ok((st, report))
}

/// Extract some entries of an archive below `dest` (see `archive::select_entries` for what
/// `paths` and `base` mean). Only the blocks that hold bytes of the chosen files are decoded
/// (blocks are independent); the chosen files are checked against their own checksums and
/// every decoded block against its block checksum, but the BLAKE3 of the whole content is
/// not checked unless every block had to be decoded. Every payload checksum of the file is
/// checked before anything is created. Same safety rules and clean-up as `extract_archive`.
#[allow(clippy::too_many_arguments)]
pub fn extract_archive_selected(input: &Path, dest: &Path, paths: &[String], base: &str, xopts: ExtractOptions, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(DecompressStats, ExtractReport)> {
    with_redo(prov, prog, |prov| extract_selected_once(input, dest, paths, base, xopts, opts, prov, prog))
}

#[allow(clippy::too_many_arguments)]
fn extract_selected_once(input: &Path, dest: &Path, paths: &[String], base: &str, xopts: ExtractOptions, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(DecompressStats, ExtractReport)> {
    let idx = inspect_file(input, true)?;
    let Some(entries) = idx.trailer.entries.as_deref() else { return Err(CodecError::NotArchive { path: input.to_path_buf() }.into()) };
    let sel = archive::select_entries(entries, paths, base)?;
    let spans: Vec<(u64, u64)> = idx.blocks.iter().map(|b| (b.meta.original_offset, b.meta.original_len)).collect();
    let keep = archive::blocks_for(&spans, &sel.ranges);
    let kept: Vec<std::ops::Range<u64>> = spans.iter().zip(&keep).filter(|(_, k)| **k).map(|(&(o, l), _)| o..o + l).collect();
    // the progress counts decoded bytes; name each chosen file over the decoded bytes up to its end
    let decoded_before = |x: u64| kept.iter().map(|b| x.clamp(b.start, b.end) - b.start).sum::<u64>();
    let mut shown = Vec::new();
    let mut last = 0u64;
    let files: Vec<&container::Entry> = sel.entries.iter().filter(|e| e.kind == container::EntryKind::File).collect();
    let mut ranges = sel.ranges.iter();
    for e in &files {
        let end = if e.size > 0 { decoded_before(ranges.next().map(|r| r.end).unwrap_or(0)) } else { last };
        shown.push((e.path.clone(), end.saturating_sub(last)));
        last = last.max(end);
    }
    prog.set_entries(shown);
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut sink = ArchiveSink::new(dest, sel.entries, xopts)?;
    let st = {
        let mut filter = archive::RangeFilter::new(&mut sink, kept, sel.ranges);
        pipeline::decompress_blocks(&mut reader, &mut filter, prov, opts, prog, &keep)?
    };
    let report = sink.finish()?;
    Ok((st, report))
}

/// Decode a `.tnc` file completely and write nothing: checks every block checksum, the
/// BLAKE3 of the whole content and, for an archive, every file's checksum and that the
/// content matches the file table. The same pass as `WriteOptions::verify`. An error names
/// what is wrong (the block, or the archive entry).
pub fn test_file(input: &Path, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<DecompressStats> {
    with_redo(prov, prog, |prov| test_file_once(input, opts, prov, prog))
}

fn test_file_once(input: &Path, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<DecompressStats> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let entries = pipeline::scan(&mut r, true)?.trailer.entries;
    r.seek(SeekFrom::Start(0))?;
    decode_and_check(&mut r, entries.as_deref(), opts, prov, prog)
}

/// Decode `r` into nothing, checking an archive's content against `entries`.
fn decode_and_check(r: &mut BufReader<File>, entries: Option<&[container::Entry]>, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<DecompressStats> {
    match entries {
        None => pipeline::decompress(r, &mut std::io::sink(), prov, opts, prog),
        Some(entries) => {
            archive::announce(prog, entries);
            let mut sink = VerifySink::new(entries);
            let st = pipeline::decompress(r, &mut sink, prov, opts, prog)?;
            sink.finish()?;
            Ok(st)
        }
    }
}

/// The header of a `.tnc` file (is it a single file or an archive, which model, ...).
pub fn read_header(input: &Path) -> Result<Header> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    Ok(Header::read(&mut BufReader::new(f))?)
}

/// What [`probe`] found, from samples: an estimate, not a promise.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Probe {
    /// regular files found (the inputs themselves and everything below input folders)
    pub files: u64,
    /// their sizes added up
    pub total_bytes: u64,
    /// bytes actually read and classified
    pub sampled_bytes: u64,
    /// Estimated split of `total_bytes`. `text_bytes` goes to the language model;
    /// `other_bytes` (binary data, text in an encoding other than UTF-8) goes to Brotli.
    pub text_bytes: u64,
    pub other_bytes: u64,
    /// The part of `other_bytes` that a fast general-purpose compressor cannot shrink by
    /// even 3 %: data that is already compressed (archives, images, video) or encrypted.
    /// Compressing it again gains nothing.
    pub dense_bytes: u64,
    /// files that could not be read (they count in `files` and `total_bytes` if their size was known)
    pub unreadable: u64,
}

/// Bytes read per sample and samples per file (start, middle, end).
const PROBE_PIECE: u64 = 64 << 10;

/// Estimate, without the model and without compressing, how much of `inputs` (files and
/// folders) is text for the language model and how much is other data. Reads at most three
/// 64 KiB pieces of each file; the result is scaled to the file sizes. Text is classified by
/// the same segmentation the compressor uses, minus the tokenizer round-trip check, so the
/// real text share can be slightly lower.
pub fn probe(inputs: &[PathBuf]) -> Result<Probe> {
    let mut out = Probe::default();
    let mut stack: Vec<PathBuf> = inputs.to_vec();
    let mut buf = vec![0u8; PROBE_PIECE as usize];
    while let Some(path) = stack.pop() {
        let Ok(md) = std::fs::symlink_metadata(&path) else {
            out.unreadable += 1;
            continue;
        };
        if md.is_dir() {
            match std::fs::read_dir(&path) {
                Ok(rd) => stack.extend(rd.flatten().map(|e| e.path())),
                Err(_) => out.unreadable += 1,
            }
            continue;
        }
        if !md.is_file() {
            continue;
        }
        let len = md.len();
        out.files += 1;
        out.total_bytes += len;
        if len == 0 {
            continue;
        }
        let Ok(mut f) = File::open(&path) else {
            out.unreadable += 1;
            out.other_bytes += len;
            continue;
        };
        // whole file if it is small, else three pieces
        let offsets: Vec<u64> = if len <= 3 * PROBE_PIECE { vec![0] } else { vec![0, (len - PROBE_PIECE) / 2, len - PROBE_PIECE] };
        let piece = if len <= 3 * PROBE_PIECE { len } else { PROBE_PIECE } as usize;
        if buf.len() < piece {
            buf.resize(piece, 0);
        }
        let (mut seen, mut text, mut dense) = (0u64, 0u64, 0u64);
        for off in offsets {
            if f.seek(SeekFrom::Start(off)).is_err() {
                break;
            }
            let mut got = 0;
            while got < piece {
                match f.read(&mut buf[got..piece]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => got += n,
                }
            }
            let data = &buf[..got];
            let mut bin: Vec<u8> = Vec::new();
            for r in crate::segment::segment(data) {
                if r.binary {
                    bin.extend_from_slice(&data[r.start..r.start + r.len]);
                } else {
                    text += r.len as u64;
                }
            }
            if bin.len() >= 256 && crate::blob::pack(&bin, 1).1.len() as u64 * 100 >= bin.len() as u64 * 97 {
                dense += bin.len() as u64;
            }
            seen += got as u64;
        }
        if seen == 0 {
            out.unreadable += 1;
            out.other_bytes += len;
            continue;
        }
        out.sampled_bytes += seen;
        let scale = |part: u64| ((part as u128 * len as u128) / seen as u128) as u64;
        let t = scale(text);
        out.text_bytes += t;
        out.other_bytes += len - t;
        out.dense_bytes += scale(dense).min(len - t);
    }
    Ok(out)
}
