//! File-level entry points: compress / decompress a path into a path without ever leaving
//! a partial output behind. The data is written to `<output>.part` and renamed when the run
//! has succeeded; on an error or a cancellation the `.part` file is removed.

use crate::archive::{self, ArchiveSink, ArchiveSource, ExtractOptions, ExtractReport};
use crate::container::{self, Header, Trailer};
use crate::pipeline::{self, CompressStats, DecodeOptions, DecompressStats, FileIndex, ModelProvider, Params};
use crate::progress::Progress;
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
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
            bail!("{} exists (use --force to overwrite)", path.display());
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

/// Compress the file `input` into `output`. `output` exists afterwards only if the run
/// succeeded; a cancelled run (`Progress::cancel`) returns the error `Cancelled`.
pub fn compress_file(input: &Path, output: &Path, overwrite: bool, p: &Params, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<CompressStats> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let len = f.metadata().with_context(|| format!("cannot read {}", input.display()))?.len();
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut out = PartFile::create(output, overwrite)?;
    let st = pipeline::compress(&mut reader, Some(len), out.writer(), p, prov, prog)?;
    out.commit()?;
    Ok(st)
}

/// Decompress the `.tnc` file `input` into `output`, verifying every checksum. `output`
/// exists afterwards only if the run succeeded.
pub fn decompress_file(input: &Path, output: &Path, overwrite: bool, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<DecompressStats> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    // look at the input before touching the output path
    let h = Header::read(&mut reader)?;
    if h.content_kind == container::CONTENT_ARCHIVE {
        bail!("{} is an archive of several files: extract it into a folder", input.display());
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
    if inputs.is_empty() {
        bail!("nothing to compress");
    }
    if !needs_archive(inputs) {
        return Ok((compress_file(&inputs[0], output, overwrite, p, prov, prog)?, Vec::new()));
    }
    let mut out = PartFile::create(output, overwrite)?;
    let mut found = archive::collect(inputs)?;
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
    let mut src = ArchiveSource::new(found.items);
    // sizes are measured while reading, so no exact length is announced
    let st = pipeline::compress_content(&mut src, None, out.writer(), p, prov, prog)?;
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
    let t = Trailer::read_from_end(&mut r)?;
    if t.entries.is_some() != (h.content_kind == container::CONTENT_ARCHIVE) {
        return Err(container::FormatError::Corrupt("the header's content kind and the end record's file table disagree".into()).into());
    }
    Ok((h, t))
}

/// Extract an archive below `dest` (created if needed) with the safety rules of FORMAT.md
/// section 5. On an error or a cancellation everything this call created is removed.
pub fn extract_archive(input: &Path, dest: &Path, xopts: ExtractOptions, opts: &DecodeOptions, prov: &mut dyn ModelProvider, prog: &Progress) -> Result<(DecompressStats, ExtractReport)> {
    // the full scan names the damaged or missing part of a broken file before anything is created
    let idx = inspect_file(input, true)?;
    let Some(entries) = idx.trailer.entries else { bail!("{} holds a single file, not an archive", input.display()) };
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut sink = ArchiveSink::new(dest, entries, xopts)?;
    let st = pipeline::decompress(&mut reader, &mut sink, prov, opts, prog)?;
    let report = sink.finish()?;
    Ok((st, report))
}

/// The header of a `.tnc` file (is it a single file or an archive, which model, ...).
pub fn read_header(input: &Path) -> Result<Header> {
    let f = File::open(input).with_context(|| format!("cannot open {}", input.display()))?;
    Ok(Header::read(&mut BufReader::new(f))?)
}
