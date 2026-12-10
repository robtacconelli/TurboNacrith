//! Archives: several files and folders in one `.tnc` (FORMAT.md section 5).
//!
//! Writing: `collect` walks the inputs into a list of entries, `ArchiveSource` feeds the
//! concatenated file bytes to the pipeline and returns the final file table.
//! Reading: `ArchiveSink` is the pipeline's output; it cuts the content stream back into
//! files under a destination directory, following the extraction-safety rules.

use crate::container::{path_problem, Entry, EntryKind};
use crate::error::CodecError;
use crate::progress::Progress;
use crate::pipeline::ContentSource;
use anyhow::{bail, Context, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use xxhash_rust::xxh3::Xxh3;

/// An entry to be written, with where its data comes from.
#[derive(Clone, Debug)]
pub struct Pending {
    pub entry: Entry,
    pub source: PathBuf,
}

/// The result of walking the inputs.
#[derive(Clone, Debug, Default)]
pub struct Collected {
    /// directories first, then links, then files by (extension, path)
    pub items: Vec<Pending>,
    /// bytes of all files as found (they are read again, and re-measured, when compressing)
    pub total_bytes: u64,
    /// what was left out and why
    pub skipped: Vec<String>,
}

impl Collected {
    /// Forget modification times, Unix permission bits and Windows attributes: what is left
    /// (kinds, names, link targets, contents) is the same on every system, so the archive
    /// is too. Used by `WriteOptions::no_metadata` and by the golden archive.
    pub fn strip_metadata(&mut self) {
        for it in self.items.iter_mut() {
            it.entry.mtime = None;
            it.entry.unix_mode = None;
            it.entry.win_attr = None;
        }
    }
}

fn mtime_of(md: &std::fs::Metadata) -> Option<(i64, u32)> {
    let t = md.modified().ok()?;
    Some(match t.duration_since(UNIX_EPOCH) {
        Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
        Err(e) => {
            // before 1970: floor to the second below
            let d = e.duration();
            if d.subsec_nanos() == 0 {
                (-(d.as_secs() as i64), 0)
            } else {
                (-(d.as_secs() as i64) - 1, 1_000_000_000 - d.subsec_nanos())
            }
        }
    })
}

#[cfg(unix)]
fn unix_mode_of(md: &std::fs::Metadata) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    Some(md.permissions().mode() & 0o7777)
}
#[cfg(not(unix))]
fn unix_mode_of(_md: &std::fs::Metadata) -> Option<u32> {
    None
}

#[cfg(windows)]
fn win_attr_of(md: &std::fs::Metadata) -> Option<u32> {
    use std::os::windows::fs::MetadataExt;
    Some(md.file_attributes() & 0x27)
}
#[cfg(not(windows))]
fn win_attr_of(_md: &std::fs::Metadata) -> Option<u32> {
    None
}

fn walk(disk: &Path, name: &str, out: &mut Collected) -> Result<()> {
    let md = std::fs::symlink_metadata(disk).with_context(|| format!("cannot read {}", disk.display()))?;
    if let Some(why) = path_problem(name) {
        out.skipped.push(format!("{}: {why}", disk.display()));
        return Ok(());
    }
    let base = Entry { path: name.to_string(), mtime: mtime_of(&md), unix_mode: unix_mode_of(&md), win_attr: win_attr_of(&md), ..Default::default() };
    let ft = md.file_type();
    if ft.is_symlink() {
        match std::fs::read_link(disk).ok().and_then(|t| t.to_str().map(|s| s.replace('\\', "/"))) {
            Some(target) if !target.is_empty() => out.items.push(Pending { entry: Entry { kind: EntryKind::Symlink, target, unix_mode: None, ..base }, source: disk.to_path_buf() }),
            _ => out.skipped.push(format!("{}: symbolic link with an unreadable target", disk.display())),
        }
    } else if ft.is_dir() {
        out.items.push(Pending { entry: Entry { kind: EntryKind::Dir, ..base }, source: disk.to_path_buf() });
        let mut names: Vec<std::ffi::OsString> = Vec::new();
        for e in std::fs::read_dir(disk).with_context(|| format!("cannot list {}", disk.display()))? {
            names.push(e.with_context(|| format!("cannot list {}", disk.display()))?.file_name());
        }
        names.sort();
        for n in names {
            match n.to_str() {
                Some(s) => walk(&disk.join(&n), &format!("{name}/{s}"), out)?,
                None => out.skipped.push(format!("{}: the name is not valid Unicode", disk.join(&n).display())),
            }
        }
    } else if ft.is_file() {
        out.total_bytes += md.len();
        out.items.push(Pending { entry: Entry { kind: EntryKind::File, size: md.len(), ..base }, source: disk.to_path_buf() });
    } else {
        out.skipped.push(format!("{}: not a regular file, directory or link", disk.display()));
    }
    Ok(())
}

fn extension(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(i) if i > 0 => name[i + 1..].to_lowercase(),
        _ => String::new(),
    }
}

/// Walk `inputs` (files and directories) into the entry list of an archive. Each input
/// appears under its own name at the top of the archive; a directory brings everything
/// below it. Symbolic links are stored as links, never followed.
pub fn collect(inputs: &[PathBuf]) -> Result<Collected> {
    let mut out = Collected::default();
    let mut tops: HashSet<String> = HashSet::new();
    for input in inputs {
        let abs = std::path::absolute(input).with_context(|| format!("cannot resolve {}", input.display()))?;
        let name = match abs.components().next_back() {
            Some(Component::Normal(n)) => match n.to_str() {
                Some(n) => n.to_string(),
                None => return Err(CodecError::BadInput { path: input.clone(), reason: "the name is not valid Unicode".into() }.into()),
            },
            _ => return Err(CodecError::BadInput { path: input.clone(), reason: "cannot add a file system root or '..' to an archive; name a folder".into() }.into()),
        };
        if !tops.insert(name.clone()) {
            return Err(CodecError::DuplicateInput { name }.into());
        }
        walk(input, &name, &mut out)?;
    }
    // directories first (a directory precedes its contents), then links, then files grouped
    // by extension so that files of one kind are neighbours in the content stream
    let rank = |k: EntryKind| match k {
        EntryKind::Dir => 0,
        EntryKind::Symlink => 1,
        EntryKind::File => 2,
    };
    out.items.sort_by_cached_key(|p| (rank(p.entry.kind), if p.entry.kind == EntryKind::File { extension(&p.entry.path) } else { String::new() }, p.entry.path.clone()));
    Ok(out)
}

/// Tell `prog` which files the content stream is made of, so that its snapshots name the
/// file at the current position (`Snapshot::entry_path`, `entry_index`, `entry_count`).
/// `compress_paths` and `extract_archive` do this themselves; call it when you drive
/// `pipeline::compress_content` / `pipeline::decompress` directly.
pub fn announce<'a>(prog: &Progress, entries: impl IntoIterator<Item = &'a Entry>) {
    prog.set_entries(entries.into_iter().filter(|e| e.kind == EntryKind::File).map(|e| (e.path.clone(), e.size)));
}

/// Output of a decoding pass that only checks: the content must be exactly the files of
/// `entries`, each with its recorded checksum. Nothing is written. Call `finish` at the end.
pub struct VerifySink {
    /// (path, size, xxh3) of the files, in order
    files: Vec<(String, u64, u64)>,
    next: usize,
    left: u64,
    hasher: Xxh3,
}

impl VerifySink {
    pub fn new(entries: &[Entry]) -> VerifySink {
        let files: Vec<(String, u64, u64)> = entries.iter().filter(|e| e.kind == EntryKind::File).map(|e| (e.path.clone(), e.size, e.xxh3)).collect();
        let left = files.first().map(|f| f.1).unwrap_or(0);
        VerifySink { files, next: 0, left, hasher: Xxh3::new() }
    }

    /// Close every file that is complete (also the empty ones).
    fn settle(&mut self) -> Result<()> {
        while self.next < self.files.len() && self.left == 0 {
            if self.hasher.digest() != self.files[self.next].2 {
                return Err(CodecError::EntryChecksum { entry: self.files[self.next].0.clone() }.into());
            }
            self.hasher = Xxh3::new();
            self.next += 1;
            self.left = self.files.get(self.next).map(|f| f.1).unwrap_or(0);
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.settle()?;
        if self.next != self.files.len() {
            bail!("the archive's content is shorter than its file table");
        }
        Ok(())
    }
}

impl Write for VerifySink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut rest = buf;
        while !rest.is_empty() {
            self.settle().map_err(std::io::Error::other)?;
            if self.next == self.files.len() {
                return Err(std::io::Error::other(anyhow::anyhow!("the archive's content is longer than its file table")));
            }
            let n = self.left.min(rest.len() as u64) as usize;
            self.hasher.update(&rest[..n]);
            self.left -= n as u64;
            rest = &rest[n..];
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The content stream of an archive: the files of `items` one after the other. Sizes and
/// checksums are taken from what is actually read.
pub struct ArchiveSource {
    items: Vec<Pending>,
    next: usize,
    current: Option<(File, usize)>,
    hasher: Xxh3,
    size: u64,
}

impl ArchiveSource {
    pub fn new(items: Vec<Pending>) -> ArchiveSource {
        ArchiveSource { items, next: 0, current: None, hasher: Xxh3::new(), size: 0 }
    }
}

impl ContentSource for ArchiveSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.current.is_none() {
                while self.next < self.items.len() && self.items[self.next].entry.kind != EntryKind::File {
                    self.next += 1;
                }
                if self.next == self.items.len() {
                    return Ok(0);
                }
                let i = self.next;
                self.next += 1;
                let path = &self.items[i].source;
                let f = File::open(path).map_err(|e| std::io::Error::new(e.kind(), format!("cannot open {}: {e}", path.display())))?;
                self.current = Some((f, i));
                self.hasher = Xxh3::new();
                self.size = 0;
            }
            let (f, i) = self.current.as_mut().unwrap();
            let n = f.read(buf).map_err(|e| std::io::Error::new(e.kind(), format!("cannot read {}: {e}", self.items[*i].source.display())))?;
            if n > 0 {
                self.hasher.update(&buf[..n]);
                self.size += n as u64;
                return Ok(n);
            }
            let i = *i;
            self.items[i].entry.size = self.size;
            self.items[i].entry.xxh3 = self.hasher.digest();
            self.current = None;
        }
    }

    fn entries(&mut self) -> Result<Option<Vec<Entry>>> {
        if self.current.is_some() || self.items[self.next..].iter().any(|p| p.entry.kind == EntryKind::File) {
            bail!("internal error: the file table was requested before the content was read");
        }
        // a file never opened (none here) keeps size 0; empty files get the hash of nothing
        let empty = Xxh3::new().digest();
        Ok(Some(
            self.items
                .iter()
                .map(|p| {
                    let mut e = p.entry.clone();
                    if e.kind == EntryKind::File && e.size == 0 {
                        e.xxh3 = empty;
                    }
                    e
                })
                .collect(),
        ))
    }

    fn is_archive(&self) -> bool {
        true
    }
}

// ---- extraction ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct ExtractOptions {
    /// replace existing files
    pub overwrite: bool,
    /// apply setuid / setgid / sticky bits instead of clearing them
    pub keep_special_mode_bits: bool,
    /// do not create symbolic links (always the case outside Unix)
    pub skip_links: bool,
    /// "keep both": a file or link whose name is already used at the destination is created
    /// under a free name instead (`notes.txt` -> `notes (2).txt`); the existing one is left
    /// alone. Ignored when `overwrite` is set.
    pub rename_existing: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ExtractReport {
    pub files: u64,
    pub dirs: u64,
    pub links: u64,
    /// entries that were not created, with the reason
    pub skipped: Vec<String>,
    /// entries created under another name (`ExtractOptions::rename_existing`): the entry's
    /// path and where it was written
    pub renamed: Vec<(String, PathBuf)>,
}

/// A free name for `path` in its folder: `notes.txt` -> `notes (2).txt`, `book.txt.tnc` ->
/// `book (2).txt.tnc`, `README` -> `README (2)`. Also avoids `taken` (names promised to an
/// earlier entry of the same run).
pub fn free_name(path: &Path, taken: &dyn Fn(&Path) -> bool) -> PathBuf {
    let used = |p: &Path| std::fs::symlink_metadata(p).is_ok() || taken(p);
    if !used(path) {
        return path.to_path_buf();
    }
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    // keep double extensions together, but not a leading dot (".profile" -> ".profile (2)")
    let (stem, ext) = match name.char_indices().skip(1).find(|(_, c)| *c == '.') {
        Some((i, _)) => (&name[..i], &name[i..]),
        None => (name.as_str(), ""),
    };
    for n in 2u64.. {
        let candidate = path.with_file_name(format!("{stem} ({n}){ext}"));
        if !used(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

/// The entries of an archive that a selection names, for extracting part of it.
#[derive(Clone, Debug, Default)]
pub struct Selected {
    /// the chosen entries in table order, with their paths made relative to the base folder
    pub entries: Vec<Entry>,
    /// content byte ranges of the chosen files, in order (empty files have none)
    pub ranges: Vec<std::ops::Range<u64>>,
}

/// Choose entries of `entries` (an archive's file table): `paths` names entries of the
/// archive; a path that is a folder brings everything below it (whether or not the folder
/// has an entry of its own). An empty `paths` means everything below `base`. `base` is a
/// folder inside the archive ("" = the top): only entries below it are chosen, and their
/// paths lose that prefix, so that `docs/a.txt` chosen in `docs` extracts as `a.txt`.
pub fn select_entries(entries: &[Entry], paths: &[String], base: &str) -> Result<Selected> {
    let base = base.trim_matches('/');
    let below = |p: &str, dir: &str| dir.is_empty() || p.strip_prefix(dir).is_some_and(|r| r.starts_with('/'));
    let mut out = Selected::default();
    let mut offset = 0u64;
    for e in entries {
        let start = offset;
        if e.kind == EntryKind::File {
            offset += e.size;
        }
        if !below(&e.path, base) {
            continue;
        }
        let chosen = paths.is_empty() || paths.iter().any(|s| {
            let s = s.trim_matches('/');
            e.path == s || below(&e.path, s)
        });
        if !chosen {
            continue;
        }
        let rel = if base.is_empty() { e.path.clone() } else { e.path[base.len() + 1..].to_string() };
        if e.kind == EntryKind::File && e.size > 0 {
            out.ranges.push(start..start + e.size);
        }
        out.entries.push(Entry { path: rel, ..e.clone() });
    }
    if out.entries.is_empty() {
        bail!("no entry of the archive matches the selection");
    }
    Ok(out)
}

/// Which blocks hold bytes of `ranges`: one flag per block of `blocks` (original offset and
/// length of each block, in file order).
pub fn blocks_for(blocks: &[(u64, u64)], ranges: &[std::ops::Range<u64>]) -> Vec<bool> {
    blocks.iter().map(|&(off, len)| ranges.iter().any(|r| r.start < off + len && off < r.end)).collect()
}

/// Sits between a decoder that delivers the bytes of some blocks only (`decompress_blocks`)
/// and an output that wants the bytes of some files only (an `ArchiveSink` made from
/// `Selected::entries`): passes on exactly the bytes inside `ranges`.
pub struct RangeFilter<'a> {
    inner: &'a mut dyn Write,
    /// content ranges of the decoded blocks, in order
    blocks: Vec<std::ops::Range<u64>>,
    wanted: Vec<std::ops::Range<u64>>,
    /// index into `blocks` and content position of the next byte that arrives
    block: usize,
    pos: u64,
}

impl<'a> RangeFilter<'a> {
    pub fn new(inner: &'a mut dyn Write, blocks: Vec<std::ops::Range<u64>>, wanted: Vec<std::ops::Range<u64>>) -> RangeFilter<'a> {
        let pos = blocks.first().map(|b| b.start).unwrap_or(0);
        RangeFilter { inner, blocks, wanted, block: 0, pos }
    }
}

impl Write for RangeFilter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut rest = buf;
        while !rest.is_empty() {
            let Some(b) = self.blocks.get(self.block).cloned() else {
                return Err(std::io::Error::other("more data than the selected blocks hold"));
            };
            if self.pos >= b.end {
                self.block += 1;
                if let Some(next) = self.blocks.get(self.block) {
                    self.pos = next.start;
                }
                continue;
            }
            let n = (b.end - self.pos).min(rest.len() as u64) as usize;
            let (start, end) = (self.pos, self.pos + n as u64);
            for w in &self.wanted {
                let (a, z) = (w.start.max(start), w.end.min(end));
                if a < z {
                    self.inner.write_all(&rest[(a - start) as usize..(z - start) as usize])?;
                }
            }
            self.pos = end;
            rest = &rest[n..];
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Why a path component cannot be created on Windows, or `None`.
pub fn windows_name_problem(c: &str) -> Option<&'static str> {
    if c.chars().any(|ch| matches!(ch, '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || (ch as u32) < 0x20) {
        return Some("character not allowed in Windows file names");
    }
    if c.ends_with('.') || c.ends_with(' ') {
        return Some("name ends with a dot or a space");
    }
    let stem = c.split('.').next().unwrap_or("").trim_end().to_ascii_uppercase();
    let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.as_bytes()[3].is_ascii_digit() && stem.as_bytes()[3] != b'0');
    if reserved {
        return Some("reserved Windows device name");
    }
    None
}

/// Whether a relative link target, resolved lexically from the directory of `link_path`,
/// stays inside the archive root. Does not look at other links: see
/// [`link_target_is_safe_with`].
pub fn link_target_is_safe(link_path: &str, target: &str) -> bool {
    link_target_is_safe_with(link_path, target, &|_| false)
}

/// Extraction rule 3 of FORMAT.md section 5: a link target is safe if it is relative,
/// stays inside the archive root when resolved lexically from the directory of `link_path`,
/// and does not pass through a symbolic link: every component of the lexical path that is
/// followed by another component must not be a link. `is_link` is asked for each such
/// component, with its path relative to the root (`a/b`).
///
/// Without the last condition `dir d`, `d/up -> ..` and `esc -> d/up/..` would escape: the
/// lexical path of `esc` is `d`, but the system resolves `d/up` to the root first and `..`
/// from there to the folder above it.
pub fn link_target_is_safe_with(link_path: &str, target: &str, is_link: &dyn Fn(&str) -> bool) -> bool {
    if target.is_empty() || target.starts_with('/') || target.contains('\0') || target.contains('\\') || target.contains(':') {
        return false;
    }
    // the link's own folder: real directories (extraction rule 2)
    let mut stack: Vec<&str> = link_path.split('/').collect();
    stack.pop();
    let parts: Vec<&str> = target.split('/').collect();
    for (k, c) in parts.iter().enumerate() {
        match *c {
            "" | "." => {}
            ".." => {
                if stack.pop().is_none() {
                    return false;
                }
            }
            _ => {
                stack.push(c);
                let more = parts[k + 1..].iter().any(|p| !p.is_empty());
                if more && is_link(&stack.join("/")) {
                    return false;
                }
            }
        }
    }
    true
}

/// The pipeline's output for an archive: writes the content stream into the files of the
/// table below `root`. Call `finish` after the pipeline succeeded; if the sink is dropped
/// without it, everything this run created is removed.
pub struct ArchiveSink {
    root: PathBuf,
    entries: Vec<Entry>,
    opts: ExtractOptions,
    /// index of the next file entry to open
    next: usize,
    current: Option<(File, usize, u64, PathBuf)>,
    hasher: Xxh3,
    created_files: Vec<PathBuf>,
    created_dirs: Vec<PathBuf>,
    created_lower: HashSet<String>,
    report: ExtractReport,
    done: bool,
}

impl ArchiveSink {
    /// Checks the whole table against the destination before anything is written:
    /// path rules, platform names, and (without `overwrite`) that no target exists.
    pub fn new(root: &Path, entries: Vec<Entry>, opts: ExtractOptions) -> Result<ArchiveSink> {
        for e in &entries {
            if let Some(why) = path_problem(&e.path) {
                return Err(CodecError::UnsafeEntry { entry: e.path.clone(), reason: why.to_string() }.into());
            }
            if cfg!(windows) {
                if let Some(why) = e.path.split('/').find_map(windows_name_problem) {
                    return Err(CodecError::UnsupportedName { entry: e.path.clone(), reason: why.to_string() }.into());
                }
            }
            if !opts.overwrite && !opts.rename_existing && e.kind != EntryKind::Dir {
                let p = root.join(&e.path);
                if std::fs::symlink_metadata(&p).is_ok() {
                    return Err(CodecError::OutputExists { path: p }.into());
                }
            }
        }
        std::fs::create_dir_all(root).with_context(|| format!("cannot create {}", root.display()))?;
        let mut s = ArchiveSink { root: root.to_path_buf(), entries, opts, next: 0, current: None, hasher: Xxh3::new(), created_files: Vec::new(), created_dirs: Vec::new(), created_lower: HashSet::new(), report: ExtractReport::default(), done: false };
        // directories first: they are cheap, and an unsafe layout fails before model work
        for i in 0..s.entries.len() {
            if s.entries[i].kind == EntryKind::Dir {
                let path = s.entries[i].path.clone();
                s.make_dirs(&path)?;
                s.report.dirs += 1;
            }
        }
        Ok(s)
    }

    /// Create (or accept) every directory of `rel`, refusing to pass through anything that
    /// is not a real directory.
    fn make_dirs(&mut self, rel: &str) -> Result<PathBuf> {
        let mut p = self.root.clone();
        if rel.is_empty() {
            return Ok(p);
        }
        for c in rel.split('/') {
            p.push(c);
            match std::fs::symlink_metadata(&p) {
                Ok(md) if md.file_type().is_dir() => {}
                Ok(_) => return Err(CodecError::BlockedPath { path: p }.into()),
                Err(_) => {
                    std::fs::create_dir(&p).with_context(|| format!("cannot create directory {}", p.display()))?;
                    self.created_dirs.push(p.clone());
                }
            }
        }
        Ok(p)
    }

    /// Parent directory made safe, then the final path of entry `i`, with the name free.
    fn prepare(&mut self, i: usize) -> Result<PathBuf> {
        let rel = self.entries[i].path.clone();
        let (dir, name) = match rel.rfind('/') {
            Some(k) => (&rel[..k], &rel[k + 1..]),
            None => ("", &rel[..]),
        };
        let mut p = self.make_dirs(dir)?;
        p.push(name);
        let lower = rel.to_lowercase();
        if let Ok(md) = std::fs::symlink_metadata(&p) {
            if self.created_lower.contains(&lower) {
                return Err(CodecError::UnsafeEntry { entry: rel.to_string(), reason: "it would overwrite a file created by an earlier entry (the names differ only by case on this file system)".into() }.into());
            }
            if self.opts.rename_existing && !self.opts.overwrite {
                let free = free_name(&p, &|_| false);
                self.report.renamed.push((rel.clone(), free.clone()));
                self.created_lower.insert(lower);
                return Ok(free);
            }
            if !self.opts.overwrite {
                return Err(CodecError::OutputExists { path: p }.into());
            }
            if md.file_type().is_dir() {
                bail!("{} is a directory; the archive has a file of that name", p.display());
            }
            std::fs::remove_file(&p).with_context(|| format!("cannot replace {}", p.display()))?;
        }
        self.created_lower.insert(lower);
        Ok(p)
    }

    fn open_next(&mut self) -> Result<bool> {
        while self.next < self.entries.len() && self.entries[self.next].kind != EntryKind::File {
            self.next += 1;
        }
        if self.next == self.entries.len() {
            return Ok(false);
        }
        let i = self.next;
        self.next += 1;
        let p = self.prepare(i)?;
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&p).with_context(|| format!("cannot create {}", p.display()))?;
        self.created_files.push(p.clone());
        self.current = Some((f, i, self.entries[i].size, p));
        self.hasher = Xxh3::new();
        Ok(true)
    }

    fn close_current(&mut self) -> Result<()> {
        let (f, i, _, p) = self.current.take().expect("a file is open");
        let e = &self.entries[i];
        if self.hasher.digest() != e.xxh3 {
            return Err(CodecError::EntryChecksum { entry: e.path.clone() }.into());
        }
        if let Some(t) = e.mtime.and_then(system_time) {
            let _ = f.set_modified(t);
        }
        drop(f);
        apply_mode(&p, e, &self.opts);
        self.report.files += 1;
        Ok(())
    }

    fn write_content(&mut self, mut buf: &[u8]) -> Result<()> {
        while !buf.is_empty() {
            if self.current.is_none() && !self.open_next()? {
                bail!("the archive's content is longer than its file table");
            }
            let (f, _, left, p) = self.current.as_mut().unwrap();
            let n = (*left).min(buf.len() as u64) as usize;
            if n > 0 {
                f.write_all(&buf[..n]).with_context(|| format!("cannot write {}", p.display()))?;
                self.hasher.update(&buf[..n]);
                *left -= n as u64;
                buf = &buf[n..];
            }
            if *left == 0 {
                self.close_current()?;
            }
        }
        Ok(())
    }

    /// Complete the extraction: empty files, links, directory times and modes.
    pub fn finish(mut self) -> Result<ExtractReport> {
        // files of size 0 at the end of the table (and a table without content)
        loop {
            if let Some((_, _, left, _)) = &self.current {
                if *left != 0 {
                    bail!("the archive's content is shorter than its file table");
                }
                self.close_current()?;
            }
            if !self.open_next()? {
                break;
            }
        }
        for i in 0..self.entries.len() {
            if self.entries[i].kind == EntryKind::Symlink {
                self.make_link(i)?;
            }
        }
        // deepest directories first, so that setting a time is not undone by a child
        let mut dirs: Vec<usize> = (0..self.entries.len()).filter(|&i| self.entries[i].kind == EntryKind::Dir).collect();
        dirs.sort_by_key(|&i| std::cmp::Reverse(self.entries[i].path.matches('/').count()));
        for i in dirs {
            let e = &self.entries[i];
            let p = self.root.join(&e.path);
            apply_mode(&p, e, &self.opts);
            if let Some(t) = e.mtime.and_then(system_time) {
                if let Ok(f) = File::open(&p) {
                    let _ = f.set_modified(t);
                }
            }
        }
        self.done = true;
        Ok(std::mem::take(&mut self.report))
    }

    fn make_link(&mut self, i: usize) -> Result<()> {
        let e = self.entries[i].clone();
        if self.opts.skip_links || !cfg!(unix) {
            self.report.skipped.push(format!("{}: symbolic link not created", e.path));
            return Ok(());
        }
        if !link_target_is_safe(&e.path, &e.target) {
            self.report.skipped.push(format!("{}: symbolic link to '{}' points outside the archive", e.path, e.target.escape_debug()));
            return Ok(());
        }
        // a link of this archive or one already at the destination; names are compared
        // without regard to case, which refuses more than needed on case-sensitive systems
        let links: HashSet<String> = self.entries.iter().filter(|x| x.kind == EntryKind::Symlink).map(|x| x.path.to_lowercase()).collect();
        let root = self.root.clone();
        let is_link = |rel: &str| links.contains(&rel.to_lowercase()) || std::fs::symlink_metadata(root.join(rel)).map(|m| m.file_type().is_symlink()).unwrap_or(false);
        if !link_target_is_safe_with(&e.path, &e.target, &is_link) {
            self.report.skipped.push(format!("{}: symbolic link to '{}' passes through another link", e.path, e.target.escape_debug()));
            return Ok(());
        }
        let p = self.prepare(i)?;
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&e.target, &p).with_context(|| format!("cannot create link {}", p.display()))?;
            self.created_files.push(p);
            self.report.links += 1;
        }
        #[cfg(not(unix))]
        let _ = p;
        Ok(())
    }
}

fn system_time((s, ns): (i64, u32)) -> Option<SystemTime> {
    if s >= 0 {
        UNIX_EPOCH.checked_add(Duration::new(s as u64, ns))
    } else {
        UNIX_EPOCH.checked_sub(Duration::from_secs(s.unsigned_abs()))?.checked_add(Duration::from_nanos(ns as u64))
    }
}

#[allow(unused_variables)]
fn apply_mode(p: &Path, e: &Entry, opts: &ExtractOptions) {
    #[cfg(unix)]
    if let Some(m) = e.unix_mode {
        use std::os::unix::fs::PermissionsExt;
        let m = if opts.keep_special_mode_bits { m & 0o7777 } else { m & 0o777 };
        let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(m));
    }
    #[cfg(windows)]
    if let Some(a) = e.win_attr {
        if a & 1 != 0 {
            if let Ok(md) = std::fs::metadata(p) {
                let mut perm = md.permissions();
                perm.set_readonly(true);
                let _ = std::fs::set_permissions(p, perm);
            }
        }
    }
}

impl Write for ArchiveSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.write_content(buf).map_err(|e| std::io::Error::other(format!("{e:#}")))?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for ArchiveSink {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        self.current = None;
        for f in self.created_files.iter().rev() {
            let _ = std::fs::remove_file(f);
        }
        for d in self.created_dirs.iter().rev() {
            let _ = std::fs::remove_dir(d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_targets() {
        assert!(link_target_is_safe("a/b/link", "../c") && link_target_is_safe("link", "x/y") && link_target_is_safe("d/up", ".."));
        assert!(!link_target_is_safe("a/link", "../../etc/passwd") && !link_target_is_safe("link", "/etc/passwd") && !link_target_is_safe("link", ".."));
        // lexically inside, but through the link d/up
        let is_link = |p: &str| p == "d/up";
        assert!(link_target_is_safe("esc", "d/up/.."));
        assert!(!link_target_is_safe_with("esc", "d/up/..", &is_link));
        assert!(!link_target_is_safe_with("esc", "d/up/x", &is_link));
        assert!(!link_target_is_safe_with("d/esc", "up/../..", &is_link));
        assert!(!link_target_is_safe_with("esc", "d/up/.", &is_link));
        // a link to a link (the last component) is resolved from that link's own folder,
        // where it was checked itself
        assert!(link_target_is_safe_with("l", "d/up", &is_link));
        assert!(link_target_is_safe_with("l", "d/up/", &is_link));
        assert!(link_target_is_safe_with("l", "d/x/../y", &is_link));
    }

    /// The three-entry escape of the format review: `dir d`, `d/up -> ..`, `esc -> d/up/..`.
    #[cfg(unix)]
    #[test]
    fn link_through_a_link_is_not_created() {
        let root = std::env::temp_dir().join(format!("tn-link-escape-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let entries = vec![
            Entry { kind: EntryKind::Dir, path: "d".into(), ..Default::default() },
            Entry { kind: EntryKind::Symlink, path: "d/up".into(), target: "..".into(), ..Default::default() },
            Entry { kind: EntryKind::Symlink, path: "esc".into(), target: "d/up/..".into(), ..Default::default() },
        ];
        crate::container::validate_entries(&entries, 0).unwrap();
        let sink = ArchiveSink::new(&root, entries.clone(), ExtractOptions::default()).unwrap();
        let rep = sink.finish().unwrap();
        assert_eq!(rep.links, 1);
        assert!(std::fs::symlink_metadata(root.join("d/up")).unwrap().file_type().is_symlink());
        assert!(std::fs::symlink_metadata(root.join("esc")).is_err(), "esc must not be created");
        assert!(rep.skipped.iter().any(|s| s.starts_with("esc:") && s.contains("passes through another link")), "{:?}", rep.skipped);
        // the same with the links in the other order, and with a link already on disk
        let _ = std::fs::remove_dir_all(&root);
        let mut rev = entries.clone();
        rev.swap(1, 2);
        let rep = ArchiveSink::new(&root, rev, ExtractOptions::default()).unwrap().finish().unwrap();
        assert!(std::fs::symlink_metadata(root.join("esc")).is_err());
        assert_eq!(rep.links, 1);
        let only_esc = vec![entries[2].clone()];
        let rep = ArchiveSink::new(&root, only_esc, ExtractOptions::default()).unwrap().finish().unwrap();
        assert!(std::fs::symlink_metadata(root.join("esc")).is_err(), "d/up on disk is a link too");
        assert_eq!(rep.links, 0);
        let _ = std::fs::remove_dir_all(&root);
    }
}
