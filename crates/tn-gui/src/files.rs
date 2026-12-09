//! The file list: what each entry is, how it will be compressed, and where its output goes.

use crate::backend::Op;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The extension of compressed files, without the dot.
pub const EXT: &str = tn_codec::files::EXTENSION;
/// Most files listed when a folder is added (each becomes one row).
pub const MAX_FOLDER_FILES: usize = 5000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    /// (almost) all text: coded with the language model
    Text,
    /// text and other data: each part gets its own method
    Mixed,
    /// no text to speak of: general-purpose compression only
    Binary,
    /// a compressed TurboNacrith file
    Tnc,
    Empty,
    /// a folder: compressed as a whole, with everything inside it
    Folder,
}

impl FileKind {
    /// The "Type" column.
    pub fn label(self) -> &'static str {
        match self {
            FileKind::Text => "Text",
            FileKind::Mixed => "Text + other data",
            FileKind::Binary => "Other data",
            FileKind::Tnc => "TurboNacrith file",
            FileKind::Empty => "Empty file",
            FileKind::Folder => "Folder",
        }
    }
    /// The "Compression" column, in plain words.
    pub fn method(self) -> &'static str {
        match self {
            FileKind::Text => "Smart text compression",
            FileKind::Mixed => "Smart text + standard",
            FileKind::Binary => "Standard compression",
            FileKind::Tnc => "Already compressed",
            FileKind::Empty => "—",
            FileKind::Folder => "Smart text + standard",
        }
    }
    /// The technical name of the method, for tooltips and details.
    pub fn method_technical(self) -> &'static str {
        match self {
            FileKind::Text => "neural (text): every word is predicted by the SmolLM2 language model. Slow, very small.",
            FileKind::Mixed => "neural (text) for the text parts, Brotli (binary) for the rest.",
            FileKind::Binary => "Brotli (binary): this is not text, so the language model cannot help. Fast, about as small as zip or 7z.",
            FileKind::Tnc => "This is a .tnc file. Select it and choose Extract to get the original back.",
            FileKind::Empty => "The file has no contents.",
            FileKind::Folder => "Everything in the folder goes into one .tnc file: neural (text) for the text, Brotli (binary) for the rest.",
        }
    }
}

/// What kind of content a share of text means.
pub fn kind_for_fraction(frac: f32) -> FileKind {
    if frac >= 0.9 {
        FileKind::Text
    } else if frac <= 0.1 {
        FileKind::Binary
    } else {
        FileKind::Mixed
    }
}

/// What a file or folder holds, as measured by the compressor's own `tn_codec::files::probe`
/// (samples of every file, classified by the rule compressing uses). No extension lists.
#[derive(Clone, Debug, PartialEq)]
pub struct Scan {
    pub kind: FileKind,
    /// bytes of all files
    pub size: u64,
    /// files inside (1 for a file)
    pub files: u64,
    /// share of the bytes that the language model will code, 0..=1
    pub text_fraction: f32,
    /// bytes that general compression cannot shrink (already compressed or encrypted)
    pub packed_bytes: u64,
    /// why it could not be read
    pub problem: Option<String>,
}

/// Look at a list entry. Reads up to three 64 KB pieces of every file: call it off the UI
/// thread for folders.
pub fn scan(path: &Path) -> Scan {
    let failed = |e: String| Scan { kind: FileKind::Binary, size: 0, files: 0, text_fraction: 0.0, packed_bytes: 0, problem: Some(e) };
    let md = match std::fs::metadata(path) {
        Ok(md) => md,
        Err(e) => return failed(e.to_string()),
    };
    if md.is_file() {
        let mut head = [0u8; 8];
        let n = match std::fs::File::open(path).and_then(|mut f| f.read(&mut head)) {
            Ok(n) => n,
            Err(e) => return failed(e.to_string()),
        };
        if head[..n].starts_with(tn_codec::container::MAGIC) || head[..n].starts_with(crate::backend::mock::MOCK_MAGIC) {
            return Scan { kind: FileKind::Tnc, size: md.len(), files: 1, text_fraction: 0.0, packed_bytes: 0, problem: None };
        }
        if md.len() == 0 {
            return Scan { kind: FileKind::Empty, size: 0, files: 1, text_fraction: 0.0, packed_bytes: 0, problem: None };
        }
    }
    let p = match tn_codec::files::probe(&[path.to_path_buf()]) {
        Ok(p) => p,
        Err(e) => return failed(format!("{e:#}")),
    };
    let frac = if p.total_bytes > 0 { p.text_bytes as f32 / p.total_bytes as f32 } else { 0.0 };
    let problem = (md.is_file() && p.unreadable > 0).then(|| "cannot be read".to_string());
    Scan { kind: if md.is_dir() { FileKind::Folder } else { kind_for_fraction(frac) }, size: p.total_bytes, files: if md.is_dir() { p.files } else { 1 }, text_fraction: frac, packed_bytes: p.dense_bytes, problem }
}

/// The name of the one `.tnc` file that several list entries go into, called after the
/// first of them: "Letters.tnc", "Moby Dick and 2 more.tnc". In `folder`, or next to the
/// first entry.
pub fn archive_path(inputs: &[PathBuf], folder: Option<&Path>) -> PathBuf {
    let first = inputs.first().map(|p| p.as_path()).unwrap_or(Path::new("Archive"));
    let parent = first.parent().filter(|p| !p.as_os_str().is_empty());
    let stem = if first.is_dir() { first.file_name() } else { first.file_stem() };
    let stem = stem.map(|n| n.to_string_lossy().to_string()).filter(|n| !n.is_empty()).unwrap_or_else(|| "Archive".to_string());
    let name = match inputs.len() {
        0 | 1 => format!("{stem}.{EXT}"),
        n => format!("{stem} and {} more.{EXT}", n - 1),
    };
    folder.or(parent).unwrap_or(Path::new(".")).join(name)
}

/// The top-level names inside an archive, in order of first appearance.
pub fn top_level(paths: impl Iterator<Item = impl AsRef<str>>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for p in paths {
        let top = p.as_ref().split('/').next().unwrap_or("").to_string();
        if !top.is_empty() && !out.contains(&top) {
            out.push(top);
        }
    }
    out
}

/// Where the output of `op` on `input` goes: next to the input, or in `folder`.
pub fn output_path(op: Op, input: &Path, folder: Option<&Path>) -> PathBuf {
    let named = match op {
        // a folder "Letters" becomes "Letters.tnc" beside it
        Op::Compress if input.is_dir() => {
            let mut n = input.as_os_str().to_os_string();
            n.push(format!(".{EXT}"));
            PathBuf::from(n)
        }
        Op::Compress => tn_codec::files::default_compressed_name(input),
        Op::Extract | Op::Test => match input.extension() {
            Some(e) if e.eq_ignore_ascii_case(EXT) && input.file_stem().is_some_and(|s| !s.is_empty()) => input.with_extension(""),
            _ => {
                let mut n = input.as_os_str().to_os_string();
                n.push(".extracted");
                PathBuf::from(n)
            }
        },
    };
    match (folder, named.file_name()) {
        (Some(dir), Some(name)) => dir.join(name),
        _ => named,
    }
}

/// A free name next to `path`: "book.txt" -> "book (2).txt", "book (3).txt", ...
/// `taken` reports names that are not free although no file exists yet (outputs of queued jobs).
pub fn unique_path(path: &Path, taken: &dyn Fn(&Path) -> bool) -> PathBuf {
    if !path.exists() && !taken(path) {
        return path.to_path_buf();
    }
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    // keep double extensions together: "book.txt.tnc" -> "book (2).txt.tnc"
    let (stem, ext) = match name.find('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name.as_str(), ""),
    };
    for n in 2..10_000 {
        let candidate = path.with_file_name(format!("{stem} ({n}){ext}"));
        if !candidate.exists() && !taken(&candidate) {
            return candidate;
        }
    }
    path.with_file_name(format!("{stem} ({}){ext}", crate::config::unix_now()))
}

/// Files named by the user: a file stays as it is, a folder becomes the files inside it
/// (sorted, folders within folders included). Returns the files and whether a folder was cut
/// short at [`MAX_FOLDER_FILES`]. Unfinished outputs (`*.part`) are skipped.
pub fn expand(paths: &[PathBuf]) -> (Vec<PathBuf>, bool) {
    let mut out = Vec::new();
    let mut cut = false;
    fn walk(dir: &Path, out: &mut Vec<PathBuf>, cut: &mut bool) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        entries.sort();
        for p in entries {
            if out.len() >= MAX_FOLDER_FILES {
                *cut = true;
                return;
            }
            if p.is_dir() {
                walk(&p, out, cut);
            } else if p.is_file() && p.extension().is_none_or(|e| e != "part") {
                out.push(p);
            }
        }
    }
    for p in paths {
        if p.is_dir() {
            walk(p, &mut out, &mut cut);
        } else {
            out.push(p.clone());
        }
    }
    (out, cut)
}

/// What a row of the list shows in its "Status" column.
#[derive(Clone, Debug, PartialEq)]
pub enum FileStatus {
    Ready,
    Waiting(Op),
    Working(Op, Option<f32>),
    /// finished: a short result such as "Compressed to 12% to book.txt.tnc"
    Done(String),
    Cancelled,
    Failed(String),
}

impl FileStatus {
    pub fn text(&self) -> String {
        match self {
            FileStatus::Ready => "Ready".into(),
            FileStatus::Waiting(_) => "Waiting".into(),
            FileStatus::Working(op, frac) => {
                let verb = if *op == Op::Compress { "Compressing" } else { "Extracting" };
                match frac {
                    Some(f) => format!("{verb} {:.0}%", (f * 100.0).floor()),
                    None => format!("{verb}…"),
                }
            }
            FileStatus::Done(s) => s.clone(),
            FileStatus::Cancelled => "Cancelled".into(),
            FileStatus::Failed(s) => format!("Failed: {s}"),
        }
    }
    /// What fits into the list's Status column; the whole text is the tooltip, and a failed
    /// job explains itself in its card.
    pub fn short(&self) -> String {
        match self {
            FileStatus::Failed(s) if s.starts_with("cannot read") => "Cannot be read".into(),
            FileStatus::Failed(_) => "Failed".into(),
            other => other.text(),
        }
    }
    pub fn is_busy(&self) -> bool {
        matches!(self, FileStatus::Waiting(_) | FileStatus::Working(..))
    }
}

/// One row of the file list.
#[derive(Clone, Debug, PartialEq)]
pub struct FileEntry {
    pub id: u64,
    pub path: PathBuf,
    /// what the "Name" column shows (the file name, or a path inside an added folder)
    pub name: String,
    pub size: u64,
    pub kind: FileKind,
    pub text_fraction: f32,
    /// files inside (folders; 1 for a file)
    pub files: u64,
    /// bytes of already-compressed data (photos, videos, zip files) that will not shrink
    pub packed_bytes: u64,
    /// its contents are still being looked at (in the background)
    pub scanning: bool,
    pub status: FileStatus,
    /// set when the file could not be read while adding it
    pub problem: Option<String>,
}

impl FileEntry {
    /// A row for `path`, looked at right away (reads the files: see [`scan`]).
    pub fn new(id: u64, path: &Path, _display_root: Option<&Path>) -> FileEntry {
        let mut e = FileEntry::pending(id, path);
        e.apply(scan(path));
        e
    }

    /// A row that is shown at once while its contents are still being looked at.
    pub fn pending(id: u64, path: &Path) -> FileEntry {
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.to_string_lossy().to_string());
        let dir = path.is_dir();
        FileEntry {
            id,
            path: path.to_path_buf(),
            name,
            size: if dir { 0 } else { std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) },
            kind: if dir { FileKind::Folder } else { FileKind::Binary },
            text_fraction: 0.0,
            files: if dir { 0 } else { 1 },
            packed_bytes: 0,
            scanning: true,
            status: FileStatus::Ready,
            problem: None,
        }
    }

    /// Fill in what [`scan`] found.
    pub fn apply(&mut self, s: Scan) {
        self.scanning = false;
        self.kind = s.kind;
        self.size = s.size;
        self.files = s.files;
        self.text_fraction = s.text_fraction;
        self.packed_bytes = s.packed_bytes;
        if let Some(p) = &s.problem {
            self.status = FileStatus::Failed(format!("cannot read ({p})"));
        }
        self.problem = s.problem;
    }

    /// The "Type" column.
    pub fn type_label(&self) -> String {
        match self.kind {
            _ if self.scanning => "Looking…".to_string(),
            FileKind::Folder => format!("Folder, {} {}", crate::fmt::commas(self.files), if self.files == 1 { "file" } else { "files" }),
            k => k.label().to_string(),
        }
    }
    /// The "Compression" column, in plain words (for a folder: by what is inside).
    pub fn method(&self) -> &'static str {
        match self.kind {
            _ if self.scanning => "—",
            FileKind::Folder if self.files == 0 => "—",
            FileKind::Folder if self.mostly_packed() => "Stored (cannot shrink)",
            FileKind::Folder => kind_for_fraction(self.text_fraction).method(),
            FileKind::Binary if self.mostly_packed() => "Stored (cannot shrink)",
            k => k.method(),
        }
    }
    /// Nearly all of it is data that no compressor can shrink.
    pub fn mostly_packed(&self) -> bool {
        self.size > 0 && self.packed_bytes as f64 >= 0.9 * self.size as f64
    }
    pub fn can_compress(&self) -> bool {
        !self.scanning && self.kind != FileKind::Tnc && self.problem.is_none() && !self.status.is_busy()
    }
    pub fn can_extract(&self) -> bool {
        !self.scanning && self.kind == FileKind::Tnc && self.problem.is_none() && !self.status.is_busy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{sample_text, temp_dir};

    #[test]
    fn scans_text_binary_mixed_tnc_empty_and_folders() {
        let d = temp_dir("files-scan");
        let w = |name: &str, data: &[u8]| {
            let p = d.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, data).unwrap();
            p
        };
        let text = w("a.txt", sample_text(300_000).as_bytes());
        let c = scan(&text);
        assert_eq!((c.kind, c.size, c.files), (FileKind::Text, 300_000, 1));
        assert!(c.text_fraction > 0.99 && c.packed_bytes == 0);

        // noise cannot be shrunk: the probe measures that, whatever the file is called
        let noise: Vec<u8> = {
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            (0..300_000).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 24) as u8 }).collect()
        };
        let c = scan(&w("holiday.txt", &noise));
        assert_eq!(c.kind, FileKind::Binary);
        assert!(c.text_fraction < 0.05 && c.packed_bytes as f64 > 0.9 * 300_000.0, "{c:?}");
        // other data that does shrink is not "packed"
        let c = scan(&w("table.dat", &vec![7u8; 100_000]));
        assert!(c.packed_bytes == 0, "{c:?}");

        let mut mixed = sample_text(20_000).into_bytes();
        mixed.extend_from_slice(&noise[..20_000]);
        let c = scan(&w("a.mix", &mixed));
        assert_eq!(c.kind, FileKind::Mixed);
        assert!((c.text_fraction - 0.5).abs() < 0.1, "{}", c.text_fraction);

        let mut tnc = tn_codec::container::MAGIC.to_vec();
        tnc.extend_from_slice(&[0; 40]);
        assert_eq!(scan(&w("a.tnc", &tnc)).kind, FileKind::Tnc);
        // the contents decide, not the name
        assert_eq!(scan(&w("text-named.tnc", b"just some words, long enough to count as a little text file for the test")).kind, FileKind::Text);
        assert_eq!(scan(&w("empty", b"")).kind, FileKind::Empty);
        assert!(scan(&d.join("missing")).problem.is_some());

        w("Folder/one.txt", sample_text(30_000).as_bytes());
        w("Folder/sub/two.bin", &noise[..10_000]);
        let c = scan(&d.join("Folder"));
        assert_eq!((c.kind, c.size, c.files), (FileKind::Folder, 40_000, 2));
        assert!((c.text_fraction - 0.75).abs() < 0.05 && c.packed_bytes > 9_000, "{c:?}");

        let e = FileEntry::new(1, &text, None);
        assert_eq!((e.name.as_str(), e.size, e.kind, e.scanning), ("a.txt", 300_000, FileKind::Text, false));
        assert!(e.can_compress() && !e.can_extract());
        let waiting = FileEntry::pending(3, &text);
        assert!(waiting.scanning && !waiting.can_compress(), "nothing starts before the look is done");
        let gone = FileEntry::new(2, &d.join("missing"), None);
        assert!(gone.problem.is_some() && !gone.can_compress());
    }

    #[test]
    fn output_names() {
        let p = |s: &str| PathBuf::from(s);
        assert_eq!(output_path(Op::Compress, &p("/a/book.txt"), None), p("/a/book.txt.tnc"));
        assert_eq!(output_path(Op::Compress, &p("/a/book.txt"), Some(&p("/out"))), p("/out/book.txt.tnc"));
        assert_eq!(output_path(Op::Extract, &p("/a/book.txt.tnc"), None), p("/a/book.txt"));
        assert_eq!(output_path(Op::Extract, &p("/a/book.TNC"), None), p("/a/book"));
        assert_eq!(output_path(Op::Extract, &p("/a/archive"), None), p("/a/archive.extracted"));
        assert_eq!(output_path(Op::Extract, &p("/a/book.txt.tnc"), Some(&p("/out"))), p("/out/book.txt"));
    }

    #[test]
    fn unique_names_never_collide() {
        let d = temp_dir("files-unique");
        let free = |_: &Path| false;
        let a = d.join("book.txt.tnc");
        assert_eq!(unique_path(&a, &free), a);
        std::fs::write(&a, b"x").unwrap();
        assert_eq!(unique_path(&a, &free), d.join("book (2).txt.tnc"));
        std::fs::write(d.join("book (2).txt.tnc"), b"x").unwrap();
        assert_eq!(unique_path(&a, &free), d.join("book (3).txt.tnc"));
        // a name promised to a queued job is not free either
        let promised = d.join("book (3).txt.tnc");
        assert_eq!(unique_path(&a, &|p: &Path| p == promised), d.join("book (4).txt.tnc"));
        let noext = d.join("README");
        std::fs::write(&noext, b"x").unwrap();
        assert_eq!(unique_path(&noext, &free), d.join("README (2)"));
    }

    #[test]
    fn folders_expand_to_their_files() {
        let d = temp_dir("files-expand");
        std::fs::create_dir_all(d.join("docs/sub")).unwrap();
        for f in ["docs/b.txt", "docs/a.txt", "docs/sub/c.txt", "docs/half.tnc.part", "single.txt"] {
            std::fs::write(d.join(f), b"hello").unwrap();
        }
        let (files, cut) = expand(&[d.join("docs"), d.join("single.txt")]);
        assert!(!cut);
        let names: Vec<String> = files.iter().map(|p| p.strip_prefix(&d).unwrap().to_string_lossy().replace('\\', "/")).collect();
        assert_eq!(names, ["docs/a.txt", "docs/b.txt", "docs/sub/c.txt", "single.txt"]);
    }

    #[test]
    fn status_texts() {
        assert_eq!(FileStatus::Ready.text(), "Ready");
        assert_eq!(FileStatus::Working(Op::Compress, Some(0.379)).text(), "Compressing 37%");
        assert_eq!(FileStatus::Working(Op::Extract, None).text(), "Extracting…");
        assert_eq!(FileStatus::Failed("the file is damaged".into()).text(), "Failed: the file is damaged");
        assert_eq!(FileStatus::Failed("the file is damaged".into()).short(), "Failed");
        assert_eq!(FileStatus::Failed("cannot read (permission denied)".into()).short(), "Cannot be read");
        assert_eq!(FileStatus::Ready.short(), "Ready");
        assert!(FileStatus::Waiting(Op::Compress).is_busy() && !FileStatus::Cancelled.is_busy());
    }
}
