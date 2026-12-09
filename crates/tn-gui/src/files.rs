//! The file list: what each entry is, how it will be compressed, and where its output goes.

use crate::backend::Op;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The extension of compressed files, without the dot.
pub const EXT: &str = tn_codec::files::EXTENSION;
/// How much of a file is read to tell text from other data: three pieces of this size.
const SAMPLE: usize = 64 << 10;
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Classified {
    pub kind: FileKind,
    /// share of the bytes that the language model will code, 0..=1
    pub text_fraction: f32,
}

/// Look at the start, the middle and the end of a file. Uses the compressor's own rule for
/// what counts as text (`tn_codec::segment`), so the answer matches what compressing will do
/// (up to the final check that the tokens reproduce the bytes exactly).
pub fn classify(path: &Path) -> std::io::Result<Classified> {
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    if len == 0 {
        return Ok(Classified { kind: FileKind::Empty, text_fraction: 0.0 });
    }
    let mut head = vec![0u8; SAMPLE.min(len as usize)];
    f.read_exact(&mut head)?;
    if head.starts_with(tn_codec::container::MAGIC) || head.starts_with(crate::backend::mock::MOCK_MAGIC) {
        return Ok(Classified { kind: FileKind::Tnc, text_fraction: 0.0 });
    }
    let (mut text, mut total) = sample_text_bytes(&head);
    if len > (3 * SAMPLE) as u64 {
        let mut buf = vec![0u8; SAMPLE];
        for start in [len / 2 - (SAMPLE / 2) as u64, len - SAMPLE as u64] {
            f.seek(SeekFrom::Start(start))?;
            f.read_exact(&mut buf)?;
            let (t, n) = sample_text_bytes(&buf);
            text += t;
            total += n;
        }
    } else if len > SAMPLE as u64 {
        let mut rest = Vec::new();
        f.read_to_end(&mut rest)?;
        let (t, n) = sample_text_bytes(&rest);
        text += t;
        total += n;
    }
    let frac = if total == 0 { 0.0 } else { text as f32 / total as f32 };
    Ok(Classified { kind: kind_for_fraction(frac), text_fraction: frac })
}

fn sample_text_bytes(data: &[u8]) -> (usize, usize) {
    let text: usize = tn_codec::segment::segment(data).iter().filter(|r| !r.binary).map(|r| r.len).sum();
    (text, data.len())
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

/// What a folder holds: files, bytes and (from a sample of the files) the share of text.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct FolderScan {
    pub files: u64,
    pub bytes: u64,
    pub text_fraction: f32,
    /// bytes in files that are already compressed (see [`is_packed`])
    pub packed_bytes: u64,
    /// the folder has more than [`MAX_FOLDER_FILES`] files; the numbers cover the first ones
    pub cut: bool,
}

/// File types whose contents are already compressed: compressing them again gains next to
/// nothing, whatever the program.
const PACKED_EXTENSIONS: [&str; 44] = [
    "jpg", "jpeg", "png", "gif", "webp", "heic", "heif", "avif", "jxl", // pictures
    "mp3", "aac", "m4a", "ogg", "opus", "flac", "wma", // sound
    "mp4", "m4v", "mkv", "mov", "avi", "webm", "wmv", "mpg", "mpeg", // video
    "zip", "7z", "rar", "gz", "tgz", "bz2", "xz", "zst", "lz4", "br", "tnc", // archives
    "docx", "xlsx", "pptx", "odt", "ods", "epub", "apk", "jar", // zip inside
];

/// Whether a file is already-compressed data, by its name or its first bytes.
pub fn is_packed(path: &Path) -> bool {
    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| PACKED_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str())) {
        return true;
    }
    let mut head = [0u8; 8];
    let n = std::fs::File::open(path).and_then(|mut f| f.read(&mut head)).unwrap_or(0);
    let h = &head[..n];
    h.starts_with(b"\xFF\xD8\xFF") || h.starts_with(b"\x89PNG") || h.starts_with(b"PK\x03\x04") || h.starts_with(b"\x1F\x8B") || h.starts_with(b"7z\xBC\xAF") || h.starts_with(b"\xFD7zXZ") || h.starts_with(b"\x28\xB5\x2F\xFD") || h.starts_with(b"Rar!")
}

/// Most files of a folder that are opened to tell text from other data.
const FOLDER_SAMPLES: usize = 160;

pub fn scan_folder(dir: &Path) -> FolderScan {
    let (list, cut) = expand(&[dir.to_path_buf()]);
    let sizes: Vec<u64> = list.iter().map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)).collect();
    let bytes: u64 = sizes.iter().sum();
    let packed_bytes: u64 = list.iter().zip(&sizes).filter(|(p, _)| p.extension().and_then(|e| e.to_str()).is_some_and(|e| PACKED_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))).map(|(_, s)| *s).sum();
    let step = list.len().div_ceil(FOLDER_SAMPLES).max(1);
    let (mut text, mut seen) = (0.0f64, 0.0f64);
    for (p, &len) in list.iter().zip(&sizes).step_by(step) {
        if let Ok(c) = classify(p) {
            text += len as f64 * c.text_fraction as f64;
            seen += len as f64;
        }
    }
    FolderScan { files: list.len() as u64, bytes, text_fraction: if seen > 0.0 { (text / seen) as f32 } else { 0.0 }, packed_bytes, cut }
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
        Op::Extract => match input.extension() {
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
    pub status: FileStatus,
    /// set when the file could not be read while adding it
    pub problem: Option<String>,
}

impl FileEntry {
    pub fn new(id: u64, path: &Path, display_root: Option<&Path>) -> FileEntry {
        let name = display_root
            .and_then(|root| root.parent())
            .and_then(|parent| path.strip_prefix(parent).ok())
            .map(|p| p.to_string_lossy().to_string())
            .or_else(|| path.file_name().map(|n| n.to_string_lossy().to_string()))
            .unwrap_or_else(|| path.to_string_lossy().to_string());
        if path.is_dir() {
            let scan = scan_folder(path);
            return FileEntry { id, path: path.to_path_buf(), name, size: scan.bytes, kind: FileKind::Folder, text_fraction: scan.text_fraction, files: scan.files, packed_bytes: scan.packed_bytes, status: FileStatus::Ready, problem: None };
        }
        let size = std::fs::metadata(path).map(|m| m.len());
        let class = classify(path);
        let problem = size.as_ref().err().or(class.as_ref().err()).map(|e| e.to_string());
        let class = class.unwrap_or(Classified { kind: FileKind::Binary, text_fraction: 0.0 });
        FileEntry {
            id,
            path: path.to_path_buf(),
            name,
            size: *size.as_ref().unwrap_or(&0),
            kind: class.kind,
            text_fraction: class.text_fraction,
            files: 1,
            packed_bytes: if class.kind == FileKind::Binary && is_packed(path) { *size.as_ref().unwrap_or(&0) } else { 0 },
            status: match &problem {
                Some(p) => FileStatus::Failed(format!("cannot read ({p})")),
                None => FileStatus::Ready,
            },
            problem,
        }
    }
    /// The "Type" column.
    pub fn type_label(&self) -> String {
        match self.kind {
            FileKind::Folder => format!("Folder, {} {}", crate::fmt::commas(self.files), if self.files == 1 { "file" } else { "files" }),
            k => k.label().to_string(),
        }
    }
    /// The "Compression" column, in plain words (for a folder: by what is inside).
    pub fn method(&self) -> &'static str {
        match self.kind {
            FileKind::Folder if self.files == 0 => "—",
            FileKind::Folder => kind_for_fraction(self.text_fraction).method(),
            FileKind::Binary if self.packed_bytes > 0 => "Stored (cannot shrink)",
            k => k.method(),
        }
    }
    pub fn can_compress(&self) -> bool {
        self.kind != FileKind::Tnc && self.problem.is_none() && !self.status.is_busy()
    }
    pub fn can_extract(&self) -> bool {
        self.kind == FileKind::Tnc && self.problem.is_none() && !self.status.is_busy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{sample_text, temp_dir};

    #[test]
    fn classifies_text_binary_mixed_tnc_empty() {
        let d = temp_dir("files-classify");
        let w = |name: &str, data: &[u8]| {
            let p = d.join(name);
            std::fs::write(&p, data).unwrap();
            p
        };
        let text = w("a.txt", sample_text(300_000).as_bytes());
        let c = classify(&text).unwrap();
        assert_eq!(c.kind, FileKind::Text);
        assert!(c.text_fraction > 0.99);

        let noise: Vec<u8> = (0..300_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let c = classify(&w("a.bin", &noise)).unwrap();
        assert_eq!(c.kind, FileKind::Binary);
        assert!(c.text_fraction < 0.05, "{}", c.text_fraction);

        let mut mixed = sample_text(20_000).into_bytes();
        mixed.extend_from_slice(&noise[..20_000]);
        let c = classify(&w("a.mix", &mixed)).unwrap();
        assert_eq!(c.kind, FileKind::Mixed);
        assert!((c.text_fraction - 0.5).abs() < 0.1, "{}", c.text_fraction);

        let mut tnc = tn_codec::container::MAGIC.to_vec();
        tnc.extend_from_slice(&[0; 40]);
        assert_eq!(classify(&w("a.tnc", &tnc)).unwrap().kind, FileKind::Tnc);
        // the contents decide, not the name
        assert_eq!(classify(&w("text-named.tnc", b"just some words, long enough to count as a little text file for the test")).unwrap().kind, FileKind::Text);
        assert_eq!(classify(&w("empty", b"")).unwrap().kind, FileKind::Empty);
        assert!(classify(&d.join("missing")).is_err());

        let e = FileEntry::new(1, &text, None);
        assert_eq!((e.name.as_str(), e.size, e.kind), ("a.txt", 300_000, FileKind::Text));
        assert!(e.can_compress() && !e.can_extract());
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
        let names: Vec<String> = files.iter().map(|p| p.strip_prefix(&d).unwrap().to_string_lossy().to_string()).collect();
        assert_eq!(names, ["docs/a.txt", "docs/b.txt", "docs/sub/c.txt", "single.txt"]);
        // rows of a folder show where they are inside it
        let e = FileEntry::new(1, &files[2], Some(&d.join("docs")));
        assert_eq!(e.name.replace('\\', "/"), "docs/sub/c.txt");
    }

    #[test]
    fn status_texts() {
        assert_eq!(FileStatus::Ready.text(), "Ready");
        assert_eq!(FileStatus::Working(Op::Compress, Some(0.379)).text(), "Compressing 37%");
        assert_eq!(FileStatus::Working(Op::Extract, None).text(), "Extracting…");
        assert_eq!(FileStatus::Failed("the file is damaged".into()).text(), "Failed: the file is damaged");
        assert!(FileStatus::Waiting(Op::Compress).is_busy() && !FileStatus::Cancelled.is_busy());
    }
}
