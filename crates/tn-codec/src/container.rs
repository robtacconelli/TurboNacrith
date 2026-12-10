//! `.tnc` container: header, block metadata, end record, TLV sections and the version
//! registry. Format version 1 (frozen) and draft version 0, see docs/FORMAT.md.
//!
//! Format version 1 is read with strict rules (minimal varints, no reserved flag bits, only
//! the values the v1 document defines). Draft files (version 0) are read with the lenient
//! rules of release 0.1.0-preview.1, so that the files it wrote still open.

use std::fmt;
use std::io::Read;

/// File magic: names the format family, never changes.
pub const MAGIC: &[u8; 4] = b"TNC1";
/// Last 4 bytes of a complete file.
pub const TAIL_MAGIC: &[u8; 4] = b"1CNT";
pub const BLOCK_MARK: &[u8; 2] = b"TB";
pub const END_MARK: &[u8; 2] = b"TE";

/// Draft format version: no compatibility promise (release 0.1.0-preview.1 wrote only this).
pub const FORMAT_DRAFT: u64 = 0;
/// Format version 1: frozen. Every later release reads it.
pub const FORMAT_V1: u64 = 1;
/// Format versions this build can read.
pub const SUPPORTED_FORMATS: &[u64] = &[FORMAT_DRAFT, FORMAT_V1];
/// The numerics of format version 1 (frozen).
pub const NUMERICS_V1: &str = tn_model::NUMERICS_VERSION;
/// The numerics name of draft files: the same arithmetic for att8 / window 2048 / 4 sinks,
/// no promise.
pub const NUMERICS_DRAFT: &str = tn_model::NUMERICS_DRAFT;
/// Numerics versions this build implements (for all format versions).
pub const SUPPORTED_NUMERICS: &[&str] = &[NUMERICS_DRAFT, NUMERICS_V1];
/// The only attention window, sink count and attention variant of format version 1.
pub const V1_WINDOW: u64 = tn_model::NUMERICS_1_WINDOW as u64;
pub const V1_SINKS: u64 = tn_model::NUMERICS_1_SINKS as u64;
pub const V1_ATTENTION_BITS: u64 = 8;

/// The numerics names a file of format version `v` may name.
pub fn numerics_for(v: u64) -> &'static [&'static str] {
    match v {
        FORMAT_DRAFT => &[NUMERICS_DRAFT],
        FORMAT_V1 => &[NUMERICS_V1],
        _ => &[],
    }
}

/// The format version and numerics a writer uses for these settings: version 1 with
/// `numerics-1` when they are the frozen subset (8-bit attention, window 2048, 4 sinks, the
/// language model alone), else the draft version 0 with `numerics-1-draft`.
pub fn format_for(window: u64, sinks: u64, attention_bits: u64, predictor_empty: bool) -> (u64, &'static str) {
    if window == V1_WINDOW && sinks == V1_SINKS && attention_bits == V1_ATTENTION_BITS && predictor_empty {
        (FORMAT_V1, NUMERICS_V1)
    } else {
        (FORMAT_DRAFT, NUMERICS_DRAFT)
    }
}

pub const FLAG_CRITICAL: u8 = 1;

pub mod tag {
    pub const FORMAT_VERSION: u16 = 0x0001;
    pub const NUMERICS: u16 = 0x0002;
    pub const MODEL: u16 = 0x0003;
    pub const TOKENIZER: u16 = 0x0004;
    pub const LAYOUT: u16 = 0x0010;
    pub const CONTEXT: u16 = 0x0011;
    pub const PREDICTOR: u16 = 0x0012;
    pub const CODER: u16 = 0x0013;
    pub const CONTENT: u16 = 0x0014;
    pub const ORIGINAL: u16 = 0x0020;
    pub const TOTALS: u16 = 0x0021;
    pub const ENTRIES: u16 = 0x0022;
    pub const CREATOR: u16 = 0x0030;
}

/// Checksum algorithm ids (ORIGINAL section).
pub const CHECKSUM_BLAKE3_256: u8 = 1;
/// Coder ids (CODER section).
pub const CODER_RC56: u64 = 1;
/// Blob methods (block metadata).
pub const BLOB_RAW: u64 = 0;
pub const BLOB_BROTLI: u64 = 1;
/// Content kinds (CONTENT section).
pub const CONTENT_FILE: u64 = 0;
pub const CONTENT_ARCHIVE: u64 = 1;
/// End record size limit of an archive (its file table can be large).
pub const MAX_ARCHIVE_END_LEN: usize = (1 << 31) - 64;
/// File table limits.
pub const MAX_ENTRIES: u64 = 1 << 32;
pub const MAX_TABLE_LEN: u64 = 1 << 30;
pub const MAX_PATH_LEN: usize = 4096;
pub const MAX_COMPONENT_LEN: usize = 255;
/// Predictor keys (PREDICTOR section). Every key is critical: an unknown key is refused.
pub const KEY_ADAPTIVE_HEAD: &str = "adaptive_head_shift";

/// Limits (FORMAT.md section 6), enforced by the reader before it allocates anything. A
/// reader of format version 1 accepts every file within them; the writer checks them too.
/// Header and end record of a single file: section list at most 1 MiB.
pub const MAX_HEADER_LEN: usize = 1 << 20;
/// Block metadata: at most 2^27 bytes. The metadata of a block of at most 2^26 bytes without
/// extension sections stays below 2^26 + 2^16 bytes (the segment list takes at most one byte
/// per byte of the block, 4096 streams at most 10 bytes each, a few fixed fields), so every
/// such block fits.
pub const MAX_META_LEN: u64 = 1 << 27;
/// Block size: at most 2^26 bytes in format version 1 (and for every writer of this build).
pub const MAX_BLOCK_SIZE: u64 = 1 << 26;
/// Block size accepted in draft files (version 0).
pub const MAX_BLOCK_SIZE_DRAFT: u64 = 1 << 30;
pub const MAX_STREAMS: u64 = 4096;
pub const MAX_STREAM_TOKENS: u64 = 1 << 24;
/// Attention window accepted in draft files: the integer bounds of the numerics hold up to
/// 2048 keys (NUMERICS.md).
pub const MAX_WINDOW_DRAFT: u64 = 2048;

/// Errors of the container layer. `Display` gives the user-facing message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    BadMagic,
    UnsupportedVersion(u64),
    UnsupportedNumerics(String),
    UnknownCritical(String),
    /// the file ends early; the string says where
    Truncated(String),
    /// bytes are present but wrong; the string says what and where
    Corrupt(String),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            FormatError::BadMagic => write!(f, "not a .tnc file (wrong magic)"),
            FormatError::UnsupportedVersion(v) => {
                write!(f, "unsupported .tnc format version {v} (this build reads versions {SUPPORTED_FORMATS:?}); use a newer tn")
            }
            FormatError::UnsupportedNumerics(n) => {
                write!(f, "numerics '{n}' is not implemented by this build (implemented: {SUPPORTED_NUMERICS:?})")
            }
            FormatError::UnknownCritical(s) => write!(f, "{s}: the file was written by a newer version of the format"),
            FormatError::Truncated(s) => write!(f, "truncated file: {s}"),
            FormatError::Corrupt(s) => write!(f, "corrupt file: {s}"),
        }
    }
}

impl std::error::Error for FormatError {}

pub type FResult<T> = Result<T, FormatError>;

fn corrupt<T>(s: impl Into<String>) -> FResult<T> {
    Err(FormatError::Corrupt(s.into()))
}

pub fn xxh3(b: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(b)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub tag: u16,
    pub critical: bool,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ModelId {
    /// Hugging Face repository, e.g. `HuggingFaceTB/SmolLM2-135M`
    pub repo: String,
    /// exact revision (commit hash) of the repository
    pub revision: String,
    pub weights_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Header {
    pub format_version: u64,
    pub numerics: String,
    pub model: ModelId,
    pub tokenizer_sha256: [u8; 32],
    /// upper bound of a block's original length in bytes
    pub block_size: u64,
    /// upper bound of the stream count of a block
    pub max_streams: u64,
    /// upper bound of the token count of a stream
    pub max_stream_tokens: u64,
    pub window: u64,
    pub sinks: u64,
    /// numerics-1 attention variant: 8 or 16
    pub attention_bits: u64,
    /// predictor parameters: (key, value); see `KEY_*`. Empty = the LLM alone.
    pub predictor: Vec<(String, i64)>,
    pub coder_id: u64,
    pub cdf_bits: u64,
    pub min_count: u64,
    pub creator: Option<String>,
    /// `CONTENT_FILE` (one file) or `CONTENT_ARCHIVE` (file table in the end record)
    pub content_kind: u64,
    /// unknown optional sections, kept for round trips
    pub unknown: Vec<Section>,
}

/// Type of an archive entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EntryKind {
    #[default]
    File,
    Dir,
    Symlink,
}

/// One entry of an archive's file table (FORMAT.md section 5).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Entry {
    pub kind: EntryKind,
    /// relative, `/`-separated, UTF-8
    pub path: String,
    /// bytes in the content stream (files only)
    pub size: u64,
    /// xxh3-64 of the file's bytes (files only)
    pub xxh3: u64,
    /// link target (symbolic links only)
    pub target: String,
    /// (seconds since the Unix epoch, nanoseconds)
    pub mtime: Option<(i64, u32)>,
    /// permission bits (`mode & 0o7777`)
    pub unix_mode: Option<u32>,
    /// Windows FILE_ATTRIBUTE_* bits
    pub win_attr: Option<u32>,
}

/// Why a path is not acceptable in an archive, or `None`.
pub fn path_problem(path: &str) -> Option<&'static str> {
    if path.is_empty() {
        return Some("empty path");
    }
    if path.len() > MAX_PATH_LEN {
        return Some("path longer than 4096 bytes");
    }
    if path.contains('\0') {
        return Some("NUL in path");
    }
    if path.starts_with('/') {
        return Some("absolute path");
    }
    for c in path.split('/') {
        match c {
            "" => return Some("empty path component"),
            "." | ".." => return Some("'.' or '..' path component"),
            _ if c.len() > MAX_COMPONENT_LEN => return Some("path component longer than 255 bytes"),
            _ => {}
        }
    }
    None
}

/// Check a file table against the rules of FORMAT.md section 5 (paths, duplicates, order,
/// sizes). `content_size` is the ORIGINAL size.
pub fn validate_entries(entries: &[Entry], content_size: u64) -> FResult<()> {
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::with_capacity(entries.len());
    let mut parents: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut total = 0u64;
    for (i, e) in entries.iter().enumerate() {
        if let Some(why) = path_problem(&e.path) {
            return corrupt(format!("archive entry {i}: {why}"));
        }
        if !seen.insert(e.path.as_str()) {
            return corrupt(format!("archive entry {i}: duplicate path '{}'", e.path));
        }
        if e.kind == EntryKind::Dir && parents.contains(e.path.as_str()) {
            return corrupt(format!("archive entry {i}: directory '{}' is listed after its contents", e.path));
        }
        let mut p = e.path.as_str();
        while let Some(k) = p.rfind('/') {
            p = &p[..k];
            if !parents.insert(p) {
                break;
            }
        }
        if e.kind != EntryKind::File && (e.size != 0 || e.xxh3 != 0) {
            return corrupt(format!("archive entry {i}: only files have content"));
        }
        if let Some((_, ns)) = e.mtime {
            if ns >= 1_000_000_000 {
                return corrupt(format!("archive entry {i}: invalid time"));
            }
        }
        total = total.checked_add(e.size).ok_or_else(|| FormatError::Corrupt("archive: file sizes overflow".into()))?;
    }
    // a file must not also be used as a directory
    for e in entries {
        if e.kind != EntryKind::Dir && parents.contains(e.path.as_str()) {
            return corrupt(format!("archive: '{}' is both a file and a directory", e.path));
        }
    }
    if total != content_size {
        return corrupt(format!("archive: the files add up to {total} bytes but the content has {content_size}"));
    }
    Ok(())
}

/// The ENTRIES section and the length of the table before compression.
fn encode_entries(entries: &[Entry]) -> (Vec<u8>, u64) {
    let mut t = Vec::with_capacity(entries.len() * 48);
    for e in entries {
        let kind = match e.kind {
            EntryKind::File => 0u8,
            EntryKind::Dir => 1,
            EntryKind::Symlink => 2,
        };
        t.push(kind | (e.mtime.is_some() as u8) << 2 | (e.unix_mode.is_some() as u8) << 3 | (e.win_attr.is_some() as u8) << 4);
        put_str(&mut t, &e.path);
        match e.kind {
            EntryKind::File => {
                put_varint(&mut t, e.size);
                t.extend_from_slice(&e.xxh3.to_le_bytes());
            }
            EntryKind::Symlink => put_str(&mut t, &e.target),
            EntryKind::Dir => {}
        }
        if let Some((s, ns)) = e.mtime {
            put_svarint(&mut t, s);
            put_varint(&mut t, ns as u64);
        }
        if let Some(m) = e.unix_mode {
            put_varint(&mut t, (m & 0o7777) as u64);
        }
        if let Some(a) = e.win_attr {
            put_varint(&mut t, a as u64);
        }
    }
    let (method, stored) = crate::blob::pack(&t, crate::blob::DEFAULT_QUALITY);
    let mut d = Vec::with_capacity(stored.len() + 16);
    put_varint(&mut d, entries.len() as u64);
    put_varint(&mut d, method);
    put_varint(&mut d, t.len() as u64);
    d.extend_from_slice(&stored);
    (d, t.len() as u64)
}

/// Parse the ENTRIES section. `strict`: the rules of format version 1 (minimal varints, mode
/// and attribute values in range, no bytes after the Brotli stream).
fn parse_entries(data: &[u8], strict: bool) -> FResult<Vec<Entry>> {
    let mut d = Reader::with(data, strict);
    let count = d.varint()?;
    let method = d.varint()?;
    let raw_len = d.varint()?;
    if count > MAX_ENTRIES || raw_len > MAX_TABLE_LEN || count > raw_len {
        return corrupt("archive: file table size is implausible");
    }
    let stored = d.rest();
    let table = crate::blob::unpack_with(method, stored, raw_len as usize, strict).map_err(|e| FormatError::Corrupt(format!("archive: file table: {e}")))?;
    let mut r = Reader::with(&table, strict);
    // no allocation from the claimed count: entries are pushed as they are read, and a path
    // that breaks the rules stops the parse at once
    let mut out = Vec::new();
    for i in 0..count {
        let kf = r.u8()?;
        if kf >> 5 != 0 {
            return Err(FormatError::UnknownCritical(format!("archive entry {i}: unknown flags {kf:#04x}")));
        }
        let kind = match kf & 3 {
            0 => EntryKind::File,
            1 => EntryKind::Dir,
            2 => EntryKind::Symlink,
            _ => return Err(FormatError::UnknownCritical(format!("archive entry {i}: unknown entry type"))),
        };
        let mut e = Entry { kind, path: r.str()?, ..Default::default() };
        if let Some(why) = path_problem(&e.path) {
            return corrupt(format!("archive entry {i}: {why}"));
        }
        match kind {
            EntryKind::File => {
                e.size = r.varint()?;
                e.xxh3 = r.u64()?;
            }
            EntryKind::Symlink => e.target = r.str()?,
            EntryKind::Dir => {}
        }
        if kf & 4 != 0 {
            let s = r.svarint()?;
            let ns = r.varint()?;
            if ns >= 1_000_000_000 {
                return corrupt(format!("archive entry {i}: invalid time"));
            }
            e.mtime = Some((s, ns as u32));
        }
        if kf & 8 != 0 {
            let m = r.varint()?;
            if strict && m > 0o7777 {
                return corrupt(format!("archive entry {i}: mode {m:#o} has bits above 0o7777"));
            }
            e.unix_mode = Some((m & 0o7777) as u32);
        }
        if kf & 16 != 0 {
            let a = r.varint()?;
            if strict && a > u32::MAX as u64 {
                return corrupt(format!("archive entry {i}: attributes {a:#x} do not fit 32 bits"));
            }
            e.win_attr = Some(a as u32);
        }
        out.push(e);
    }
    if !r.done() {
        return corrupt("archive: file table has trailing bytes");
    }
    Ok(out)
}

/// End record: what is only known once the whole input has been read.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Trailer {
    pub original_size: u64,
    pub checksum_alg: u8,
    pub checksum: Vec<u8>,
    pub block_count: u64,
    pub token_count: u64,
    /// the file table of an archive (`None` for a single file)
    pub entries: Option<Vec<Entry>>,
    pub unknown: Vec<Section>,
}

// ---- primitive encoders -------------------------------------------------------------------

pub fn put_varint(b: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            b.push(byte);
            return;
        }
        b.push(byte | 0x80);
    }
}

pub fn put_svarint(b: &mut Vec<u8>, v: i64) {
    put_varint(b, ((v << 1) ^ (v >> 63)) as u64); // zigzag
}

pub fn put_str(b: &mut Vec<u8>, s: &str) {
    put_varint(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}

pub struct Reader<'a> {
    pub b: &'a [u8],
    pub i: usize,
    /// refuse varints that are not in their shortest form (format version 1)
    pub strict: bool,
}

impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Reader { b, i: 0, strict: false }
    }
    pub fn with(b: &'a [u8], strict: bool) -> Self {
        Reader { b, i: 0, strict }
    }
    pub fn done(&self) -> bool {
        self.i >= self.b.len()
    }
    /// Everything not yet read.
    pub fn rest(&mut self) -> &'a [u8] {
        let s = &self.b[self.i..];
        self.i = self.b.len();
        s
    }
    pub fn bytes(&mut self, n: usize) -> FResult<&'a [u8]> {
        if n > self.b.len() - self.i {
            return corrupt("field runs past the end of its section");
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> FResult<u8> {
        Ok(self.bytes(1)?[0])
    }
    pub fn u16(&mut self) -> FResult<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> FResult<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    pub fn varint(&mut self) -> FResult<u64> {
        let mut v = 0u64;
        for k in 0..10 {
            let byte = self.u8()?;
            if k == 9 && byte > 1 {
                break;
            }
            v |= ((byte & 0x7f) as u64) << (7 * k);
            if byte & 0x80 == 0 {
                if self.strict && k > 0 && byte == 0 {
                    return corrupt("non-minimal varint (format version 1 requires the shortest form)");
                }
                return Ok(v);
            }
        }
        corrupt("varint longer than 64 bits")
    }
    pub fn svarint(&mut self) -> FResult<i64> {
        let u = self.varint()?;
        Ok((u >> 1) as i64 ^ -((u & 1) as i64))
    }
    pub fn str(&mut self) -> FResult<String> {
        let n = self.varint()?;
        if n > self.b.len() as u64 {
            return corrupt("string runs past the end of its section");
        }
        String::from_utf8(self.bytes(n as usize)?.to_vec()).or_else(|_| corrupt("string is not UTF-8"))
    }
    pub fn arr32(&mut self) -> FResult<[u8; 32]> {
        Ok(self.bytes(32)?.try_into().unwrap())
    }
}

pub fn put_section(b: &mut Vec<u8>, tag: u16, critical: bool, data: &[u8]) {
    b.extend_from_slice(&tag.to_le_bytes());
    b.push(if critical { FLAG_CRITICAL } else { 0 });
    put_varint(b, data.len() as u64);
    b.extend_from_slice(data);
}

/// Walk a TLV section list. `f` returns false for a tag it does not know. `strict` (format
/// version 1): reserved flag bits and non-minimal lengths are refused.
fn walk_sections<'a>(body: &'a [u8], what: &str, first: Option<u16>, strict: bool, mut f: impl FnMut(u16, &'a [u8]) -> FResult<bool>) -> FResult<Vec<Section>> {
    let mut r = Reader::with(body, strict);
    let mut seen = std::collections::HashSet::new();
    let mut unknown = Vec::new();
    let mut is_first = true;
    while !r.done() {
        let t = r.u16()?;
        let flags = r.u8()?;
        if strict && flags & !FLAG_CRITICAL != 0 {
            return corrupt(format!("{what}: section {t:#06x} has reserved flag bits set ({flags:#04x})"));
        }
        let len = r.varint()?;
        if len > body.len() as u64 {
            return corrupt(format!("{what}: section {t:#06x} runs past the end"));
        }
        let data = r.bytes(len as usize)?;
        if !seen.insert(t) {
            return corrupt(format!("{what}: duplicate section {t:#06x}"));
        }
        if is_first {
            if let Some(ft) = first {
                if t != ft {
                    return corrupt(format!("{what}: first section must be {ft:#06x}"));
                }
            }
        }
        is_first = false;
        if !f(t, data)? {
            if flags & FLAG_CRITICAL != 0 {
                return Err(FormatError::UnknownCritical(format!("{what}: unknown critical section {t:#06x}")));
            }
            unknown.push(Section { tag: t, critical: false, data: data.to_vec() });
        }
    }
    Ok(unknown)
}

// ---- header -------------------------------------------------------------------------------

impl Header {
    /// magic + u32 len + sections + xxh3_64(sections)
    pub fn encode(&self) -> Vec<u8> {
        let mut s = Vec::new();
        let mut d = Vec::new();
        put_varint(&mut d, self.format_version);
        put_section(&mut s, tag::FORMAT_VERSION, true, &d);
        d.clear();
        put_str(&mut d, &self.numerics);
        put_section(&mut s, tag::NUMERICS, true, &d);
        d.clear();
        put_str(&mut d, &self.model.repo);
        put_str(&mut d, &self.model.revision);
        d.extend_from_slice(&self.model.weights_sha256);
        put_section(&mut s, tag::MODEL, true, &d);
        put_section(&mut s, tag::TOKENIZER, true, &self.tokenizer_sha256);
        d.clear();
        put_varint(&mut d, self.block_size);
        put_varint(&mut d, self.max_streams);
        put_varint(&mut d, self.max_stream_tokens);
        put_section(&mut s, tag::LAYOUT, true, &d);
        d.clear();
        put_varint(&mut d, self.window);
        put_varint(&mut d, self.sinks);
        put_varint(&mut d, self.attention_bits);
        put_section(&mut s, tag::CONTEXT, true, &d);
        d.clear();
        put_varint(&mut d, self.predictor.len() as u64);
        for (k, v) in &self.predictor {
            put_str(&mut d, k);
            put_svarint(&mut d, *v);
        }
        put_section(&mut s, tag::PREDICTOR, true, &d);
        d.clear();
        put_varint(&mut d, self.coder_id);
        put_varint(&mut d, self.cdf_bits);
        put_varint(&mut d, self.min_count);
        put_section(&mut s, tag::CODER, true, &d);
        if self.content_kind != CONTENT_FILE {
            d.clear();
            put_varint(&mut d, self.content_kind);
            put_section(&mut s, tag::CONTENT, true, &d);
        }
        if let Some(c) = &self.creator {
            d.clear();
            put_str(&mut d, c);
            put_section(&mut s, tag::CREATOR, false, &d);
        }
        for u in &self.unknown {
            put_section(&mut s, u.tag, u.critical, &u.data);
        }
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(&s);
        out.extend_from_slice(&xxh3(&s).to_le_bytes());
        out
    }

    /// Read and validate the header from the start of a file.
    pub fn read(r: &mut impl Read) -> FResult<Header> {
        let mut m = [0u8; 4];
        match read_fully(r, &mut m) {
            Ok(4) => {}
            Ok(n) if n > 0 && m[..n] == MAGIC[..n] => return Err(FormatError::Truncated("the file ends inside the magic".into())),
            _ => return Err(FormatError::BadMagic),
        }
        if &m != MAGIC {
            return Err(FormatError::BadMagic);
        }
        let mut l = [0u8; 4];
        read_exact(r, &mut l, "the file ends inside the header")?;
        let n = u32::from_le_bytes(l) as usize;
        if n > MAX_HEADER_LEN {
            return corrupt(format!("header length {n} is implausible"));
        }
        let mut body = vec![0u8; n];
        read_exact(r, &mut body, "the file ends inside the header")?;
        let mut ck = [0u8; 8];
        read_exact(r, &mut ck, "the file ends inside the header")?;
        if xxh3(&body).to_le_bytes() != ck {
            return corrupt("header checksum mismatch");
        }
        Header::parse_sections(&body)
    }

    /// Parse from a byte slice; returns the header and the number of bytes consumed.
    pub fn decode(b: &[u8]) -> FResult<(Header, usize)> {
        let mut c = std::io::Cursor::new(b);
        let h = Header::read(&mut c)?;
        Ok((h, c.position() as usize))
    }

    fn parse_sections(body: &[u8]) -> FResult<Header> {
        let mut h = Header::default();
        let mut seen = Vec::new();
        let version;
        // The version is checked before anything else is interpreted.
        {
            let mut r = Reader::new(body);
            if r.u16()? != tag::FORMAT_VERSION {
                return corrupt("header: first section must be FORMAT_VERSION");
            }
            r.u8()?;
            let len = r.varint()?;
            let v = Reader::new(r.bytes(len.min(body.len() as u64) as usize)?).varint()?;
            if !SUPPORTED_FORMATS.contains(&v) {
                return Err(FormatError::UnsupportedVersion(v));
            }
            version = v;
        }
        let strict = version >= FORMAT_V1;
        let mut explicit_content = false;
        let unknown = walk_sections(body, "header", Some(tag::FORMAT_VERSION), strict, |t, data| {
            let mut d = Reader::with(data, strict);
            match t {
                tag::FORMAT_VERSION => h.format_version = d.varint()?,
                tag::NUMERICS => {
                    h.numerics = d.str()?;
                    if !SUPPORTED_NUMERICS.contains(&h.numerics.as_str()) {
                        return Err(FormatError::UnsupportedNumerics(h.numerics.clone()));
                    }
                }
                tag::MODEL => {
                    h.model.repo = d.str()?;
                    h.model.revision = d.str()?;
                    h.model.weights_sha256 = d.arr32()?;
                }
                tag::TOKENIZER => h.tokenizer_sha256 = d.arr32()?,
                tag::LAYOUT => {
                    h.block_size = d.varint()?;
                    h.max_streams = d.varint()?;
                    h.max_stream_tokens = d.varint()?;
                }
                tag::CONTEXT => {
                    h.window = d.varint()?;
                    h.sinks = d.varint()?;
                    h.attention_bits = d.varint()?;
                }
                tag::PREDICTOR => {
                    let k = d.varint()?;
                    for _ in 0..k {
                        let key = d.str()?;
                        h.predictor.push((key, d.svarint()?));
                    }
                }
                tag::CODER => {
                    h.coder_id = d.varint()?;
                    h.cdf_bits = d.varint()?;
                    h.min_count = d.varint()?;
                }
                tag::CREATOR => h.creator = Some(d.str()?),
                tag::CONTENT => {
                    h.content_kind = d.varint()?;
                    explicit_content = true;
                }
                _ => return Ok(false),
            }
            if !d.done() {
                return corrupt(format!("header: section {t:#06x} has trailing bytes"));
            }
            seen.push(t);
            Ok(true)
        })?;
        h.unknown = unknown;
        for need in [tag::NUMERICS, tag::MODEL, tag::TOKENIZER, tag::LAYOUT, tag::CONTEXT, tag::PREDICTOR, tag::CODER] {
            if !seen.contains(&need) {
                return corrupt(format!("header: missing section {need:#06x}"));
            }
        }
        if strict && explicit_content && h.content_kind == CONTENT_FILE {
            return corrupt("header: format version 1 writes no CONTENT section for a single file (found CONTENT = 0)");
        }
        h.validate()?;
        Ok(h)
    }

    /// Whether this file is of the frozen format (version 1 or later), as opposed to a draft.
    pub fn is_frozen(&self) -> bool {
        self.format_version >= FORMAT_V1
    }

    /// Reject parameter values this build cannot decode, or that the header's format version
    /// does not allow.
    pub fn validate(&self) -> FResult<()> {
        let v = self.format_version;
        if !SUPPORTED_FORMATS.contains(&v) {
            return Err(FormatError::UnsupportedVersion(v));
        }
        if !SUPPORTED_NUMERICS.contains(&self.numerics.as_str()) {
            return Err(FormatError::UnsupportedNumerics(self.numerics.clone()));
        }
        if !numerics_for(v).contains(&self.numerics.as_str()) {
            return corrupt(format!("header: format version {v} goes with numerics {:?}, not '{}'", numerics_for(v), self.numerics));
        }
        if self.coder_id != CODER_RC56 || self.cdf_bits != 24 || self.min_count != 1 {
            return Err(FormatError::UnknownCritical(format!(
                "coder id {} with {}-bit total and minimum count {} is not supported",
                self.coder_id, self.cdf_bits, self.min_count
            )));
        }
        if self.content_kind != CONTENT_FILE && self.content_kind != CONTENT_ARCHIVE {
            return Err(FormatError::UnknownCritical(format!("content kind {} is not supported", self.content_kind)));
        }
        if v >= FORMAT_V1 {
            // the frozen subset: the language model alone, 8-bit attention, window 2048 with 4 sinks
            if self.attention_bits != V1_ATTENTION_BITS {
                return corrupt(format!("header: format version 1 allows only 8-bit attention, found attention variant {}", self.attention_bits));
            }
            if let Some((k, val)) = self.predictor.first() {
                return corrupt(format!("header: format version 1 has no predictor parameters, found '{k}' = {val}"));
            }
            if self.window != V1_WINDOW || self.sinks != V1_SINKS {
                return corrupt(format!("header: format version 1 requires window {V1_WINDOW} with {V1_SINKS} sinks, found window {} with {} sinks", self.window, self.sinks));
            }
        } else {
            if self.attention_bits != 8 && self.attention_bits != 16 {
                return Err(FormatError::UnknownCritical(format!("attention variant {} is not supported", self.attention_bits)));
            }
            for (k, val) in &self.predictor {
                match k.as_str() {
                    KEY_ADAPTIVE_HEAD if (1..=24).contains(val) => {}
                    _ => return Err(FormatError::UnknownCritical(format!("predictor parameter '{k}' = {val} is not supported"))),
                }
            }
            if self.window < 2 || self.window > MAX_WINDOW_DRAFT || self.sinks >= self.window {
                return corrupt(format!("header: window {} / sinks {} out of range (window 2..={MAX_WINDOW_DRAFT}, sinks below the window)", self.window, self.sinks));
            }
        }
        let max_block = if v >= FORMAT_V1 { MAX_BLOCK_SIZE } else { MAX_BLOCK_SIZE_DRAFT };
        if self.block_size == 0 || self.block_size > max_block {
            return corrupt(format!("header: block size {} out of range (1..={max_block})", self.block_size));
        }
        if self.max_streams == 0 || self.max_streams > MAX_STREAMS {
            return corrupt(format!("header: stream bound {} out of range", self.max_streams));
        }
        if self.max_stream_tokens == 0 || self.max_stream_tokens > MAX_STREAM_TOKENS {
            return corrupt(format!("header: stream length bound {} out of range", self.max_stream_tokens));
        }
        Ok(())
    }

    pub fn predictor_value(&self, key: &str) -> Option<i64> {
        self.predictor.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
    }
}

// ---- blocks -------------------------------------------------------------------------------

/// A piece of a block's original bytes: text coded as tokens, or bytes kept in the blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub binary: bool,
    pub len: u64,
}

/// Per-block metadata (FORMAT.md section 4).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BlockMeta {
    pub index: u64,
    pub original_offset: u64,
    pub original_len: u64,
    pub original_xxh3: u64,
    pub payload_xxh3: u64,
    pub segments: Vec<Segment>,
    pub blob_method: u64,
    /// bytes of all binary segments together
    pub blob_raw_len: u64,
    /// bytes of the blob as stored in the payload
    pub blob_stored_len: u64,
    /// per stream: (token count, byte length)
    pub streams: Vec<(u64, u64)>,
    /// reserved extension sections (empty in v0)
    pub ext: Vec<u8>,
}

impl BlockMeta {
    pub fn token_count(&self) -> u64 {
        self.streams.iter().map(|s| s.0).sum()
    }
    pub fn payload_len(&self) -> u64 {
        self.blob_stored_len + self.streams.iter().map(|s| s.1).sum::<u64>()
    }
    pub fn text_len(&self) -> u64 {
        self.segments.iter().filter(|s| !s.binary).map(|s| s.len).sum()
    }

    /// "TB" + varint meta_len + meta + xxh3_64(meta)
    pub fn encode(&self) -> Vec<u8> {
        let mut m = Vec::new();
        put_varint(&mut m, self.index);
        put_varint(&mut m, self.original_offset);
        put_varint(&mut m, self.original_len);
        m.extend_from_slice(&self.original_xxh3.to_le_bytes());
        m.extend_from_slice(&self.payload_xxh3.to_le_bytes());
        put_varint(&mut m, self.segments.len() as u64);
        for s in &self.segments {
            put_varint(&mut m, (s.len << 1) | s.binary as u64);
        }
        put_varint(&mut m, self.blob_method);
        put_varint(&mut m, self.blob_raw_len);
        put_varint(&mut m, self.blob_stored_len);
        put_varint(&mut m, self.streams.len() as u64);
        for &(t, l) in &self.streams {
            put_varint(&mut m, t);
            put_varint(&mut m, l);
        }
        put_varint(&mut m, self.ext.len() as u64);
        m.extend_from_slice(&self.ext);
        let mut b = BLOCK_MARK.to_vec();
        put_varint(&mut b, m.len() as u64);
        b.extend_from_slice(&m);
        b.extend_from_slice(&xxh3(&m).to_le_bytes());
        b
    }

    /// Parse the metadata bytes (after the checksum has been verified) and check them
    /// against the header bounds. `what` names the block in error messages.
    pub fn parse(m: &[u8], h: &Header, what: &str) -> FResult<BlockMeta> {
        let strict = h.is_frozen();
        let mut r = Reader::with(m, strict);
        let mut b = BlockMeta { index: r.varint()?, original_offset: r.varint()?, original_len: r.varint()?, ..Default::default() };
        b.original_xxh3 = r.u64()?;
        b.payload_xxh3 = r.u64()?;
        if b.original_len == 0 || b.original_len > h.block_size {
            return corrupt(format!("{what}: original length {} outside 1..={}", b.original_len, h.block_size));
        }
        let nseg = r.varint()?;
        if nseg > b.original_len {
            return corrupt(format!("{what}: {nseg} segments for {} bytes", b.original_len));
        }
        let mut sum = 0u64;
        for _ in 0..nseg {
            let v = r.varint()?;
            let s = Segment { binary: v & 1 == 1, len: v >> 1 };
            if s.len == 0 || s.len > b.original_len - sum {
                return corrupt(format!("{what}: segment lengths do not add up to the block length"));
            }
            sum += s.len;
            b.segments.push(s);
        }
        if sum != b.original_len {
            return corrupt(format!("{what}: segment lengths do not add up to the block length"));
        }
        b.blob_method = r.varint()?;
        b.blob_raw_len = r.varint()?;
        b.blob_stored_len = r.varint()?;
        let bin: u64 = b.segments.iter().filter(|s| s.binary).map(|s| s.len).sum();
        if b.blob_raw_len != bin {
            return corrupt(format!("{what}: blob length {} does not match the binary segments ({bin} bytes)", b.blob_raw_len));
        }
        if b.blob_method != BLOB_RAW && b.blob_method != BLOB_BROTLI {
            return Err(FormatError::UnknownCritical(format!("{what}: blob method {} is not supported", b.blob_method)));
        }
        // a writer stores the blob raw unless the compressed form is strictly smaller
        if b.blob_stored_len > b.blob_raw_len || (b.blob_method == BLOB_RAW && b.blob_stored_len != b.blob_raw_len) {
            return corrupt(format!("{what}: implausible stored blob length {}", b.blob_stored_len));
        }
        let ns = r.varint()?;
        if ns > h.max_streams {
            return corrupt(format!("{what}: {ns} streams, the header allows {}", h.max_streams));
        }
        let text = b.original_len - bin;
        let mut tokens = 0u64;
        for i in 0..ns {
            let (t, l) = (r.varint()?, r.varint()?);
            if t == 0 || t > h.max_stream_tokens {
                return corrupt(format!("{what}: stream {i} has {t} tokens, the header allows 1..={}", h.max_stream_tokens));
            }
            // a token is at least one byte of text and costs at most 24 bits (+ flush)
            if l > 3 * t + 8 {
                return corrupt(format!("{what}: stream {i} length {l} is implausible for {t} tokens"));
            }
            tokens += t;
            b.streams.push((t, l));
        }
        if tokens > text || (tokens == 0) != (text == 0) {
            return corrupt(format!("{what}: {tokens} tokens for {text} bytes of text"));
        }
        let ext = r.varint()?;
        if ext > (m.len() - r.i) as u64 {
            return corrupt(format!("{what}: extension runs past the metadata"));
        }
        b.ext = r.bytes(ext as usize)?.to_vec();
        // no block extension section is defined; a critical one must be refused
        walk_sections(&b.ext, what, None, strict, |_, _| Ok(false))?;
        if !r.done() {
            return corrupt(format!("{what}: trailing bytes in the metadata"));
        }
        Ok(b)
    }
}

/// What follows the header: a block or the end record.
pub enum Item {
    Block(BlockMeta),
    End(Trailer),
}

fn read_fully(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// read_exact with a format error that says where the file ended
pub fn read_exact(r: &mut impl Read, buf: &mut [u8], what: &str) -> FResult<()> {
    match read_fully(r, buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(FormatError::Truncated(what.to_string())),
        Err(e) => Err(FormatError::Corrupt(format!("read error ({e}) while reading: {what}"))),
    }
}

fn read_varint(r: &mut impl Read, what: &str, strict: bool) -> FResult<u64> {
    let mut v = 0u64;
    for k in 0..10 {
        let mut b = [0u8; 1];
        read_exact(r, &mut b, what)?;
        if k == 9 && b[0] > 1 {
            break;
        }
        v |= ((b[0] & 0x7f) as u64) << (7 * k);
        if b[0] & 0x80 == 0 {
            if strict && k > 0 && b[0] == 0 {
                return corrupt(format!("{what}: non-minimal varint (format version 1 requires the shortest form)"));
            }
            return Ok(v);
        }
    }
    corrupt(format!("{what}: varint longer than 64 bits"))
}

/// Read `n` bytes that a file claims to have. Memory grows with the bytes actually present,
/// so a short file that claims a large length costs nothing before it is found truncated.
fn read_claimed(r: &mut impl Read, n: u64, what: &str) -> FResult<Vec<u8>> {
    let mut v = Vec::new();
    match (&mut *r).take(n).read_to_end(&mut v) {
        Ok(_) if v.len() as u64 == n => Ok(v),
        Ok(_) => Err(FormatError::Truncated(what.to_string())),
        Err(e) => Err(FormatError::Corrupt(format!("read error ({e}) while reading: {what}"))),
    }
}

/// Read the next item after the header or after a block's payload. `next_index` is the
/// index the next block must have (used for messages and checked).
pub fn read_item(r: &mut impl Read, h: &Header, next_index: u64) -> FResult<Item> {
    let mut mark = [0u8; 2];
    let ctx = if next_index == 0 {
        "the end record is missing (the file ends after the header)".to_string()
    } else {
        format!("the end record is missing (the file ends after block {})", next_index - 1)
    };
    read_exact(r, &mut mark, &ctx)?;
    if &mark == BLOCK_MARK {
        let what = format!("block {next_index}");
        let trunc = format!("the file ends inside the metadata of block {next_index}");
        let n = read_varint(r, &trunc, h.is_frozen())?;
        if n > MAX_META_LEN {
            return corrupt(format!("{what}: metadata length {n} is implausible"));
        }
        let m = read_claimed(r, n, &trunc)?;
        let mut ck = [0u8; 8];
        read_exact(r, &mut ck, &trunc)?;
        if xxh3(&m).to_le_bytes() != ck {
            return corrupt(format!("{what}: metadata checksum mismatch"));
        }
        let b = BlockMeta::parse(&m, h, &what)?;
        if b.index != next_index {
            return corrupt(format!("{what}: found block index {} instead", b.index));
        }
        Ok(Item::Block(b))
    } else if &mark == END_MARK {
        let trunc = "the file ends inside the end record";
        let mut l = [0u8; 4];
        read_exact(r, &mut l, trunc)?;
        let n = u32::from_le_bytes(l) as usize;
        if n > if h.content_kind == CONTENT_ARCHIVE { MAX_ARCHIVE_END_LEN } else { MAX_HEADER_LEN } {
            return corrupt(format!("end record length {n} is implausible"));
        }
        let body = read_claimed(r, n as u64, trunc)?;
        let mut tail = [0u8; 16];
        read_exact(r, &mut tail, trunc)?;
        if xxh3(&body).to_le_bytes() != tail[..8] {
            return corrupt("end record checksum mismatch");
        }
        if u32::from_le_bytes(tail[8..12].try_into().unwrap()) as usize != n + 14 || &tail[12..] != TAIL_MAGIC {
            return corrupt("end record tail is damaged");
        }
        let t = Trailer::parse_sections(&body, h.is_frozen())?;
        Ok(Item::End(t))
    } else {
        corrupt(format!("expected block {next_index} or the end record, found bytes {:02x} {:02x}", mark[0], mark[1]))
    }
}

// ---- end record ---------------------------------------------------------------------------

impl Trailer {
    /// "TE" + u32 len + sections + xxh3_64(sections) + u32 (distance from "TE" to this
    /// field) + "1CNT". No limit is checked: see [`Trailer::encode_checked`].
    pub fn encode(&self) -> Vec<u8> {
        self.encode_inner().0
    }

    /// [`Trailer::encode`] for a writer: refuses an end record that a reader would refuse
    /// for its size (FORMAT.md section 6), so that a writer never produces a file its
    /// reader cannot open. `content_kind` is the header's.
    pub fn encode_checked(&self, content_kind: u64) -> Result<Vec<u8>, String> {
        let (out, table_len) = self.encode_inner();
        if let Some(e) = &self.entries {
            if e.len() as u64 > MAX_ENTRIES {
                return Err(format!("cannot write an archive of {} entries (at most {MAX_ENTRIES})", e.len()));
            }
            if table_len > MAX_TABLE_LEN {
                return Err(format!("cannot write the archive: its file table has {table_len} bytes (at most {MAX_TABLE_LEN})"));
            }
        }
        let limit = if content_kind == CONTENT_ARCHIVE { MAX_ARCHIVE_END_LEN } else { MAX_HEADER_LEN };
        if out.len() - 22 > limit {
            return Err(format!("cannot write the end record: {} bytes (at most {limit})", out.len() - 22));
        }
        Ok(out)
    }

    fn encode_inner(&self) -> (Vec<u8>, u64) {
        let mut table_len = 0;
        let mut s = Vec::new();
        let mut d = Vec::new();
        put_varint(&mut d, self.original_size);
        d.push(self.checksum_alg);
        d.extend_from_slice(&self.checksum);
        put_section(&mut s, tag::ORIGINAL, true, &d);
        d.clear();
        put_varint(&mut d, self.block_count);
        put_varint(&mut d, self.token_count);
        put_section(&mut s, tag::TOTALS, true, &d);
        if let Some(e) = &self.entries {
            let (d, n) = encode_entries(e);
            table_len = n;
            put_section(&mut s, tag::ENTRIES, true, &d);
        }
        for u in &self.unknown {
            put_section(&mut s, u.tag, u.critical, &u.data);
        }
        let mut out = END_MARK.to_vec();
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(&s);
        out.extend_from_slice(&xxh3(&s).to_le_bytes());
        out.extend_from_slice(&((s.len() + 14) as u32).to_le_bytes());
        out.extend_from_slice(TAIL_MAGIC);
        (out, table_len)
    }

    fn parse_sections(body: &[u8], strict: bool) -> FResult<Trailer> {
        let mut t = Trailer::default();
        let mut seen = Vec::new();
        let unknown = walk_sections(body, "end record", None, strict, |tg, data| {
            let mut d = Reader::with(data, strict);
            match tg {
                tag::ORIGINAL => {
                    t.original_size = d.varint()?;
                    t.checksum_alg = d.u8()?;
                    if t.checksum_alg != CHECKSUM_BLAKE3_256 {
                        return Err(FormatError::UnknownCritical(format!("checksum algorithm {} is not supported", t.checksum_alg)));
                    }
                    t.checksum = d.bytes(32)?.to_vec();
                }
                tag::TOTALS => {
                    t.block_count = d.varint()?;
                    t.token_count = d.varint()?;
                }
                tag::ENTRIES => t.entries = Some(parse_entries(d.rest(), strict)?),
                _ => return Ok(false),
            }
            if !d.done() {
                return corrupt(format!("end record: section {tg:#06x} has trailing bytes"));
            }
            seen.push(tg);
            Ok(true)
        })?;
        t.unknown = unknown;
        for need in [tag::ORIGINAL, tag::TOTALS] {
            if !seen.contains(&need) {
                return corrupt(format!("end record: missing section {need:#06x}"));
            }
        }
        if let Some(e) = &t.entries {
            validate_entries(e, t.original_size)?;
        }
        Ok(t)
    }

    /// Read the end record of a seekable file without walking the blocks, with the lenient
    /// rules and the archive size limit (the header is not known). Prefer
    /// [`Trailer::read_from_end_for`] when the header has been read.
    pub fn read_from_end<R: Read + std::io::Seek>(r: &mut R) -> FResult<Trailer> {
        Self::read_from_end_for(r, &Header { content_kind: CONTENT_ARCHIVE, ..Header::default() })
    }

    /// Read the end record of a seekable file without walking the blocks (`tn info`), with
    /// the rules and the size limit of the file's header `h`.
    pub fn read_from_end_for<R: Read + std::io::Seek>(r: &mut R, h: &Header) -> FResult<Trailer> {
        use std::io::SeekFrom;
        let io = |e: std::io::Error| FormatError::Corrupt(format!("read error ({e}) at the end record"));
        let len = r.seek(SeekFrom::End(0)).map_err(io)?;
        let missing = || FormatError::Truncated("the end record is missing (the file is incomplete)".into());
        if len < 8 + 16 {
            return Err(missing());
        }
        r.seek(SeekFrom::End(-8)).map_err(io)?;
        let mut tail = [0u8; 8];
        read_exact(r, &mut tail, "the end record is missing")?;
        if &tail[4..] != TAIL_MAGIC {
            return Err(missing());
        }
        let back = u32::from_le_bytes(tail[..4].try_into().unwrap()) as u64;
        if back + 8 > len || back < 14 {
            return corrupt("end record tail is damaged");
        }
        r.seek(SeekFrom::End(-(back as i64) - 8)).map_err(io)?;
        // read_item needs the header only for blocks, the size limit and the version's rules
        match read_item(r, h, 0)? {
            Item::End(t) => Ok(t),
            Item::Block(_) => corrupt("end record tail is damaged"),
        }
    }
}

pub fn blake3_256(data: &[u8]) -> Vec<u8> {
    blake3::hash(data).as_bytes().to_vec()
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn sample() -> Header {
        Header {
            format_version: 0,
            numerics: "numerics-1-draft".into(),
            model: ModelId { repo: "HuggingFaceTB/SmolLM2-135M".into(), revision: "abc123".into(), weights_sha256: [7; 32] },
            tokenizer_sha256: [9; 32],
            block_size: 1 << 20,
            max_streams: 32,
            max_stream_tokens: 65536,
            window: 2048,
            sinks: 4,
            attention_bits: 8,
            predictor: vec![(KEY_ADAPTIVE_HEAD.into(), 10)],
            coder_id: CODER_RC56,
            cdf_bits: 24,
            min_count: 1,
            creator: Some("tn 0.1".into()),
            content_kind: CONTENT_FILE,
            unknown: vec![],
        }
    }

    fn sample_block() -> BlockMeta {
        BlockMeta {
            index: 0,
            original_offset: 0,
            original_len: 1000,
            original_xxh3: 11,
            payload_xxh3: 22,
            segments: vec![Segment { binary: false, len: 900 }, Segment { binary: true, len: 100 }],
            blob_method: BLOB_BROTLI,
            blob_raw_len: 100,
            blob_stored_len: 60,
            streams: vec![(120, 200), (119, 190)],
            ext: vec![],
        }
    }

    #[test]
    fn header_roundtrip_and_skip_rules() {
        let h = sample();
        let b = h.encode();
        let (h2, n) = Header::decode(&b).unwrap();
        assert_eq!(h, h2);
        assert_eq!(n, b.len());
        // optional unknown section is skipped (kept), critical unknown is refused
        let mut h3 = h.clone();
        h3.unknown.push(Section { tag: 0x7777, critical: false, data: vec![1, 2, 3] });
        assert_eq!(Header::decode(&h3.encode()).unwrap().0, h3);
        let mut h4 = h.clone();
        h4.unknown.push(Section { tag: 0x7778, critical: true, data: vec![] });
        let mut e = h4.encode();
        assert!(matches!(Header::decode(&e), Err(FormatError::UnknownCritical(_))));
        // corruption is detected
        e[20] ^= 1;
        assert!(matches!(Header::decode(&e), Err(FormatError::Corrupt(_))));
    }

    #[test]
    fn header_errors() {
        let h = sample();
        let b = h.encode();
        assert_eq!(Header::decode(b"PK\x03\x04aaaaaaaaaaaaaaaa").unwrap_err(), FormatError::BadMagic);
        assert_eq!(Header::decode(b"").unwrap_err(), FormatError::BadMagic);
        assert_eq!(Header::decode(b"hi").unwrap_err(), FormatError::BadMagic);
        assert!(matches!(Header::decode(&b[..3]), Err(FormatError::Truncated(_))));
        assert!(matches!(Header::decode(&b[..b.len() - 1]), Err(FormatError::Truncated(_))));
        assert!(matches!(Header::decode(&b[..10]), Err(FormatError::Truncated(_))));
        let mut v = h.clone();
        v.format_version = 7;
        assert_eq!(Header::decode(&v.encode()).unwrap_err(), FormatError::UnsupportedVersion(7));
        let mut v = h.clone();
        v.numerics = "numerics-9".into();
        assert!(matches!(Header::decode(&v.encode()), Err(FormatError::UnsupportedNumerics(_))));
        let mut v = h.clone();
        v.predictor.push(("ngram_order".into(), 4));
        assert!(matches!(Header::decode(&v.encode()), Err(FormatError::UnknownCritical(_))));
        let mut v = h.clone();
        v.coder_id = 2;
        assert!(matches!(Header::decode(&v.encode()), Err(FormatError::UnknownCritical(_))));
        let mut v = h.clone();
        v.attention_bits = 12;
        assert!(Header::decode(&v.encode()).is_err());
    }

    #[test]
    fn block_and_trailer_roundtrip() {
        let h = sample();
        let bm = sample_block();
        let t = Trailer { original_size: 1000, checksum_alg: CHECKSUM_BLAKE3_256, checksum: blake3_256(b"x"), block_count: 1, token_count: 239, entries: None, unknown: vec![] };
        let mut f = h.encode();
        let hl = f.len();
        f.extend(bm.encode());
        let bl = f.len();
        f.extend(t.encode());
        let mut c = std::io::Cursor::new(&f[hl..]);
        match read_item(&mut c, &h, 0).unwrap() {
            Item::Block(b) => assert_eq!(b, bm),
            _ => panic!(),
        }
        match read_item(&mut c, &h, 1).unwrap() {
            Item::End(e) => assert_eq!(e, t),
            _ => panic!(),
        }
        assert_eq!(Trailer::read_from_end(&mut std::io::Cursor::new(&f)).unwrap(), t);
        // truncated: no end record
        assert!(matches!(Trailer::read_from_end(&mut std::io::Cursor::new(&f[..bl])), Err(FormatError::Truncated(_))));
        assert!(matches!(Trailer::read_from_end(&mut std::io::Cursor::new(&f[..f.len() - 3])), Err(FormatError::Truncated(_))));
        // every truncation point inside the block metadata / end record is reported as truncation
        for cut in hl..f.len() {
            let mut c = std::io::Cursor::new(&f[hl..cut]);
            let r = read_item(&mut c, &h, 0).and_then(|_| read_item(&mut c, &h, 1));
            assert!(matches!(r, Err(FormatError::Truncated(_))), "cut {cut}: {:?}", r.err());
        }
        // every single-bit flip in the block metadata or the end record is detected
        for i in hl..f.len() {
            let mut g = f.clone();
            g[i] ^= 0x10;
            let mut c = std::io::Cursor::new(&g[hl..]);
            let r = read_item(&mut c, &h, 0).and_then(|_| read_item(&mut c, &h, 1));
            assert!(r.is_err(), "flip at {i} not detected");
        }
        // wrong index
        let mut c = std::io::Cursor::new(&f[hl..]);
        assert!(matches!(read_item(&mut c, &h, 5), Err(FormatError::Corrupt(_))));
    }

    #[test]
    fn block_bounds() {
        let h = sample();
        let enc = |b: &BlockMeta| {
            let e = b.encode();
            let mut c = std::io::Cursor::new(e);
            read_item(&mut c, &h, 0).map(|_| ())
        };
        assert!(enc(&sample_block()).is_ok());
        let mut b = sample_block();
        b.original_len = (1 << 20) + 1;
        b.segments[0].len += (1 << 20) + 1 - 1000;
        assert!(enc(&b).is_err());
        let mut b = sample_block();
        b.streams = vec![(1, 1); 33];
        assert!(enc(&b).is_err());
        let mut b = sample_block();
        b.streams[0].0 = 70000;
        assert!(enc(&b).is_err());
        let mut b = sample_block();
        b.segments[1].len = 99;
        assert!(enc(&b).is_err());
        let mut b = sample_block();
        b.blob_method = 9;
        assert!(matches!(enc(&b), Err(FormatError::UnknownCritical(_))));
        let mut b = sample_block();
        b.blob_stored_len = 101;
        assert!(enc(&b).is_err());
        let mut b = sample_block();
        b.streams.clear();
        assert!(enc(&b).is_err());
        let mut b = sample_block();
        put_section(&mut b.ext, 0x99, true, &[1]);
        assert!(matches!(enc(&b), Err(FormatError::UnknownCritical(_))));
        let mut b = sample_block();
        put_section(&mut b.ext, 0x99, false, &[1]);
        assert!(enc(&b).is_ok());
    }

    #[test]
    fn archive_table_roundtrip() {
        let entries = vec![
            Entry { kind: EntryKind::Dir, path: "d".into(), mtime: Some((-5, 999_999_999)), unix_mode: Some(0o755), ..Default::default() },
            Entry { kind: EntryKind::File, path: "d/a.txt".into(), size: 700, xxh3: 0x1122334455667788, mtime: Some((1_700_000_000, 5)), unix_mode: Some(0o644), win_attr: Some(0x21), ..Default::default() },
            Entry { kind: EntryKind::Symlink, path: "d/l".into(), target: "a.txt".into(), ..Default::default() },
            Entry { kind: EntryKind::File, path: "z".into(), size: 300, xxh3: 7, ..Default::default() },
        ];
        let mut h = sample();
        h.content_kind = CONTENT_ARCHIVE;
        let (h2, hl) = Header::decode(&h.encode()).unwrap();
        assert_eq!(h2, h);
        // a single-file header carries no CONTENT section at all
        assert_eq!(sample().encode().len() + 5, hl);
        let t = Trailer { original_size: 1000, checksum_alg: CHECKSUM_BLAKE3_256, checksum: blake3_256(b"x"), block_count: 0, token_count: 0, entries: Some(entries.clone()), unknown: vec![] };
        let bytes = t.encode();
        match read_item(&mut &bytes[..], &h, 0).unwrap() {
            Item::End(t2) => assert_eq!(t2, t),
            _ => panic!(),
        }
        // a table whose sizes do not match the content is refused
        let bad = Trailer { original_size: 999, ..t.clone() };
        assert!(matches!(read_item(&mut &bad.encode()[..], &h, 0), Err(FormatError::Corrupt(_))));
        // unknown entry flags are refused as "newer version"
        let mut raw = Vec::new();
        raw.push(0x20u8);
        put_str(&mut raw, "x");
        let mut d = Vec::new();
        put_varint(&mut d, 1);
        put_varint(&mut d, BLOB_RAW);
        put_varint(&mut d, raw.len() as u64);
        d.extend(&raw);
        assert!(matches!(parse_entries(&d, false), Err(FormatError::UnknownCritical(_))));
        assert!(matches!(parse_entries(&d, true), Err(FormatError::UnknownCritical(_))));
    }

    /// A header of format version 1 (the frozen subset).
    fn sample_v1() -> Header {
        Header { format_version: FORMAT_V1, numerics: NUMERICS_V1.into(), predictor: vec![], ..sample() }
    }

    /// The error message of decoding a header.
    fn refusal(b: &[u8]) -> String {
        Header::decode(b).unwrap_err().to_string()
    }

    /// Re-frame a header whose section list was edited: new length and checksum.
    fn reframe(sections: &[u8]) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        out.extend_from_slice(sections);
        out.extend_from_slice(&xxh3(sections).to_le_bytes());
        out
    }

    fn sections_of(h: &Header) -> Vec<u8> {
        let b = h.encode();
        b[8..b.len() - 8].to_vec()
    }

    #[test]
    fn version_1_header_rules() {
        let v1 = sample_v1();
        assert_eq!(Header::decode(&v1.encode()).unwrap().0, v1);
        assert!(Header::decode(&v1.encode()).unwrap().0.is_frozen());
        // the writer's choice: the frozen subset gives version 1, anything else a draft
        assert_eq!(format_for(2048, 4, 8, true), (FORMAT_V1, NUMERICS_V1));
        assert_eq!(format_for(2048, 4, 16, true), (FORMAT_DRAFT, NUMERICS_DRAFT));
        assert_eq!(format_for(2048, 4, 8, false), (FORMAT_DRAFT, NUMERICS_DRAFT));
        assert_eq!(format_for(1024, 4, 8, true), (FORMAT_DRAFT, NUMERICS_DRAFT));
        let cases: Vec<(Header, &str)> = vec![
            (Header { attention_bits: 16, ..v1.clone() }, "format version 1 allows only 8-bit attention"),
            (Header { predictor: vec![(KEY_ADAPTIVE_HEAD.into(), 10)], ..v1.clone() }, "format version 1 has no predictor parameters"),
            (Header { window: 1024, ..v1.clone() }, "format version 1 requires window 2048 with 4 sinks"),
            (Header { window: 4096, ..v1.clone() }, "format version 1 requires window 2048 with 4 sinks"),
            (Header { sinks: 2, ..v1.clone() }, "format version 1 requires window 2048 with 4 sinks"),
            (Header { numerics: NUMERICS_DRAFT.into(), ..v1.clone() }, "format version 1 goes with numerics"),
            (Header { block_size: MAX_BLOCK_SIZE + 1, ..v1.clone() }, "block size"),
        ];
        for (h, want) in &cases {
            let e = refusal(&h.encode());
            assert!(e.contains(want), "{want}: got {e}");
        }
        // the same settings in a draft header (version 0) are accepted, as release
        // 0.1.0-preview.1 wrote them
        let d = Header { format_version: FORMAT_DRAFT, numerics: NUMERICS_DRAFT.into(), ..v1.clone() };
        for h in [Header { attention_bits: 16, ..d.clone() }, Header { predictor: vec![(KEY_ADAPTIVE_HEAD.into(), 10)], ..d.clone() }, Header { window: 1024, sinks: 2, ..d.clone() }, Header { block_size: 1 << 30, ..d.clone() }] {
            assert_eq!(Header::decode(&h.encode()).unwrap().0, h);
        }
        // a draft file with the v1 numerics name, and windows above 2048 in any version
        assert!(refusal(&Header { numerics: NUMERICS_V1.into(), ..d.clone() }.encode()).contains("format version 0 goes with numerics"));
        assert!(refusal(&Header { window: 2049, ..d.clone() }.encode()).contains("window 2049"));
        assert!(refusal(&Header { block_size: (1 << 30) + 1, ..d.clone() }.encode()).contains("block size"));
    }

    #[test]
    fn version_1_byte_level_rules() {
        let v1 = sample_v1();
        let s = sections_of(&v1);
        // FORMAT_VERSION is the first section: tag 01 00, flags 01, length 01, value 01
        assert_eq!(&s[..5], &[1, 0, 1, 1, 1]);
        // a reserved flag bit
        let mut t = s.clone();
        t[2] |= 0x02;
        assert!(refusal(&reframe(&t)).contains("reserved flag bits"));
        let ds = sections_of(&Header { format_version: FORMAT_DRAFT, numerics: NUMERICS_DRAFT.into(), ..v1.clone() });
        assert_eq!(&ds[..5], &[1, 0, 1, 1, 0]);
        let mut d = ds.clone();
        d[2] |= 0x02;
        assert!(Header::decode(&reframe(&d)).is_ok(), "the draft reader ignores reserved flag bits");
        // a non-minimal varint: the version 1 written as 0x81 0x00
        let mut t = s[..3].to_vec();
        t.extend_from_slice(&[2, 0x81, 0x00]);
        t.extend_from_slice(&s[5..]);
        assert!(refusal(&reframe(&t)).contains("non-minimal varint"));
        let mut d = ds[..3].to_vec();
        d.extend_from_slice(&[2, 0x80, 0x00]);
        d.extend_from_slice(&ds[5..]);
        assert!(Header::decode(&reframe(&d)).is_ok(), "the draft reader accepts non-minimal varints");
        // an explicit CONTENT = 0
        let mut t = s.clone();
        put_section(&mut t, tag::CONTENT, true, &[0]);
        assert!(refusal(&reframe(&t)).contains("CONTENT"));
        let mut d = ds.clone();
        put_section(&mut d, tag::CONTENT, true, &[0]);
        assert!(Header::decode(&reframe(&d)).is_ok());
        // a critical flag on a known optional section, or none on a known critical one, is
        // ignored; an unknown optional section is skipped
        let mut t = s.clone();
        let mut c = Vec::new();
        put_str(&mut c, "x");
        put_section(&mut t, tag::CREATOR, true, &c);
        assert!(Header::decode(&reframe(&t)).is_err(), "CREATOR twice");
        let mut v = v1.clone();
        v.creator = None;
        let mut t = sections_of(&v);
        put_section(&mut t, tag::CREATOR, true, &c);
        put_section(&mut t, 0x7000, false, &[1, 2, 3]);
        let h = Header::decode(&reframe(&t)).unwrap().0;
        assert_eq!(h.creator.as_deref(), Some("x"));
        assert_eq!(h.unknown.len(), 1);
    }

    #[test]
    fn writer_limits() {
        let t = Trailer { original_size: 0, checksum_alg: CHECKSUM_BLAKE3_256, checksum: blake3_256(b""), block_count: 0, token_count: 0, entries: None, unknown: vec![] };
        assert_eq!(t.encode_checked(CONTENT_FILE).unwrap(), t.encode());
        // an end record above 1 MiB is refused for a single file, accepted for an archive
        let big = Trailer { unknown: vec![Section { tag: 0x7001, critical: false, data: vec![0; MAX_HEADER_LEN] }], ..t.clone() };
        assert!(big.encode_checked(CONTENT_FILE).is_err());
        let mut c = std::io::Cursor::new(big.encode());
        assert!(read_item(&mut c, &sample(), 0).is_err(), "the reader refuses what the writer refuses");
        let arch = Trailer { entries: Some(vec![]), ..big };
        assert!(arch.encode_checked(CONTENT_ARCHIVE).is_ok());
    }

    /// Small hostile inputs that claim large sizes: each gives an error, without allocating
    /// what it claims (the reader allocates as the bytes arrive).
    #[test]
    fn hostile_sizes() {
        let h = sample_v1();
        let ha = Header { content_kind: CONTENT_ARCHIVE, ..h.clone() };
        // block metadata that claims 2^27 bytes, end records that claim 1 MiB / 2 GiB
        let mut b = BLOCK_MARK.to_vec();
        put_varint(&mut b, MAX_META_LEN);
        b.extend_from_slice(&[0; 40]);
        assert!(matches!(read_item(&mut &b[..], &h, 0), Err(FormatError::Truncated(_))));
        let mut b = BLOCK_MARK.to_vec();
        put_varint(&mut b, MAX_META_LEN + 1);
        assert!(matches!(read_item(&mut &b[..], &h, 0), Err(FormatError::Corrupt(_))));
        for (hd, n) in [(&h, MAX_HEADER_LEN as u32), (&ha, MAX_ARCHIVE_END_LEN as u32)] {
            let mut e = END_MARK.to_vec();
            e.extend_from_slice(&n.to_le_bytes());
            e.extend_from_slice(&[0; 64]);
            assert!(matches!(read_item(&mut &e[..], hd, 0), Err(FormatError::Truncated(_))));
        }
        // a single file whose end record claims the archive size: refused by its size alone
        let mut f = h.encode();
        let te = f.len();
        f.extend_from_slice(END_MARK);
        f.extend_from_slice(&(MAX_ARCHIVE_END_LEN as u32).to_le_bytes());
        f.extend_from_slice(&[0; 24]);
        let back = (f.len() - te) as u32;
        f.extend_from_slice(&back.to_le_bytes());
        f.extend_from_slice(TAIL_MAGIC);
        let e = Trailer::read_from_end_for(&mut std::io::Cursor::new(&f), &h).unwrap_err();
        assert!(e.to_string().contains("implausible"), "{e}");
        // a file table that claims 2^30 entries in 2^30 bytes, stored in a few bytes
        for method in [BLOB_RAW, BLOB_BROTLI] {
            for strict in [false, true] {
                let mut d = Vec::new();
                put_varint(&mut d, MAX_TABLE_LEN);
                put_varint(&mut d, method);
                put_varint(&mut d, MAX_TABLE_LEN);
                d.extend_from_slice(&[0x1b, 0xff, 0xff, 0x0f]);
                assert!(parse_entries(&d, strict).is_err());
            }
        }
        // a table of 2^16 entries whose first entry breaks the path rules: refused at once
        let raw = vec![0u8; 1 << 16];
        let (m, st) = crate::blob::pack(&raw, 5);
        let mut d = Vec::new();
        put_varint(&mut d, 1 << 16);
        put_varint(&mut d, m);
        put_varint(&mut d, raw.len() as u64);
        d.extend_from_slice(&st);
        assert!(parse_entries(&d, true).unwrap_err().to_string().contains("empty path"));
        // metadata of a 2^26-byte text block with 4096 streams of 2^24 tokens: more tokens
        // than bytes of text
        let hb = Header { block_size: MAX_BLOCK_SIZE, max_streams: MAX_STREAMS, max_stream_tokens: MAX_STREAM_TOKENS, ..h.clone() };
        let bm = BlockMeta { original_len: MAX_BLOCK_SIZE, segments: vec![Segment { binary: false, len: MAX_BLOCK_SIZE }], streams: vec![(MAX_STREAM_TOKENS, 0); MAX_STREAMS as usize], ..Default::default() };
        let e = bm.encode();
        match read_item(&mut &e[..], &hb, 0) {
            Err(e) => assert!(e.to_string().contains("tokens for"), "{e}"),
            Ok(_) => panic!("accepted"),
        }
    }

    #[test]
    fn varints() {
        for v in [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
            let mut b = Vec::new();
            put_varint(&mut b, v);
            assert_eq!(Reader::new(&b).varint().unwrap(), v);
            assert_eq!(read_varint(&mut std::io::Cursor::new(&b), "x", false).unwrap(), v);
            assert_eq!(read_varint(&mut std::io::Cursor::new(&b), "x", true).unwrap(), v);
            assert_eq!(Reader::with(&b, true).varint().unwrap(), v);
        }
        for v in [0i64, -1, 1, i64::MIN, i64::MAX] {
            let mut b = Vec::new();
            put_svarint(&mut b, v);
            assert_eq!(Reader::new(&b).svarint().unwrap(), v);
        }
        assert!(Reader::new(&[0xff; 11]).varint().is_err());
        assert!(Reader::new(&[0x80]).varint().is_err());
    }
}
