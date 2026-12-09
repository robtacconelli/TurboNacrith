//! `.tnc` container: header, block metadata, end record, TLV sections and the version
//! registry. Draft v0 (revision 2), see docs/FORMAT.md. Not frozen until the user approves
//! format version 1.

use std::fmt;
use std::io::Read;

/// File magic: names the format family, never changes.
pub const MAGIC: &[u8; 4] = b"TNC1";
/// Last 4 bytes of a complete file.
pub const TAIL_MAGIC: &[u8; 4] = b"1CNT";
pub const BLOCK_MARK: &[u8; 2] = b"TB";
pub const END_MARK: &[u8; 2] = b"TE";

/// Format versions this build can read (0 = draft, no compatibility promise).
pub const SUPPORTED_FORMATS: &[u64] = &[0];
/// The version this build writes.
pub const FORMAT_VERSION: u64 = 0;
/// Numerics versions this build implements (`tn_model::NUMERICS_VERSION` is the one it writes).
pub const SUPPORTED_NUMERICS: &[&str] = &["numerics-1-draft"];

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
    pub const ORIGINAL: u16 = 0x0020;
    pub const TOTALS: u16 = 0x0021;
    pub const CREATOR: u16 = 0x0030;
}

/// Checksum algorithm ids (ORIGINAL section).
pub const CHECKSUM_BLAKE3_256: u8 = 1;
/// Coder ids (CODER section).
pub const CODER_RC56: u64 = 1;
/// Blob methods (block metadata).
pub const BLOB_RAW: u64 = 0;
pub const BLOB_BROTLI: u64 = 1;
/// Predictor keys (PREDICTOR section). Every key is critical: an unknown key is refused.
pub const KEY_ADAPTIVE_HEAD: &str = "adaptive_head_shift";

/// Hard limits of draft v0, enforced by the reader before it allocates anything.
pub const MAX_HEADER_LEN: usize = 1 << 20;
pub const MAX_META_LEN: u64 = 1 << 26;
pub const MAX_BLOCK_SIZE: u64 = 1 << 30;
pub const MAX_STREAMS: u64 = 4096;
pub const MAX_STREAM_TOKENS: u64 = 1 << 24;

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
    /// unknown optional sections, kept for round trips
    pub unknown: Vec<Section>,
}

/// End record: what is only known once the whole input has been read.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Trailer {
    pub original_size: u64,
    pub checksum_alg: u8,
    pub checksum: Vec<u8>,
    pub block_count: u64,
    pub token_count: u64,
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
}

impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Reader { b, i: 0 }
    }
    pub fn done(&self) -> bool {
        self.i >= self.b.len()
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

/// Walk a TLV section list. `f` returns false for a tag it does not know.
fn walk_sections<'a>(body: &'a [u8], what: &str, first: Option<u16>, mut f: impl FnMut(u16, &'a [u8]) -> FResult<bool>) -> FResult<Vec<Section>> {
    let mut r = Reader::new(body);
    let mut seen = std::collections::HashSet::new();
    let mut unknown = Vec::new();
    let mut is_first = true;
    while !r.done() {
        let t = r.u16()?;
        let flags = r.u8()?;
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
        }
        let unknown = walk_sections(body, "header", Some(tag::FORMAT_VERSION), |t, data| {
            let mut d = Reader::new(data);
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
        h.validate()?;
        Ok(h)
    }

    /// Reject parameter values this build cannot decode.
    pub fn validate(&self) -> FResult<()> {
        if self.coder_id != CODER_RC56 || self.cdf_bits != 24 || self.min_count != 1 {
            return Err(FormatError::UnknownCritical(format!(
                "coder id {} with {}-bit total and minimum count {} is not supported",
                self.coder_id, self.cdf_bits, self.min_count
            )));
        }
        if self.attention_bits != 8 && self.attention_bits != 16 {
            return Err(FormatError::UnknownCritical(format!("attention variant {} is not supported", self.attention_bits)));
        }
        for (k, v) in &self.predictor {
            match k.as_str() {
                KEY_ADAPTIVE_HEAD if (1..=24).contains(v) => {}
                _ => return Err(FormatError::UnknownCritical(format!("predictor parameter '{k}' = {v} is not supported"))),
            }
        }
        if self.block_size == 0 || self.block_size > MAX_BLOCK_SIZE {
            return corrupt(format!("header: block size {} out of range", self.block_size));
        }
        if self.max_streams == 0 || self.max_streams > MAX_STREAMS {
            return corrupt(format!("header: stream bound {} out of range", self.max_streams));
        }
        if self.max_stream_tokens == 0 || self.max_stream_tokens > MAX_STREAM_TOKENS {
            return corrupt(format!("header: stream length bound {} out of range", self.max_stream_tokens));
        }
        if self.window < 2 || self.window > 1 << 20 || self.sinks >= self.window {
            return corrupt(format!("header: window {} / sinks {} out of range", self.window, self.sinks));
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
        let mut r = Reader::new(m);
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
        // v0 defines no block extension; a critical one must be refused
        walk_sections(&b.ext, what, None, |_, _| Ok(false))?;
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

fn read_varint(r: &mut impl Read, what: &str) -> FResult<u64> {
    let mut v = 0u64;
    for k in 0..10 {
        let mut b = [0u8; 1];
        read_exact(r, &mut b, what)?;
        if k == 9 && b[0] > 1 {
            break;
        }
        v |= ((b[0] & 0x7f) as u64) << (7 * k);
        if b[0] & 0x80 == 0 {
            return Ok(v);
        }
    }
    corrupt(format!("{what}: varint longer than 64 bits"))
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
        let n = read_varint(r, &trunc)?;
        if n > MAX_META_LEN {
            return corrupt(format!("{what}: metadata length {n} is implausible"));
        }
        let mut m = vec![0u8; n as usize];
        read_exact(r, &mut m, &trunc)?;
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
        if n > MAX_HEADER_LEN {
            return corrupt(format!("end record length {n} is implausible"));
        }
        let mut body = vec![0u8; n];
        read_exact(r, &mut body, trunc)?;
        let mut tail = [0u8; 16];
        read_exact(r, &mut tail, trunc)?;
        if xxh3(&body).to_le_bytes() != tail[..8] {
            return corrupt("end record checksum mismatch");
        }
        if u32::from_le_bytes(tail[8..12].try_into().unwrap()) as usize != n + 14 || &tail[12..] != TAIL_MAGIC {
            return corrupt("end record tail is damaged");
        }
        Ok(Item::End(Trailer::parse_sections(&body)?))
    } else {
        corrupt(format!("expected block {next_index} or the end record, found bytes {:02x} {:02x}", mark[0], mark[1]))
    }
}

// ---- end record ---------------------------------------------------------------------------

impl Trailer {
    /// "TE" + u32 len + sections + xxh3_64(sections) + u32 (distance from "TE" to this
    /// field) + "1CNT"
    pub fn encode(&self) -> Vec<u8> {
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
        for u in &self.unknown {
            put_section(&mut s, u.tag, u.critical, &u.data);
        }
        let mut out = END_MARK.to_vec();
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(&s);
        out.extend_from_slice(&xxh3(&s).to_le_bytes());
        out.extend_from_slice(&((s.len() + 14) as u32).to_le_bytes());
        out.extend_from_slice(TAIL_MAGIC);
        out
    }

    fn parse_sections(body: &[u8]) -> FResult<Trailer> {
        let mut t = Trailer::default();
        let mut seen = Vec::new();
        let unknown = walk_sections(body, "end record", None, |tg, data| {
            let mut d = Reader::new(data);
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
        Ok(t)
    }

    /// Read the end record of a seekable file without walking the blocks (`tn info`).
    pub fn read_from_end<R: Read + std::io::Seek>(r: &mut R) -> FResult<Trailer> {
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
        // read_item needs the header only for blocks
        match read_item(r, &Header::default(), 0)? {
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
        let t = Trailer { original_size: 1000, checksum_alg: CHECKSUM_BLAKE3_256, checksum: blake3_256(b"x"), block_count: 1, token_count: 239, unknown: vec![] };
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
    fn varints() {
        for v in [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
            let mut b = Vec::new();
            put_varint(&mut b, v);
            assert_eq!(Reader::new(&b).varint().unwrap(), v);
            assert_eq!(read_varint(&mut std::io::Cursor::new(&b), "x").unwrap(), v);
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
