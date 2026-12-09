//! `.tnc` container: header structures, TLV sections and the version registry.
//! Draft v0, see docs/FORMAT.md. Not frozen until the user approves format version 1.

use anyhow::{bail, Context, Result};

/// File magic: names the format family, never changes.
pub const MAGIC: &[u8; 4] = b"TNC1";

/// Format versions this build can read (0 = draft, no compatibility promise).
pub const SUPPORTED_FORMATS: &[u64] = &[0];
/// Numerics versions this build implements (`crate::NUMERICS_VERSION` is the one it writes).
pub const SUPPORTED_NUMERICS: &[&str] = &["numerics-1-draft"];

pub const FLAG_CRITICAL: u8 = 1;

pub mod tag {
    pub const FORMAT_VERSION: u16 = 0x0001;
    pub const NUMERICS: u16 = 0x0002;
    pub const MODEL: u16 = 0x0003;
    pub const TOKENIZER: u16 = 0x0004;
    pub const STREAMS: u16 = 0x0010;
    pub const WINDOW: u16 = 0x0011;
    pub const ENSEMBLE: u16 = 0x0012;
    pub const CODER: u16 = 0x0013;
    pub const ORIGINAL: u16 = 0x0020;
    pub const CREATOR: u16 = 0x0030;
}

/// Checksum algorithm ids (ORIGINAL section).
pub const CHECKSUM_BLAKE3_256: u8 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub tag: u16,
    pub critical: bool,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ModelId {
    pub repo: String,
    pub revision: String,
    pub weights_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Header {
    pub format_version: u64,
    pub numerics: String,
    pub model: ModelId,
    pub tokenizer_sha256: [u8; 32],
    pub streams: u64,
    pub block_size: u64,
    pub window: u64,
    pub sinks: u64,
    /// ensemble parameters: (key, fixed-point value); scale defined per key in FORMAT.md
    pub ensemble: Vec<(String, i64)>,
    pub coder_id: u64,
    pub cdf_bits: u64,
    pub prob_floor: u64,
    pub original_size: u64,
    pub checksum_alg: u8,
    pub checksum: Vec<u8>,
    pub creator: Option<String>,
    /// unknown optional sections, kept for round trips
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
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.i + n > self.b.len() {
            bail!("truncated");
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    pub fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for k in 0..10 {
            let byte = self.u8()?;
            v |= ((byte & 0x7f) as u64) << (7 * k);
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("varint too long")
    }
    pub fn svarint(&mut self) -> Result<i64> {
        let u = self.varint()?;
        Ok((u >> 1) as i64 ^ -((u & 1) as i64))
    }
    pub fn str(&mut self) -> Result<String> {
        let n = self.varint()? as usize;
        Ok(String::from_utf8(self.bytes(n)?.to_vec())?)
    }
    pub fn arr32(&mut self) -> Result<[u8; 32]> {
        Ok(self.bytes(32)?.try_into().unwrap())
    }
}

pub fn put_section(b: &mut Vec<u8>, tag: u16, critical: bool, data: &[u8]) {
    b.extend_from_slice(&tag.to_le_bytes());
    b.push(if critical { FLAG_CRITICAL } else { 0 });
    put_varint(b, data.len() as u64);
    b.extend_from_slice(data);
}

// ---- header -------------------------------------------------------------------------------

impl Header {
    /// magic + u32 header_len + sections + xxh3_64(sections)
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
        put_varint(&mut d, self.streams);
        put_varint(&mut d, self.block_size);
        put_section(&mut s, tag::STREAMS, true, &d);
        d.clear();
        put_varint(&mut d, self.window);
        put_varint(&mut d, self.sinks);
        put_section(&mut s, tag::WINDOW, true, &d);
        d.clear();
        put_varint(&mut d, self.ensemble.len() as u64);
        for (k, v) in &self.ensemble {
            put_str(&mut d, k);
            put_svarint(&mut d, *v);
        }
        put_section(&mut s, tag::ENSEMBLE, true, &d);
        d.clear();
        put_varint(&mut d, self.coder_id);
        put_varint(&mut d, self.cdf_bits);
        put_varint(&mut d, self.prob_floor);
        put_section(&mut s, tag::CODER, true, &d);
        d.clear();
        put_varint(&mut d, self.original_size);
        d.push(self.checksum_alg);
        d.extend_from_slice(&self.checksum);
        put_section(&mut s, tag::ORIGINAL, true, &d);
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
        out.extend_from_slice(&crate::hash_bytes(&s).to_le_bytes());
        out
    }

    /// Parse; returns the header and the number of bytes consumed.
    pub fn decode(b: &[u8]) -> Result<(Header, usize)> {
        if b.len() < 8 || &b[0..4] != MAGIC {
            bail!("not a .tnc file (bad magic)");
        }
        let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let body = b.get(8..8 + n).context("truncated header")?;
        let ck = b.get(8 + n..16 + n).context("truncated header checksum")?;
        if crate::hash_bytes(body).to_le_bytes() != ck {
            bail!("header checksum mismatch (corrupted file)");
        }
        let mut h = Header::default();
        let mut r = Reader::new(body);
        let mut first = true;
        let mut seen = std::collections::HashSet::new();
        while !r.done() {
            let t = r.u16()?;
            let flags = r.u8()?;
            let len = r.varint()? as usize;
            let data = r.bytes(len)?;
            if !seen.insert(t) {
                bail!("duplicate section {t:#06x}");
            }
            if first && t != tag::FORMAT_VERSION {
                bail!("first section must be FORMAT_VERSION");
            }
            let mut d = Reader::new(data);
            match t {
                tag::FORMAT_VERSION => {
                    h.format_version = d.varint()?;
                    if !SUPPORTED_FORMATS.contains(&h.format_version) {
                        bail!("format version {} not supported by this build (supported: {SUPPORTED_FORMATS:?})", h.format_version);
                    }
                }
                tag::NUMERICS => {
                    h.numerics = d.str()?;
                    if !SUPPORTED_NUMERICS.contains(&h.numerics.as_str()) {
                        bail!("numerics '{}' not implemented by this build", h.numerics);
                    }
                }
                tag::MODEL => {
                    h.model.repo = d.str()?;
                    h.model.revision = d.str()?;
                    h.model.weights_sha256 = d.arr32()?;
                }
                tag::TOKENIZER => h.tokenizer_sha256 = d.arr32()?,
                tag::STREAMS => {
                    h.streams = d.varint()?;
                    h.block_size = d.varint()?;
                }
                tag::WINDOW => {
                    h.window = d.varint()?;
                    h.sinks = d.varint()?;
                }
                tag::ENSEMBLE => {
                    let k = d.varint()?;
                    for _ in 0..k {
                        let key = d.str()?;
                        h.ensemble.push((key, d.svarint()?));
                    }
                }
                tag::CODER => {
                    h.coder_id = d.varint()?;
                    h.cdf_bits = d.varint()?;
                    h.prob_floor = d.varint()?;
                }
                tag::ORIGINAL => {
                    h.original_size = d.varint()?;
                    h.checksum_alg = d.u8()?;
                    let rest = data.len() - d.i;
                    h.checksum = d.bytes(rest)?.to_vec();
                }
                tag::CREATOR => h.creator = Some(d.str()?),
                _ => {
                    if flags & FLAG_CRITICAL != 0 {
                        bail!("unknown critical section {t:#06x}: file written by a newer version");
                    }
                    h.unknown.push(Section { tag: t, critical: false, data: data.to_vec() });
                }
            }
            first = false;
        }
        for need in [tag::FORMAT_VERSION, tag::NUMERICS, tag::MODEL, tag::ORIGINAL] {
            if !seen.contains(&need) {
                bail!("missing section {need:#06x}");
            }
        }
        Ok((h, 16 + n))
    }
}

/// Per-block header (see FORMAT.md section 3).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BlockHeader {
    pub index: u64,
    pub original_offset: u64,
    pub original_len: u64,
    pub token_count: u64,
    /// per stream: (token count, byte length)
    pub streams: Vec<(u64, u64)>,
    pub payload_xxh3: u64,
    pub original_xxh3: u64,
}

impl BlockHeader {
    pub fn encode(&self) -> Vec<u8> {
        let mut b = b"TB".to_vec();
        for v in [self.index, self.original_offset, self.original_len, self.token_count, self.streams.len() as u64] {
            put_varint(&mut b, v);
        }
        for &(t, l) in &self.streams {
            put_varint(&mut b, t);
            put_varint(&mut b, l);
        }
        b.extend_from_slice(&self.payload_xxh3.to_le_bytes());
        b.extend_from_slice(&self.original_xxh3.to_le_bytes());
        put_varint(&mut b, 0); // ext_len (reserved)
        b
    }

    pub fn decode(r: &mut Reader) -> Result<BlockHeader> {
        if r.bytes(2)? != b"TB" {
            bail!("bad block marker at offset {}", r.i - 2);
        }
        let mut h = BlockHeader { index: r.varint()?, original_offset: r.varint()?, original_len: r.varint()?, token_count: r.varint()?, ..Default::default() };
        let ns = r.varint()?;
        for _ in 0..ns {
            h.streams.push((r.varint()?, r.varint()?));
        }
        h.payload_xxh3 = u64::from_le_bytes(r.bytes(8)?.try_into().unwrap());
        h.original_xxh3 = u64::from_le_bytes(r.bytes(8)?.try_into().unwrap());
        let ext = r.varint()? as usize;
        r.bytes(ext)?; // future per-block extensions, skipped in v0
        Ok(h)
    }
}

pub fn blake3_256(data: &[u8]) -> Vec<u8> {
    blake3::hash(data).as_bytes().to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Header {
        Header {
            format_version: 0,
            numerics: "numerics-1-draft".into(),
            model: ModelId { repo: "HuggingFaceTB/SmolLM2-135M".into(), revision: "abc123".into(), weights_sha256: [7; 32] },
            tokenizer_sha256: [9; 32],
            streams: 1,
            block_size: 1 << 20,
            window: 2048,
            sinks: 4,
            ensemble: vec![("ngram_order".into(), 4), ("mixer_lr_q16".into(), -3)],
            coder_id: 1,
            cdf_bits: 24,
            prob_floor: 1,
            original_size: 152089,
            checksum_alg: CHECKSUM_BLAKE3_256,
            checksum: blake3_256(b"hello"),
            creator: Some("tn 0.1".into()),
            unknown: vec![],
        }
    }

    #[test]
    fn roundtrip_and_skip_rules() {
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
        assert!(Header::decode(&e).is_err());
        // corruption is detected
        e[20] ^= 1;
        assert!(Header::decode(&e).is_err());
        let bh = BlockHeader { index: 3, original_offset: 9, original_len: 10, token_count: 4, streams: vec![(4, 5)], payload_xxh3: 1, original_xxh3: 2 };
        let enc = bh.encode();
        assert_eq!(BlockHeader::decode(&mut Reader::new(&enc)).unwrap(), bh);
    }
}
