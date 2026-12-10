//! Tokenizer wrapper with an exact byte view of every token.
//!
//! The decoder never calls the tokenizer library: a token id maps to a fixed byte string
//! (`TokenTable`, derived from `tokenizer.json`), and the decoded text is the concatenation
//! of those strings. The encoder uses the Hugging Face tokenizer only to find a token
//! sequence, then verifies with the same table that the sequence reproduces the bytes
//! exactly. Text that does not survive this check is stored as binary, so the format is
//! lossless whatever the tokenizer does.

use crate::segment::Run;
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// Byte string of every token id.
pub struct TokenTable {
    bytes: Vec<u8>,
    /// offs[id]..offs[id + 1] in `bytes`; an empty range marks an id that cannot be decoded
    offs: Vec<u32>,
}

impl TokenTable {
    pub fn vocab(&self) -> usize {
        self.offs.len() - 1
    }
    /// Bytes of token `id`; empty for an id that is out of range or not decodable.
    #[inline]
    pub fn get(&self, id: u32) -> &[u8] {
        match self.offs.get(id as usize + 1) {
            Some(&e) => &self.bytes[self.offs[id as usize] as usize..e as usize],
            None => &[],
        }
    }
    #[inline]
    pub fn len_of(&self, id: u32) -> usize {
        self.get(id).len()
    }
    pub fn from_strings(tokens: impl Iterator<Item = Option<Vec<u8>>>) -> TokenTable {
        let mut t = TokenTable { bytes: Vec::new(), offs: vec![0] };
        for tk in tokens {
            if let Some(b) = tk {
                t.bytes.extend_from_slice(&b);
            }
            t.offs.push(t.bytes.len() as u32);
        }
        t
    }
}

/// The byte <-> char alphabet of byte-level BPE (GPT-2 `bytes_to_unicode`).
fn byte_level_alphabet() -> HashMap<char, u8> {
    let direct = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut m = HashMap::new();
    let mut n = 0u32;
    for b in 0..256u32 {
        let c = if direct(b) {
            b
        } else {
            n += 1;
            255 + n
        };
        m.insert(char::from_u32(c).unwrap(), b as u8);
    }
    m
}

pub struct TextTokenizer {
    tok: tokenizers::Tokenizer,
    table: TokenTable,
}

/// A piece of a text run after the exactness check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    pub binary: bool,
    pub start: usize,
    pub len: usize,
    /// token ids (empty for binary pieces)
    pub tokens: Vec<u32>,
}

impl TextTokenizer {
    pub fn from_file(path: &Path) -> Result<TextTokenizer> {
        let tok = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        Self::new(tok)
    }

    pub fn from_bytes(json: &[u8]) -> Result<TextTokenizer> {
        let tok = tokenizers::Tokenizer::from_bytes(json).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
        Self::new(tok)
    }

    fn new(tok: tokenizers::Tokenizer) -> Result<TextTokenizer> {
        let n = tok.get_vocab_size(true);
        if n == 0 || n > 1 << 24 {
            bail!("tokenizer vocabulary size {n} is not supported");
        }
        let added: HashMap<u32, String> = tok.get_added_tokens_decoder().into_iter().map(|(id, t)| (id, t.content)).collect();
        let alpha = byte_level_alphabet();
        let table = TokenTable::from_strings((0..n as u32).map(|id| {
            if let Some(c) = added.get(&id) {
                return Some(c.as_bytes().to_vec());
            }
            let s = tok.id_to_token(id)?;
            s.chars().map(|c| alpha.get(&c).copied()).collect::<Option<Vec<u8>>>()
        }));
        Ok(TextTokenizer { tok, table })
    }

    pub fn table(&self) -> &TokenTable {
        &self.table
    }

    pub fn vocab(&self) -> usize {
        self.table.vocab()
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tok.encode_fast(text, false).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Concatenated bytes of `ids` equal `text`?
    fn exact(&self, ids: &[u32], text: &[u8]) -> bool {
        let mut pos = 0;
        for &id in ids {
            let tb = self.table.get(id);
            if tb.is_empty() || !text[pos..].starts_with(tb) {
                return false;
            }
            pos += tb.len();
        }
        pos == text.len()
    }

    /// Token ids of `text` if they reproduce it byte for byte.
    pub fn encode_exact(&self, text: &[u8]) -> Result<Option<Vec<u32>>> {
        let Ok(s) = std::str::from_utf8(text) else { return Ok(None) };
        let ids = self.encode(s)?;
        Ok(if self.exact(&ids, text) { Some(ids) } else { None })
    }

    /// Turn a text run (`data[run]`, valid UTF-8) into pieces: token-coded text where the
    /// tokens reproduce the bytes, binary for the characters the tokenizer drops or alters.
    pub fn plan_text(&self, data: &[u8], run: Run) -> Result<Vec<Piece>> {
        let text = &data[run.start..run.start + run.len];
        let whole_binary = || vec![Piece { binary: true, start: run.start, len: run.len, tokens: Vec::new() }];
        let Ok(s) = std::str::from_utf8(text) else { return Ok(whole_binary()) };
        let ids = self.encode(s)?;
        if self.exact(&ids, text) {
            return Ok(vec![Piece { binary: false, start: run.start, len: run.len, tokens: ids }]);
        }
        // Repair. A byte-level BPE without an unknown token drops the characters it has no
        // token for (and may then merge across the gap), so the decoded bytes are a
        // subsequence of the text: align them byte by byte and mark the bytes that have no
        // counterpart.
        let mut bad = vec![false; text.len()];
        let mut pos = 0;
        let mut aligned = true;
        'tokens: for &id in &ids {
            for &b in self.table.get(id) {
                while pos < text.len() && text[pos] != b {
                    bad[pos] = true;
                    pos += 1;
                }
                if pos == text.len() {
                    aligned = false;
                    break 'tokens;
                }
                pos += 1;
            }
        }
        if aligned {
            bad[pos..].iter_mut().for_each(|b| *b = true);
        } else {
            // The tokenizer altered something instead of dropping it: test every distinct
            // character on its own. Pieces are verified below in any case.
            let mut verdict: std::collections::HashMap<char, bool> = std::collections::HashMap::new();
            let mut buf = [0u8; 4];
            bad.iter_mut().for_each(|b| *b = false);
            for (i, c) in s.char_indices() {
                let v = match verdict.get(&c) {
                    Some(&v) => v,
                    None => {
                        let v = self.encode_exact(c.encode_utf8(&mut buf).as_bytes())?.is_none();
                        verdict.insert(c, v);
                        v
                    }
                };
                if v {
                    bad[i..i + c.len_utf8()].iter_mut().for_each(|b| *b = true);
                }
            }
        }
        // whole characters only, so that the text pieces stay valid UTF-8
        for (i, c) in s.char_indices() {
            let n = c.len_utf8();
            if n > 1 && bad[i..i + n].iter().any(|&b| b) {
                bad[i..i + n].iter_mut().for_each(|b| *b = true);
            }
        }
        let mut out: Vec<Piece> = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let mut j = i;
            while j < text.len() && bad[j] == bad[i] {
                j += 1;
            }
            let mut p = Piece { binary: bad[i], start: run.start + i, len: j - i, tokens: Vec::new() };
            if !p.binary {
                // each piece is tokenized on its own, exactly as the decoder will see it
                match self.encode_exact(&text[i..j])? {
                    Some(t) => p.tokens = t,
                    None => p.binary = true,
                }
            }
            match out.last_mut() {
                Some(l) if l.binary && p.binary => l.len += p.len,
                _ => out.push(p),
            }
            i = j;
        }
        Ok(out)
    }
}

/// The plan of one block: segments in file order, all tokens, all binary bytes.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BlockPlan {
    /// (binary, length) covering the block
    pub segments: Vec<(bool, usize)>,
    pub tokens: Vec<u32>,
    pub blob: Vec<u8>,
}

/// Segment a block and tokenize its text.
pub fn plan_block(data: &[u8], tk: &TextTokenizer) -> Result<BlockPlan> {
    let mut plan = BlockPlan::default();
    for run in crate::segment::segment(data) {
        let pieces = if run.binary { vec![Piece { binary: true, start: run.start, len: run.len, tokens: Vec::new() }] } else { tk.plan_text(data, run)? };
        for p in pieces {
            if p.binary {
                plan.blob.extend_from_slice(&data[p.start..p.start + p.len]);
            } else {
                plan.tokens.extend_from_slice(&p.tokens);
            }
            match plan.segments.last_mut() {
                Some(l) if l.0 && p.binary => l.1 += p.len,
                _ => plan.segments.push((p.binary, p.len)),
            }
        }
    }
    debug_assert_eq!(plan.segments.iter().map(|s| s.1).sum::<usize>(), data.len());
    Ok(plan)
}

/// Rebuild a block from its plan (what the decoder does). Errors name the first problem.
pub fn rebuild_block(segments: &[(bool, usize)], tokens: &[u32], blob: &[u8], table: &TokenTable) -> Result<Vec<u8>> {
    let total: usize = segments.iter().map(|s| s.1).sum();
    // the block length comes from the file: memory grows with the bytes actually rebuilt
    let mut out = Vec::with_capacity(total.min(1 << 24));
    let (mut ti, mut bi) = (0usize, 0usize);
    for (si, &(binary, len)) in segments.iter().enumerate() {
        if binary {
            let b = blob.get(bi..bi + len).with_context(|| format!("segment {si}: the blob is too short"))?;
            out.extend_from_slice(b);
            bi += len;
        } else {
            let end = out.len() + len;
            while out.len() < end {
                let id = *tokens.get(ti).with_context(|| format!("segment {si}: ran out of tokens"))?;
                let tb = table.get(id);
                if tb.is_empty() || out.len() + tb.len() > end {
                    bail!("segment {si}: token {id} does not fit the segment (decoded tokens are wrong)");
                }
                out.extend_from_slice(tb);
                ti += 1;
            }
        }
    }
    if ti != tokens.len() || bi != blob.len() {
        bail!("{} tokens and {} blob bytes are left over", tokens.len() - ti, blob.len() - bi);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alphabet() {
        let a = byte_level_alphabet();
        assert_eq!(a.len(), 256);
        assert_eq!(a[&'A'], b'A');
        assert_eq!(a[&'Ġ'], b' '); // U+0120
        assert_eq!(a[&'Ċ'], b'\n'); // U+010A
        assert_eq!(a[&'Ā'], 0); // U+0100
        assert_eq!(a[&'ÿ'], 0xFF);
        assert_eq!(a[&'\u{0143}'], 0xAD); // soft hyphen is the last remapped byte
        let mut seen = [false; 256];
        a.values().for_each(|&b| seen[b as usize] = true);
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn table_and_rebuild() {
        let t = TokenTable::from_strings(vec![Some(b"ab".to_vec()), None, Some(b"c".to_vec()), Some("é".as_bytes()[..1].to_vec()), Some("é".as_bytes()[1..].to_vec())].into_iter());
        assert_eq!(t.vocab(), 5);
        assert_eq!(t.get(0), b"ab");
        assert_eq!(t.get(1), b"");
        assert_eq!(t.get(99), b"");
        let segs = [(false, 3usize), (true, 2), (false, 2)];
        assert_eq!(rebuild_block(&segs, &[0, 2, 3, 4], &[0xFF, 0x00], &t).unwrap(), b"abc\xFF\x00\xC3\xA9");
        assert!(rebuild_block(&segs, &[0, 2, 3], &[0xFF, 0x00], &t).is_err()); // out of tokens
        assert!(rebuild_block(&segs, &[0, 0, 3, 4], &[0xFF, 0x00], &t).is_err()); // token crosses a segment end
        assert!(rebuild_block(&segs, &[0, 2, 3, 4, 2], &[0xFF, 0x00], &t).is_err()); // left over
        assert!(rebuild_block(&segs, &[0, 2, 3, 4], &[0xFF], &t).is_err());
        assert!(rebuild_block(&segs, &[0, 1, 3, 4], &[0xFF, 0x00], &t).is_err()); // undecodable id
    }
}
