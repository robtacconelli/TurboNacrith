//! Binary segments of a block: stored with Brotli (RFC 7932) or raw.
//!
//! Brotli was chosen because (1) its bit stream is an IETF standard that is frozen, so any
//! conforming decoder will read these blobs forever; (2) the `brotli` crate is pure Rust for
//! both directions (no C toolchain when cross-compiling, unlike zstd / xz bindings); (3) at
//! quality 11 its ratio is in the xz class, well ahead of deflate. The pure-Rust LZMA and
//! zstd crates either lack a real encoder or are young.

use crate::container::{BLOB_BROTLI, BLOB_RAW};
use anyhow::{bail, Context, Result};
use std::io::{Read, Write};

pub const DEFAULT_QUALITY: u32 = 11;

/// Returns (method, stored bytes). Raw unless Brotli is strictly smaller.
pub fn pack(raw: &[u8], quality: u32) -> (u64, Vec<u8>) {
    if raw.is_empty() {
        return (BLOB_RAW, Vec::new());
    }
    let lgwin = (usize::BITS - (raw.len() - 1).leading_zeros()).clamp(16, 24);
    let mut out = Vec::with_capacity(raw.len() / 2 + 64);
    {
        let mut w = brotli::CompressorWriter::new(&mut out, 1 << 16, quality.min(11), lgwin);
        w.write_all(raw).expect("write to Vec");
        w.flush().expect("write to Vec");
    }
    if out.len() < raw.len() {
        (BLOB_BROTLI, out)
    } else {
        (BLOB_RAW, raw.to_vec())
    }
}

/// Inverse of `pack` with the lenient rules of draft files; the result has exactly `raw_len`
/// bytes or it is an error.
pub fn unpack(method: u64, stored: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    unpack_with(method, stored, raw_len, false)
}

/// Inverse of `pack`. `strict` (format version 1): the Brotli stream must end exactly at the
/// end of `stored` (no byte after it) and must not use the large-window extension.
pub fn unpack_with(method: u64, stored: &[u8], raw_len: usize, strict: bool) -> Result<Vec<u8>> {
    match method {
        BLOB_RAW => {
            if stored.len() != raw_len {
                bail!("raw blob has {} bytes, expected {raw_len}", stored.len());
            }
            Ok(stored.to_vec())
        }
        BLOB_BROTLI if strict => unpack_brotli_strict(stored, raw_len),
        BLOB_BROTLI => {
            // memory grows with the bytes actually produced, not with the claimed size
            let mut out = Vec::with_capacity(raw_len.min(1 << 20));
            let d = brotli::Decompressor::new(stored, 1 << 16);
            // never inflate past the declared size
            d.take(raw_len as u64 + 1).read_to_end(&mut out).context("Brotli blob is damaged")?;
            if out.len() != raw_len {
                bail!("Brotli blob decodes to {} bytes, expected {raw_len}", out.len());
            }
            Ok(out)
        }
        m => bail!("blob method {m} is not supported"),
    }
}

fn unpack_brotli_strict(stored: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    use brotli::{BrotliDecompressStream, BrotliResult, BrotliState, HeapAlloc, HuffmanCode};
    // new_strict: RFC 7932 only, no large-window extension
    let mut state = BrotliState::new_strict(HeapAlloc::<u8>::new(0), HeapAlloc::<u32>::new(0), HeapAlloc::<HuffmanCode>::new(HuffmanCode::default()));
    let mut out = Vec::with_capacity(raw_len.min(1 << 20));
    let mut chunk = vec![0u8; 1 << 16];
    let (mut avail_in, mut in_off, mut total) = (stored.len(), 0usize, 0usize);
    loop {
        let (mut avail_out, mut out_off) = (chunk.len(), 0usize);
        let res = BrotliDecompressStream(&mut avail_in, &mut in_off, stored, &mut avail_out, &mut out_off, &mut chunk, &mut total, &mut state);
        out.extend_from_slice(&chunk[..out_off]);
        if out.len() > raw_len {
            bail!("Brotli blob decodes to more than the {raw_len} bytes expected");
        }
        match res {
            BrotliResult::ResultSuccess => break,
            BrotliResult::NeedsMoreOutput => {}
            BrotliResult::NeedsMoreInput => bail!("Brotli blob is incomplete"),
            BrotliResult::ResultFailure => bail!("Brotli blob is damaged"),
        }
    }
    if avail_in != 0 {
        bail!("{avail_in} byte(s) after the end of the Brotli stream (format version 1 allows none)");
    }
    if out.len() != raw_len {
        bail!("Brotli blob decodes to {} bytes, expected {raw_len}", out.len());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let mut s = 1u64;
        let mut rnd = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (s >> 33) as u8
                })
                .collect()
        };
        for data in [Vec::new(), vec![7u8], rnd(100), rnd(70000), vec![0u8; 100000], b"abcabcabc".repeat(1000)] {
            for q in [5, 11] {
                let (m, st) = pack(&data, q);
                assert!(st.len() <= data.len());
                assert_eq!(unpack(m, &st, data.len()).unwrap(), data);
            }
        }
        let (m, st) = pack(&vec![0u8; 100000], 11);
        assert_eq!(m, BLOB_BROTLI);
        assert!(st.len() < 100);
        // wrong declared size / damage is an error, not a panic
        assert!(unpack(m, &st, 99999).is_err());
        assert!(unpack(m, &st, 100001).is_err());
        assert!(unpack(m, &st[..st.len() - 2], 100000).is_err());
        assert!(unpack(BLOB_RAW, &[1, 2, 3], 4).is_err());
        assert!(unpack(7, &[1, 2, 3], 3).is_err());
    }

    #[test]
    fn strict_brotli() {
        let data = b"abcabcabc".repeat(1000);
        let (m, st) = pack(&data, 11);
        assert_eq!(m, BLOB_BROTLI);
        assert_eq!(unpack_with(m, &st, data.len(), true).unwrap(), data);
        // bytes after a complete stream: accepted by the draft rules, refused by version 1
        let mut tail = st.clone();
        tail.extend_from_slice(&[0, 1, 2]);
        assert_eq!(unpack(m, &tail, data.len()).unwrap(), data);
        let e = unpack_with(m, &tail, data.len(), true).unwrap_err().to_string();
        assert!(e.contains("3 byte(s) after the end of the Brotli stream"), "{e}");
        // incomplete, wrong length, damaged
        assert!(unpack_with(m, &st[..st.len() - 1], data.len(), true).is_err());
        assert!(unpack_with(m, &st, data.len() - 1, true).is_err());
        assert!(unpack_with(m, &st, data.len() + 1, true).is_err());
        let mut bad = st.clone();
        bad[st.len() / 2] ^= 0x55;
        let _ = unpack_with(m, &bad, data.len(), true); // an error or wrong bytes, never a panic
        // a few bytes that claim 2^26 bytes of output
        for strict in [false, true] {
            assert!(unpack_with(BLOB_BROTLI, &[0x1b, 0xff, 0xff], 1 << 26, strict).is_err());
            assert!(unpack_with(BLOB_RAW, &[1, 2, 3], 1 << 26, strict).is_err());
        }
        for len in [1usize, 100, 70000, 300000] {
            let d: Vec<u8> = (0..len).map(|i| (i * 7 % 251) as u8).collect();
            let (m, st) = pack(&d, 5);
            assert_eq!(unpack_with(m, &st, d.len(), true).unwrap(), d);
        }
    }
}
