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

/// Inverse of `pack`; the result has exactly `raw_len` bytes or it is an error.
pub fn unpack(method: u64, stored: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    match method {
        BLOB_RAW => {
            if stored.len() != raw_len {
                bail!("raw blob has {} bytes, expected {raw_len}", stored.len());
            }
            Ok(stored.to_vec())
        }
        BLOB_BROTLI => {
            let mut out = Vec::with_capacity(raw_len);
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
}
