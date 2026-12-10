//! End-to-end tests of the pipeline and the container around a fake model
//! (`tn_codec::mock`), with the real tokenizer. Needs `tokenizer.json`: from
//! TURBONACRITH_MODEL_DIR, else from the per-user model cache that `tn model download` fills
//! (the tests are skipped with a note otherwise).

use std::io::Cursor;
use std::path::PathBuf;
use tn_codec::container::{self, FormatError};
use tn_codec::mock::MockProvider;
use tn_codec::pipeline::{self, DecodeOptions, Params};
use tn_codec::Progress;

fn tokenizer_path() -> Option<PathBuf> {
    let dir = match std::env::var_os("TURBONACRITH_MODEL_DIR").filter(|v| !v.is_empty()) {
        Some(d) => PathBuf::from(d),
        // the cache folder of tn-runtime's model_store (pinned revision 93efa2f0)
        None => directories::ProjectDirs::from("", "", "turbonacrith")?.cache_dir().join("models").join("smollm2-135m-93efa2f0"),
    };
    let p = dir.join("tokenizer.json");
    p.exists().then_some(p)
}

macro_rules! provider {
    () => {
        match tokenizer_path() {
            Some(p) => MockProvider::new(&p),
            None => {
                eprintln!("SKIPPED: no tokenizer.json (set TURBONACRITH_MODEL_DIR, or run `tn model download`)");
                return;
            }
        }
    };
}

fn small_params() -> Params {
    Params { block_size: 1 << 20, max_streams: 4, min_stream_tokens: 16, ..Default::default() }
}

fn compress(data: &[u8], p: &Params, prov: &mut MockProvider) -> (Vec<u8>, pipeline::CompressStats) {
    let mut out = Vec::new();
    let prog = Progress::new();
    let st = pipeline::compress(&mut &data[..], Some(data.len() as u64), &mut out, p, prov, &prog).expect("compress");
    assert_eq!(st.compressed as usize, out.len());
    assert_eq!(st.original as usize, data.len());
    let snap = prog.snapshot();
    assert_eq!(snap.done_bytes as usize, data.len(), "progress must account for every byte");
    assert_eq!(snap.tokens, st.tokens);
    (out, st)
}

fn decompress(tnc: &[u8], prov: &mut MockProvider, group: usize) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    let prog = Progress::new();
    let st = pipeline::decompress(&mut Cursor::new(tnc), &mut out, prov, &DecodeOptions { max_group: group }, &prog)?;
    assert_eq!(st.original as usize, out.len());
    assert_eq!(prog.snapshot().done_bytes as usize, out.len());
    Ok(out)
}

fn roundtrip(data: &[u8], p: &Params, prov: &mut MockProvider) -> (Vec<u8>, pipeline::CompressStats) {
    let (tnc, st) = compress(data, p, prov);
    let back = decompress(&tnc, prov, 0).expect("decompress");
    assert!(back == data, "round trip differs ({} vs {} bytes)", back.len(), data.len());
    (tnc, st)
}

fn text(n: usize) -> String {
    let words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "and", "runs", "away", "from", "42", "hunters,", "who", "said:", "\"stop!\"\n"];
    let mut s = String::new();
    let mut x = 7u64;
    while s.len() < n {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        s.push_str(words[(x >> 33) as usize % words.len()]);
        s.push(' ');
    }
    s.truncate(n);
    s
}

fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as u8
        })
        .collect()
}

#[test]
fn edge_cases_roundtrip() {
    let mut prov = provider!();
    let p = small_params();
    // empty file: header + end record, no model needed
    let (tnc, st) = roundtrip(b"", &p, &mut prov);
    assert_eq!((st.blocks, st.tokens), (0, 0));
    assert!(prov.requests.is_empty());
    assert!(tnc.len() < 400);
    // one byte, a few bytes: stored raw
    for d in [&b"A"[..], b"\n", b"\x00", b"\xFF", b"hello\n", "é".as_bytes()] {
        let (_, st) = roundtrip(d, &p, &mut prov);
        assert_eq!(st.tokens, 0);
        assert_eq!(st.binary_bytes as usize, d.len());
    }
    assert!(prov.requests.is_empty(), "binary-only files must not load the model");
    // text
    let t = text(3000);
    let (_, st) = roundtrip(t.as_bytes(), &p, &mut prov);
    assert_eq!(st.text_bytes, 3000);
    assert!(st.tokens > 300);
    // CRLF line ends, tabs, no final newline, only whitespace
    let crlf = t.replace('\n', "\r\n");
    roundtrip(crlf.as_bytes(), &p, &mut prov);
    roundtrip(format!("\r\n\r\n{t}\t\t\r").as_bytes(), &p, &mut prov);
    roundtrip(" \n".repeat(200).as_bytes(), &p, &mut prov);
    roundtrip("\r".repeat(300).as_bytes(), &p, &mut prov);
    // non-English text, emoji, combining marks, BOM
    let multi = "\u{FEFF}Съешь же ещё этих мягких французских булок, да выпей чаю. 你好，世界。🙂 e\u{301} zażółć gęślą jaźń. ".repeat(12);
    let (_, st) = roundtrip(multi.as_bytes(), &p, &mut prov);
    assert_eq!(st.binary_bytes, 0);
    // the tokenizer's special tokens written out in the text
    roundtrip(format!("{t}<|endoftext|><|im_start|>user\n{t}<|im_end|>").as_bytes(), &p, &mut prov);
}

#[test]
fn binary_and_mixed_roundtrip() {
    let mut prov = provider!();
    let p = small_params();
    let t = text(2000);
    // pure binary
    let (_, st) = roundtrip(&noise(5000, 1), &p, &mut prov);
    assert_eq!(st.tokens, 0);
    let (_, st) = roundtrip(&vec![0u8; 100_000], &p, &mut prov);
    assert!(st.compressed < 600, "zeros must be packed by the blob compressor");
    // text + binary + text
    let mut d = t.as_bytes().to_vec();
    d.extend(noise(3000, 2));
    d.extend(t.as_bytes());
    d.extend([0xFF, 0xFE, 0x00]);
    let (_, st) = roundtrip(&d, &p, &mut prov);
    assert!(st.text_bytes >= 3900 && st.binary_bytes >= 2900, "{st:?}");
    // invalid UTF-8 sprinkled into text: text stays text around it
    let mut d = Vec::new();
    for (i, chunk) in t.as_bytes().chunks(150).enumerate() {
        d.extend(chunk);
        d.push([0xFF, 0xC3, 0x80, 0xED][i % 4]);
    }
    let (_, st) = roundtrip(&d, &p, &mut prov);
    assert!(st.text_bytes >= 1900, "{st:?}");
    // control characters the tokenizer has no token for (it drops them): they become
    // one-byte binary segments, the text around them is still coded as text
    let mut d = Vec::new();
    for (i, chunk) in t.as_bytes().chunks(120).enumerate() {
        d.extend(chunk);
        d.push([0x04, 0x06, 0x13, 0x14, 0x16, 0x1D, 0x0C, 0x1B, 0x00, 0x7F][i % 10]);
    }
    let (_, st) = roundtrip(&d, &p, &mut prov);
    assert!(st.text_bytes >= 2000 && st.binary_bytes >= 5 && st.binary_bytes < 20, "{st:?}");
    // a dropped character inside a word: the tokenizer merges across the gap ("st\x04op" gives
    // the token "stop"), the repair must still keep the text on both sides
    let d = format!("{}st\u{4}op{}", &t[..700], &t[700..1400]).into_bytes();
    let (_, st) = roundtrip(&d, &p, &mut prov);
    assert!(st.text_bytes == d.len() as u64 - 1 && st.binary_bytes == 1, "{st:?}");
    // UTF-16 text is binary
    let utf16: Vec<u8> = t.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
    let (_, st) = roundtrip(&utf16, &p, &mut prov);
    assert_eq!(st.tokens, 0);
    // Latin-1 text with accents: the accents are invalid UTF-8
    let latin1: Vec<u8> = "Voil\u{e0} un texte fran\u{e7}ais assez long pour \u{ea}tre cod\u{e9} par le mod\u{e8}le, avec des accents. ".repeat(10).chars().map(|c| c as u32 as u8).collect();
    roundtrip(&latin1, &p, &mut prov);
}

#[test]
fn blocks_and_streams() {
    let mut prov = provider!();
    let t = text(20_000);
    // several blocks, cut at newlines; several streams per block
    let p = Params { block_size: 3000, max_streams: 4, min_stream_tokens: 50, ..Default::default() };
    let (tnc, st) = roundtrip(t.as_bytes(), &p, &mut prov);
    assert!(st.blocks >= 7 && st.max_streams == 4, "{st:?}");
    let idx = pipeline::scan(&mut Cursor::new(&tnc), true).unwrap();
    assert_eq!(idx.blocks.len() as u64, st.blocks);
    assert_eq!(idx.trailer.original_size, 20_000);
    assert_eq!(idx.trailer.token_count, st.tokens);
    let mut off = 0;
    for (i, b) in idx.blocks.iter().enumerate() {
        assert_eq!(b.meta.original_offset, off);
        assert!(b.meta.original_len <= 3000);
        off += b.meta.original_len;
        if i + 1 < idx.blocks.len() {
            assert_eq!(t.as_bytes()[off as usize - 1], b'\n', "blocks end at a newline");
        }
        assert!(b.meta.streams.len() as u64 <= idx.header.max_streams);
        let lens: Vec<u64> = b.meta.streams.iter().map(|s| s.0).collect();
        assert!(lens.iter().max().unwrap() - lens.iter().min().unwrap() <= 1, "streams are balanced: {lens:?}");
        assert!(*lens.iter().max().unwrap() <= idx.header.max_stream_tokens);
    }
    // stream counts 1, 3, 8: all decode to the same bytes; decoding in groups gives the same result
    for n in [1usize, 3, 8] {
        let p = Params { max_streams: n, min_stream_tokens: 1, ..Default::default() };
        let (tnc, st) = compress(t.as_bytes(), &p, &mut prov);
        assert_eq!(st.max_streams, n);
        for g in [0usize, 1, 2, 5] {
            assert!(decompress(&tnc, &mut prov, g).unwrap() == t.as_bytes(), "streams {n} group {g}");
        }
    }
    // a multi-byte character must not be split by a block cut (no newline anywhere)
    let cjk = "你好世界".repeat(700);
    let p = Params { block_size: 1000, max_streams: 2, min_stream_tokens: 16, ..Default::default() };
    let (_, st) = roundtrip(cjk.as_bytes(), &p, &mut prov);
    assert_eq!(st.binary_bytes, 0, "no character was cut in half");
    // the stream cap forces more streams than requested
    let p = Params { max_streams: 1, stream_token_cap: 700, ..Default::default() };
    let (tnc, st) = roundtrip(t.as_bytes(), &p, &mut prov);
    assert!(st.max_streams > 1);
    let idx = pipeline::scan(&mut Cursor::new(&tnc), false).unwrap();
    assert!(idx.max_stream_tokens() <= 700 && idx.header.max_stream_tokens == 700);
}

#[test]
fn output_does_not_depend_on_batching() {
    let mut prov = provider!();
    let mut d = text(6000).into_bytes();
    d.extend(noise(500, 3));
    d.extend(text(3000).as_bytes());
    let p = Params { block_size: 4000, max_streams: 3, min_stream_tokens: 64, ..Default::default() };
    let (reference, _) = compress(&d, &p, &mut prov);
    for (batch, seqs, device_cdf) in [(1usize, 1usize, true), (7, 2, true), (1000, 8, true), (5, 8, false), (64, 1, false)] {
        let mut q = provider!();
        q.max_batch = batch;
        q.max_seqs = seqs;
        q.device_cdf = device_cdf;
        let (tnc, _) = compress(&d, &p, &mut q);
        assert!(tnc == reference, "compressed bytes differ for batch {batch}, device CDF {device_cdf}");
        assert!(decompress(&reference, &mut q, 0).unwrap() == d, "decode with {seqs} sequences, device CDF {device_cdf}");
    }
}

#[test]
fn adaptive_head_roundtrip() {
    let mut prov = provider!();
    let t = text(6000);
    let plain = Params { max_streams: 2, min_stream_tokens: 100, ..Default::default() };
    let head = Params { adaptive_head: Some(10), ..plain.clone() };
    let (a, _) = roundtrip(t.as_bytes(), &plain, &mut prov);
    let (b, _) = roundtrip(t.as_bytes(), &head, &mut prov);
    assert!(a != b, "the head must change the coded bytes");
    let (ha, _) = container::Header::decode(&a).unwrap();
    let (hb, _) = container::Header::decode(&b).unwrap();
    assert_eq!(ha.predictor_value(container::KEY_ADAPTIVE_HEAD), None);
    assert_eq!(hb.predictor_value(container::KEY_ADAPTIVE_HEAD), Some(10));
    // other learning rates and the int16 attention flag travel in the header too
    let p = Params { adaptive_head: Some(7), att16: true, ..plain };
    let (c, _) = roundtrip(t.as_bytes(), &p, &mut prov);
    let (hc, _) = container::Header::decode(&c).unwrap();
    assert_eq!((hc.predictor_value(container::KEY_ADAPTIVE_HEAD), hc.attention_bits), (Some(7), 16));
    assert!(prov.requests.last().unwrap().att16);
}

fn format_error(r: anyhow::Result<Vec<u8>>) -> FormatError {
    match r {
        Ok(_) => panic!("damage was not detected"),
        Err(e) => e.downcast::<FormatError>().expect("a FormatError"),
    }
}

#[test]
fn damage_is_reported_with_its_block() {
    let mut prov = provider!();
    let t = text(9000);
    let p = Params { block_size: 3000, max_streams: 2, min_stream_tokens: 50, ..Default::default() };
    let (tnc, _) = compress(t.as_bytes(), &p, &mut prov);
    let idx = pipeline::scan(&mut Cursor::new(&tnc), true).unwrap();
    assert!(idx.blocks.len() >= 3);

    // a flipped bit in the payload of block 1
    let mut bad = tnc.clone();
    let b1 = &idx.blocks[1];
    bad[b1.payload_pos as usize + 5] ^= 0x40;
    let e = format_error(decompress(&bad, &mut prov, 0));
    let msg = e.to_string();
    assert!(matches!(e, FormatError::Corrupt(_)) && msg.contains("block 1 ") && msg.contains("payload checksum"), "{msg}");
    assert!(msg.contains(&format!("{}..{}", b1.meta.original_offset, b1.meta.original_offset + b1.meta.original_len)), "{msg}");

    // the same damage with the payload checksum "repaired": caught by the block checksum
    let mut meta = b1.meta.clone();
    let pl = &bad[b1.payload_pos as usize..(b1.payload_pos + meta.payload_len()) as usize];
    meta.payload_xxh3 = container::xxh3(pl);
    let enc = meta.encode();
    let start = b1.payload_pos as usize - enc.len();
    bad[start..b1.payload_pos as usize].copy_from_slice(&enc);
    let msg = format_error(decompress(&bad, &mut prov, 0)).to_string();
    assert!(msg.contains("block 1 ") && (msg.contains("block checksum") || msg.contains("rebuild")), "{msg}");

    // truncation anywhere: an error that says "truncated", never a panic or silent success
    let mut cuts: Vec<usize> = (0..tnc.len()).step_by(97).collect();
    cuts.extend([tnc.len() - 1, tnc.len() - 8, tnc.len() - 30, idx.blocks[2].payload_pos as usize, idx.blocks[2].payload_pos as usize + 10]);
    for cut in cuts {
        let e = format_error(decompress(&tnc[..cut], &mut prov, 0));
        if cut == 0 {
            assert_eq!(e, FormatError::BadMagic);
        } else {
            assert!(matches!(e, FormatError::Truncated(_)), "cut at {cut}: {e}");
        }
    }
    let msg = format_error(decompress(&tnc[..idx.blocks[2].payload_pos as usize + 10], &mut prov, 0)).to_string();
    assert!(msg.contains("payload of block 2"), "{msg}");
    let msg = format_error(decompress(&tnc[..idx.blocks[2].payload_pos as usize - 3], &mut prov, 0)).to_string();
    assert!(msg.contains("metadata of block 2"), "{msg}");
    let msg = format_error(decompress(&tnc[..tnc.len() - 40], &mut prov, 0)).to_string();
    assert!(msg.contains("end record"), "{msg}");

    // any single flipped byte is detected
    for i in (0..tnc.len()).step_by(41) {
        let mut bad = tnc.clone();
        bad[i] ^= 0x01;
        assert!(decompress(&bad, &mut prov, 0).is_err(), "flip at {i} not detected");
    }
    // trailing garbage, wrong magic, a zip file
    let mut bad = tnc.clone();
    bad.extend(b"junk");
    assert!(decompress(&bad, &mut prov, 0).is_err());
    assert_eq!(format_error(decompress(b"PK\x03\x04 this is not a tnc file at all", &mut prov, 0)), FormatError::BadMagic);
    assert_eq!(format_error(decompress(t.as_bytes(), &mut prov, 0)), FormatError::BadMagic);

    // a newer format version / an unknown model
    let (mut h, hl) = container::Header::decode(&tnc).unwrap();
    h.format_version = 3;
    let mut newer = h.encode();
    newer.extend(&tnc[hl..]);
    assert_eq!(format_error(decompress(&newer, &mut prov, 0)), FormatError::UnsupportedVersion(3));
    h.format_version = 1;
    h.model.revision = "f".repeat(40);
    let mut other = h.encode();
    other.extend(&tnc[hl..]);
    let e = decompress(&other, &mut prov, 0).unwrap_err().to_string();
    assert!(e.contains("not available"), "{e}");
}

/// Which format version a file gets: version 1 for the frozen subset, the draft version 0
/// for draft-only settings or on request; and the rules only version 1 applies.
#[test]
fn format_version_per_file() {
    let mut prov = provider!();
    let d = text(3000).into_bytes();
    let plain = Params { block_size: 1 << 20, max_streams: 2, min_stream_tokens: 64, ..Default::default() };
    let version = |tnc: &[u8]| {
        let h = container::Header::decode(tnc).unwrap().0;
        (h.format_version, h.numerics)
    };
    let (v1, _) = roundtrip(&d, &plain, &mut prov);
    assert_eq!(version(&v1), (1, "numerics-1".to_string()));
    for p in [Params { att16: true, ..plain.clone() }, Params { adaptive_head: Some(10), ..plain.clone() }, Params { draft: true, ..plain.clone() }] {
        let (tnc, _) = roundtrip(&d, &p, &mut prov);
        assert_eq!(version(&tnc), (0, "numerics-1-draft".to_string()));
    }
    // the draft switch changes nothing but the two header fields
    let (draft, _) = compress(&d, &Params { draft: true, ..plain.clone() }, &mut prov);
    let (h1, l1) = container::Header::decode(&v1).unwrap();
    let (h0, l0) = container::Header::decode(&draft).unwrap();
    assert_eq!(container::Header { format_version: 1, numerics: "numerics-1".into(), ..h0 }, h1);
    assert_eq!(v1[l1..], draft[l0..]);
    // no window above 2048, in any version
    assert!(pipeline::compress(&mut &d[..], None, &mut Vec::new(), &Params { window: 4096, ..plain.clone() }, &mut prov, &Progress::new()).is_err());

    // A stream padded with zero bytes up to the metadata bound (3 * tokens + 8): the decoder
    // reads zeros past the end anyway, so the tokens are the same, but the padding is never
    // read. Version 1 refuses it, the draft reader accepts it.
    let pad = |tnc: &[u8]| -> Vec<u8> {
        let idx = pipeline::scan(&mut Cursor::new(tnc), true).unwrap();
        assert_eq!(idx.blocks.len(), 1);
        let b = &idx.blocks[0];
        let mut meta = b.meta.clone();
        let old = tnc[b.payload_pos as usize..(b.payload_pos + meta.payload_len()) as usize].to_vec();
        let (t, l) = meta.streams[0];
        let start = meta.blob_stored_len as usize;
        let mut payload = old[..start + l as usize].to_vec();
        payload.resize(start + (3 * t + 8) as usize, 0);
        payload.extend_from_slice(&old[start + l as usize..]);
        meta.streams[0].1 = 3 * t + 8;
        meta.payload_xxh3 = container::xxh3(&payload);
        let enc = meta.encode();
        let mstart = b.payload_pos as usize - b.meta.encode().len();
        let mut out = tnc[..mstart].to_vec();
        out.extend(enc);
        out.extend(payload);
        out.extend(&tnc[(b.payload_pos + b.meta.payload_len()) as usize..]);
        out
    };
    let e = decompress(&pad(&v1), &mut prov, 0).unwrap_err().to_string();
    assert!(e.contains("stream 0 has bytes after its last symbol"), "{e}");
    assert!(decompress(&pad(&draft), &mut prov, 0).unwrap() == d);
}

#[test]
fn compression_is_deterministic_and_streamed() {
    let mut prov = provider!();
    let d = text(5000).into_bytes();
    let p = Params { block_size: 2048, max_streams: 2, min_stream_tokens: 64, ..Default::default() };
    let (a, _) = compress(&d, &p, &mut prov);
    let (b, _) = compress(&d, &p, &mut prov);
    assert!(a == b);
    // unknown input length (a pipe): same blocks and payloads, only header bounds may differ
    struct OneByte<'a>(&'a [u8]);
    impl std::io::Read for OneByte<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.len().min(1).min(buf.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }
    let mut out = Vec::new();
    pipeline::compress(&mut OneByte(&d), None, &mut out, &p, &mut prov, &Progress::new()).unwrap();
    assert!(decompress(&out, &mut prov, 0).unwrap() == d);
    let ia = pipeline::scan(&mut Cursor::new(&a), true).unwrap();
    let ib = pipeline::scan(&mut Cursor::new(&out), true).unwrap();
    assert_eq!(ia.blocks.len(), ib.blocks.len());
    for (x, y) in ia.blocks.iter().zip(&ib.blocks) {
        assert_eq!(x.meta, y.meta);
    }
}

/// The library API a GUI uses: file helpers, phases, totals, time split, cancellation
/// that leaves nothing behind.
#[test]
fn progress_phases_timing_and_cancellation() {
    use std::sync::{Arc, Mutex};
    use tn_codec::{files, is_cancelled, Phase};
    let mut prov = provider!();
    let dir = std::env::temp_dir().join(format!("tn-codec-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.txt");
    let tnc = dir.join("in.txt.tnc");
    let back = dir.join("back.txt");
    let part = |p: &std::path::Path| PathBuf::from(format!("{}.part", p.display()));
    let data = text(30_000);
    std::fs::write(&input, &data).unwrap();
    let p = Params { block_size: 8000, max_streams: 2, min_stream_tokens: 16, ..Default::default() };

    // a complete run: phases in order, totals, buckets
    let prog = Arc::new(Progress::new());
    let seen: Arc<Mutex<Vec<Phase>>> = Arc::new(Mutex::new(Vec::new()));
    let seen2 = seen.clone();
    prog.set_callback(move |s| {
        let mut v = seen2.lock().unwrap();
        if v.last() != Some(&s.phase) {
            v.push(s.phase);
        }
    });
    let st = files::compress_file(&input, &tnc, false, &p, &mut prov, &prog).unwrap();
    assert!(tnc.exists() && !part(&tnc).exists());
    let s = prog.snapshot();
    assert_eq!(s.phase, Phase::Done);
    assert_eq!((s.done_bytes, s.total_bytes), (30_000, 30_000));
    assert_eq!((s.tokens, s.total_tokens), (st.tokens, st.tokens));
    assert_eq!(s.blocks, st.blocks);
    assert!(s.steps > 0 && s.model_ns > 0 && s.coder_ns > 0 && s.host_ns > 0, "{s:?}");
    let phases = seen.lock().unwrap().clone();
    assert_eq!(phases.first(), Some(&Phase::LoadingModel));
    assert!(phases.contains(&Phase::Compressing) && phases.contains(&Phase::Verifying));
    assert_eq!(phases.last(), Some(&Phase::Done));
    // an existing output is not replaced without `overwrite`
    assert!(files::compress_file(&input, &tnc, false, &p, &mut prov, &Progress::new()).is_err());

    let prog = Progress::new();
    let ds = files::decompress_file(&tnc, &back, false, &DecodeOptions::default(), &mut prov, &prog).unwrap();
    assert_eq!(std::fs::read(&back).unwrap(), data.as_bytes());
    let s = prog.snapshot();
    assert_eq!((s.phase, s.done_bytes, s.tokens, s.total_tokens, s.blocks, s.total_blocks), (Phase::Done, 30_000, ds.tokens, ds.tokens, ds.blocks, ds.blocks));
    assert!(s.steps > 0 && s.model_ns > 0 && s.coder_ns > 0);

    // cancel compression after a few model steps: error `Cancelled`, no output, no .part
    let out2 = dir.join("cancelled.tnc");
    let prog = Arc::new(Progress::new());
    let p2 = prog.clone();
    prog.set_callback(move |s| {
        if s.steps >= 3 {
            p2.cancel();
        }
    });
    let e = files::compress_file(&input, &out2, false, &p, &mut prov, &prog).unwrap_err();
    assert!(is_cancelled(&e), "{e:#}");
    assert!(!out2.exists() && !part(&out2).exists());
    let s = prog.snapshot();
    assert!(s.cancel_requested && s.steps <= 4 && s.phase != Phase::Done, "{s:?}");

    // cancel decompression: an existing output file is left untouched
    std::fs::write(&back, b"keep me").unwrap();
    let prog = Arc::new(Progress::new());
    let p2 = prog.clone();
    prog.set_callback(move |s| {
        if s.steps >= 5 {
            p2.cancel();
        }
    });
    let e = files::decompress_file(&tnc, &back, true, &DecodeOptions::default(), &mut prov, &prog).unwrap_err();
    assert!(is_cancelled(&e), "{e:#}");
    assert_eq!(std::fs::read(&back).unwrap(), b"keep me");
    assert!(!part(&back).exists());
    assert!(prog.snapshot().steps <= 6);
    // cancelled before the start
    let prog = Progress::new();
    prog.cancel();
    assert!(is_cancelled(&files::compress_file(&input, &out2, false, &p, &mut prov, &prog).unwrap_err()));
    assert!(!out2.exists() && !part(&out2).exists());
    // the provider still works after cancelled runs
    let st2 = files::compress_file(&input, &out2, false, &p, &mut prov, &Progress::new()).unwrap();
    assert_eq!(st2.compressed, st.compressed);
    assert_eq!(std::fs::read(&out2).unwrap(), std::fs::read(&tnc).unwrap());
    // a file that is not a container: the output path is not touched
    let e = files::decompress_file(&input, &back, true, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert!(matches!(e.downcast_ref::<FormatError>(), Some(FormatError::BadMagic)));
    assert_eq!(std::fs::read(&back).unwrap(), b"keep me");
    let idx = files::inspect_file(&tnc, true).unwrap();
    assert_eq!(idx.trailer.original_size, 30_000);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Archives: folders and several files in one container, extraction rules.
#[test]
fn archive_roundtrip_and_extraction_safety() {
    use tn_codec::archive::{link_target_is_safe, windows_name_problem, ArchiveSink, ExtractOptions};
    use tn_codec::container::{path_problem, validate_entries, Entry, EntryKind, CONTENT_ARCHIVE};
    use tn_codec::files;
    let mut prov = provider!();
    let base = std::env::temp_dir().join(format!("tn-codec-archive-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let src = base.join("proj");
    std::fs::create_dir_all(src.join("docs/empty-dir")).unwrap();
    std::fs::create_dir_all(src.join("src")).unwrap();
    let t = text(6000);
    let files_in: Vec<(&str, Vec<u8>)> = vec![
        ("README.md", t[..1500].as_bytes().to_vec()),
        ("docs/guide.md", t[1500..4000].as_bytes().to_vec()),
        ("docs/notes.txt", t[4000..4300].as_bytes().to_vec()),
        ("src/a.txt", t[4300..5200].as_bytes().to_vec()),
        ("src/b.txt", t[5200..].as_bytes().to_vec()),
        ("src/data.bin", noise(3000, 9)),
        ("src/empty.txt", Vec::new()),
        ("tiny", b"x".to_vec()),
    ];
    for (name, data) in &files_in {
        std::fs::write(src.join(name), data).unwrap();
    }
    let old = std::time::UNIX_EPOCH + std::time::Duration::new(1_000_000_000, 123_000_000);
    std::fs::File::options().write(true).open(src.join("README.md")).unwrap().set_modified(old).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(src.join("src/a.txt"), std::fs::Permissions::from_mode(0o640)).unwrap();
        std::os::unix::fs::symlink("docs/guide.md", src.join("guide-link")).unwrap();
        std::os::unix::fs::symlink("../../../outside", src.join("src/escape")).unwrap();
    }
    let single = base.join("single.txt");
    std::fs::write(&single, &t[..800]).unwrap();

    let p = Params { block_size: 2500, max_streams: 2, min_stream_tokens: 16, ..Default::default() };
    let tnc = base.join("proj.tnc");
    let (st, skipped) = files::compress_paths(&[src.clone(), single.clone()], &tnc, false, &p, &mut prov, &Progress::new()).unwrap();
    assert!(skipped.is_empty(), "{skipped:?}");
    assert_eq!(st.original, 6000 + 3000 + 1 + 800);
    assert!(st.blocks >= 4, "small files must share blocks: {st:?}");
    assert!(st.text_bytes >= 6500 && st.binary_bytes >= 2900, "{st:?}");

    // the table: readable without the model, complete, ordered
    let (h, tr) = files::read_ends(&tnc).unwrap();
    assert_eq!(h.content_kind, CONTENT_ARCHIVE);
    let entries = tr.entries.unwrap();
    let paths: Vec<&str> = entries.iter().map(|e| e.path.as_str()).collect();
    for want in ["proj", "proj/docs", "proj/docs/empty-dir", "proj/src", "proj/README.md", "proj/src/empty.txt", "proj/tiny", "single.txt"] {
        assert!(paths.contains(&want), "{want} missing in {paths:?}");
    }
    let pos = |p: &str| paths.iter().position(|x| *x == p).unwrap();
    assert!(pos("proj/docs") < pos("proj/docs/guide.md"));
    assert!(pos("proj/src/a.txt") + 1 == pos("proj/src/b.txt"), "files of one extension are neighbours: {paths:?}");
    assert_eq!(entries[pos("proj/README.md")].mtime, Some((1_000_000_000, 123_000_000)));

    // a single-file call on an archive is refused; extraction recreates everything
    let e = files::decompress_file(&tnc, &base.join("x"), false, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert!(format!("{e:#}").contains("is an archive"));
    let dest = base.join("out");
    let (ds, rep) = files::extract_archive(&tnc, &dest, ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!(ds.original, st.original);
    assert_eq!(rep.files, 9);
    assert_eq!(rep.dirs, 4);
    for (name, data) in &files_in {
        assert_eq!(&std::fs::read(dest.join("proj").join(name)).unwrap(), data, "{name}");
    }
    assert_eq!(std::fs::read(dest.join("single.txt")).unwrap(), t[..800].as_bytes());
    assert!(dest.join("proj/docs/empty-dir").is_dir());
    assert_eq!(std::fs::metadata(dest.join("proj/README.md")).unwrap().modified().unwrap(), old);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(dest.join("proj/src/a.txt")).unwrap().permissions().mode() & 0o777, 0o640);
        assert_eq!(std::fs::read_link(dest.join("proj/guide-link")).unwrap(), PathBuf::from("docs/guide.md"));
        assert_eq!(rep.links, 1);
        assert!(std::fs::symlink_metadata(dest.join("proj/src/escape")).is_err(), "a link that leaves the archive is not created");
        assert!(rep.skipped.iter().any(|s| s.contains("proj/src/escape")), "{:?}", rep.skipped);
    }
    // nothing is overwritten without `overwrite`, and a refused run changes nothing
    let e = files::extract_archive(&tnc, &dest, ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert!(format!("{e:#}").contains("exists"), "{e:#}");
    std::fs::write(dest.join("proj/tiny"), b"changed").unwrap();
    files::extract_archive(&tnc, &dest, ExtractOptions { overwrite: true, ..Default::default() }, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!(std::fs::read(dest.join("proj/tiny")).unwrap(), b"x");

    // cancellation removes what the run created
    let dest2 = base.join("out2");
    let prog = std::sync::Arc::new(Progress::new());
    let p2 = prog.clone();
    prog.set_callback(move |s| {
        if s.blocks >= 2 {
            p2.cancel();
        }
    });
    let e = files::extract_archive(&tnc, &dest2, ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &prog).unwrap_err();
    assert!(tn_codec::is_cancelled(&e), "{e:#}");
    assert!(!dest2.join("proj").exists(), "a cancelled extraction leaves no files behind");

    // a single file still makes a single-file container of the same size as before
    let one = base.join("one.tnc");
    let (s1, _) = files::compress_paths(&[single.clone()], &one, false, &p, &mut prov, &Progress::new()).unwrap();
    let plain = compress(&std::fs::read(&single).unwrap(), &p, &mut prov).0;
    assert_eq!(std::fs::read(&one).unwrap(), plain);
    assert_eq!(s1.entries, 0);

    // ---- rules on paths, tables and targets
    for bad in ["", "/abs", "a//b", "a/../b", "..", "./a", "a/", "a\0b"] {
        assert!(path_problem(bad).is_some(), "{bad:?} must be refused");
    }
    assert!(path_problem("a/b c/d.txt").is_none() && path_problem("\u{e9}t\u{e9}/\u{65e5}\u{672c}").is_none());
    let f = |p: &str, size| Entry { kind: EntryKind::File, path: p.into(), size, ..Default::default() };
    let d = |p: &str| Entry { kind: EntryKind::Dir, path: p.into(), ..Default::default() };
    assert!(validate_entries(&[d("a"), f("a/x", 3), f("b", 2)], 5).is_ok());
    assert!(validate_entries(&[f("a/x", 3), f("a/x", 2)], 5).is_err(), "duplicate");
    assert!(validate_entries(&[f("a/x", 3), d("a")], 3).is_err(), "directory after its contents");
    assert!(validate_entries(&[f("a", 3), f("a/x", 2)], 5).is_err(), "file used as a directory");
    assert!(validate_entries(&[f("a", 3)], 4).is_err(), "sizes must add up");
    assert!(validate_entries(&[f("../evil", 1)], 1).is_err());
    assert!(link_target_is_safe("a/b/link", "../c") && link_target_is_safe("link", "x/y"));
    assert!(!link_target_is_safe("a/link", "../../etc/passwd") && !link_target_is_safe("link", "/etc/passwd") && !link_target_is_safe("link", ".."));
    for bad in ["CON", "nul.txt", "COM1", "a:b", "what?", "dot.", "space "] {
        assert!(windows_name_problem(bad).is_some(), "{bad}");
    }
    assert!(windows_name_problem("normal-name.txt").is_none() && windows_name_problem("COM0").is_none() && windows_name_problem("console").is_none());

    // ---- a hostile table: the sink never leaves the destination
    let jail = base.join("jail");
    assert!(ArchiveSink::new(&jail, vec![f("../escape.txt", 1)], ExtractOptions::default()).is_err());
    assert!(ArchiveSink::new(&jail, vec![f("/tmp/abs.txt", 1)], ExtractOptions::default()).is_err());
    #[cfg(unix)]
    {
        use std::io::Write;
        // a directory of the destination replaced by a link to the outside
        let outside = base.join("outside-dir");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&jail).unwrap();
        std::os::unix::fs::symlink(&outside, jail.join("sub")).unwrap();
        let mut sink = ArchiveSink::new(&jail, vec![f("sub/owned.txt", 4)], ExtractOptions { overwrite: true, ..Default::default() }).unwrap();
        let err = sink.write_all(b"data").unwrap_err();
        assert!(err.to_string().contains("refusing to extract through"), "{err}");
        drop(sink);
        assert!(!outside.join("owned.txt").exists());
        // a file target that is itself a link is replaced, not followed
        std::fs::write(outside.join("victim"), b"safe").unwrap();
        std::os::unix::fs::symlink(outside.join("victim"), jail.join("f.txt")).unwrap();
        let mut e = f("f.txt", 3);
        e.xxh3 = container::xxh3(b"new");
        let mut sink = ArchiveSink::new(&jail, vec![e], ExtractOptions { overwrite: true, ..Default::default() }).unwrap();
        sink.write_all(b"new").unwrap();
        sink.finish().unwrap();
        assert_eq!(std::fs::read(outside.join("victim")).unwrap(), b"safe");
        assert_eq!(std::fs::read(jail.join("f.txt")).unwrap(), b"new");
        assert!(!std::fs::symlink_metadata(jail.join("f.txt")).unwrap().file_type().is_symlink());
    }
    // a wrong per-file checksum is reported with the file's name and nothing stays
    let jail2 = base.join("jail2");
    let mut sink = ArchiveSink::new(&jail2, vec![f("good.txt", 2)], ExtractOptions::default()).unwrap();
    let err = std::io::Write::write_all(&mut sink, b"zz").unwrap_err();
    assert!(err.to_string().contains("good.txt") && err.to_string().contains("checksum"), "{err}");
    drop(sink);
    assert!(!jail2.join("good.txt").exists());
    std::fs::remove_dir_all(&base).unwrap();
}

/// What a front end relies on: errors as values, the current file of an archive in the
/// progress snapshots, the read-back check before the output is kept, and `probe`.
#[test]
fn front_end_api_typed_errors_entries_verify_probe() {
    use std::sync::{Arc, Mutex};
    use tn_codec::archive::ExtractOptions;
    use tn_codec::files::{self, WriteOptions};
    use tn_codec::CodecError;
    let part = |p: &PathBuf| PathBuf::from(format!("{}.part", p.display()));
    let mut prov = provider!();
    let base = std::env::temp_dir().join(format!("tn-codec-frontend-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let src = base.join("docs");
    std::fs::create_dir_all(&src).unwrap();
    let t = text(9000);
    std::fs::write(src.join("a.txt"), &t[..3000]).unwrap();
    std::fs::write(src.join("b.txt"), &t[3000..6000]).unwrap();
    std::fs::write(src.join("c.txt"), &t[6000..]).unwrap();
    std::fs::write(src.join("empty.txt"), b"").unwrap();
    std::fs::write(src.join("z.bin"), noise(2000, 5)).unwrap();
    let p = Params { block_size: 2000, max_streams: 2, min_stream_tokens: 16, ..Default::default() };

    // probe: text and other data without compressing; random bytes are "dense"
    let pr = files::probe(std::slice::from_ref(&src)).unwrap();
    assert_eq!((pr.files, pr.total_bytes, pr.sampled_bytes), (5, 11_000, 11_000));
    assert_eq!((pr.text_bytes, pr.other_bytes, pr.dense_bytes), (9000, 2000, 2000), "{pr:?}");

    // compress with the read-back check: the snapshots name every file, in both passes
    let tnc = base.join("docs.tnc");
    let prog = Arc::new(Progress::new());
    let seen: Arc<Mutex<Vec<(u64, u64, u64, String)>>> = Arc::default();
    let s2 = seen.clone();
    prog.set_callback(move |s| {
        let mut v = s2.lock().unwrap();
        let item = (s.pass, s.entry_index, s.entry_count, s.entry_path.clone());
        if v.last() != Some(&item) {
            v.push(item);
        }
    });
    let w = WriteOptions { overwrite: false, verify: true, ..Default::default() };
    let (st, _) = files::compress_paths_with(std::slice::from_ref(&src), &tnc, w, &p, &mut prov, &prog).unwrap();
    assert_eq!(st.original, 11_000);
    assert!(tnc.exists() && !part(&tnc).exists());
    let seen = seen.lock().unwrap().clone();
    for pass in [0, 1] {
        let names: Vec<&str> = seen.iter().filter(|x| x.0 == pass).map(|x| x.3.as_str()).collect();
        assert!(names.iter().all(|n| n.starts_with("docs/")), "{names:?}");
        for f in ["docs/z.bin", "docs/a.txt", "docs/b.txt", "docs/c.txt"] {
            assert!(names.contains(&f), "pass {pass}: {f} never shown in {names:?}");
        }
        assert!(!names.contains(&"docs/empty.txt"), "an empty file is never the current one");
    }
    assert!(seen.iter().all(|x| x.2 == 5 && x.1 < 5), "{seen:?}");
    let snap = prog.snapshot();
    assert_eq!((snap.pass, snap.done_bytes, snap.total_bytes), (1, 11_000, 11_000));
    // reset: the same object follows another run
    prog.cancel();
    prog.reset();
    let z = prog.snapshot();
    assert!(!z.cancel_requested && z.done_bytes == 0 && z.entry_count == 0 && z.pass == 0 && z.model_ns == 0);

    // no_metadata: the archive depends only on names and contents, not on times or
    // permission bits, and it is not the archive that stores them
    let plain = WriteOptions { overwrite: true, no_metadata: true, ..Default::default() };
    let (m1, m2) = (base.join("m1.tnc"), base.join("m2.tnc"));
    files::compress_paths_with(std::slice::from_ref(&src), &m1, plain, &p, &mut prov, &Progress::new()).unwrap();
    let old = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_234_567_890);
    std::fs::File::options().write(true).open(src.join("b.txt")).unwrap().set_modified(old).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(src.join("c.txt"), std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    files::compress_paths_with(std::slice::from_ref(&src), &m2, plain, &p, &mut prov, &Progress::new()).unwrap();
    let (b1, b2) = (std::fs::read(&m1).unwrap(), std::fs::read(&m2).unwrap());
    assert!(b1 == b2, "an archive without metadata must not change with times or modes");
    let kept = std::fs::read(&tnc).unwrap();
    assert!(b1.len() < kept.len() && b1 != kept, "the default archive stores times and modes");
    let idx = files::inspect_file(&m1, false).unwrap();
    assert!(idx.trailer.entries.as_ref().unwrap().iter().all(|e| e.mtime.is_none() && e.unix_mode.is_none() && e.win_attr.is_none()));
    // the CREATOR default is the library's own name, whoever calls it
    assert_eq!(idx.header.creator.as_deref(), Some(tn_codec::CREATOR));
    assert_eq!(Params::default().creator.as_deref(), Some(tn_codec::CREATOR));

    // a single file: verified too, no entries
    let one = base.join("a.tnc");
    files::compress_file_with(&src.join("a.txt"), &one, w, &p, &mut prov, &prog).unwrap();
    assert_eq!(prog.snapshot().entry_count, 0);

    // errors are values
    let e = files::compress_paths_with(std::slice::from_ref(&src), &tnc, w, &p, &mut prov, &Progress::new()).unwrap_err();
    assert_eq!(CodecError::of(&e), Some(&CodecError::OutputExists { path: tnc.clone() }));
    assert!(!format!("{e:#}").contains("--"), "no command-line wording in library messages: {e:#}");
    let e = files::compress_paths(&[src.clone(), base.join("other/../docs")], &base.join("dup.tnc"), false, &p, &mut prov, &Progress::new()).unwrap_err();
    assert_eq!(CodecError::of(&e), Some(&CodecError::DuplicateInput { name: "docs".into() }));
    assert!(!base.join("dup.tnc").exists() && !part(&base.join("dup.tnc")).exists());
    let e = files::compress_paths(&[], &base.join("none.tnc"), false, &p, &mut prov, &Progress::new()).unwrap_err();
    assert_eq!(CodecError::of(&e), Some(&CodecError::NoInput));
    let e = files::decompress_file(&tnc, &base.join("x"), false, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert_eq!(CodecError::of(&e), Some(&CodecError::IsArchive { path: tnc.clone() }));
    let e = files::extract_archive(&one, &base.join("y"), ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert_eq!(CodecError::of(&e), Some(&CodecError::NotArchive { path: one.clone() }));
    let dest = base.join("out");
    let prog = Progress::new();
    files::extract_archive(&tnc, &dest, ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &prog).unwrap();
    assert_eq!((prog.snapshot().entry_count, prog.snapshot().entry_path.as_str()), (5, "docs/c.txt"));
    let e = files::extract_archive(&tnc, &dest, ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert!(matches!(CodecError::of(&e), Some(CodecError::OutputExists { path }) if path.starts_with(&dest)), "{e:#}");
    // a link in the way is named
    #[cfg(unix)]
    {
        let jail = base.join("jail");
        std::fs::create_dir_all(&jail).unwrap();
        std::os::unix::fs::symlink(&base, jail.join("docs")).unwrap();
        let e = files::extract_archive(&tnc, &jail, ExtractOptions { overwrite: true, ..Default::default() }, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
        assert_eq!(CodecError::of(&e), Some(&CodecError::BlockedPath { path: jail.join("docs") }), "{e:#}");
    }
    std::fs::remove_dir_all(&base).unwrap();
}

/// Part of an archive: only the blocks that hold the chosen files are decoded, paths are
/// re-rooted below the folder being looked at, "keep both" renames instead of refusing, and
/// `test_file` decodes everything without writing.
#[test]
fn selected_entries_keep_both_and_test() {
    use tn_codec::archive::{blocks_for, free_name, select_entries, ExtractOptions, RangeFilter};
    use tn_codec::container::{Entry, EntryKind};
    use tn_codec::files::{self, WriteOptions};
    let mut prov = provider!();
    let base = std::env::temp_dir().join(format!("tn-codec-select-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let src = base.join("lib");
    std::fs::create_dir_all(src.join("sub/deeper")).unwrap();
    let t = text(12_000);
    let data: Vec<(&str, Vec<u8>)> = vec![
        ("a.txt", t[..3000].as_bytes().to_vec()),
        ("b.txt", t[3000..6000].as_bytes().to_vec()),
        ("c.txt", t[6000..9000].as_bytes().to_vec()),
        ("sub/d.txt", t[9000..11_000].as_bytes().to_vec()),
        ("sub/deeper/f.txt", t[11_000..].as_bytes().to_vec()),
        ("sub/e.bin", noise(2500, 3)),
        ("empty.txt", Vec::new()),
    ];
    for (n, d) in &data {
        std::fs::write(src.join(n), d).unwrap();
    }
    let p = Params { block_size: 2000, max_streams: 2, min_stream_tokens: 16, ..Default::default() };
    let tnc = base.join("lib.tnc");
    let w = WriteOptions { no_metadata: true, ..Default::default() };
    files::compress_paths_with(std::slice::from_ref(&src), &tnc, w, &p, &mut prov, &Progress::new()).unwrap();
    let idx = files::inspect_file(&tnc, false).unwrap();
    let total_blocks = idx.blocks.len() as u64;
    assert!(total_blocks >= 7, "{total_blocks}");
    let read = |p: PathBuf| std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let names = |dir: &std::path::Path| {
        let mut v: Vec<String> = Vec::new();
        fn walk(d: &std::path::Path, root: &std::path::Path, v: &mut Vec<String>) {
            for e in std::fs::read_dir(d).unwrap() {
                let p = e.unwrap().path();
                v.push(p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/"));
                if p.is_dir() {
                    walk(&p, root, v);
                }
            }
        }
        walk(dir, dir, &mut v);
        v.sort();
        v
    };

    // one file from the top: only its blocks are decoded
    let d1 = base.join("one");
    let prog = Progress::new();
    let (st, rep) = files::extract_archive_selected(&tnc, &d1, &["lib/b.txt".to_string()], "", ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &prog).unwrap();
    assert_eq!(read(d1.join("lib/b.txt")), data[1].1);
    assert_eq!(names(&d1), ["lib", "lib/b.txt"]);
    assert_eq!(rep.files, 1);
    assert!(st.blocks >= 2 && st.blocks <= 3, "3000 bytes span 2 or 3 blocks of 2000, not {} of {total_blocks}", st.blocks);
    assert_eq!(st.original, prog.snapshot().total_bytes);
    assert!(st.original < 7000, "{}", st.original);
    assert_eq!(prog.snapshot().entry_path, "lib/b.txt");

    // a folder chosen inside the folder "lib": paths lose the "lib/" prefix
    let d2 = base.join("two");
    files::extract_archive_selected(&tnc, &d2, &["lib/sub".to_string()], "lib", ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!(names(&d2), ["sub", "sub/d.txt", "sub/deeper", "sub/deeper/f.txt", "sub/e.bin"]);
    assert_eq!(read(d2.join("sub/e.bin")), data[5].1);
    assert_eq!(read(d2.join("sub/deeper/f.txt")), data[4].1);

    // everything below a folder, and two names at once
    let d3 = base.join("three");
    files::extract_archive_selected(&tnc, &d3, &[], "lib/sub", ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!(names(&d3), ["d.txt", "deeper", "deeper/f.txt", "e.bin"]);
    let d4 = base.join("four");
    files::extract_archive_selected(&tnc, &d4, &["lib/empty.txt".to_string(), "lib/c.txt".to_string()], "lib", ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!(names(&d4), ["c.txt", "empty.txt"]);
    assert_eq!(read(d4.join("c.txt")), data[2].1);
    // only an empty file: no block at all, no model needed
    let d5 = base.join("five");
    let (st, _) = files::extract_archive_selected(&tnc, &d5, &["lib/empty.txt".to_string()], "lib", ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!((st.blocks, st.original, st.engine.is_none()), (0, 0, true));
    assert_eq!(read(d5.join("empty.txt")), b"");
    // nothing matches
    let e = files::extract_archive_selected(&tnc, &base.join("six"), &["lib/nope".to_string()], "", ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert!(format!("{e:#}").contains("matches"), "{e:#}");
    assert!(!base.join("six").exists());

    // the same file again: refused by default, kept both with `rename_existing`
    let e = files::extract_archive_selected(&tnc, &d1, &["lib/b.txt".to_string()], "", ExtractOptions::default(), &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert!(format!("{e:#}").contains("exists"), "{e:#}");
    std::fs::write(d1.join("lib/b.txt"), b"mine").unwrap();
    let keep = ExtractOptions { rename_existing: true, ..Default::default() };
    let (_, rep) = files::extract_archive_selected(&tnc, &d1, &["lib/b.txt".to_string()], "", keep, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!(read(d1.join("lib/b.txt")), b"mine", "the existing file is left alone");
    assert_eq!(read(d1.join("lib/b (2).txt")), data[1].1);
    assert_eq!(rep.renamed, vec![("lib/b.txt".to_string(), d1.join("lib/b (2).txt"))]);
    // whole archive with rename: every clash gets a new name, nothing is replaced
    let (_, rep) = files::extract_archive(&tnc, &d2, keep, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert!(rep.renamed.is_empty(), "d2 holds 'sub', not 'lib': {:?}", rep.renamed);
    let (_, rep) = files::extract_archive(&tnc, &d2, keep, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!(rep.renamed.len(), 7, "{:?}", rep.renamed);
    assert_eq!(read(d2.join("lib/sub/e (2).bin")), data[5].1);
    assert_eq!(free_name(&d2.join("lib/.hidden"), &|_| false), d2.join("lib/.hidden"));
    std::fs::write(d2.join("lib/.hidden"), b"").unwrap();
    assert_eq!(free_name(&d2.join("lib/.hidden"), &|_| false), d2.join("lib/.hidden (2)"));
    assert_eq!(free_name(&d2.join("lib/a.txt"), &|p| p.ends_with("a (2).txt")), d2.join("lib/a (3).txt"));

    // test: decodes everything, writes nothing; damage is found
    let st = files::test_file(&tnc, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap();
    assert_eq!((st.blocks, st.original), (total_blocks, 12_000 + 2500));
    let single = base.join("a.txt.tnc");
    files::compress_file(&src.join("a.txt"), &single, false, &p, &mut prov, &Progress::new()).unwrap();
    assert_eq!(files::test_file(&single, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap().original, 3000);
    let mut bytes = std::fs::read(&tnc).unwrap();
    let at = idx.blocks[1].payload_pos as usize + 3;
    bytes[at] ^= 0x40;
    let broken = base.join("broken.tnc");
    std::fs::write(&broken, &bytes).unwrap();
    let e = files::test_file(&broken, &DecodeOptions::default(), &mut prov, &Progress::new()).unwrap_err();
    assert!(format!("{e:#}").contains("block 1"), "{e:#}");

    // the pieces on their own
    let f = |p: &str, size| Entry { kind: EntryKind::File, path: p.into(), size, ..Default::default() };
    let d = |p: &str| Entry { kind: EntryKind::Dir, path: p.into(), ..Default::default() };
    let table = vec![d("x"), f("x/a", 5), f("x/y/b", 0), f("x/y/c", 7), f("z", 3)];
    let s = select_entries(&table, &["x/y".into()], "x").unwrap();
    assert_eq!(s.entries.iter().map(|e| e.path.as_str()).collect::<Vec<_>>(), ["y/b", "y/c"]);
    assert_eq!(s.ranges, vec![5..12]);
    let s = select_entries(&table, &[], "").unwrap();
    assert_eq!((s.entries.len(), s.ranges.clone()), (5, vec![0..5, 5..12, 12..15]));
    assert_eq!(select_entries(&table, &["x".into()], "x").unwrap().entries.len(), 3, "the base folder means what is inside it, not itself");
    assert!(select_entries(&table, &["xa".into()], "").is_err(), "a prefix of a name is not a folder");
    assert_eq!(blocks_for(&[(0, 4), (4, 4), (8, 4), (12, 3)], &[5..9]), [false, true, true, false]);
    let mut got = Vec::new();
    {
        let mut rf = RangeFilter::new(&mut got, vec![0..10, 20..30], vec![5..8, 22..25, 28..40]);
        use std::io::Write;
        let stream: Vec<u8> = (0..10u8).chain(20..30u8).collect();
        rf.write_all(&stream[..7]).unwrap();
        rf.write_all(&stream[7..]).unwrap();
        assert!(rf.write_all(b"!").is_err(), "more than the blocks hold");
    }
    assert_eq!(got, [5, 6, 7, 22, 23, 24, 28, 29]);
    std::fs::remove_dir_all(&base).unwrap();
}
