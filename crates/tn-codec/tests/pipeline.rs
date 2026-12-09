//! End-to-end tests of the pipeline and the container around a fake model
//! (`tn_codec::mock`), with the real tokenizer. Needs `tokenizer.json`:
//! set TURBONACRITH_MODEL_DIR (the tests are skipped with a note otherwise).

use std::io::Cursor;
use std::path::PathBuf;
use tn_codec::container::{self, FormatError};
use tn_codec::mock::MockProvider;
use tn_codec::pipeline::{self, DecodeOptions, Params};
use tn_codec::Progress;

fn tokenizer_path() -> Option<PathBuf> {
    let dir = std::env::var_os("TURBONACRITH_MODEL_DIR")?;
    let p = PathBuf::from(dir).join("tokenizer.json");
    p.exists().then_some(p)
}

macro_rules! provider {
    () => {
        match tokenizer_path() {
            Some(p) => MockProvider::new(&p),
            None => {
                eprintln!("SKIPPED: set TURBONACRITH_MODEL_DIR to a folder with tokenizer.json");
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
    h.format_version = 0;
    h.model.revision = "f".repeat(40);
    let mut other = h.encode();
    other.extend(&tnc[hl..]);
    let e = decompress(&other, &mut prov, 0).unwrap_err().to_string();
    assert!(e.contains("not available"), "{e}");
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
