//! Hand-built golden files of format version 1 (tests/golden/v1): files that the reference
//! writer does not make but a reader of version 1 must read, built here field by field. They
//! hold no text tokens, so no model is needed.
//!
//! - `archive-meta.tnc`: an archive with modification times (one before 1970), Unix modes,
//!   Windows attributes, an empty folder, an empty file and a symbolic link.
//! - `extensions.tnc`: a single file with an unknown optional section in the header and in
//!   the end record, and an optional section in the block metadata extension.
//!
//! The test builds both files again and compares them with the committed bytes, then reads
//! them with the real reader. `TN_WRITE_GOLDEN=1 cargo test -p tn-codec --test golden_v1`
//! writes them (and their `.orig` contents) instead; that is done once, when they are made.
//!
//! It also has the negative cases at the level of whole files: bytes after a Brotli stream,
//! refused in version 1 and accepted in the draft version 0.

use anyhow::{bail, Result};
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use tn_codec::container::{self, BlockMeta, Entry, EntryKind, Header, ModelId, Section, Segment, Trailer};
use tn_codec::pipeline::{self, DecodeOptions, Engine, EngineReq, ModelInfo, ModelProvider};
use tn_codec::tokens::TextTokenizer;
use tn_codec::Progress;

fn golden_v1() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/v1")
}

fn unhex32(s: &str) -> [u8; 32] {
    let mut o = [0u8; 32];
    for (i, b) in o.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
    }
    o
}

/// A header of format version 1 naming the model of version 1 (docs/FORMAT.md, section 4).
fn header(content_kind: u64) -> Header {
    Header {
        format_version: container::FORMAT_V1,
        numerics: container::NUMERICS_V1.into(),
        model: ModelId {
            repo: "HuggingFaceTB/SmolLM2-135M".into(),
            revision: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2".into(),
            weights_sha256: unhex32("80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
        },
        tokenizer_sha256: unhex32("9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
        block_size: 4096,
        max_streams: 32,
        max_stream_tokens: 4096,
        window: 2048,
        sinks: 4,
        attention_bits: 8,
        predictor: vec![],
        coder_id: container::CODER_RC56,
        cdf_bits: 24,
        min_count: 1,
        creator: Some("tn golden (hand-built)".into()),
        content_kind,
        unknown: vec![],
    }
}

/// One block that holds `content` as a single binary segment, with blob `method` (or the
/// writer's choice) and optional extension sections.
fn binary_block(content: &[u8], method: Option<u64>, ext: Vec<u8>, extra_blob_bytes: &[u8]) -> Vec<u8> {
    let (m, mut stored) = match method {
        None => tn_codec::blob::pack(content, 11),
        Some(container::BLOB_BROTLI) => {
            let (m, s) = tn_codec::blob::pack(content, 11);
            assert_eq!(m, container::BLOB_BROTLI, "this content must compress");
            (m, s)
        }
        Some(_) => (container::BLOB_RAW, content.to_vec()),
    };
    stored.extend_from_slice(extra_blob_bytes);
    let meta = BlockMeta {
        index: 0,
        original_offset: 0,
        original_len: content.len() as u64,
        original_xxh3: container::xxh3(content),
        payload_xxh3: container::xxh3(&stored),
        segments: vec![Segment { binary: true, len: content.len() as u64 }],
        blob_method: m,
        blob_raw_len: content.len() as u64,
        blob_stored_len: stored.len() as u64,
        streams: vec![],
        ext,
    };
    let mut b = meta.encode();
    b.extend_from_slice(&stored);
    b
}

fn trailer(content: &[u8], blocks: u64, entries: Option<Vec<Entry>>, unknown: Vec<Section>) -> Vec<u8> {
    Trailer { original_size: content.len() as u64, checksum_alg: container::CHECKSUM_BLAKE3_256, checksum: container::blake3_256(content), block_count: blocks, token_count: 0, entries, unknown }.encode()
}

const NOTES: &[u8] = b"short note\n";
const SCRIPT: &[u8] = b"#!/bin/sh\necho hi\n";

fn meta_entries() -> Vec<Entry> {
    let x = |b: &[u8]| container::xxh3(b);
    vec![
        Entry { kind: EntryKind::Dir, path: "meta".into(), mtime: Some((1_700_000_000, 123_456_789)), unix_mode: Some(0o755), ..Default::default() },
        Entry { kind: EntryKind::Dir, path: "meta/empty-dir".into(), mtime: Some((-31_536_000, 500)), unix_mode: Some(0o700), win_attr: Some(0x2), ..Default::default() },
        Entry { kind: EntryKind::Symlink, path: "meta/link".into(), target: "notes.txt".into(), mtime: Some((1_600_000_000, 0)), ..Default::default() },
        Entry { kind: EntryKind::File, path: "meta/notes.txt".into(), size: NOTES.len() as u64, xxh3: x(NOTES), mtime: Some((1_700_000_001, 0)), unix_mode: Some(0o644), win_attr: Some(0x21), ..Default::default() },
        Entry { kind: EntryKind::File, path: "meta/run.sh".into(), size: SCRIPT.len() as u64, xxh3: x(SCRIPT), mtime: Some((1_700_000_002, 999_999_999)), unix_mode: Some(0o755), ..Default::default() },
        Entry { kind: EntryKind::File, path: "meta/empty.txt".into(), size: 0, xxh3: x(b""), unix_mode: Some(0o600), win_attr: Some(0x1), ..Default::default() },
    ]
}

fn archive_meta() -> (Vec<u8>, Vec<u8>) {
    let content = [NOTES, SCRIPT].concat();
    let mut f = header(container::CONTENT_ARCHIVE).encode();
    f.extend(binary_block(&content, None, vec![], &[]));
    f.extend(trailer(&content, 1, Some(meta_entries()), vec![]));
    (f, content)
}

const EXT_CONTENT: &[u8] = b"\x00\x01\x02 eight bytes of binary data and a little more \xff\xfe";

fn extensions() -> (Vec<u8>, Vec<u8>) {
    let mut h = header(container::CONTENT_FILE);
    h.unknown.push(Section { tag: 0x7f01, critical: false, data: b"an optional header section a reader skips".to_vec() });
    let mut ext = Vec::new();
    container::put_section(&mut ext, 0x0101, false, b"an optional block section");
    let mut f = h.encode();
    f.extend(binary_block(EXT_CONTENT, Some(container::BLOB_RAW), ext, &[]));
    f.extend(trailer(EXT_CONTENT, 1, None, vec![Section { tag: 0x7f02, critical: false, data: b"an optional end record section".to_vec() }]));
    (f, EXT_CONTENT.to_vec())
}

/// A provider for files without tokens: every request is an error.
struct NoModel;
impl ModelProvider for NoModel {
    fn select(&mut self, _: Option<&Header>) -> Result<ModelInfo> {
        bail!("no model in this test")
    }
    fn tokenizer(&mut self) -> Result<Arc<TextTokenizer>> {
        bail!("no model in this test")
    }
    fn engine(&mut self, _: &EngineReq) -> Result<Engine> {
        bail!("no model in this test")
    }
}

fn decode(tnc: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    pipeline::decompress(&mut Cursor::new(tnc), &mut out, &mut NoModel, &DecodeOptions::default(), &Progress::new())?;
    Ok(out)
}

#[test]
fn hand_built_goldens() {
    let dir = golden_v1();
    let write = std::env::var_os("TN_WRITE_GOLDEN").is_some_and(|v| v == "1");
    for (name, (tnc, content)) in [("archive-meta", archive_meta()), ("extensions", extensions())] {
        let path = dir.join(format!("{name}.tnc"));
        if write {
            std::fs::write(&path, &tnc).unwrap();
            std::fs::write(dir.join(format!("{name}.orig")), &content).unwrap();
            eprintln!("wrote {} ({} bytes)", path.display(), tnc.len());
        }
        let committed = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(committed == tnc, "{name}.tnc differs from the bytes this test builds");
        assert_eq!(std::fs::read(dir.join(format!("{name}.orig"))).unwrap(), content);
        assert_eq!(decode(&committed).unwrap(), content, "{name}");
    }
    // what the reader sees in them
    let (tnc, _) = archive_meta();
    let idx = pipeline::scan(&mut Cursor::new(&tnc), true).unwrap();
    assert!(idx.header.is_frozen());
    assert_eq!(idx.trailer.entries.as_deref(), Some(&meta_entries()[..]));
    let (tnc, _) = extensions();
    let idx = pipeline::scan(&mut Cursor::new(&tnc), true).unwrap();
    assert_eq!(idx.header.unknown.len(), 1);
    assert_eq!(idx.trailer.unknown.len(), 1);
    assert!(!idx.blocks[0].meta.ext.is_empty());
}

/// The archive extracts with its times, modes and link (Unix).
#[cfg(unix)]
#[test]
fn hand_built_archive_extracts() {
    use std::os::unix::fs::PermissionsExt;
    let (tnc, _) = archive_meta();
    let root = std::env::temp_dir().join(format!("tn-golden-meta-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let idx = pipeline::scan(&mut Cursor::new(&tnc), true).unwrap();
    let mut sink = tn_codec::archive::ArchiveSink::new(&root, idx.trailer.entries.unwrap(), Default::default()).unwrap();
    pipeline::decompress(&mut Cursor::new(&tnc), &mut sink, &mut NoModel, &DecodeOptions::default(), &Progress::new()).unwrap();
    let rep = sink.finish().unwrap();
    assert_eq!((rep.files, rep.dirs, rep.links), (3, 2, 1));
    assert_eq!(std::fs::read(root.join("meta/notes.txt")).unwrap(), NOTES);
    assert_eq!(std::fs::read_link(root.join("meta/link")).unwrap(), PathBuf::from("notes.txt"));
    assert_eq!(std::fs::metadata(root.join("meta/run.sh")).unwrap().permissions().mode() & 0o777, 0o755);
    assert_eq!(std::fs::metadata(root.join("meta/empty.txt")).unwrap().permissions().mode() & 0o777, 0o600);
    let t = std::fs::metadata(root.join("meta/notes.txt")).unwrap().modified().unwrap();
    assert_eq!(t.duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(), 1_700_000_001);
    let _ = std::fs::remove_dir_all(&root);
}

/// Bytes after a complete Brotli stream: refused in version 1, accepted in version 0 (the
/// lenient rules of the drafts).
#[test]
fn bytes_after_a_brotli_stream() {
    let content: Vec<u8> = (0..3000u32).map(|i| (i % 7) as u8 * 31).collect();
    let file = |version: u64, extra: &[u8]| {
        let mut h = header(container::CONTENT_FILE);
        if version == 0 {
            h.format_version = 0;
            h.numerics = container::NUMERICS_DRAFT.into();
        }
        let mut f = h.encode();
        f.extend(binary_block(&content, Some(container::BLOB_BROTLI), vec![], extra));
        f.extend(trailer(&content, 1, None, vec![]));
        f
    };
    assert_eq!(decode(&file(1, &[])).unwrap(), content);
    let e = decode(&file(1, &[0])).unwrap_err().to_string();
    assert!(e.contains("byte(s) after the end of the Brotli stream"), "{e}");
    assert_eq!(decode(&file(0, &[0])).unwrap(), content);
    // and a critical block extension is refused in both
    for v in [0u64, 1] {
        let mut h = header(container::CONTENT_FILE);
        if v == 0 {
            h.format_version = 0;
            h.numerics = container::NUMERICS_DRAFT.into();
        }
        let mut ext = Vec::new();
        container::put_section(&mut ext, 0x0102, true, b"x");
        let mut f = h.encode();
        f.extend(binary_block(&content, None, ext, &[]));
        f.extend(trailer(&content, 1, None, vec![]));
        let e = decode(&f).unwrap_err().to_string();
        assert!(e.contains("unknown critical section"), "{e}");
    }
}
