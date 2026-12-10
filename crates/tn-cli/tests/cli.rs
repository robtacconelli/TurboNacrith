//! Tests of the `tn` binary: golden files on every backend, error messages, file handling.
//!
//! The golden test needs the model: TURBONACRITH_MODEL_DIR, or the per-user cache filled by
//! `tn model download` (it is skipped with a note otherwise; tests never download).
//! TN_GOLDEN_DEVICES=cpu,gpu:nvidia restricts the devices.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn tn() -> Command {
    Command::new(env!("CARGO_BIN_EXE_tn"))
}

/// `tn` that can never reach a model (and so never downloads one).
fn tn_no_model() -> Command {
    let mut c = tn();
    c.env("TURBONACRITH_MODEL_DIR", tmp("no-such-model-dir")).env_remove("TN_MODEL_DIR");
    c
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden")
}

/// Golden files of format version 1 (frozen) and of the draft version 0.
fn v1() -> PathBuf {
    golden_dir().join("v1")
}
fn draft() -> PathBuf {
    golden_dir().join("draft")
}

fn tmp(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tn-cli-tests");
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

/// Every file of the golden folder must be in git: a file that an ignore rule keeps out
/// (`*.bin` once hid `archive.dir/src/blob.bin`) makes the golden check fail on every
/// fresh checkout while it passes here. `scripts/check_fresh_clone.sh` runs the whole
/// golden check from a fresh clone.
#[test]
fn golden_folder_is_completely_tracked_by_git() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let git = |args: &[&str]| Command::new("git").arg("-C").arg(&root).args(args).output();
    match git(&["rev-parse", "--is-inside-work-tree"]) {
        Ok(o) if o.status.success() => {}
        _ => {
            eprintln!("SKIPPED: not a git checkout (or git is not installed)");
            return;
        }
    }
    let o = git(&["ls-files", "--others", "--", "tests/golden"]).unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let untracked = String::from_utf8_lossy(&o.stdout);
    assert!(untracked.trim().is_empty(), "files of tests/golden that git does not track (ignored or never added):\n{untracked}");
    // and the folder is not empty in git
    let o = git(&["ls-files", "--", "tests/golden"]).unwrap();
    assert!(String::from_utf8_lossy(&o.stdout).lines().count() >= 20);
}

#[test]
fn golden_files_decode_and_reencode_on_every_backend() {
    // `tn model path` says where tn looks (the variable, else the cache) and whether the model is complete there
    let o = tn().env_remove("TN_MODEL_DIR").args(["model", "path"]).output().unwrap();
    let t = text(&o);
    if !o.status.success() || !t.contains("; complete") {
        eprintln!("SKIPPED: the model is not installed (set TURBONACRITH_MODEL_DIR, or run `tn model download`):\n{t}");
        return;
    }
    let mut c = tn();
    c.env_remove("TN_MODEL_DIR").args(["golden", "check"]).arg(golden_dir());
    if let Ok(d) = std::env::var("TN_GOLDEN_DEVICES") {
        c.args(["--devices", &d]);
    }
    let o = c.output().unwrap();
    let t = text(&o);
    println!("{t}");
    assert!(o.status.success(), "golden check failed");
    assert!(t.contains("all golden files decode and re-encode identically"));
    assert!(!t.contains("DIFFERS") && !t.contains("FAILED"));
}

#[test]
fn info_prints_the_header() {
    let o = tn_no_model().arg("info").arg(v1().join("streams.tnc")).arg("--blocks").output().unwrap();
    let t = text(&o);
    assert!(o.status.success(), "{t}");
    for want in ["format version   1 (frozen format", "numerics         numerics-1\n", "window 2048 + 4 attention sinks, int8 attention", "LLM only", "original size    2,600 B", "blocks           2"] {
        assert!(t.contains(want), "missing '{want}' in:\n{t}");
    }
    let o = tn_no_model().arg("info").arg(draft().join("streams.tnc")).arg("--blocks").output().unwrap();
    let t = text(&o);
    assert!(o.status.success(), "{t}");
    for want in ["format version   0 (draft: no compatibility promise)", "numerics-1-draft", "HuggingFaceTB/SmolLM2-135M @ 93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "window 2048 + 4 attention sinks, int8 attention", "LLM only", "rc56", "original size    2,600 B", "blocks           2", "block    1", "payload checksums OK"] {
        assert!(t.contains(want), "missing '{want}' in:\n{t}");
    }
    let o = tn_no_model().arg("info").arg(draft().join("head.tnc")).output().unwrap();
    assert!(text(&o).contains("adaptive_head_shift=10"));
    let o = tn_no_model().arg("info").arg(draft().join("att16.tnc")).output().unwrap();
    assert!(text(&o).contains("int16 attention"));
}

#[test]
fn files_without_text_need_no_model() {
    for dir in [v1(), draft()] {
        for (name, len) in [("empty", 0usize), ("one-byte", 1)] {
            let out = tmp(&format!("{name}.out"));
            let o = tn_no_model().arg("decompress").arg(dir.join(format!("{name}.tnc"))).arg("-o").arg(&out).args(["--force", "--quiet"]).output().unwrap();
            assert!(o.status.success(), "{}", text(&o));
            let got = std::fs::read(&out).unwrap();
            assert_eq!(got.len(), len);
            assert_eq!(got, std::fs::read(dir.join(format!("{name}.orig"))).unwrap());
            assert!(text(&o).contains("BLAKE3 verified"));
        }
    }
}

fn decompress_err(file: &Path) -> String {
    let out = tmp("should-not-exist.out");
    let _ = std::fs::remove_file(&out);
    let o = tn_no_model().arg("decompress").arg(file).arg("-o").arg(&out).arg("--quiet").output().unwrap();
    assert!(!o.status.success(), "decompressing {} must fail", file.display());
    assert!(!out.exists(), "no output file may be left behind after an error");
    assert!(!Path::new(&format!("{}.part", out.display())).exists(), "no .part file may be left behind");
    let t = text(&o);
    assert!(t.starts_with("error: "), "{t}");
    t
}

#[test]
fn clear_errors_for_bad_files() {
    let good = std::fs::read(v1().join("streams.tnc")).unwrap();
    let write = |name: &str, bytes: &[u8]| {
        let p = tmp(name);
        std::fs::write(&p, bytes).unwrap();
        p
    };
    // not a .tnc file
    let t = decompress_err(&write("zip.tnc", b"PK\x03\x04 definitely something else"));
    assert!(t.contains("not a .tnc file"), "{t}");
    let t = decompress_err(&v1().join("streams.orig"));
    assert!(t.contains("not a .tnc file"), "{t}");
    let t = decompress_err(&write("zero.tnc", b""));
    assert!(t.contains("not a .tnc file"), "{t}");
    // truncated at several places: the message says where
    let idx = tn_codec::pipeline::scan(&mut std::io::Cursor::new(&good), true).unwrap();
    let p1 = idx.blocks[1].payload_pos as usize;
    let t = decompress_err(&write("cut-header.tnc", &good[..100]));
    assert!(t.contains("truncated file") && t.contains("header"), "{t}");
    let t = decompress_err(&write("cut-payload.tnc", &good[..p1 + 20]));
    assert!(t.contains("truncated file") && t.contains("payload of block 1 (original bytes 1495..2600)"), "{t}");
    let t = decompress_err(&write("cut-meta.tnc", &good[..p1 - 5]));
    assert!(t.contains("truncated file") && t.contains("metadata of block 1"), "{t}");
    let t = decompress_err(&write("cut-end.tnc", &good[..good.len() - 10]));
    assert!(t.contains("truncated file") && t.contains("end record"), "{t}");
    let after_block1 = p1 + idx.blocks[1].meta.payload_len() as usize;
    let t = decompress_err(&write("cut-noend.tnc", &good[..after_block1]));
    assert!(t.contains("truncated file") && t.contains("end record is missing (the file ends after block 1)"), "{t}");
    // corrupt payload: which block, which bytes of the original
    let mut bad = good.clone();
    bad[p1 + 7] ^= 0x20;
    let t = decompress_err(&write("flip.tnc", &bad));
    assert!(t.contains("corrupt file") && t.contains("block 1 (original bytes 1495..2600): payload checksum mismatch"), "{t}");
    let mut bad = good.clone();
    bad[idx.blocks[0].payload_pos as usize] ^= 0x01;
    let t = decompress_err(&write("flip0.tnc", &bad));
    assert!(t.contains("block 0 (original bytes 0..1495): payload checksum mismatch"), "{t}");
    // corrupt header
    let mut bad = good.clone();
    bad[30] ^= 0x01;
    let t = decompress_err(&write("flip-header.tnc", &bad));
    assert!(t.contains("corrupt file") && t.contains("header checksum"), "{t}");
    // a file from a newer format version, a newer numerics, an unknown critical section
    let (h, hl) = tn_codec::container::Header::decode(&good).unwrap();
    let rehead = |h: &tn_codec::container::Header| {
        let mut f = h.encode();
        f.extend(&good[hl..]);
        f
    };
    let mut v = h.clone();
    v.format_version = 9;
    let t = decompress_err(&write("v9.tnc", &rehead(&v)));
    assert!(t.contains("unsupported .tnc format version 9"), "{t}");
    let mut v = h.clone();
    v.numerics = "numerics-2".into();
    let t = decompress_err(&write("n2.tnc", &rehead(&v)));
    assert!(t.contains("numerics 'numerics-2' is not implemented"), "{t}");
    let mut v = h.clone();
    v.unknown.push(tn_codec::container::Section { tag: 0x0abc, critical: true, data: vec![1] });
    let t = decompress_err(&write("crit.tnc", &rehead(&v)));
    assert!(t.contains("unknown critical section") && t.contains("newer version"), "{t}");
    let mut v = h.clone();
    v.model.revision = "0123456789abcdef0123456789abcdef01234567".into();
    let t = decompress_err(&write("model.tnc", &rehead(&v)));
    assert!(t.contains("which this build does not know"), "{t}");
    // `tn info` reports the same problems
    let o = tn_no_model().arg("info").arg(tmp("cut-payload.tnc")).output().unwrap();
    assert!(!o.status.success() && text(&o).contains("payload of block 1"));
}

/// Settings no format version allows are refused before any work.
#[test]
fn settings_beyond_the_format_are_refused() {
    let o = tn_no_model().arg("compress").arg(v1().join("text-en.orig")).args(["--block-size", "65M", "-o"]).arg(tmp("big.tnc")).output().unwrap();
    assert!(!o.status.success() && text(&o).contains("above 64M"), "{}", text(&o));
    let o = tn_no_model().args(["logits", "--window", "4096"]).arg(v1().join("text-en.orig")).output().unwrap();
    assert!(!o.status.success() && text(&o).contains("outside 2..=2048"), "{}", text(&o));
    let o = tn_no_model().args(["compress", "--help"]).output().unwrap();
    assert!(text(&o).contains("writes a draft file"), "{}", text(&o));
}

#[test]
fn existing_output_is_not_overwritten() {
    let out = tmp("keep.out");
    std::fs::write(&out, b"precious").unwrap();
    let o = tn_no_model().arg("decompress").arg(v1().join("one-byte.tnc")).arg("-o").arg(&out).arg("--quiet").output().unwrap();
    assert!(!o.status.success());
    assert!(text(&o).contains("exists (use --force"));
    assert_eq!(std::fs::read(&out).unwrap(), b"precious");
    let o = tn_no_model().arg("decompress").arg(v1().join("one-byte.tnc")).arg("-o").arg(&out).args(["--quiet", "--force"]).output().unwrap();
    assert!(o.status.success());
    assert_eq!(std::fs::read(&out).unwrap(), b"A");
    // missing input
    let o = tn_no_model().arg("decompress").arg(tmp("nope.tnc")).output().unwrap();
    assert!(!o.status.success() && text(&o).contains("cannot open"));
    // a model directory that lacks the files is an error, not a download
    let o = tn_no_model().arg("compress").arg(v1().join("text-en.orig")).arg("-o").arg(tmp("x.tnc")).output().unwrap();
    assert!(!o.status.success() && text(&o).contains("lacks"), "{}", text(&o));
    assert!(!tmp("x.tnc").exists() && !tmp("x.tnc.part").exists());
}
