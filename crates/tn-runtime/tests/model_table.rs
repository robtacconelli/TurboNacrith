//! The model of format version 1, as docs/FORMAT.md (section 4, "Models of format version 1")
//! states it: the registry entry, and the token table derived from `tokenizer.json`, whose
//! SHA-256 the document prints.
//!
//! The table is derived twice: by `tn_codec::tokens` (what the decoder uses) and here,
//! directly from the JSON by the rule of the document. Both must give the same bytes.
//! Canonical serialization: for each id 0..V in order, LEB128 length + bytes.
//!
//! Needs `tokenizer.json` (TURBONACRITH_MODEL_DIR, or the per-user cache filled by `tn model
//! download`); skipped with a note otherwise.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;
use tn_runtime::model_store;

/// SHA-256 of the canonical serialization of the token table of SmolLM2-135M at revision
/// 93efa2f0 (FORMAT.md section 4).
const TOKEN_TABLE_SHA256: &str = "40821e310608a0fa7784fe22e31aae4ccf09a7e571249b278746385e8e8ddeb3";

fn model_dir() -> Option<PathBuf> {
    let spec = model_store::by_name(model_store::DEFAULT_MODEL).unwrap();
    let dir = match std::env::var_os("TURBONACRITH_MODEL_DIR").filter(|v| !v.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => model_store::resolve_dir(None, spec).ok()?.0,
    };
    dir.join(model_store::TOKENIZER).is_file().then_some(dir)
}

fn put_varint(b: &mut Vec<u8>, mut v: u64) {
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

/// The derivation of FORMAT.md section 4, from the JSON alone.
fn table_from_json(json: &[u8]) -> Vec<Vec<u8>> {
    let t: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(t["model"]["type"], "BPE");
    // byte-level alphabet: U+0021..U+007E, U+00A1..U+00AC, U+00AE..U+00FF stand for the byte of
    // the same value; the other 68 bytes, in increasing order, are U+0100..U+0143
    let mut alpha: HashMap<char, u8> = HashMap::new();
    let mut next = 0x100u32;
    for b in 0..=255u32 {
        let direct = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        let c = if direct {
            b
        } else {
            next += 1;
            next - 1
        };
        alpha.insert(char::from_u32(c).unwrap(), b as u8);
    }
    assert_eq!(next, 0x144);
    let mut by_id: HashMap<u64, Vec<u8>> = HashMap::new();
    let mut max_id = 0;
    for (s, id) in t["model"]["vocab"].as_object().unwrap() {
        let id = id.as_u64().unwrap();
        max_id = max_id.max(id);
        // a string with a character outside the alphabet maps to no bytes (cannot be coded)
        let bytes: Option<Vec<u8>> = s.chars().map(|c| alpha.get(&c).copied()).collect();
        assert!(by_id.insert(id, bytes.unwrap_or_default()).is_none(), "id {id} twice in model.vocab");
    }
    // added tokens: the UTF-8 bytes of their content, in place of the vocabulary string
    for a in t["added_tokens"].as_array().unwrap() {
        let id = a["id"].as_u64().unwrap();
        max_id = max_id.max(id);
        by_id.insert(id, a["content"].as_str().unwrap().as_bytes().to_vec());
    }
    (0..=max_id).map(|id| by_id.remove(&id).unwrap_or_default()).collect()
}

fn serialize(table: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for t in table {
        put_varint(&mut out, t.len() as u64);
        out.extend_from_slice(t);
    }
    out
}

#[test]
fn model_of_format_version_1() {
    // the registry entry the document's table copies
    let spec = model_store::by_name("smollm2-135m").unwrap();
    assert_eq!(spec.repo, "HuggingFaceTB/SmolLM2-135M");
    assert_eq!(spec.revision, "93efa2f097d58c2a74874c7e644dbc9b0cee75a2");
    assert_eq!(spec.file(model_store::WEIGHTS).sha256, "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1");
    assert_eq!(spec.file(model_store::TOKENIZER).sha256, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c");
    assert_eq!(spec.file(model_store::CONFIG).sha256, "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843");
    assert_eq!(spec.bos, 0);

    let Some(dir) = model_dir() else {
        eprintln!("SKIPPED: no tokenizer.json (set TURBONACRITH_MODEL_DIR, or run `tn model download`)");
        return;
    };
    model_store::verify_file(&dir, spec, model_store::TOKENIZER).unwrap();
    let json = std::fs::read(dir.join(model_store::TOKENIZER)).unwrap();
    let from_json = table_from_json(&json);
    let tk = tn_codec::tokens::TextTokenizer::from_bytes(&json).unwrap();
    let from_codec: Vec<Vec<u8>> = (0..tk.vocab() as u32).map(|id| tk.table().get(id).to_vec()).collect();
    assert_eq!(from_json.len(), 49152, "vocabulary size");
    assert!(from_json == from_codec, "the decoder's token table differs from the derivation of FORMAT.md");
    // every token has at least one byte: a block has no more tokens than bytes of text
    let empty = from_json.iter().filter(|t| t.is_empty()).count();
    let longest = from_json.iter().map(|t| t.len()).max().unwrap();
    assert_eq!(empty, 0, "tokens without bytes");
    assert_eq!(from_json[0], b"<|endoftext|>", "BOS");
    let ser = serialize(&from_json);
    let sha: String = Sha256::digest(&ser).iter().map(|b| format!("{b:02x}")).collect();
    println!("token table: {} ids, longest {longest} bytes, serialization {} bytes, sha256 {sha}", from_json.len(), ser.len());
    assert_eq!(sha, TOKEN_TABLE_SHA256);
}
