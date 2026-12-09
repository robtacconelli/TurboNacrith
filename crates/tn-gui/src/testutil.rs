//! Helpers shared by unit and integration tests. Nothing here touches `$HOME` or `/tmp`:
//! scratch folders live under `$TURBONACRITH_TEST_DIR` (set by `scripts/gui-test.sh`), else under
//! the build's target folder.

use std::path::PathBuf;

/// A fresh, empty scratch folder for one test.
pub fn temp_dir(name: &str) -> PathBuf {
    let base = std::env::var_os("TURBONACRITH_TEST_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("CARGO_TARGET_TMPDIR").map(PathBuf::from))
        .unwrap_or_else(|| std::env::temp_dir().join("turbonacrith-gui-tests"));
    let dir = base.join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the test folder");
    dir
}

/// English-looking text of exactly `bytes` bytes.
pub fn sample_text(bytes: usize) -> String {
    const SENTENCES: [&str; 6] = [
        "The quick brown fox jumps over the lazy dog near the quiet river bank. ",
        "Every morning the baker opens the shop before the sun is up.\n",
        "She wrote a long letter to her brother, who lived far across the sea. ",
        "Nothing in the old house had changed since the summer they left it.\n\n",
        "A small model can guess the next word surprisingly often. ",
        "That is the whole trick behind this way of making files smaller.\n",
    ];
    let mut s = String::with_capacity(bytes + 80);
    let mut i = 0;
    while s.len() < bytes {
        s.push_str(SENTENCES[i % SENTENCES.len()]);
        i += 1;
    }
    s.truncate(bytes);
    s
}
