//! Text / binary segmentation of a block and the choice of block boundaries.
//!
//! This is encoder policy, not part of the format: any split into segments decodes. The
//! rules follow Nacrith's `_segment_chunks` with one change: "text" is valid UTF-8 (not only
//! printable ASCII), so non-English text goes to the model.

/// Text runs shorter than this are not worth a model context of their own.
pub const MIN_TEXT_RUN: usize = 64;
/// Control-character gaps up to this length between text are bridged before short text runs
/// are demoted.
pub const MAX_BRIDGE_GAP: usize = 8;
/// ... if the text touching the gap is at least this many times longer than the gap.
pub const BRIDGE_TEXT_PER_GAP: usize = 16;
/// Valid-UTF-8 non-text runs shorter than this are absorbed into adjacent text.
pub const MIN_BINARY_RUN: usize = 64;
/// A block boundary is moved back to the last newline within this many bytes.
pub const CUT_SEARCH: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub binary: bool,
    pub start: usize,
    pub len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// printable text: valid UTF-8 without control characters (tab, LF, CR allowed)
    Text,
    /// valid UTF-8 control characters (C0 except tab/LF/CR, DEL, C1)
    Control,
    /// bytes that are not valid UTF-8
    Invalid,
}

#[derive(Clone, Copy, Debug)]
struct R {
    kind: Kind,
    start: usize,
    len: usize,
}

/// Length and kind of the character at the start of `d` (`d` is not empty).
#[inline]
fn classify_char(d: &[u8]) -> (Kind, usize) {
    let b = d[0];
    if b < 0x80 {
        let text = (0x20..0x7f).contains(&b) || b == b'\t' || b == b'\n' || b == b'\r';
        return (if text { Kind::Text } else { Kind::Control }, 1);
    }
    let n = match b {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return (Kind::Invalid, 1),
    };
    if d.len() < n || std::str::from_utf8(&d[..n]).is_err() {
        return (Kind::Invalid, 1);
    }
    // U+0080..U+009F (C1 controls) are C2 80 .. C2 9F
    if b == 0xC2 && d[1] < 0xA0 {
        (Kind::Control, 2)
    } else {
        (Kind::Text, n)
    }
}

fn merge(runs: Vec<R>) -> Vec<R> {
    let mut out: Vec<R> = Vec::with_capacity(runs.len());
    for r in runs {
        match out.last_mut() {
            Some(l) if l.kind == r.kind => l.len += r.len,
            _ => out.push(r),
        }
    }
    out
}

/// Split `data` into text and binary runs (they cover `data` exactly, alternate, and every
/// text run is valid UTF-8).
pub fn segment(data: &[u8]) -> Vec<Run> {
    if data.is_empty() {
        return Vec::new();
    }
    // 1. maximal runs of each kind
    let mut runs: Vec<R> = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let (kind, n) = classify_char(&data[i..]);
        match runs.last_mut() {
            Some(l) if l.kind == kind => l.len += n,
            _ => runs.push(R { kind, start: i, len: n }),
        }
        i += n;
    }
    // 2. bridge short control gaps that touch text (form feeds, escape codes, ...)
    //    Only where text dominates: in UTF-16 or in binary data that happens to be valid
    //    UTF-8, "text" and controls alternate every few bytes, and that must stay binary.
    let n = runs.len();
    let snapshot: Vec<R> = runs.clone();
    for j in 0..n {
        if snapshot[j].kind == Kind::Control && snapshot[j].len <= MAX_BRIDGE_GAP {
            let left = if j > 0 && snapshot[j - 1].kind == Kind::Text { snapshot[j - 1].len } else { 0 };
            let right = if j + 1 < n && snapshot[j + 1].kind == Kind::Text { snapshot[j + 1].len } else { 0 };
            if left + right >= BRIDGE_TEXT_PER_GAP * snapshot[j].len {
                runs[j].kind = Kind::Text;
            }
        }
    }
    let mut runs = merge(runs);
    // 3. short text runs are not worth coding with the model
    for r in runs.iter_mut() {
        if r.kind == Kind::Text && r.len < MIN_TEXT_RUN {
            r.kind = Kind::Control;
        }
    }
    let mut runs = merge(runs);
    // 4. small valid-UTF-8 leftovers next to text join the text (keeps the context going)
    let n = runs.len();
    let snapshot: Vec<Kind> = runs.iter().map(|r| r.kind).collect();
    for j in 0..n {
        if snapshot[j] == Kind::Control && runs[j].len < MIN_BINARY_RUN {
            let left = j > 0 && snapshot[j - 1] == Kind::Text;
            let right = j + 1 < n && snapshot[j + 1] == Kind::Text;
            if left || right {
                runs[j].kind = Kind::Text;
            }
        }
    }
    let runs = merge(runs);
    // 5. text / binary
    let mut out: Vec<Run> = Vec::with_capacity(runs.len());
    for r in runs {
        let binary = r.kind != Kind::Text;
        match out.last_mut() {
            Some(l) if l.binary == binary => l.len += r.len,
            _ => out.push(Run { binary, start: r.start, len: r.len }),
        }
    }
    out
}

/// Where to end a block that was filled to `buf.len()` bytes while more input follows:
/// after the last newline of the final `CUT_SEARCH` bytes if there is one, otherwise before
/// an incomplete UTF-8 character at the end, otherwise at the end. Always > 0.
pub fn block_cut(buf: &[u8]) -> usize {
    let n = buf.len();
    if n <= 1 {
        return n;
    }
    let lo = n - CUT_SEARCH.min(n / 2);
    if let Some(p) = buf[lo..].iter().rposition(|&b| b == b'\n') {
        return lo + p + 1;
    }
    // back off over a truncated multi-byte character (at most 3 bytes)
    for back in 1..=3.min(n - 1) {
        let b = buf[n - back];
        if b & 0xC0 == 0x80 {
            continue; // continuation byte, keep looking for the lead byte
        }
        let need = match b {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => 1,
        };
        return if need > back { n - back } else { n };
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(data: &[u8]) -> Vec<(bool, usize)> {
        let r = segment(data);
        // invariants: cover, alternate, text is valid UTF-8
        let mut pos = 0;
        for (i, x) in r.iter().enumerate() {
            assert_eq!(x.start, pos);
            assert!(x.len > 0);
            pos += x.len;
            if i > 0 {
                assert_ne!(r[i - 1].binary, x.binary);
            }
            if !x.binary {
                assert!(std::str::from_utf8(&data[x.start..x.start + x.len]).is_ok());
            }
        }
        assert_eq!(pos, data.len());
        r.iter().map(|x| (x.binary, x.len)).collect()
    }

    #[test]
    fn basic() {
        assert!(kinds(b"").is_empty());
        assert_eq!(kinds(b"A"), vec![(true, 1)]);
        assert_eq!(kinds(&[0xFF]), vec![(true, 1)]);
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(4);
        assert_eq!(kinds(text.as_bytes()), vec![(false, text.len())]);
        // CRLF and tabs are text
        let crlf = "line one\r\n\tline two\r\n".repeat(8);
        assert_eq!(kinds(crlf.as_bytes()), vec![(false, crlf.len())]);
        // non-ASCII text is text
        let ru = "Съешь же ещё этих мягких французских булок, да выпей чаю. 你好，世界。🙂 ".repeat(3);
        assert_eq!(kinds(ru.as_bytes()), vec![(false, ru.len())]);
    }

    #[test]
    fn mixed() {
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(4);
        let bin: Vec<u8> = (0..200u32).map(|i| (i * 37 % 256) as u8 | 0x80).collect();
        let mut d = text.as_bytes().to_vec();
        d.extend(&bin);
        d.extend(text.as_bytes());
        let k = kinds(&d);
        assert_eq!(k.len(), 3);
        assert_eq!(k[0], (false, text.len()));
        assert!(k[1].0);
        assert_eq!(k[2].1 + k[1].1, bin.len() + text.len());
        // an invalid byte in the middle of text is a 1-byte binary segment
        let mut d = text.as_bytes().to_vec();
        d.push(0xFF);
        d.extend(text.as_bytes());
        assert_eq!(kinds(&d), vec![(false, text.len()), (true, 1), (false, text.len())]);
        // a form feed or an escape sequence stays inside the text
        let mut d = text.as_bytes().to_vec();
        d.extend(b"\x0c\x1b[31m");
        d.extend(text.as_bytes());
        assert_eq!(kinds(&d), vec![(false, d.len())]);
        // short text between binary is binary
        let mut d = bin.clone();
        d.extend(b"hello world");
        d.extend(&bin);
        assert_eq!(kinds(&d), vec![(true, d.len())]);
        // a long run of NULs is binary even next to text
        let mut d = text.as_bytes().to_vec();
        d.extend([0u8; 100]);
        assert_eq!(kinds(&d), vec![(false, text.len()), (true, 100)]);
        // truncated UTF-8 at the end
        let mut d = text.as_bytes().to_vec();
        d.extend(&"é".as_bytes()[..1]);
        assert_eq!(kinds(&d), vec![(false, text.len()), (true, 1)]);
        // overlong / surrogate encodings are invalid
        assert_eq!(kinds(&[0xC0, 0x80, 0xED, 0xA0, 0x80]), vec![(true, 5)]);
    }

    #[test]
    fn random_bytes_never_panic() {
        let mut s = 12345u64;
        for len in [1usize, 2, 3, 63, 64, 65, 1000, 5000] {
            for mode in 0..4 {
                let d: Vec<u8> = (0..len)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let b = (s >> 33) as u8;
                        match mode {
                            0 => b,
                            1 => b & 0x7f,
                            2 => b"ab \n\xC3\xA9\x00\xFF"[(b % 8) as usize],
                            _ => b | 0x80,
                        }
                    })
                    .collect();
                kinds(&d);
            }
        }
    }

    #[test]
    fn cuts() {
        assert_eq!(block_cut(b"a"), 1);
        assert_eq!(block_cut(b"abc\nde"), 4);
        assert_eq!(block_cut(b"abcdef"), 6);
        // the newline search is limited to the second half
        assert_eq!(block_cut(b"a\nbcdefgh"), 9);
        let e = "é".as_bytes();
        assert_eq!(block_cut(&[b'a', b'b', b'c', e[0]]), 3);
        assert_eq!(block_cut(&[b'a', b'b', e[0], e[1]]), 4);
        let w = "🙂".as_bytes();
        assert_eq!(block_cut(&[b'a', b'b', b'c', b'd', w[0], w[1], w[2]]), 4);
        assert_eq!(block_cut(&[b'a', w[0], w[1], w[2], w[3]]), 5);
        // garbage continuation bytes: cut at the end
        assert_eq!(block_cut(&[b'a', 0x80, 0x80, 0x80, 0x80, 0x80]), 6);
    }
}
