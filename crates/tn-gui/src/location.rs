//! Where the file manager is: a folder on disk, the list of drives (Windows), or a folder
//! inside a `.tnc` file. And what the address bar accepts.

use std::path::{Path, PathBuf};

/// What the address bar shows for the list of drives.
pub const DRIVES_NAME: &str = "This PC";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Location {
    /// The drives of the computer (Windows: the level above `C:\`). Not used elsewhere.
    Drives,
    Dir(PathBuf),
    /// A folder inside a `.tnc` file: `inner` is `/`-separated, "" = the top of the file.
    Archive { file: PathBuf, inner: String },
}

impl Location {
    pub fn archive(file: &Path, inner: &str) -> Location {
        Location::Archive { file: file.to_path_buf(), inner: inner.trim_matches('/').to_string() }
    }

    /// One level up. A drive root goes to the drive list on Windows; the top of an archive
    /// goes to the folder the archive is in. `None` at the top of everything.
    pub fn parent(&self) -> Option<Location> {
        match self {
            Location::Drives => None,
            Location::Dir(p) => match p.parent().filter(|q| !q.as_os_str().is_empty()) {
                Some(q) => Some(Location::Dir(q.to_path_buf())),
                None if cfg!(windows) => Some(Location::Drives),
                None => None,
            },
            Location::Archive { file, inner } if inner.is_empty() => file.parent().filter(|q| !q.as_os_str().is_empty()).map(|q| Location::Dir(q.to_path_buf())),
            Location::Archive { file, inner } => Some(Location::archive(file, inner.rsplit_once('/').map(|(a, _)| a).unwrap_or(""))),
        }
    }

    /// The name of what one goes up from: selected in the parent's list after "Up".
    pub fn leaf_name(&self) -> Option<String> {
        match self {
            Location::Drives => None,
            Location::Dir(p) => Some(p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.to_string_lossy().to_string())),
            Location::Archive { file, inner } if inner.is_empty() => file.file_name().map(|n| n.to_string_lossy().to_string()),
            Location::Archive { inner, .. } => inner.rsplit('/').next().map(|s| s.to_string()),
        }
    }

    /// What the address bar shows: `C:\Users\anna\notes.tnc\letters` inside an archive.
    pub fn address(&self) -> String {
        match self {
            Location::Drives => DRIVES_NAME.to_string(),
            Location::Dir(p) => p.to_string_lossy().to_string(),
            Location::Archive { file, inner } => {
                let mut s = file.to_string_lossy().to_string();
                if !inner.is_empty() {
                    s.push(std::path::MAIN_SEPARATOR);
                    s.push_str(&inner.replace('/', std::path::MAIN_SEPARATOR_STR));
                }
                s
            }
        }
    }

    /// A short name (window title, history menu).
    pub fn title(&self) -> String {
        match self {
            Location::Drives => DRIVES_NAME.to_string(),
            _ => self.leaf_name().unwrap_or_else(|| self.address()),
        }
    }

    /// The folder on disk this location is in (an archive: the folder that holds the file).
    pub fn disk_folder(&self) -> Option<&Path> {
        match self {
            Location::Drives => None,
            Location::Dir(p) => Some(p),
            Location::Archive { file, .. } => file.parent(),
        }
    }

    pub fn is_archive(&self) -> bool {
        matches!(self, Location::Archive { .. })
    }
}

/// Clean up what was typed or pasted into the address bar, as text. `windows` selects the
/// Windows rules (so that they can be tested anywhere):
/// - surrounding spaces and quotes go, `file://` URLs become paths (with `%20` decoded);
/// - Windows: `/` becomes `\`, `c:` becomes `C:\`, doubled separators are joined (except
///   the `\\` of a network path), "This PC" means the drive list (returned as `None`);
/// - a trailing separator is dropped, except on a root.
///
/// Returns `None` for the drive list, `Some("")` for an empty input.
pub fn normalize(text: &str, windows: bool) -> Option<String> {
    let mut t = text.trim().trim_matches('"').trim_matches('\'').trim().to_string();
    if let Some(rest) = t.strip_prefix("file://") {
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        t = percent_decode(rest);
        if windows {
            // file:///C:/x -> C:/x
            if t.len() >= 3 && t.starts_with('/') && t.as_bytes()[2] == b':' {
                t.remove(0);
            }
        }
    }
    if windows {
        if t.eq_ignore_ascii_case(DRIVES_NAME) || t.eq_ignore_ascii_case("computer") || t.eq_ignore_ascii_case("my computer") {
            return None;
        }
        let mut s = t.replace('/', "\\");
        let unc = s.starts_with("\\\\");
        while s.contains("\\\\") {
            s = s.replace("\\\\", "\\");
        }
        if unc {
            s.insert(0, '\\');
        }
        // drive letters: "c:" and "c:\" -> "C:\"
        let b = s.as_bytes();
        if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
            let letter = (b[0] as char).to_ascii_uppercase();
            let rest = &s[2..];
            s = format!("{letter}:{}", if rest.starts_with('\\') { rest.to_string() } else { format!("\\{rest}") });
        }
        while s.len() > 3 && s.ends_with('\\') && !(unc && s.matches('\\').count() <= 4) {
            s.pop();
        }
        Some(s)
    } else {
        let mut s = t;
        while s.contains("//") {
            s = s.replace("//", "/");
        }
        while s.len() > 1 && s.ends_with('/') {
            s.pop();
        }
        Some(s)
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Some(v) = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// What an address means on this computer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolved {
    Go(Location),
    /// an ordinary file: show its folder with the file selected
    File(PathBuf),
    /// nothing there; the text says what was looked for
    NotFound(String),
}

/// Whether a file is a `.tnc` file, by its first bytes (the simulated backend's stand-ins too).
pub fn is_tnc_file(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 8];
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    let n = f.read(&mut head).unwrap_or(0);
    head[..n].starts_with(tn_codec::container::MAGIC) || head[..n].starts_with(crate::backend::mock::MOCK_MAGIC)
}

/// Turn the address bar's text into a place. A relative path is taken from `current`
/// (a folder); `~` is the home folder. A path that goes on past a `.tnc` file leads inside
/// it: `/home/anna/notes.tnc/letters`.
pub fn resolve(text: &str, current: Option<&Path>, home: Option<&Path>) -> Resolved {
    let Some(norm) = normalize(text, cfg!(windows)) else {
        return if cfg!(windows) { Resolved::Go(Location::Drives) } else { Resolved::NotFound(text.to_string()) };
    };
    if norm.is_empty() {
        return Resolved::NotFound(String::new());
    }
    let mut path = if norm == "~" {
        home.map(|h| h.to_path_buf()).unwrap_or_else(|| PathBuf::from(&norm))
    } else if let Some(rest) = norm.strip_prefix("~/").or_else(|| norm.strip_prefix("~\\")) {
        home.map(|h| h.join(rest)).unwrap_or_else(|| PathBuf::from(&norm))
    } else {
        PathBuf::from(&norm)
    };
    if path.is_relative() {
        if let Some(c) = current {
            path = c.join(path);
        }
    }
    if path.is_dir() {
        return Resolved::Go(Location::Dir(path));
    }
    if path.is_file() {
        return if is_tnc_file(&path) { Resolved::Go(Location::archive(&path, "")) } else { Resolved::File(path) };
    }
    // a path that continues inside a .tnc file
    let mut inner: Vec<String> = Vec::new();
    let mut p = path.as_path();
    while let (Some(parent), Some(name)) = (p.parent(), p.file_name()) {
        inner.push(name.to_string_lossy().to_string());
        p = parent;
        if p.is_file() {
            if is_tnc_file(p) {
                inner.reverse();
                return Resolved::Go(Location::archive(p, &inner.join("/")));
            }
            break;
        }
        if p.is_dir() {
            break;
        }
    }
    Resolved::NotFound(path.to_string_lossy().to_string())
}

/// The folders offered under "Places", with their names: home, desktop, documents,
/// downloads (those that exist), then the drives (Windows) or the root (elsewhere).
pub fn places() -> Vec<(String, Location)> {
    let mut out = Vec::new();
    if let Some(u) = directories::UserDirs::new() {
        let home = u.home_dir().to_path_buf();
        out.push(("Home".to_string(), Location::Dir(home)));
        for (name, dir) in [("Desktop", u.desktop_dir()), ("Documents", u.document_dir()), ("Downloads", u.download_dir())] {
            if let Some(d) = dir.filter(|d| d.is_dir()) {
                out.push((name.to_string(), Location::Dir(d.to_path_buf())));
            }
        }
    }
    if cfg!(windows) {
        out.push((DRIVES_NAME.to_string(), Location::Drives));
        for d in crate::browse::drive_roots() {
            out.push((d.to_string_lossy().to_string(), Location::Dir(d)));
        }
    } else {
        out.push(("Computer (/)".to_string(), Location::Dir(PathBuf::from("/"))));
    }
    out
}

/// The home folder, if known.
pub fn home() -> Option<PathBuf> {
    directories::UserDirs::new().map(|u| u.home_dir().to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::temp_dir;

    #[test]
    fn addresses_are_cleaned_unix() {
        let n = |s: &str| normalize(s, false).unwrap();
        assert_eq!(n("  /home/anna/  "), "/home/anna");
        assert_eq!(n("\"/home/anna/My Files\""), "/home/anna/My Files");
        assert_eq!(n("/home//anna///x/"), "/home/anna/x");
        assert_eq!(n("/"), "/");
        assert_eq!(n("file:///home/anna/My%20Files"), "/home/anna/My Files");
        assert_eq!(n("~/notes.tnc/letters"), "~/notes.tnc/letters");
        assert_eq!(n(""), "");
    }

    #[test]
    fn addresses_are_cleaned_windows() {
        let n = |s: &str| normalize(s, true);
        assert_eq!(n("c:"), Some("C:\\".into()));
        assert_eq!(n("c:\\"), Some("C:\\".into()));
        assert_eq!(n("d:/Users/anna/"), Some("D:\\Users\\anna".into()));
        assert_eq!(n("C:\\Users\\\\anna\\notes.tnc\\letters\\"), Some("C:\\Users\\anna\\notes.tnc\\letters".into()));
        assert_eq!(n("\\\\server\\share\\docs\\"), Some("\\\\server\\share\\docs".into()));
        assert_eq!(n("\\\\server\\share\\"), Some("\\\\server\\share\\".into()));
        assert_eq!(n("file:///C:/Users/anna/My%20Files"), Some("C:\\Users\\anna\\My Files".into()));
        assert_eq!(n("This PC"), None);
        assert_eq!(n(" computer "), None);
        assert_eq!(n("\"C:\\Program Files\""), Some("C:\\Program Files".into()));
    }

    #[test]
    fn locations_go_up_and_show_themselves() {
        let a = Location::archive(Path::new("/home/anna/notes.tnc"), "letters/2019/");
        assert_eq!(a, Location::Archive { file: "/home/anna/notes.tnc".into(), inner: "letters/2019".into() });
        let sep = std::path::MAIN_SEPARATOR;
        assert_eq!(a.address(), format!("/home/anna/notes.tnc{sep}letters{sep}2019"));
        assert_eq!(a.leaf_name().as_deref(), Some("2019"));
        let up = a.parent().unwrap();
        assert_eq!(up, Location::archive(Path::new("/home/anna/notes.tnc"), "letters"));
        let top = up.parent().unwrap();
        assert_eq!(top, Location::archive(Path::new("/home/anna/notes.tnc"), ""));
        assert_eq!(top.leaf_name().as_deref(), Some("notes.tnc"));
        assert_eq!(top.parent(), Some(Location::Dir("/home/anna".into())));
        assert_eq!(top.disk_folder(), Some(Path::new("/home/anna")));
        assert_eq!(Location::Dir("/home".into()).parent(), Some(Location::Dir("/".into())));
        #[cfg(unix)]
        assert_eq!(Location::Dir("/".into()).parent(), None);
        #[cfg(windows)]
        assert_eq!(Location::Dir("C:\\".into()).parent(), Some(Location::Drives));
        assert_eq!(Location::Drives.parent(), None);
        assert_eq!(Location::Drives.address(), "This PC");
    }

    #[test]
    fn addresses_resolve_to_folders_files_and_archive_insides() {
        let d = temp_dir("location-resolve");
        std::fs::create_dir_all(d.join("Letters/2019")).unwrap();
        std::fs::write(d.join("plain.txt"), b"hello").unwrap();
        let mut tnc = crate::backend::mock::MOCK_MAGIC.to_vec();
        tnc.extend_from_slice(b"{}\n");
        std::fs::write(d.join("notes.tnc"), &tnc).unwrap();
        std::fs::write(d.join("fake.tnc"), b"not really").unwrap();
        let r = |s: &str| resolve(s, Some(&d), Some(&d));
        assert_eq!(r(&d.join("Letters").to_string_lossy()), Resolved::Go(Location::Dir(d.join("Letters"))));
        assert_eq!(r("Letters/2019"), Resolved::Go(Location::Dir(d.join("Letters/2019"))));
        assert_eq!(r("~/Letters"), Resolved::Go(Location::Dir(d.join("Letters"))));
        assert_eq!(r("plain.txt"), Resolved::File(d.join("plain.txt")));
        assert_eq!(r("notes.tnc"), Resolved::Go(Location::archive(&d.join("notes.tnc"), "")));
        assert_eq!(r(&format!("{}/a/b", d.join("notes.tnc").display())), Resolved::Go(Location::archive(&d.join("notes.tnc"), "a/b")));
        assert_eq!(r("fake.tnc"), Resolved::File(d.join("fake.tnc")), "the contents decide, not the name");
        assert!(matches!(r("fake.tnc/inside"), Resolved::NotFound(_)));
        assert!(matches!(r("nothing/here"), Resolved::NotFound(_)));
        assert!(matches!(r("   "), Resolved::NotFound(_)));
    }
}
