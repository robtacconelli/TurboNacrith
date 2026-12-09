//! What a folder holds, as the list shows it: folders on disk (read off the UI thread),
//! the inside of a `.tnc` file (from its file table: nothing is decoded), the drives of a
//! Windows computer. Sorting rules of the list.

use crate::backend::{EntryType, TncInfo};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemKind {
    Folder,
    File,
    /// a symbolic link (or a Windows reparse point): shown as such; `to_folder` when it
    /// leads to a folder, which can be opened like one (one level at a time, never walked)
    Link { to_folder: bool },
    Drive,
}

/// One row of the list.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    /// as shown (a name that is not valid Unicode is shown with replacement characters)
    pub name: String,
    /// lower-case name, for sorting and type-to-find
    pub key: String,
    /// on disk: the real path (operations use this, never the shown name). Inside an
    /// archive: empty.
    pub path: PathBuf,
    /// inside an archive: the entry's path in the archive (`/`-separated)
    pub inner: String,
    pub kind: ItemKind,
    /// bytes (files; folders inside an archive: everything below; drives: capacity)
    pub size: Option<u64>,
    /// seconds since 1970
    pub modified: Option<i64>,
    /// hidden (Unix: the name starts with a dot; Windows: hidden or system attribute)
    pub hidden: bool,
    /// the name ends in `.tnc`
    pub tnc: bool,
    /// the "Type" column
    pub type_label: String,
    /// where a link points
    pub target: Option<String>,
}

impl Item {
    pub fn new(name: String, path: PathBuf, inner: String, kind: ItemKind) -> Item {
        let tnc = kind != ItemKind::Folder && kind != ItemKind::Drive && has_tnc_extension(&name);
        Item { key: name.to_lowercase(), type_label: type_label(&name, kind), name, path, inner, kind, size: None, modified: None, hidden: false, tnc, target: None }
    }
    /// Opens like a folder (a folder, a drive, a link to a folder).
    pub fn is_folder_like(&self) -> bool {
        matches!(self.kind, ItemKind::Folder | ItemKind::Drive | ItemKind::Link { to_folder: true })
    }
}

pub fn has_tnc_extension(name: &str) -> bool {
    name.len() > 4 && name[name.len() - 4..].eq_ignore_ascii_case(".tnc")
}

/// "Folder", "TurboNacrith file", "TXT file", "File".
pub fn type_label(name: &str, kind: ItemKind) -> String {
    match kind {
        ItemKind::Folder => "Folder".into(),
        ItemKind::Drive => "Drive".into(),
        ItemKind::Link { to_folder: true } => "Link to a folder".into(),
        ItemKind::Link { to_folder: false } => "Link".into(),
        ItemKind::File if has_tnc_extension(name) => "TurboNacrith file".into(),
        ItemKind::File => match name.rfind('.') {
            Some(i) if i > 0 && i + 1 < name.len() && name.len() - i <= 9 => format!("{} file", name[i + 1..].to_uppercase()),
            _ => "File".into(),
        },
    }
}

/// Why a folder could not be listed, in plain words.
pub fn list_error_text(e: &std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::PermissionDenied => "You do not have permission to open this folder.".into(),
        std::io::ErrorKind::NotFound => "This folder does not exist any more (it may have been moved, renamed or deleted).".into(),
        _ => format!("This folder cannot be read ({e})."),
    }
}

fn unix_secs(t: std::io::Result<std::time::SystemTime>) -> Option<i64> {
    let t = t.ok()?;
    Some(match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs() as i64,
        Err(e) => -(e.duration().as_secs() as i64),
    })
}

#[cfg(windows)]
fn hidden_attr(md: &std::fs::Metadata, _name: &str) -> bool {
    use std::os::windows::fs::MetadataExt;
    // FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM
    md.file_attributes() & 0x6 != 0
}
#[cfg(not(windows))]
fn hidden_attr(_md: &std::fs::Metadata, name: &str) -> bool {
    name.starts_with('.')
}

/// Read a folder: one row per entry, links not followed (only looked at, to say where
/// they lead). Our own unfinished outputs (`*.part` next to a job) are listed like any file.
pub fn list_dir(dir: &Path) -> std::io::Result<Vec<Item>> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let Ok(e) = e else { continue };
        let path = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        // the entry's own metadata: a link is not followed
        let md = e.metadata();
        let ft = md.as_ref().map(|m| m.file_type()).ok();
        let kind = match ft {
            Some(t) if t.is_symlink() => ItemKind::Link { to_folder: std::fs::metadata(&path).map(|m| m.is_dir()).unwrap_or(false) },
            Some(t) if t.is_dir() => ItemKind::Folder,
            _ => ItemKind::File,
        };
        let mut it = Item::new(name, path, String::new(), kind);
        if let Ok(md) = &md {
            if kind == ItemKind::File {
                it.size = Some(md.len());
            }
            it.modified = unix_secs(md.modified());
            it.hidden = hidden_attr(md, &it.name);
        }
        if matches!(kind, ItemKind::Link { .. }) {
            it.target = std::fs::read_link(&it.path).ok().map(|t| t.to_string_lossy().to_string());
            if let Ok(m) = std::fs::metadata(&it.path) {
                if m.is_file() {
                    it.size = Some(m.len());
                    it.tnc = has_tnc_extension(&it.name);
                }
            }
        }
        out.push(it);
    }
    Ok(out)
}

/// The rows of a folder inside an archive (`inner`, "" = the top). Folders that have no
/// entry of their own (they are implied by the paths below them) appear too, with the size
/// of everything below them. A single-file `.tnc` shows its one file, named after the
/// `.tnc` file without its extension.
pub fn list_archive(info: &TncInfo, file: &Path, inner: &str) -> Vec<Item> {
    let inner = inner.trim_matches('/');
    if !info.archive {
        let fname = file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let name = single_name(&fname);
        let mut it = Item::new(name.clone(), PathBuf::new(), name, ItemKind::File);
        it.size = info.body.as_ref().map(|b| b.original_bytes).or(info.original_bytes);
        it.modified = std::fs::metadata(file).ok().and_then(|m| unix_secs(m.modified()));
        return if inner.is_empty() { vec![it] } else { Vec::new() };
    }
    let prefix = if inner.is_empty() { String::new() } else { format!("{inner}/") };
    let mut out: Vec<Item> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for e in &info.entries {
        let Some(rest) = e.path.strip_prefix(&prefix) else { continue };
        if rest.is_empty() {
            continue;
        }
        let (name, deeper) = match rest.split_once('/') {
            Some((a, _)) => (a, true),
            None => (rest, false),
        };
        let kind = if deeper || e.kind == EntryType::Folder {
            ItemKind::Folder
        } else if e.kind == EntryType::Link {
            ItemKind::Link { to_folder: false }
        } else {
            ItemKind::File
        };
        let i = *at.entry(name.to_string()).or_insert_with(|| {
            let mut it = Item::new(name.to_string(), PathBuf::new(), format!("{prefix}{name}"), kind);
            it.hidden = name.starts_with('.');
            if kind == ItemKind::Folder {
                it.size = Some(0);
            }
            out.push(it);
            out.len() - 1
        });
        let it = &mut out[i];
        if e.kind == EntryType::File {
            if deeper {
                *it.size.get_or_insert(0) += e.size;
            } else {
                it.size = Some(e.size);
            }
        }
        if !deeper {
            it.modified = e.modified_unix;
        }
    }
    out
}

/// The name of the one file in a single-file `.tnc`: the file's name without `.tnc`.
pub fn single_name(tnc_name: &str) -> String {
    if has_tnc_extension(tnc_name) {
        tnc_name[..tnc_name.len() - 4].to_string()
    } else {
        format!("{tnc_name} (contents)")
    }
}

/// The drive roots of this computer (`C:\`, `D:\`, ...), from the system's own list.
#[cfg(windows)]
pub fn drive_roots() -> Vec<PathBuf> {
    // SAFETY: GetLogicalDrives takes no arguments and returns a bit mask.
    let mask = unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() };
    (0..26u32).filter(|i| mask & (1 << i) != 0).map(|i| PathBuf::from(format!("{}:\\", (b'A' + i as u8) as char))).collect()
}
#[cfg(not(windows))]
pub fn drive_roots() -> Vec<PathBuf> {
    Vec::new()
}

/// The rows of the drive list (Windows). Removable and network drives are not asked for
/// their size (a sleeping disc or a lost network would make the list wait).
pub fn list_drives() -> Vec<Item> {
    drive_roots()
        .into_iter()
        .map(|root| {
            let name = root.to_string_lossy().to_string();
            #[cfg_attr(not(windows), allow(unused_mut))]
            let mut it = Item::new(name, root.clone(), String::new(), ItemKind::Drive);
            #[cfg(windows)]
            {
                use std::os::windows::ffi::OsStrExt;
                use windows_sys::Win32::Storage::FileSystem::{GetDiskFreeSpaceExW, GetDriveTypeW};
                let wide: Vec<u16> = root.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
                // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the calls.
                let t = unsafe { GetDriveTypeW(wide.as_ptr()) };
                it.type_label = match t {
                    2 => "Removable drive",
                    3 => "Local disk",
                    4 => "Network drive",
                    5 => "CD/DVD drive",
                    6 => "RAM disk",
                    _ => "Drive",
                }
                .to_string();
                if t == 3 || t == 6 {
                    let mut total = 0u64;
                    // SAFETY: valid string, and a valid pointer for the total; the others may be null.
                    if unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), std::ptr::null_mut(), &mut total, std::ptr::null_mut()) } != 0 {
                        it.size = Some(total);
                    }
                }
            }
            it
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum SortKey {
    #[default]
    Name,
    Size,
    Type,
    Modified,
}

/// "file2" before "file10"; case does not matter (ties: the exact name).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (mut x, mut y) = (a.as_bytes(), b.as_bytes());
    loop {
        match (x.first(), y.first()) {
            (None, None) => return Ordering::Equal,
            (None, _) => return Ordering::Less,
            (_, None) => return Ordering::Greater,
            (Some(c), Some(d)) if c.is_ascii_digit() && d.is_ascii_digit() => {
                let n = x.iter().take_while(|c| c.is_ascii_digit()).count();
                let m = y.iter().take_while(|c| c.is_ascii_digit()).count();
                let (p, q) = (&x[..n], &y[..m]);
                let strip = |s: &[u8]| -> usize { s.iter().take_while(|c| **c == b'0').count().min(s.len().saturating_sub(1)) };
                let (p2, q2) = (&p[strip(p)..], &q[strip(q)..]);
                let o = p2.len().cmp(&q2.len()).then_with(|| p2.cmp(q2));
                if o != Ordering::Equal {
                    return o;
                }
                x = &x[n..];
                y = &y[m..];
            }
            (Some(_), Some(_)) => {
                // compare one character (UTF-8 sequences compare in code-point order)
                let cx = std::str::from_utf8(x).ok().and_then(|s| s.chars().next());
                let cy = std::str::from_utf8(y).ok().and_then(|s| s.chars().next());
                match (cx, cy) {
                    (Some(c), Some(d)) => {
                        if c != d {
                            return c.cmp(&d);
                        }
                        x = &x[c.len_utf8()..];
                        y = &y[d.len_utf8()..];
                    }
                    _ => return x.cmp(y),
                }
            }
        }
    }
}

/// Order `view` (indices into `items`): folders (and drives, links to folders) first,
/// whatever the order; then by `key`, ties by name.
pub fn sort_view(items: &[Item], view: &mut [usize], key: SortKey, ascending: bool) {
    view.sort_by(|&a, &b| {
        let (x, y) = (&items[a], &items[b]);
        let group = |i: &Item| if i.is_folder_like() { 0 } else { 1 };
        let by_name = || natural_cmp(&x.key, &y.key).then_with(|| x.name.cmp(&y.name));
        let o = match key {
            SortKey::Name => by_name(),
            SortKey::Size => x.size.cmp(&y.size).then_with(by_name),
            SortKey::Type => x.type_label.cmp(&y.type_label).then_with(by_name),
            SortKey::Modified => x.modified.cmp(&y.modified).then_with(by_name),
        };
        group(x).cmp(&group(y)).then(if ascending { o } else { o.reverse() })
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::EntryInfo;
    use crate::testutil::temp_dir;

    #[test]
    fn natural_order() {
        let mut v = vec!["file10.txt", "File2.txt", "file1.txt", "a", "file02.txt", "Zeta", "éclair", "b10", "b9"];
        v.sort_by(|a, b| natural_cmp(&a.to_lowercase(), &b.to_lowercase()));
        assert_eq!(v, ["a", "b9", "b10", "file1.txt", "File2.txt", "file02.txt", "file10.txt", "Zeta", "éclair"]);
        assert_eq!(natural_cmp("x", "x"), Ordering::Equal);
        assert_eq!(natural_cmp("x1", "x"), Ordering::Greater);
    }

    #[test]
    fn types_and_extensions() {
        assert_eq!(type_label("book.txt", ItemKind::File), "TXT file");
        assert_eq!(type_label("book.TNC", ItemKind::File), "TurboNacrith file");
        assert_eq!(type_label("README", ItemKind::File), "File");
        assert_eq!(type_label(".profile", ItemKind::File), "File");
        assert_eq!(type_label("x.verylongextension", ItemKind::File), "File");
        assert_eq!(type_label("Letters", ItemKind::Folder), "Folder");
        assert!(has_tnc_extension("a.tnc") && !has_tnc_extension(".tnc") && !has_tnc_extension("a.tnc.part"));
        assert_eq!(single_name("book.txt.tnc"), "book.txt");
        assert_eq!(single_name("weird"), "weird (contents)");
    }

    #[test]
    fn folders_are_listed_with_links_hidden_files_and_odd_names() {
        let d = temp_dir("browse-list");
        std::fs::create_dir_all(d.join("Letters")).unwrap();
        std::fs::write(d.join("book.txt"), b"hello world").unwrap();
        std::fs::write(d.join(".secret"), b"x").unwrap();
        // Windows hides by attribute, not by a leading dot
        #[cfg(windows)]
        {
            let st = std::process::Command::new("attrib").arg("+h").arg(d.join(".secret")).status().unwrap();
            assert!(st.success());
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(d.join("Letters"), d.join("to-letters")).unwrap();
            std::os::unix::fs::symlink(&d, d.join("Letters/loop")).unwrap();
            std::os::unix::fs::symlink(d.join("missing"), d.join("broken")).unwrap();
        }
        // a name that is not valid UTF-8 (macOS file systems refuse to create one: EILSEQ)
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            use std::os::unix::ffi::OsStrExt;
            std::fs::write(d.join(std::ffi::OsStr::from_bytes(b"bad-\xff-name.txt")), b"z").unwrap();
        }
        let items = list_dir(&d).unwrap();
        let get = |n: &str| items.iter().find(|i| i.name == n).unwrap_or_else(|| panic!("{n} in {items:?}"));
        assert_eq!(get("Letters").kind, ItemKind::Folder);
        assert_eq!((get("book.txt").kind, get("book.txt").size), (ItemKind::File, Some(11)));
        assert!(get(".secret").hidden && !get("book.txt").hidden);
        #[cfg(unix)]
        {
            assert_eq!(get("to-letters").kind, ItemKind::Link { to_folder: true });
            assert_eq!(get("broken").kind, ItemKind::Link { to_folder: false });
            assert!(get("to-letters").target.as_deref().unwrap().ends_with("Letters"));
            // shown lossily, operated on by the real path
            #[cfg(not(target_os = "macos"))]
            {
                let bad = get("bad-\u{fffd}-name.txt");
                assert!(bad.path.exists() && bad.path.file_name().unwrap().len() == 14);
            }
            // a link back up is just a row: listing never walks into it
            let inner = list_dir(&d.join("Letters")).unwrap();
            assert_eq!(inner[0].kind, ItemKind::Link { to_folder: true });
        }
        let err = list_dir(&d.join("nope")).unwrap_err();
        assert!(list_error_text(&err).contains("does not exist"));
    }

    fn entry(kind: EntryType, path: &str, size: u64) -> EntryInfo {
        EntryInfo { kind, path: path.into(), size, modified_unix: Some(1_700_000_000) }
    }

    #[test]
    fn archive_folders_from_the_file_table() {
        let info = TncInfo {
            archive: true,
            entries: vec![
                entry(EntryType::Folder, "proj", 0),
                entry(EntryType::Folder, "proj/empty", 0),
                entry(EntryType::File, "proj/a.txt", 10),
                entry(EntryType::File, "proj/deep/er/b.txt", 20),
                entry(EntryType::File, "proj/deep/c.txt", 5),
                entry(EntryType::Link, "proj/link", 0),
                entry(EntryType::File, "top.txt", 7),
            ],
            ..Default::default()
        };
        let f = Path::new("/x/p.tnc");
        let names = |v: &[Item]| v.iter().map(|i| (i.name.clone(), i.kind, i.size)).collect::<Vec<_>>();
        assert_eq!(names(&list_archive(&info, f, "")), [("proj".to_string(), ItemKind::Folder, Some(35)), ("top.txt".to_string(), ItemKind::File, Some(7))]);
        let proj = list_archive(&info, f, "proj");
        assert_eq!(
            names(&proj),
            [
                ("empty".to_string(), ItemKind::Folder, Some(0)),
                ("a.txt".to_string(), ItemKind::File, Some(10)),
                ("deep".to_string(), ItemKind::Folder, Some(25)),
                ("link".to_string(), ItemKind::Link { to_folder: false }, None)
            ]
        );
        assert_eq!(proj[2].inner, "proj/deep");
        assert_eq!(proj[1].modified, Some(1_700_000_000));
        assert!(list_archive(&info, f, "proj/nothing").is_empty());
        // a single file
        let one = TncInfo { archive: false, original_bytes: Some(1234), ..Default::default() };
        let v = list_archive(&one, Path::new("/x/book.txt.tnc"), "");
        assert_eq!((v[0].name.as_str(), v[0].inner.as_str(), v[0].size, v[0].tnc), ("book.txt", "book.txt", Some(1234), false));
    }

    #[test]
    fn folders_first_then_the_chosen_order() {
        let mk = |n: &str, k: ItemKind, size: Option<u64>, m: i64| {
            let mut i = Item::new(n.into(), PathBuf::from(n), String::new(), k);
            i.size = size;
            i.modified = Some(m);
            i
        };
        let items = vec![mk("b.txt", ItemKind::File, Some(5), 3), mk("Zed", ItemKind::Folder, None, 1), mk("a.jpg", ItemKind::File, Some(50), 2), mk("alpha", ItemKind::Folder, None, 9), mk("c.tnc", ItemKind::File, Some(1), 5)];
        let order = |key, asc| {
            let mut v: Vec<usize> = (0..items.len()).collect();
            sort_view(&items, &mut v, key, asc);
            v.iter().map(|&i| items[i].name.as_str()).collect::<Vec<_>>()
        };
        assert_eq!(order(SortKey::Name, true), ["alpha", "Zed", "a.jpg", "b.txt", "c.tnc"]);
        assert_eq!(order(SortKey::Name, false), ["Zed", "alpha", "c.tnc", "b.txt", "a.jpg"]);
        assert_eq!(order(SortKey::Size, false), ["Zed", "alpha", "a.jpg", "b.txt", "c.tnc"], "folders have no size: by name, reversed too");
        assert_eq!(order(SortKey::Modified, true), ["Zed", "alpha", "a.jpg", "b.txt", "c.tnc"]);
        assert_eq!(order(SortKey::Type, true), ["alpha", "Zed", "a.jpg", "b.txt", "c.tnc"]);
    }
}
