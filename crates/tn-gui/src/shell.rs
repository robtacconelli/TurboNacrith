//! What the operating system does for us: open a file with its default program, show a
//! file in the system's file manager, move files to the recycle bin / trash. Behind a trait,
//! so that tests never open programs and never touch a real trash.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrashError {
    /// there is no trash for these files (some network drives, some file systems)
    Unavailable(String),
    /// the trash exists but moving failed (in use, no permission...)
    Failed(String),
}

impl TrashError {
    pub fn text(&self) -> &str {
        match self {
            TrashError::Unavailable(s) | TrashError::Failed(s) => s,
        }
    }
}

pub trait Shell: Send + Sync {
    /// Open with the default program (a folder: in the system's file manager).
    fn open(&self, path: &Path) -> Result<(), String>;
    /// Show the file selected in the system's file manager.
    fn reveal(&self, path: &Path) -> Result<(), String>;
    /// Move to the recycle bin / trash.
    fn trash(&self, paths: &[PathBuf]) -> Result<(), TrashError>;
}

/// The real thing.
pub struct SystemShell;

impl Shell for SystemShell {
    fn open(&self, path: &Path) -> Result<(), String> {
        open::that_detached(path).map_err(|e| e.to_string())
    }

    fn reveal(&self, path: &Path) -> Result<(), String> {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // explorer wants "/select," and the path in one argument
            let mut arg = std::ffi::OsString::from("/select,\"");
            arg.push(path.as_os_str());
            arg.push("\"");
            return std::process::Command::new("explorer.exe").raw_arg(arg).spawn().map(|_| ()).map_err(|e| e.to_string());
        }
        #[cfg(target_os = "macos")]
        {
            return std::process::Command::new("open").arg("-R").arg(path).spawn().map(|_| ()).map_err(|e| e.to_string());
        }
        #[allow(unreachable_code)]
        {
            // elsewhere: open the folder that holds it
            let dir = if path.is_dir() { path } else { path.parent().unwrap_or(path) };
            open::that_detached(dir).map_err(|e| e.to_string())
        }
    }

    fn trash(&self, paths: &[PathBuf]) -> Result<(), TrashError> {
        // whatever the reason, the answer for the user is the same question: delete for good?
        trash::delete_all(paths).map_err(|e| match e {
            trash::Error::TargetedRoot => TrashError::Failed("a drive or the top folder cannot be moved to the trash".into()),
            e => TrashError::Unavailable(e.to_string()),
        })
    }
}

/// For tests: records what was asked; "trash" moves files into a folder of the test.
pub struct FakeShell {
    pub log: Mutex<Vec<String>>,
    /// where trashed files go; `None`: there is no trash
    pub trash_dir: Option<PathBuf>,
}

impl FakeShell {
    pub fn new(trash_dir: Option<PathBuf>) -> FakeShell {
        FakeShell { log: Mutex::new(Vec::new()), trash_dir }
    }
    pub fn calls(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
}

impl Shell for FakeShell {
    fn open(&self, path: &Path) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("open {}", path.display()));
        Ok(())
    }
    fn reveal(&self, path: &Path) -> Result<(), String> {
        self.log.lock().unwrap().push(format!("reveal {}", path.display()));
        Ok(())
    }
    fn trash(&self, paths: &[PathBuf]) -> Result<(), TrashError> {
        let Some(dir) = &self.trash_dir else {
            self.log.lock().unwrap().push("trash unavailable".to_string());
            return Err(TrashError::Unavailable("there is no trash on this drive (test)".into()));
        };
        std::fs::create_dir_all(dir).map_err(|e| TrashError::Failed(e.to_string()))?;
        for p in paths {
            self.log.lock().unwrap().push(format!("trash {}", p.display()));
            let to = dir.join(p.file_name().unwrap_or_default());
            std::fs::rename(p, crate::files::unique_path(&to, &|_| false)).map_err(|e| TrashError::Failed(e.to_string()))?;
        }
        Ok(())
    }
}

/// Delete for good (only after the user confirmed twice: there was no trash). A link is
/// removed itself, never what it points to; a folder with everything in it (the standard
/// library does not follow links inside it).
pub fn delete_permanently(paths: &[PathBuf]) -> Result<(), String> {
    for p in paths {
        let md = std::fs::symlink_metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let r = if md.is_dir() { std::fs::remove_dir_all(p) } else { std::fs::remove_file(p) };
        r.map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}

/// Why a new name cannot be used, in plain words (`None`: it can).
pub fn name_problem(name: &str) -> Option<&'static str> {
    if name.trim().is_empty() {
        return Some("The name cannot be empty.");
    }
    if name == "." || name == ".." {
        return Some("This name is reserved.");
    }
    if name.contains('/') || name.contains('\0') || (cfg!(windows) && name.contains('\\')) {
        return Some("A name cannot contain a slash.");
    }
    if cfg!(windows) {
        if let Some(why) = tn_codec::archive::windows_name_problem(name) {
            return Some(match why {
                "character not allowed in Windows file names" => "A name cannot contain any of \\ / : * ? \" < > |",
                "name ends with a dot or a space" => "A name cannot end with a dot or a space.",
                _ => "This name is reserved by Windows.",
            });
        }
    }
    if name.len() > 255 {
        return Some("The name is too long.");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::temp_dir;

    #[test]
    fn fake_trash_and_permanent_delete_stay_in_the_test_folder() {
        let d = temp_dir("shell-trash");
        std::fs::create_dir_all(d.join("work/sub")).unwrap();
        std::fs::write(d.join("work/a.txt"), b"a").unwrap();
        std::fs::write(d.join("work/sub/b.txt"), b"b").unwrap();
        let s = FakeShell::new(Some(d.join("trash")));
        s.trash(&[d.join("work/a.txt"), d.join("work/sub")]).unwrap();
        assert!(!d.join("work/a.txt").exists() && d.join("trash/a.txt").exists() && d.join("trash/sub/b.txt").exists());
        let none = FakeShell::new(None);
        assert!(matches!(none.trash(&[d.join("work")]), Err(TrashError::Unavailable(_))));
        #[cfg(unix)]
        {
            // a link to a folder is removed itself, not what it leads to
            std::os::unix::fs::symlink(d.join("trash"), d.join("work/link")).unwrap();
            delete_permanently(&[d.join("work/link")]).unwrap();
            assert!(d.join("trash/a.txt").exists());
        }
        delete_permanently(&[d.join("work")]).unwrap();
        assert!(!d.join("work").exists());
        assert!(delete_permanently(&[d.join("work")]).is_err());
    }

    #[test]
    fn names() {
        assert!(name_problem("").is_some() && name_problem("  ").is_some() && name_problem("a/b").is_some() && name_problem("..").is_some());
        assert!(name_problem("Letters 2019").is_none() && name_problem(".hidden").is_none());
        assert!(name_problem(&"x".repeat(300)).is_some());
    }
}
