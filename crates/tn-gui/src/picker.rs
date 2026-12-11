//! Native "open file" / "choose folder" dialogs. Behind a trait so that tests (and machines
//! without a desktop) never open one.

use std::path::PathBuf;

pub trait Picker {
    fn pick_files(&mut self) -> Vec<PathBuf>;
    fn pick_folder(&mut self, title: &str) -> Option<PathBuf>;
}

/// The system's own dialogs (via `rfd`: GTK/portal on Linux, Cocoa on macOS, Win32 on Windows).
pub struct NativePicker;

/// While a dialog is open the UI thread waits in it: the start-up watchdog (`rescue.rs`) knows.
impl Picker for NativePicker {
    fn pick_files(&mut self) -> Vec<PathBuf> {
        let _open = crate::rescue::DialogOpen::new();
        rfd::FileDialog::new().set_title("Add files").pick_files().unwrap_or_default()
    }
    fn pick_folder(&mut self, title: &str) -> Option<PathBuf> {
        let _open = crate::rescue::DialogOpen::new();
        rfd::FileDialog::new().set_title(title).pick_folder()
    }
}

/// Answers with fixed paths (tests).
#[derive(Default)]
pub struct ScriptedPicker {
    pub files: Vec<PathBuf>,
    pub folder: Option<PathBuf>,
}

impl Picker for ScriptedPicker {
    fn pick_files(&mut self) -> Vec<PathBuf> {
        self.files.clone()
    }
    fn pick_folder(&mut self, _title: &str) -> Option<PathBuf> {
        self.folder.clone()
    }
}
