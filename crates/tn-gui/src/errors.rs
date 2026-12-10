//! Errors as the user sees them: a short title, one or two plain sentences, a suggestion,
//! and the technical message for the details view.

use crate::fmt;
use tn_codec::FormatError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Cancelled,
    /// not a TurboNacrith file at all
    NotTnc,
    /// bytes are wrong (checksum mismatch, impossible values)
    Damaged,
    /// the file stops early (interrupted copy or download)
    Incomplete,
    /// written by a newer version of the app
    NewerVersion,
    /// the language model files are not there (and were not downloaded)
    ModelMissing,
    /// downloading the model failed
    ModelDownload,
    /// model files are present but are not the exact ones the file needs
    ModelMismatch,
    OutOfGpuMemory,
    /// the graphics card or its driver failed in another way
    GpuProblem,
    /// the graphics card computes wrong results (the engine's self-test): it is not used
    GpuUnusable,
    OutputExists,
    DiskFull,
    NoPermission,
    FileMissing,
    Other,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UserError {
    pub kind: ErrorKind,
    pub title: String,
    pub message: String,
    /// what the user can do about it
    pub hint: Option<String>,
    /// the technical message, shown on request
    pub details: String,
}

impl std::fmt::Display for UserError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}: {}", self.title, self.message)
    }
}

impl std::error::Error for UserError {}

/// "block 3 (original bytes 12582912..16777216)" found in a message of tn-codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRef {
    pub index: u64,
    pub bytes: Option<(u64, u64)>,
}

pub fn find_block(msg: &str) -> Option<BlockRef> {
    let at = msg.find("block ")?;
    let rest = &msg[at + 6..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let index: u64 = digits.parse().ok()?;
    let bytes = rest.find("original bytes ").and_then(|p| {
        let r = &rest[p + 15..];
        let a: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
        let r2 = r[a.len()..].strip_prefix("..")?;
        let b: String = r2.chars().take_while(|c| c.is_ascii_digit()).collect();
        Some((a.parse().ok()?, b.parse().ok()?))
    });
    Some(BlockRef { index, bytes })
}

fn where_in_file(msg: &str) -> String {
    match find_block(msg) {
        Some(BlockRef { index, bytes: Some((a, b)) }) => {
            format!(" The damaged part is block {index}, which holds {} to {} of the original file.", fmt::size(a), fmt::size(b))
        }
        Some(BlockRef { index, bytes: None }) => format!(" The damaged part is block {index}."),
        None => String::new(),
    }
}

impl UserError {
    pub fn new(kind: ErrorKind, title: &str, message: impl Into<String>, hint: Option<&str>, details: impl Into<String>) -> UserError {
        UserError { kind, title: title.to_string(), message: message.into(), hint: hint.map(|s| s.to_string()), details: details.into() }
    }

    pub fn cancelled() -> UserError {
        UserError::new(ErrorKind::Cancelled, "Cancelled", "Stopped at your request. Nothing was left behind.", None, "cancelled by the user")
    }

    pub fn is_cancelled(&self) -> bool {
        self.kind == ErrorKind::Cancelled
    }

    pub fn output_exists(path: &std::path::Path) -> UserError {
        UserError::new(
            ErrorKind::OutputExists,
            "A file with that name already exists",
            format!("\"{}\" is already there, and nothing is ever overwritten without asking.", path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()),
            Some("Choose \"Keep both\" or pick another folder."),
            format!("output exists: {}", path.display()),
        )
    }

    pub fn other(details: impl Into<String>) -> UserError {
        let details = details.into();
        UserError::new(ErrorKind::Other, "Something went wrong", first_sentence(&details), None, details)
    }

    /// An error of the `.tnc` container layer.
    pub fn from_format(e: &FormatError) -> UserError {
        let details = e.to_string();
        match e {
            FormatError::BadMagic => UserError::new(
                ErrorKind::NotTnc,
                "This is not a TurboNacrith file",
                "The file does not start the way a .tnc file does. It may be another kind of file with the wrong name.",
                Some("Only files made with TurboNacrith can be extracted."),
                details,
            ),
            FormatError::UnsupportedVersion(_) | FormatError::UnsupportedNumerics(_) | FormatError::UnknownCritical(_) => UserError::new(
                ErrorKind::NewerVersion,
                "This file needs a newer version",
                "The file was made with a newer version of TurboNacrith than this one.",
                Some("Update TurboNacrith, then try again."),
                details,
            ),
            FormatError::Truncated(s) => UserError::new(
                ErrorKind::Incomplete,
                "This file is incomplete",
                format!("The file ends too early, as if a copy or a download was interrupted.{}", match find_block(s) {
                    Some(b) => format!(" It stops inside block {}.", b.index),
                    None => String::new(),
                }),
                Some("Get the file again from where it came from."),
                details,
            ),
            FormatError::Corrupt(s) => UserError::new(
                ErrorKind::Damaged,
                "This file is damaged",
                format!("Some of its contents have changed since it was made, so it cannot be extracted safely.{}", where_in_file(s)),
                Some("Get the file again from where it came from. No output file was written."),
                details,
            ),
        }
    }

    /// Explain any error of the compression pipeline, by its type (`tn_runtime::error_kind`):
    /// no message text is matched. `on_gpu`: the job ran on a graphics card.
    pub fn from_anyhow(e: &anyhow::Error, on_gpu: bool) -> UserError {
        use tn_codec::error::CodecError as C;
        use tn_runtime::{ErrorKind as K, GpuError as G, ModelError as M};
        if let Some(u) = e.chain().find_map(|c| c.downcast_ref::<UserError>()) {
            return u.clone();
        }
        let details = format!("{e:#}");
        let d = details.as_str();
        match tn_runtime::error_kind(e) {
            K::Cancelled => UserError::cancelled(),
            K::Format(f) => UserError::from_format(f),
            K::Codec(c) => match c {
                C::OutputExists { path } => {
                    let mut u = UserError::output_exists(path);
                    u.details = details;
                    u
                }
                C::UnsafeEntry { entry, .. } | C::UnsupportedName { entry, .. } => UserError::new(
                    ErrorKind::Damaged,
                    "This archive cannot be extracted safely",
                    &format!("\"{entry}\" inside it has a name or a place that could put files outside the folder you chose, or that this system cannot create. Nothing was extracted."),
                    Some("If you made the archive yourself, make it again on this kind of computer; otherwise do not trust it."),
                    d,
                ),
                C::BlockedPath { path } => UserError::new(
                    ErrorKind::NoPermission,
                    "Something is in the way",
                    &format!("{} already exists and is not a folder, so the files cannot be put there. Nothing was extracted.", path.display()),
                    Some("Choose another output folder, or move that item away."),
                    d,
                ),
                C::DuplicateInput { name } => UserError::new(ErrorKind::Other, "Two items have the same name", &format!("Two of the chosen files or folders are both called \"{name}\", so they cannot go into one file together."), Some("Compress them separately, or rename one."), d),
                C::BadInput { path, .. } => UserError::new(ErrorKind::Other, "This item cannot be stored", &format!("{} cannot be put into a compressed file (a whole drive, or a name the system cannot spell).", path.display()), Some("Choose a folder or a file instead."), d),
                C::IsArchive { .. } | C::NotArchive { .. } => UserError::new(ErrorKind::Other, "The file is not what was expected", "The file changed between looking at it and extracting it.", Some("Remove it from the list, add it again and try once more."), d),
                C::EntryChecksum { entry } => UserError::new(ErrorKind::Damaged, "This file is damaged", &format!("\"{entry}\" did not come out the way it went in, so nothing was kept."), Some("Use another copy of the compressed file if you have one."), d),
                C::NoInput => UserError::new(ErrorKind::Other, "Nothing to compress", "None of the chosen items could be read.", None, d),
            },
            K::Model(m) => match m {
                M::Unknown { .. } => UserError::new(ErrorKind::NewerVersion, "This file needs a different language model", "The file was made with a language model this version of TurboNacrith does not have.", Some("Update TurboNacrith, then try again."), d),
                M::Missing { .. } => UserError::new(ErrorKind::ModelMissing, "The language model was not found", "The model folder chosen in Settings does not contain the language model files.", Some("Choose the right folder in Settings, or clear it to download the model automatically."), d),
                M::Mismatch { .. } => UserError::new(
                    ErrorKind::ModelMismatch,
                    "The language model files are not the right ones",
                    "Compressed files only open with exactly the same language model they were made with, and the files in the model folder are different.",
                    Some("In Settings, clear the model folder so the right files are downloaded again."),
                    d,
                ),
                M::Download { .. } => UserError::new(
                    ErrorKind::ModelDownload,
                    "The language model could not be downloaded",
                    "TurboNacrith needs a small language model (about 270 MB) the first time it runs, and the download did not finish.",
                    Some("Check the internet connection and try again."),
                    d,
                ),
            },
            K::Gpu(G::OutOfMemory) => UserError::gpu_out_of_memory(d),
            K::Gpu(G::WrongResults { .. }) => UserError::new(
                ErrorKind::GpuUnusable,
                "This graphics card cannot be used",
                "It gives wrong results in TurboNacrith's self-test, so files made with it could not be opened on other computers.",
                Some("Switch the device to CPU or Automatic in the device panel."),
                d,
            ),
            K::Gpu(G::WrongResultsLater { .. }) => UserError::new(
                ErrorKind::GpuUnusable,
                "This graphics card stopped working correctly",
                "It gave wrong results in TurboNacrith's check after the job, so what it computed was thrown away and no file was written.",
                Some("Switch the device to CPU or Automatic in the device panel and start the job again."),
                d,
            ),
            K::Gpu(_) => UserError::new(
                ErrorKind::GpuProblem,
                "The graphics card had a problem",
                "The graphics card or its driver stopped the job.",
                Some("Try again. If it keeps happening, switch the device to CPU in the device panel: it is slower but always works."),
                d,
            ),
            K::Io(io) => from_io(io, d).unwrap_or_else(|| UserError::other(d)),
            K::Other => {
                let _ = on_gpu;
                UserError::other(d)
            }
        }
    }

    /// The graphics card could not hold the job even after the runtime reduced the number
    /// of streams it steps together.
    pub fn gpu_out_of_memory(details: &str) -> UserError {
        UserError::new(
            ErrorKind::OutOfGpuMemory,
            "The graphics card ran out of memory",
            "There was not enough free memory on the graphics card for this job.",
            Some("Close other programs that use the graphics card, choose fewer streams in Settings, or switch the device to CPU."),
            details,
        )
    }
}

fn disk_full(details: &str) -> UserError {
    UserError::new(ErrorKind::DiskFull, "The disk is full", "There is not enough free space to write the output file.", Some("Free some space or choose another output folder."), details)
}

fn no_permission(details: &str) -> UserError {
    UserError::new(ErrorKind::NoPermission, "No permission to use that location", "The file could not be read, or the output folder cannot be written to.", Some("Choose another output folder."), details)
}

fn from_io(io: &std::io::Error, details: &str) -> Option<UserError> {
    use std::io::ErrorKind as K;
    match io.kind() {
        K::StorageFull | K::QuotaExceeded => Some(disk_full(details)),
        K::PermissionDenied | K::ReadOnlyFilesystem => Some(no_permission(details)),
        K::NotFound => Some(UserError::new(ErrorKind::FileMissing, "The file is no longer there", "The file was moved, renamed or deleted after it was added to the list.", Some("Add it again from its new place."), details)),
        _ => None,
    }
}

fn first_sentence(s: &str) -> String {
    let t = s.trim();
    let mut out: String = t.chars().take(200).collect();
    if t.chars().count() > 200 {
        out.push('…');
    }
    if let Some(c) = out.chars().next() {
        if c.is_lowercase() {
            out = c.to_uppercase().collect::<String>() + &out[c.len_utf8()..];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_reference_is_found() {
        let b = find_block("block 3 (original bytes 12582912..16777216): payload checksum mismatch").unwrap();
        assert_eq!(b, BlockRef { index: 3, bytes: Some((12582912, 16777216)) });
        assert_eq!(find_block("block 7: original offset 5 but the previous blocks end at 9").unwrap(), BlockRef { index: 7, bytes: None });
        assert_eq!(find_block("header checksum mismatch"), None);
    }

    #[test]
    fn damaged_file_names_the_block() {
        let e = FormatError::Corrupt("block 3 (original bytes 12582912..16777216): payload checksum mismatch".into());
        let u = UserError::from_format(&e);
        assert_eq!(u.kind, ErrorKind::Damaged);
        assert!(u.message.contains("block 3") && u.message.contains("12.6 MB") && u.message.contains("16.8 MB"), "{}", u.message);
        assert!(u.details.contains("payload checksum mismatch"));
        // through anyhow, as the pipeline returns it
        let a = anyhow::Error::from(e).context("book.tnc");
        assert_eq!(UserError::from_anyhow(&a, true).kind, ErrorKind::Damaged);
    }

    #[test]
    fn container_errors() {
        assert_eq!(UserError::from_format(&FormatError::BadMagic).kind, ErrorKind::NotTnc);
        assert_eq!(UserError::from_format(&FormatError::UnsupportedVersion(9)).kind, ErrorKind::NewerVersion);
        let t = UserError::from_format(&FormatError::Truncated("the file ends inside the payload of block 2 (original bytes 8..16)".into()));
        assert_eq!(t.kind, ErrorKind::Incomplete);
        assert!(t.message.contains("block 2"));
    }

    #[test]
    fn typed_errors_choose_the_explanation() {
        use tn_codec::error::CodecError;
        use tn_runtime::{GpuError, ModelError};
        let of = |e: anyhow::Error| UserError::from_anyhow(&e.context("while doing the job"), true);
        let oom = of(GpuError::OutOfMemory.into());
        assert_eq!(oom.kind, ErrorKind::OutOfGpuMemory);
        assert!(oom.hint.as_deref().unwrap().contains("fewer streams") && oom.hint.as_deref().unwrap().contains("CPU"));
        assert_eq!(of(GpuError::DeviceLost("driver reset".into()).into()).kind, ErrorKind::GpuProblem);
        let wrong = of(GpuError::WrongResults { adapter: "Apple Paravirtual device (Metal)".into(), at: "forward call 1 of 10".into() }.into());
        assert_eq!(wrong.kind, ErrorKind::GpuUnusable);
        assert!(wrong.message.contains("wrong results") && wrong.hint.as_deref().unwrap().contains("CPU"));
        assert!(wrong.details.contains("Apple Paravirtual device (Metal)") && wrong.details.contains("forward call 1 of 10"));
        let later = of(GpuError::WrongResultsLater { adapter: "Apple Paravirtual device (Metal)".into(), at: "forward call 1 of 7".into() }.into());
        assert_eq!(later.kind, ErrorKind::GpuUnusable);
        assert!(later.message.contains("no file was written") && later.hint.as_deref().unwrap().contains("CPU"));
        assert_eq!(of(ModelError::Missing { dir: "/x".into(), files: vec!["model.safetensors".into()], chosen_by: "$TURBONACRITH_MODEL_DIR".into() }.into()).kind, ErrorKind::ModelMissing);
        assert_eq!(of(ModelError::Download { url: "https://example.org/x".into(), reason: "timeout".into() }.into()).kind, ErrorKind::ModelDownload);
        assert_eq!(of(ModelError::Mismatch { path: "/m/model.safetensors".into(), expected_sha256: "aa".into(), found_sha256: "bb".into() }.into()).kind, ErrorKind::ModelMismatch);
        assert_eq!(of(ModelError::Unknown { repo: "r".into(), revision: "v".into(), weights_sha256: "s".into() }.into()).kind, ErrorKind::NewerVersion);
        let exists = of(CodecError::OutputExists { path: "/out/book.txt".into() }.into());
        assert_eq!(exists.kind, ErrorKind::OutputExists);
        let unsafe_entry = of(CodecError::UnsafeEntry { entry: "../evil".into(), reason: "leaves the folder".into() }.into());
        assert_eq!(unsafe_entry.kind, ErrorKind::Damaged);
        assert!(unsafe_entry.message.contains("../evil"));
        assert!(of(CodecError::DuplicateInput { name: "a.txt".into() }.into()).message.contains("a.txt"));
        assert!(of(tn_codec::Cancelled.into()).is_cancelled());
        // no type: the text is shown as it is, never guessed at
        let o = UserError::from_anyhow(&anyhow::anyhow!("something odd happened: out of memory"), true);
        assert_eq!(o.kind, ErrorKind::Other);
    }

    #[test]
    fn io_errors() {
        let full = anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::StorageFull)).context("writing the output");
        assert_eq!(UserError::from_anyhow(&full, false).kind, ErrorKind::DiskFull);
        let perm = anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::PermissionDenied)).context("cannot create out.tnc");
        assert_eq!(UserError::from_anyhow(&perm, false).kind, ErrorKind::NoPermission);
        let gone = anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::NotFound)).context("cannot open a.txt");
        assert_eq!(UserError::from_anyhow(&gone, false).kind, ErrorKind::FileMissing);
        // a UserError passes through unchanged
        let u = anyhow::Error::from(UserError::cancelled()).context("x");
        assert!(UserError::from_anyhow(&u, true).is_cancelled());
    }
}
