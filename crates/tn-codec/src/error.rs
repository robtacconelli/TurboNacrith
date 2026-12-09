//! Typed errors of the file and archive layer.
//!
//! The library returns `anyhow::Error`; the conditions a front end reacts to are values of
//! the types below (and of [`crate::FormatError`], [`crate::Cancelled`]) inside it. Find them
//! with [`CodecError::of`] or `err.downcast_ref::<CodecError>()`; never match message text.
//! `Display` gives a neutral sentence without any command-line wording.

use std::fmt;
use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    /// The output (a file, or a file or folder an archive would create) exists and
    /// overwriting was not requested. Nothing was written.
    OutputExists { path: PathBuf },
    /// An archive entry breaks the path or link rules of FORMAT.md section 5 (absolute path,
    /// `..`, a name that hides another entry, ...). Nothing was extracted.
    UnsafeEntry { entry: String, reason: String },
    /// An entry's name cannot exist on this platform (Windows name rules).
    UnsupportedName { entry: String, reason: String },
    /// Extraction would have to pass through `path`, which exists and is not a directory
    /// (a symbolic link or a file). The library never writes through links.
    BlockedPath { path: PathBuf },
    /// Two inputs would get the same name at the top level of an archive.
    DuplicateInput { name: String },
    /// An input cannot be stored (a file-system root, `..`, a name that is not Unicode).
    BadInput { path: PathBuf, reason: String },
    /// A single file was expected and `path` is an archive (extract it into a folder).
    IsArchive { path: PathBuf },
    /// An archive was expected and `path` holds a single file.
    NotArchive { path: PathBuf },
    /// A decoded file does not have the checksum its archive entry records.
    EntryChecksum { entry: String },
    /// There is nothing to compress (no input, or every input was unusable).
    NoInput,
}

impl CodecError {
    /// The `CodecError` inside an error of this library, whatever context was added to it.
    pub fn of(e: &anyhow::Error) -> Option<&CodecError> {
        e.chain().find_map(|c| c.downcast_ref::<CodecError>())
    }
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodecError::OutputExists { path } => write!(f, "{} already exists", path.display()),
            CodecError::UnsafeEntry { entry, reason } => write!(f, "unsafe archive entry '{}': {reason}", entry.escape_debug()),
            CodecError::UnsupportedName { entry, reason } => write!(f, "archive entry '{}' cannot be created on this system: {reason}", entry.escape_debug()),
            CodecError::BlockedPath { path } => write!(f, "refusing to extract through {}: it is not a directory (a link or a file)", path.display()),
            CodecError::DuplicateInput { name } => write!(f, "two inputs are both named '{name}'; an archive cannot hold both at its top level"),
            CodecError::BadInput { path, reason } => write!(f, "{}: {reason}", path.display()),
            CodecError::IsArchive { path } => write!(f, "{} is an archive of several files: extract it into a folder", path.display()),
            CodecError::NotArchive { path } => write!(f, "{} holds a single file, not an archive", path.display()),
            CodecError::EntryChecksum { entry } => write!(f, "archive entry '{}': checksum mismatch after decoding", entry.escape_debug()),
            CodecError::NoInput => write!(f, "nothing to compress"),
        }
    }
}

impl std::error::Error for CodecError {}
