//! Where models live: the registry of models this build knows (pinned by repository,
//! revision and SHA-256), the model directory, and the downloader.
//!
//! Directory: `--model-dir`, else `$TURBONACRITH_MODEL_DIR`, else `$TN_MODEL_DIR` (legacy),
//! else the per-user cache (`~/.cache/turbonacrith` on Linux, `~/Library/Caches/turbonacrith`
//! on macOS, `%LOCALAPPDATA%\turbonacrith\cache` on Windows) under `models/<name>-<rev>`.
//! Only the cache location is filled automatically on first use; an explicit directory
//! must already hold the files (or use `tn model download --model-dir DIR`).

use anyhow::{anyhow, Context, Result};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tn_codec::container::ModelId;
use tn_codec::progress::{Phase, Progress};

/// Where the runtime reports what it does. A command-line tool prints; a GUI passes a
/// logger and its `Progress` (download progress arrives as phase `DownloadingModel` with
/// `aux_done / aux_total`, and `Progress::cancel` stops a download).
#[derive(Clone, Default)]
pub struct Hooks {
    /// print messages and download progress to stderr
    pub print: bool,
    /// receives every message
    pub log: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    pub progress: Option<Arc<Progress>>,
}

impl Hooks {
    pub fn quiet() -> Hooks {
        Hooks::default()
    }
    pub fn stderr() -> Hooks {
        Hooks { print: true, ..Hooks::default() }
    }
    pub fn from_quiet(quiet: bool) -> Hooks {
        Hooks { print: !quiet, ..Hooks::default() }
    }
    pub fn say(&self, text: &str) {
        if self.print {
            eprintln!("{text}");
        }
        if let Some(f) = &self.log {
            f(text);
        }
    }
}

pub struct ModelFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub struct ModelSpec {
    /// short name used on the command line and in the cache path
    pub name: &'static str,
    /// Hugging Face repository
    pub repo: &'static str,
    /// pinned commit of the repository
    pub revision: &'static str,
    pub files: &'static [ModelFile],
    /// token fed at position 0 of every stream
    pub bos: u32,
}

pub const WEIGHTS: &str = "model.safetensors";
pub const TOKENIZER: &str = "tokenizer.json";
pub const CONFIG: &str = "config.json";

/// Models known to this build. A released format version never removes an entry.
pub const REGISTRY: &[ModelSpec] = &[ModelSpec {
    name: "smollm2-135m",
    repo: "HuggingFaceTB/SmolLM2-135M",
    revision: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    files: &[
        ModelFile { name: CONFIG, size: 704, sha256: "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843" },
        ModelFile { name: TOKENIZER, size: 2_104_556, sha256: "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c" },
        ModelFile { name: WEIGHTS, size: 269_060_552, sha256: "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1" },
    ],
    bos: 0,
}];

pub const DEFAULT_MODEL: &str = "smollm2-135m";

pub fn unhex32(s: &str) -> [u8; 32] {
    let mut o = [0u8; 32];
    for (i, b) in o.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex digest");
    }
    o
}

impl ModelSpec {
    pub fn file(&self, name: &str) -> &ModelFile {
        self.files.iter().find(|f| f.name == name).expect("registry entry has this file")
    }
    pub fn id(&self) -> ModelId {
        ModelId { repo: self.repo.into(), revision: self.revision.into(), weights_sha256: unhex32(self.file(WEIGHTS).sha256) }
    }
    pub fn tokenizer_sha256(&self) -> [u8; 32] {
        unhex32(self.file(TOKENIZER).sha256)
    }
}

/// What can be wrong with the model, as a value (`ModelError::of(&err)`); `Display` gives a
/// neutral sentence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelError {
    /// The file was written with a model this build has no registry entry for.
    Unknown { repo: String, revision: String, weights_sha256: String },
    /// A model directory chosen by the user lacks files. Nothing is downloaded into a
    /// directory the user chose; `chosen_by` is `--model-dir` or `$VARIABLE`.
    Missing { dir: PathBuf, files: Vec<String>, chosen_by: String },
    /// A model file is not the pinned one (compressed files are tied to the exact bytes).
    Mismatch { path: PathBuf, expected_sha256: String, found_sha256: String },
    /// The download failed, was interrupted, or delivered other bytes than the pinned ones.
    Download { url: String, reason: String },
}

impl ModelError {
    pub fn of(e: &anyhow::Error) -> Option<&ModelError> {
        e.chain().find_map(|c| c.downcast_ref::<ModelError>())
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Unknown { repo, revision, weights_sha256 } => write!(
                f,
                "the file was written with model {repo} at revision {revision} (weights sha256 {weights_sha256}), which this build does not know; known models: {}",
                REGISTRY.iter().map(|m| format!("{} @ {}", m.repo, &m.revision[..8])).collect::<Vec<_>>().join(", ")
            ),
            ModelError::Missing { dir, files, chosen_by } => write!(f, "model directory {} (from {chosen_by}) lacks {}", dir.display(), files.join(", ")),
            ModelError::Mismatch { path, expected_sha256, found_sha256 } => {
                write!(f, "{} is not the pinned model file (sha256 {found_sha256} instead of {expected_sha256}); compressed files are tied to the exact model files", path.display())
            }
            ModelError::Download { url, reason } => write!(f, "download of {url} failed: {reason}"),
        }
    }
}

impl std::error::Error for ModelError {}

pub fn by_name(name: &str) -> Result<&'static ModelSpec> {
    REGISTRY.iter().find(|m| m.name == name).ok_or_else(|| anyhow!("unknown model '{name}' (known: {})", REGISTRY.iter().map(|m| m.name).collect::<Vec<_>>().join(", ")))
}

/// The registry entry a file header asks for.
pub fn by_id(id: &ModelId, tokenizer_sha256: &[u8; 32]) -> Result<&'static ModelSpec> {
    REGISTRY
        .iter()
        .find(|m| m.id() == *id && m.tokenizer_sha256() == *tokenizer_sha256)
        .ok_or_else(|| ModelError::Unknown { repo: id.repo.clone(), revision: id.revision.clone(), weights_sha256: tn_codec::container::hex(&id.weights_sha256) }.into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirSource {
    Flag,
    Env(&'static str),
    Cache,
}

/// The per-user cache directory of the tool.
pub fn cache_dir() -> Result<PathBuf> {
    let d = directories::ProjectDirs::from("", "", "turbonacrith").context("cannot determine the per-user cache directory; pass --model-dir")?;
    Ok(d.cache_dir().to_path_buf())
}

/// Model directory by precedence: flag (clap also reads TURBONACRITH_MODEL_DIR into it),
/// legacy TN_MODEL_DIR, per-user cache.
pub fn resolve_dir(flag: Option<&Path>, spec: &ModelSpec) -> Result<(PathBuf, DirSource)> {
    if let Some(p) = flag {
        let from_env = std::env::var_os("TURBONACRITH_MODEL_DIR").map(|v| Path::new(&v) == p).unwrap_or(false);
        return Ok((p.to_path_buf(), if from_env { DirSource::Env("TURBONACRITH_MODEL_DIR") } else { DirSource::Flag }));
    }
    if let Some(v) = std::env::var_os("TN_MODEL_DIR").filter(|v| !v.is_empty()) {
        return Ok((PathBuf::from(v), DirSource::Env("TN_MODEL_DIR")));
    }
    Ok((cache_dir()?.join("models").join(format!("{}-{}", spec.name, &spec.revision[..8])), DirSource::Cache))
}

pub fn missing_files(dir: &Path, spec: &ModelSpec) -> Vec<&'static str> {
    spec.files.iter().filter(|f| !dir.join(f.name).is_file()).map(|f| f.name).collect()
}

pub fn sha256_file(path: &Path) -> Result<[u8; 32]> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let mut o = [0u8; 32];
    o.copy_from_slice(h.finalize().as_slice());
    Ok(o)
}

/// Check one file of a model directory against the registry.
pub fn verify_file(dir: &Path, spec: &ModelSpec, name: &str) -> Result<()> {
    let f = spec.file(name);
    let path = dir.join(name);
    let got = sha256_file(&path)?;
    if got != unhex32(f.sha256) {
        return Err(ModelError::Mismatch { path, expected_sha256: f.sha256.to_string(), found_sha256: tn_codec::container::hex(&got) }.into());
    }
    Ok(())
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "https://huggingface.co".into()).trim_end_matches('/').to_string()
}

pub fn file_url(spec: &ModelSpec, name: &str) -> String {
    format!("{}/{}/resolve/{}/{}", endpoint(), spec.repo, spec.revision, name)
}

/// Download one file to `dir` (via `<name>.part`), checking size and SHA-256 before it
/// gets its final name.
pub fn download_file(spec: &ModelSpec, dir: &Path, name: &str, hooks: &Hooks) -> Result<()> {
    download_file_part(spec, dir, name, hooks, 0, spec.file(name).size)
}

/// `before` / `total`: bytes of the whole download already done / in total (for progress).
fn download_file_part(spec: &ModelSpec, dir: &Path, name: &str, hooks: &Hooks, before: u64, total: u64) -> Result<()> {
    let quiet = !hooks.print;
    let f = spec.file(name);
    if let Some(p) = &hooks.progress {
        p.set_phase(Phase::DownloadingModel);
        p.set_aux(before, total);
    }
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let url = file_url(spec, name);
    let part = dir.join(format!("{name}.part"));
    let resp = ureq::get(&url).header("User-Agent", concat!("turbonacrith/", env!("CARGO_PKG_VERSION"))).call();
    let mut resp = resp.map_err(|e| ModelError::Download { url: url.clone(), reason: e.to_string() })?;
    let mut reader = resp.body_mut().as_reader();
    let mut out = std::fs::File::create(&part).with_context(|| format!("create {}", part.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 18];
    let mut done = 0u64;
    let mut last = std::time::Instant::now();
    loop {
        let n = reader.read(&mut buf).map_err(|e| ModelError::Download { url: url.clone(), reason: format!("interrupted: {e}") })?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        out.write_all(&buf[..n]).with_context(|| format!("write {}", part.display()))?;
        done += n as u64;
        if done > f.size {
            break;
        }
        if let Some(p) = &hooks.progress {
            p.set_aux(before + done, total);
            if p.is_cancel_requested() {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return p.check();
            }
        }
        if !quiet && last.elapsed().as_millis() >= 500 {
            last = std::time::Instant::now();
            eprint!("\r  {name}: {:5.1}% of {:.1} MB", 100.0 * done as f64 / f.size as f64, f.size as f64 / 1e6);
        }
    }
    if !quiet && f.size > 1 << 20 {
        eprintln!("\r  {name}: 100.0% of {:.1} MB", f.size as f64 / 1e6);
    }
    drop(out);
    let digest = h.finalize();
    if done != f.size || digest.as_slice() != unhex32(f.sha256) {
        let _ = std::fs::remove_file(&part);
        return Err(ModelError::Download {
            url,
            reason: format!("{name} does not match the pinned revision ({done} bytes, sha256 {}; expected {} bytes, sha256 {})", tn_codec::container::hex(digest.as_slice()), f.size, f.sha256),
        }
        .into());
    }
    std::fs::rename(&part, dir.join(name)).with_context(|| format!("rename {}", part.display()))?;
    Ok(())
}

/// Make sure `dir` holds the model. Files are fetched only into the cache location.
pub fn ensure(dir: &Path, source: DirSource, spec: &ModelSpec, hooks: &Hooks) -> Result<()> {
    let missing = missing_files(dir, spec);
    if missing.is_empty() {
        return Ok(());
    }
    if source != DirSource::Cache {
        let how = match source {
            DirSource::Flag => "--model-dir".to_string(),
            DirSource::Env(v) => format!("${v}"),
            DirSource::Cache => unreachable!(),
        };
        return Err(ModelError::Missing { dir: dir.to_path_buf(), files: missing.iter().map(|s| s.to_string()).collect(), chosen_by: how }.into());
    }
    hooks.say(&format!("Model {} (revision {}) is not installed: downloading to {}", spec.repo, &spec.revision[..8], dir.display()));
    let total: u64 = missing.iter().map(|n| spec.file(n).size).sum();
    let mut before = 0;
    for name in missing {
        download_file_part(spec, dir, name, hooks, before, total)?;
        before += spec.file(name).size;
    }
    if let Some(p) = &hooks.progress {
        p.set_phase(Phase::LoadingModel);
    }
    Ok(())
}

/// State of the model on this machine, for a UI that wants to ask before a download.
#[derive(Clone, Debug)]
pub struct ModelStatus {
    pub name: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub dir: PathBuf,
    pub source: DirSource,
    /// files not present in `dir`
    pub missing: Vec<&'static str>,
    /// bytes a download would fetch
    pub download_bytes: u64,
    /// missing files are fetched automatically on first use (only the cache location is)
    pub auto_download: bool,
}

/// Where the default model is (or would be installed) and what is missing there.
pub fn status(model_dir: Option<&Path>) -> Result<ModelStatus> {
    let spec = by_name(DEFAULT_MODEL)?;
    let (dir, source) = resolve_dir(model_dir, spec)?;
    let missing = missing_files(&dir, spec);
    let download_bytes = missing.iter().map(|n| spec.file(n).size).sum();
    Ok(ModelStatus { name: spec.name, repo: spec.repo, revision: spec.revision, dir, source, missing, download_bytes, auto_download: source == DirSource::Cache })
}

/// Download whatever is missing into the model directory (explicit directories included).
pub fn install(model_dir: Option<&Path>, hooks: &Hooks) -> Result<PathBuf> {
    let spec = by_name(DEFAULT_MODEL)?;
    let (dir, _) = resolve_dir(model_dir, spec)?;
    ensure(&dir, DirSource::Cache, spec, hooks)?;
    Ok(dir)
}
