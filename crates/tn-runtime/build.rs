//! Build information for `tn --version` and the GUI's About box: the release name and the
//! commit. Never written into .tnc files (their creator string is `tn <package version>`).
//!
//! - `TN_BUILD_VERSION`: the release name, e.g. the tag `v0.1.0-preview.1` (set by the release
//!   workflow); default: `<package version>-dev`.
//! - `TN_BUILD_COMMIT`: the commit (CI sets it from GITHUB_SHA); default: `git rev-parse HEAD`
//!   when the source is a git checkout, else "unknown".

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    if !o.status.success() {
        return None;
    }
    let s = String::from_utf8(o.stdout).ok()?.trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn main() {
    println!("cargo:rerun-if-env-changed=TN_BUILD_VERSION");
    println!("cargo:rerun-if-env-changed=TN_BUILD_COMMIT");
    let pkg = env!("CARGO_PKG_VERSION");
    let version = std::env::var("TN_BUILD_VERSION").ok().filter(|v| !v.is_empty()).map(|v| v.trim_start_matches('v').to_string()).unwrap_or_else(|| format!("{pkg}-dev"));
    let commit = match std::env::var("TN_BUILD_COMMIT").ok().filter(|v| !v.is_empty()) {
        Some(c) => c,
        None => {
            // rebuild when HEAD moves: HEAD itself, the branch it points to, packed refs
            for p in ["HEAD", "packed-refs"].into_iter().map(String::from).chain(git(&["symbolic-ref", "-q", "HEAD"])) {
                if let Some(path) = git(&["rev-parse", "--git-path", &p]) {
                    let path = PathBuf::from(path);
                    let path = if path.is_absolute() { path } else { Path::new(env!("CARGO_MANIFEST_DIR")).join(path) };
                    if path.exists() {
                        println!("cargo:rerun-if-changed={}", path.display());
                    }
                }
            }
            git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into())
        }
    };
    let short: String = commit.chars().take(10).collect();
    println!("cargo:rustc-env=TN_BUILD_VERSION={version}");
    println!("cargo:rustc-env=TN_BUILD_COMMIT={short}");
}
