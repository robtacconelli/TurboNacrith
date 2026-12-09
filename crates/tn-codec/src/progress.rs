//! Progress state shared between the pipeline (writer) and a UI thread (reader).
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

#[derive(Default)]
pub struct Progress {
    total_bytes: AtomicU64,
    done_bytes: AtomicU64,
    tokens: AtomicU64,
    engine: Mutex<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// original bytes in total (0 if unknown)
    pub total_bytes: u64,
    /// original bytes coded / decoded so far
    pub done_bytes: u64,
    /// tokens coded / decoded so far
    pub tokens: u64,
    /// backend name once the model is ready, empty before
    pub engine: String,
}

impl Progress {
    pub fn new() -> Progress {
        Progress::default()
    }
    pub fn set_total(&self, bytes: u64) {
        self.total_bytes.store(bytes, Ordering::Relaxed);
    }
    pub fn set_engine(&self, name: &str) {
        *self.engine.lock().unwrap() = name.to_string();
    }
    pub fn add(&self, bytes: u64, tokens: u64) {
        self.done_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.tokens.fetch_add(tokens, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            total_bytes: self.total_bytes.load(Ordering::Relaxed),
            done_bytes: self.done_bytes.load(Ordering::Relaxed),
            tokens: self.tokens.load(Ordering::Relaxed),
            engine: self.engine.lock().unwrap().clone(),
        }
    }
}
