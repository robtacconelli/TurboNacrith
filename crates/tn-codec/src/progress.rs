//! Progress, timing and cancellation state shared between the pipeline (writer) and a UI
//! (reader).
//!
//! A UI has two ways to follow a run, and may use both:
//! - poll [`Progress::snapshot`] from its own thread (everything is atomic, a snapshot never
//!   blocks the pipeline);
//! - register a callback with [`Progress::set_callback`]: it is called on the pipeline's
//!   thread at every phase change and after every model step, so it must be cheap (send the
//!   snapshot into a channel, or request a repaint).
//!
//! [`Progress::cancel`] asks the run to stop. The pipeline checks the flag before every model
//! call (one decoding step, or one batch of at most `max_batch` positions when encoding) and
//! between blocks, and returns the error [`Cancelled`]. The file helpers in `files.rs` then
//! remove the partial output.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// What a run is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    /// nothing started yet
    #[default]
    Idle = 0,
    /// reading and checking the structure and the payload checksums of a `.tnc` file
    Scanning = 1,
    /// fetching model files (only when they are not on disk yet)
    DownloadingModel = 2,
    /// verifying the model files, quantizing the weights, creating the device and its kernels
    LoadingModel = 3,
    /// reading, tokenizing and coding blocks
    Compressing = 4,
    /// decoding blocks
    Decoding = 5,
    /// final checks (whole-file checksum, end record) and flushing the output
    Verifying = 6,
    /// the run finished successfully
    Done = 7,
}

impl Phase {
    fn from_u8(v: u8) -> Phase {
        match v {
            1 => Phase::Scanning,
            2 => Phase::DownloadingModel,
            3 => Phase::LoadingModel,
            4 => Phase::Compressing,
            5 => Phase::Decoding,
            6 => Phase::Verifying,
            7 => Phase::Done,
            _ => Phase::Idle,
        }
    }
    /// Short text for a status line.
    pub fn label(self) -> &'static str {
        match self {
            Phase::Idle => "starting",
            Phase::Scanning => "checking file",
            Phase::DownloadingModel => "downloading model",
            Phase::LoadingModel => "loading model",
            Phase::Compressing => "compressing",
            Phase::Decoding => "decoding",
            Phase::Verifying => "verifying",
            Phase::Done => "done",
        }
    }
}

/// Where the time of a run goes. Buckets are disjoint; their sum is close to the wall time
/// of the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bucket {
    /// Inside `Backend::forward*`: the model, including the device round trip. With the
    /// default settings this also contains the search of the coder's interval in the 2^24
    /// CDF, which the backend does itself (on the GPU or in the CPU kernels) so that only
    /// three integers per token come back.
    Model,
    /// Range coder on the host, and the CDF and adaptive head when the head is enabled.
    /// With the default settings this is a few tens of nanoseconds per token, against
    /// milliseconds for the model: a display will show it as 0 % on every device.
    Coder,
    /// reading, segmentation, tokenization, Brotli, checksums, writing
    Host,
    /// model download, verification, quantization, device and kernel creation
    Load,
}

/// The error returned by a cancelled run (`err.downcast_ref::<Cancelled>()` or
/// [`is_cancelled`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Whether an error of the pipeline is a cancellation.
pub fn is_cancelled(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.downcast_ref::<Cancelled>().is_some())
}

type Callback = Box<dyn Fn(&Snapshot) + Send + Sync>;

#[derive(Default)]
pub struct Progress {
    phase: AtomicU8,
    total_bytes: AtomicU64,
    done_bytes: AtomicU64,
    total_tokens: AtomicU64,
    tokens: AtomicU64,
    total_blocks: AtomicU64,
    blocks: AtomicU64,
    steps: AtomicU64,
    aux_done: AtomicU64,
    aux_total: AtomicU64,
    model_ns: AtomicU64,
    coder_ns: AtomicU64,
    host_ns: AtomicU64,
    load_ns: AtomicU64,
    cancel: AtomicBool,
    pass: AtomicU64,
    engine: Mutex<String>,
    /// files of an archive: (content offset where the file ends, path)
    entries: Mutex<Vec<(u64, String)>>,
    callback: Mutex<Option<Callback>>,
    has_callback: AtomicBool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub phase: Phase,
    /// original bytes in total (0 if unknown, e.g. compressing from a pipe)
    pub total_bytes: u64,
    /// original bytes coded / decoded so far
    pub done_bytes: u64,
    /// tokens in total: known when decoding; when compressing it grows as blocks are tokenized
    pub total_tokens: u64,
    /// tokens coded / decoded so far
    pub tokens: u64,
    /// blocks in total (known when decoding, 0 when compressing)
    pub total_blocks: u64,
    /// blocks finished
    pub blocks: u64,
    /// model calls so far
    pub steps: u64,
    /// bytes of the model download done / in total (phase `DownloadingModel`)
    pub aux_done: u64,
    pub aux_total: u64,
    /// time inside the model (`Backend::forward*`), nanoseconds
    pub model_ns: u64,
    /// time in the range coder and the adaptive head
    pub coder_ns: u64,
    /// time reading, tokenizing, compressing binary data, hashing and writing
    pub host_ns: u64,
    /// time downloading and loading the model and creating the device
    pub load_ns: u64,
    /// 0 during the run itself; 1 during the read-back check that `WriteOptions::verify`
    /// adds after compressing (the counters and totals above start again for that pass)
    pub pass: u64,
    /// Archives only: number of files, and the index (from 0) and path of the file at the
    /// current position `done_bytes` of the content. Several places of a block are worked on
    /// at once (one per stream), so this is the file the progress bar is passing, not the
    /// only one being worked on. `entry_count` is 0 for a single file.
    pub entry_count: u64,
    pub entry_index: u64,
    pub entry_path: String,
    /// cancellation was requested
    pub cancel_requested: bool,
    /// backend name once the model is ready, empty before
    pub engine: String,
}

impl Progress {
    pub fn new() -> Progress {
        Progress::default()
    }

    /// Call `f` at every phase change and after every model step, on the pipeline's thread.
    pub fn set_callback(&self, f: impl Fn(&Snapshot) + Send + Sync + 'static) {
        *self.callback.lock().unwrap() = Some(Box::new(f));
        self.has_callback.store(true, Ordering::Release);
    }

    fn notify(&self) {
        if self.has_callback.load(Ordering::Acquire) {
            let s = self.snapshot();
            if let Some(f) = self.callback.lock().unwrap().as_ref() {
                f(&s);
            }
        }
    }

    /// Ask the run to stop. It ends with the error [`Cancelled`] at its next check.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
    pub fn is_cancel_requested(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
    /// `Err(Cancelled)` once cancellation was requested.
    pub fn check(&self) -> anyhow::Result<()> {
        if self.is_cancel_requested() {
            Err(anyhow::Error::new(Cancelled))
        } else {
            Ok(())
        }
    }

    pub fn set_phase(&self, p: Phase) {
        if self.phase.swap(p as u8, Ordering::Relaxed) != p as u8 {
            self.notify();
        }
    }
    pub fn phase(&self) -> Phase {
        Phase::from_u8(self.phase.load(Ordering::Relaxed))
    }
    pub fn set_total(&self, bytes: u64) {
        self.total_bytes.store(bytes, Ordering::Relaxed);
    }
    pub fn set_total_tokens(&self, tokens: u64) {
        self.total_tokens.store(tokens, Ordering::Relaxed);
    }
    pub fn add_total_tokens(&self, tokens: u64) {
        self.total_tokens.fetch_add(tokens, Ordering::Relaxed);
    }
    pub fn set_total_blocks(&self, blocks: u64) {
        self.total_blocks.store(blocks, Ordering::Relaxed);
    }
    pub fn block_done(&self) {
        self.blocks.fetch_add(1, Ordering::Relaxed);
        self.notify();
    }
    /// The files of an archive in content order, as (path, size): lets snapshots name the
    /// file at the current position. An empty list (the default) means a single file.
    pub fn set_entries(&self, files: impl IntoIterator<Item = (String, u64)>) {
        let mut end = 0u64;
        let list: Vec<(u64, String)> = files
            .into_iter()
            .map(|(path, size)| {
                end += size;
                (end, path)
            })
            .collect();
        *self.entries.lock().unwrap() = list;
    }
    /// Start a further pass over the same data (the read-back check after compressing):
    /// the done counters go back to 0, the time buckets and the cancel flag are kept.
    pub fn begin_pass(&self) {
        for a in [&self.done_bytes, &self.tokens, &self.total_tokens, &self.blocks, &self.total_blocks] {
            a.store(0, Ordering::Relaxed);
        }
        self.pass.fetch_add(1, Ordering::Relaxed);
        self.notify();
    }
    /// Start the same job again from its beginning (the provider changed the device after a
    /// failure, see `ModelProvider::redo_elsewhere`): the done counters, the totals of tokens
    /// and blocks and the pass go back to 0; the time buckets and the cancel flag are kept.
    pub fn restart(&self) {
        for a in [&self.done_bytes, &self.tokens, &self.total_tokens, &self.blocks, &self.total_blocks, &self.pass] {
            a.store(0, Ordering::Relaxed);
        }
        self.notify();
    }
    /// Forget a finished or cancelled run, so that the object can follow another one:
    /// clears the cancel flag, counters, totals, time buckets and the file list. The
    /// callback stays.
    pub fn reset(&self) {
        for a in [
            &self.total_bytes,
            &self.done_bytes,
            &self.total_tokens,
            &self.tokens,
            &self.total_blocks,
            &self.blocks,
            &self.steps,
            &self.aux_done,
            &self.aux_total,
            &self.model_ns,
            &self.coder_ns,
            &self.host_ns,
            &self.load_ns,
            &self.pass,
        ] {
            a.store(0, Ordering::Relaxed);
        }
        self.phase.store(Phase::Idle as u8, Ordering::Relaxed);
        self.cancel.store(false, Ordering::Release);
        self.engine.lock().unwrap().clear();
        self.entries.lock().unwrap().clear();
    }
    pub fn set_engine(&self, name: &str) {
        *self.engine.lock().unwrap() = name.to_string();
    }
    /// Progress of a model download (called by the model provider).
    pub fn set_aux(&self, done: u64, total: u64) {
        self.aux_done.store(done, Ordering::Relaxed);
        self.aux_total.store(total, Ordering::Relaxed);
        self.notify();
    }
    /// Bytes and tokens finished without a model step (binary data).
    pub fn add(&self, bytes: u64, tokens: u64) {
        self.done_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.tokens.fetch_add(tokens, Ordering::Relaxed);
    }
    /// One model step finished: `bytes` original bytes and `tokens` tokens are done.
    pub fn step(&self, bytes: u64, tokens: u64) {
        self.add(bytes, tokens);
        self.steps.fetch_add(1, Ordering::Relaxed);
        self.notify();
    }
    /// Add the time since `since` to a bucket and return the current time, so that
    /// consecutive sections can be timed with one clock read each.
    pub fn lap(&self, bucket: Bucket, since: Instant) -> Instant {
        let now = Instant::now();
        let ns = now.duration_since(since).as_nanos() as u64;
        let a = match bucket {
            Bucket::Model => &self.model_ns,
            Bucket::Coder => &self.coder_ns,
            Bucket::Host => &self.host_ns,
            Bucket::Load => &self.load_ns,
        };
        a.fetch_add(ns, Ordering::Relaxed);
        now
    }

    pub fn snapshot(&self) -> Snapshot {
        let done_bytes = self.done_bytes.load(Ordering::Relaxed);
        let (entry_count, entry_index, entry_path) = {
            let e = self.entries.lock().unwrap();
            if e.is_empty() {
                (0, 0, String::new())
            } else {
                // the first file that ends after the current position (empty files are passed over)
                let mut i = e.partition_point(|(end, _)| *end <= done_bytes).min(e.len() - 1);
                // at the very end: the last file that has content
                while i > 0 && e[i].0 == e[i - 1].0 {
                    i -= 1;
                }
                (e.len() as u64, i as u64, e[i].1.clone())
            }
        };
        Snapshot {
            phase: self.phase(),
            total_bytes: self.total_bytes.load(Ordering::Relaxed),
            done_bytes,
            pass: self.pass.load(Ordering::Relaxed),
            entry_count,
            entry_index,
            entry_path,
            total_tokens: self.total_tokens.load(Ordering::Relaxed),
            tokens: self.tokens.load(Ordering::Relaxed),
            total_blocks: self.total_blocks.load(Ordering::Relaxed),
            blocks: self.blocks.load(Ordering::Relaxed),
            steps: self.steps.load(Ordering::Relaxed),
            aux_done: self.aux_done.load(Ordering::Relaxed),
            aux_total: self.aux_total.load(Ordering::Relaxed),
            model_ns: self.model_ns.load(Ordering::Relaxed),
            coder_ns: self.coder_ns.load(Ordering::Relaxed),
            host_ns: self.host_ns.load(Ordering::Relaxed),
            load_ns: self.load_ns.load(Ordering::Relaxed),
            cancel_requested: self.is_cancel_requested(),
            engine: self.engine.lock().unwrap().clone(),
        }
    }
}
