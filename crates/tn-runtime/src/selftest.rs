//! The GPU self-test. Before a GPU engine is handed out for the first time in a process, a
//! short fixed token sequence runs through it and through the CPU backend (the portable
//! integer code that defines the numerics), and every output the coder can be given (the
//! logits, the CDF answers computed on the device) must be identical. A device that computes
//! integers wrongly would write files that no other machine can decode; it is refused with
//! [`GpuError::WrongResults`] instead.
//!
//! What runs, on one fixed pseudo-random token sequence: position 0 alone (a device that
//! computes everything wrongly fails here, after one row); a prefill call up to position
//! `att_chunk() + 7`, so that its last rows combine two attention chunks; then, continuing
//! with that context, one decoding call for every row count that reaches a compiled pipeline
//! not yet run (the GEMM and attention variants are chosen by the number of rows of a call,
//! see `tn_gpu::GpuBackend::kernels_for`), and a last call that computes the CDF answers on
//! the device, for encoding and decoding queries. Each call is compared as soon as it
//! returns. With the default settings: 7 calls, 152 rows (1, 135, 1, 2, 3, 5 and 5), and every
//! pipeline real work can reach is run. `gemm_small` and `gemm_vn*` are compiled but reached
//! only with the diagnostic variables `TN_SMALL_MAX` / `TN_FUSE_MAX`; with those set they are
//! reached by some row count and so tested too (`TN_PV256` likewise). Not reached: positions
//! past the attention window (ring buffer wrap-around, attention sinks), and row counts above
//! the prefill call's (with the default settings they use the same pipelines as that call).
//!
//! Once an engine of an adapter passed, later engines of the same adapter and options in this
//! process skip the test unless they can reach a pipeline the earlier test did not run. A
//! failure is remembered too: the adapter is refused at once for the rest of the process.
//!
//! The closing check (`closing_check`) runs the same calls again on an engine that has just
//! compressed, before the output is kept, whatever passed before: a device can pass and go wrong
//! later in the same job. It compares with a digest of the CPU reference kept for the process
//! (`Digest`, about 4 KB per model and options) and computes the full reference only to name a
//! difference. A failure is [`GpuError::WrongResultsLater`].
//!
//! `TN_GPU_SELFTEST=0` turns both off, for diagnosis only.

use anyhow::Result;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;
use tn_gpu::{GpuBackend, GpuError};
use tn_model::ints::{self, CdfAnswer, CdfQuery};
use tn_model::{Backend, BackendOpts, QModel, Row};

/// What the self-test did for an engine (see [`crate::EngineInfo::self_test`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelfTest {
    /// not a GPU engine
    NotGpu,
    /// run on this engine and passed: forward calls, rows, and the milliseconds it added
    /// after the engine was created (GPU calls, waiting for the CPU reference, comparison)
    Passed { calls: usize, rows: usize, millis: u64 },
    /// an engine of the same adapter and options passed it earlier in this process
    PassedBefore,
    /// switched off with `TN_GPU_SELFTEST=0`
    Off,
}

impl std::fmt::Display for SelfTest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SelfTest::NotGpu => write!(f, "not a GPU"),
            SelfTest::Passed { calls, rows, millis } => write!(f, "GPU self-test passed ({calls} forward calls, {rows} rows, {:.2} s)", *millis as f64 / 1000.0),
            SelfTest::PassedBefore => write!(f, "GPU self-test passed earlier in this process"),
            SelfTest::Off => write!(f, "GPU self-test switched off (TN_GPU_SELFTEST=0)"),
        }
    }
}

/// `false` when the environment variable `TN_GPU_SELFTEST` is `0`.
pub fn enabled() -> bool {
    std::env::var_os("TN_GPU_SELFTEST").is_none_or(|v| v != "0")
}

/// Rows of the prefill call: enough positions for the last rows to use two attention chunks.
pub fn prefill_rows() -> usize {
    tn_gpu::att_chunk() + 8
}

/// Positions the CPU reference is started with before the engine exists (the prefill plus
/// the decoding calls of the default settings, with room to spare); a plan that needs more
/// computes the reference again.
pub(crate) fn reference_len() -> usize {
    prefill_rows() + 32
}

/// The token at position `p` of every test sequence (a fixed pseudo-random sequence: the
/// outputs of a row depend only on its position, whatever sequence slot it is in).
fn token_at(p: usize, vocab: usize) -> u32 {
    (((p as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % vocab as u64) as u32
}

/// The coder's query on the distribution predicted at position `p`: the next token's interval
/// at even positions, a decoding target at odd ones.
fn query_at(p: usize, vocab: usize) -> CdfQuery {
    if p % 2 == 0 {
        CdfQuery::Encode(token_at(p + 1, vocab))
    } else {
        CdfQuery::Decode(((p as u64 + 7).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 40) as u32 & 0xff_ffff)
    }
}

/// The CPU backend's logits for positions `0..len` of the test sequence.
pub(crate) struct Reference {
    logits: Vec<i32>,
    len: usize,
}

/// Compute the reference (CPU backend, all cores; same window, sinks and attention variant).
pub(crate) fn reference(m: Arc<QModel>, window: usize, sinks: usize, att16: bool, len: usize) -> Result<Reference> {
    let voc = m.cfg.vocab;
    let mut cpu = tn_cpu::CpuBackend::new(m, tn_cpu::gemm::Kernel::Simd, BackendOpts { window, sinks, att16, max_batch: len, max_seqs: 1 });
    let rows: Vec<Row> = (0..len).map(|p| Row { seq: 0, pos: p as u32, token: token_at(p, voc) }).collect();
    let mut logits = vec![0i32; len * voc];
    cpu.forward(&rows, Some(&mut logits))?;
    Ok(Reference { logits, len })
}

/// Start computing the reference on another thread (while the GPU engine is being created).
pub(crate) fn start_reference(m: Arc<QModel>, window: usize, sinks: usize, att16: bool) -> JoinHandle<Result<Reference>> {
    let len = reference_len();
    std::thread::spawn(move || reference(m, window, sinks, att16, len))
}

/// One forward call of the test.
struct Call {
    rows: Vec<Row>,
    /// CDF answers computed on the device (else the logits are read back)
    cdf: bool,
}

struct Plan {
    calls: Vec<Call>,
    /// pipelines the calls dispatch
    covered: BTreeSet<String>,
    /// positions of the longest sequence (sequence 0)
    positions: usize,
}

/// The calls for an engine of at most `nmax` rows per call and `max_seqs` sequences.
fn plan(b: &GpuBackend, nmax: usize, max_seqs: usize, vocab: usize) -> Plan {
    let mut calls = Vec::new();
    let mut next = vec![0usize; max_seqs.max(1)];
    let mut row = |s: usize| {
        let p = next[s];
        next[s] += 1;
        Row { seq: s as u32, pos: p as u32, token: token_at(p, vocab) }
    };
    // position 0 alone first: a device that computes everything wrongly is refused after
    // one row instead of the whole test
    calls.push(Call { rows: vec![row(0)], cdf: false });
    let mut first = BTreeSet::new();
    first.extend(b.kernels_for(1, false));
    // prefill: the next positions of sequence 0, in calls as large as the engine allows
    let mut covered = BTreeSet::new();
    let prefill = prefill_rows();
    let mut done = 1;
    while done < prefill {
        let n = (prefill - done).min(nmax);
        covered.extend(b.kernels_for(n, false));
        calls.push(Call { rows: (0..n).map(|_| row(0)).collect(), cdf: false });
        done += n;
    }
    // decoding, with a context of more than one attention chunk: one call for every row count
    // that reaches a pipeline the prefill did not run, then one that computes the CDF answers
    // on the device; one row per sequence (as when decompressing) where the engine has enough
    // sequences, else consecutive positions of sequence 0
    let mut rows_of = |n: usize| -> Vec<Row> { if max_seqs >= n { (0..n).map(&mut row).collect() } else { (0..n).map(|_| row(0)).collect() } };
    let mut last = 1;
    for n in 1..=nmax {
        let ks = b.kernels_for(n, false);
        if ks.iter().all(|k| covered.contains(k)) {
            continue;
        }
        covered.extend(ks);
        calls.push(Call { rows: rows_of(n), cdf: false });
        last = n;
    }
    covered.extend(b.kernels_for(last, true));
    calls.push(Call { rows: rows_of(last), cdf: true });
    covered.extend(first);
    Plan { calls, covered, positions: next[0] }
}

/// What a call returned.
enum Out {
    Logits(Vec<i32>),
    Cdf(Vec<CdfAnswer>),
}

/// Passes and failures of this process.
struct Seen {
    /// (adapter and options, pipelines run)
    passed: Vec<(String, BTreeSet<String>)>,
    /// (adapter, the error)
    failed: Vec<(String, GpuError)>,
}

static SEEN: Mutex<Seen> = Mutex::new(Seen { passed: Vec::new(), failed: Vec::new() });

/// What identifies an adapter for the failure record: its identity and the dot-product code
/// path (the shaders differ).
pub(crate) fn adapter_key(identity: &str, native_dot: bool) -> String {
    format!("{identity} | {}", if native_dot { "dot4I8Packed" } else { "manual dot4" })
}

/// The pass record also keeps the options that change the shaders or the data path.
fn pass_key(adapter: &str, o: &BackendOpts) -> String {
    format!("{adapter} | att16 {} | window {} | sinks {}", o.att16, o.window, o.sinks)
}

/// The error an adapter failed with earlier in this process.
pub(crate) fn known_failure(adapter: &str) -> Option<GpuError> {
    SEEN.lock().unwrap().failed.iter().find(|(k, _)| k == adapter).map(|(_, e)| e.clone())
}

/// Whether an engine of this adapter and these options passed the test in this process (an
/// engine that can reach more pipelines may still need one, see [`check`]).
pub(crate) fn passed_before(adapter: &str, o: &BackendOpts) -> bool {
    let key = pass_key(adapter, o);
    SEEN.lock().unwrap().passed.iter().any(|(k, _)| *k == key)
}

/// The name an error shows for the adapter: name and graphics API.
fn adapter_label(b: &GpuBackend) -> String {
    format!("{} ({:?})", b.gpu.info.name, b.gpu.info.backend)
}

/// When the self-test runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// on an engine that was just created, before it is handed out
    Opening,
    /// on an engine that just produced coded data, before that data is kept: run whatever
    /// earlier tests found (see [`closing_check`])
    Closing,
}

/// Run the self-test on a GPU engine that was just created. `started`: the CPU reference
/// if it was started before the engine (see [`start_reference`]). `fault`: change one value
/// the GPU returned before comparing (tests of the failure path only; nothing is recorded).
/// `cancel` is called between the calls (an error stops the test). Leaves the engine reset.
pub(crate) fn check(b: &mut GpuBackend, model_key: &str, started: Option<JoinHandle<Result<Reference>>>, fault: bool, cancel: &dyn Fn() -> Result<()>) -> Result<SelfTest> {
    run(b, model_key, started, Mode::Opening, fault, cancel)
}

/// The closing check: the same test again on an engine that just did a job, whatever passed
/// before, so that the job's output is kept only if the device still computes correctly
/// after producing it. Compared with the reference digest the opening test left (computed
/// again if there is none). A failure is [`GpuError::WrongResultsLater`] and is recorded
/// like an opening failure. Returns `Off` when `TN_GPU_SELFTEST=0`.
pub(crate) fn closing_check(b: &mut GpuBackend, model_key: &str, fault: bool, cancel: &dyn Fn() -> Result<()>) -> Result<SelfTest> {
    run(b, model_key, None, Mode::Closing, fault, cancel)
}

fn run(b: &mut GpuBackend, model_key: &str, started: Option<JoinHandle<Result<Reference>>>, mode: Mode, fault: bool, cancel: &dyn Fn() -> Result<()>) -> Result<SelfTest> {
    if !enabled() && !fault {
        return Ok(SelfTest::Off);
    }
    let opts = b.opts();
    let m = b.model().clone();
    let adapter = adapter_key(&b.gpu.identity(), b.gpu.native_dot);
    let nmax = opts.max_batch.max(opts.max_seqs).max(1);
    let key = pass_key(&adapter, &opts);
    if !fault && mode == Mode::Opening {
        if let Some(e) = known_failure(&adapter) {
            return Err(e.into());
        }
        let reach: BTreeSet<String> = (1..=nmax).flat_map(|n| b.kernels_for(n, true)).collect();
        let seen = SEEN.lock().unwrap();
        if seen.passed.iter().any(|(k, covered)| *k == key && reach.is_subset(covered)) {
            return Ok(SelfTest::PassedBefore);
        }
    }
    let label = if mode == Mode::Closing { "closing self-test" } else { "self-test" };
    let t0 = Instant::now();
    let voc = m.cfg.vocab;
    let p = plan(b, nmax, opts.max_seqs, voc);
    let rows: usize = p.calls.iter().map(|c| c.rows.len()).sum();
    tn_gpu::stage(format_args!("{label}: {} forward calls, {rows} rows; pipelines {}", p.calls.len(), p.covered.iter().cloned().collect::<Vec<_>>().join(" ")));
    let ncalls = p.calls.len();
    let lut = &m.tables.voc_exp2;
    let dkey = digest_key(model_key, &opts);
    // the opening test compares with the full reference (started with the engine); the
    // closing check with the digest the opening test left, and computes the full reference
    // only to name a difference the digest found
    let mut full: Option<Reference> = None;
    let digest: Option<Arc<Digest>> = if mode == Mode::Closing { cached_digest(&dkey, p.positions) } else { None };
    let mut gpu_secs = 0.0;
    let mut started = started;
    let get_full = |started: &mut Option<JoinHandle<Result<Reference>>>| -> Result<Reference> {
        let r = match started.take().map(|h| h.join()) {
            Some(Ok(Ok(r))) if r.len >= p.positions => r,
            Some(Err(_)) => anyhow::bail!("the CPU reference of the GPU self-test panicked"),
            Some(Ok(Err(e))) => return Err(e.context("the CPU reference of the GPU self-test")),
            _ => reference(m.clone(), opts.window, opts.sinks, opts.att16, p.positions)?,
        };
        store_digest(&dkey, &r, voc, lut);
        Ok(r)
    };
    // each call is compared as soon as it returns: a wrong device is refused at its first
    // wrong call
    for (ci, c) in p.calls.iter().enumerate() {
        cancel()?;
        let n = c.rows.len();
        let t = Instant::now();
        let mut out = if c.cdf {
            let q: Vec<CdfQuery> = c.rows.iter().map(|r| query_at(r.pos as usize, voc)).collect();
            let mut a = vec![CdfAnswer::default(); n];
            b.forward_cdf(&c.rows, &q, &mut a)?;
            Out::Cdf(a)
        } else {
            let mut l = vec![0i32; n * voc];
            b.forward(&c.rows, Some(&mut l))?;
            Out::Logits(l)
        };
        gpu_secs += t.elapsed().as_secs_f64();
        if fault && ci == ncalls - 1 {
            // the last value of the last call: the comparison must find it
            match &mut out {
                Out::Logits(l) => *l.last_mut().unwrap() ^= 1,
                Out::Cdf(a) => a.last_mut().unwrap().hi ^= 1,
            }
        }
        if full.is_none() && digest.is_none() {
            full = Some(get_full(&mut started)?);
        }
        let differs = match (&full, &digest) {
            (Some(r), _) => differences(c, &out, r, voc, lut),
            (None, Some(d)) if d.matches(c, &out, voc) => None,
            _ => {
                full = Some(get_full(&mut started)?);
                differences(c, &out, full.as_ref().unwrap(), voc, lut)
            }
        };
        if let Some((first, differ, total)) = differs {
            let what = if c.cdf { "CDF answers" } else { "logits" };
            let n_s = if n == 1 { "" } else { "s" };
            let at = format!("forward call {} of {ncalls} ({n} row{n_s}), {first}; {differ} of {total} {what} of that call differ", ci + 1);
            tn_gpu::stage(format_args!("{label} FAILED after {:.3} s: {at}", t0.elapsed().as_secs_f64()));
            let e = match mode {
                Mode::Opening => GpuError::WrongResults { adapter: adapter_label(b), at },
                Mode::Closing => GpuError::WrongResultsLater { adapter: adapter_label(b), at },
            };
            if !fault {
                SEEN.lock().unwrap().failed.push((adapter, e.clone()));
            }
            return Err(e.into());
        }
    }
    b.reset();
    let millis = (t0.elapsed().as_secs_f64() * 1000.0).round() as u64;
    tn_gpu::stage(format_args!("{label} passed: GPU calls {gpu_secs:.3} s, {:.3} s in all", millis as f64 / 1000.0));
    if !fault && mode == Mode::Opening {
        SEEN.lock().unwrap().passed.push((key, p.covered));
    }
    Ok(SelfTest::Passed { calls: ncalls, rows, millis })
}

/// Compare a call's outputs with the full reference: `None`, or (where the first difference
/// is, how many values differ, how many were compared).
fn differences(c: &Call, out: &Out, r: &Reference, voc: usize, lut: &[u32]) -> Option<(String, u64, u64)> {
    let mut scratch = Vec::new();
    let (mut first, mut differ, mut total) = (None::<String>, 0u64, 0u64);
    for (i, row) in c.rows.iter().enumerate() {
        let pos = row.pos as usize;
        let want = &r.logits[pos * voc..(pos + 1) * voc];
        let place = || format!("row {i} (sequence {}, position {pos})", row.seq);
        match out {
            Out::Logits(l) => {
                let got = &l[i * voc..(i + 1) * voc];
                total += voc as u64;
                if got != want {
                    differ += got.iter().zip(want).filter(|(g, w)| g != w).count() as u64;
                    if first.is_none() {
                        let v = got.iter().zip(want).position(|(g, w)| g != w).unwrap();
                        first = Some(format!("{}, logit of token {v}: GPU {:08x}, CPU {:08x}", place(), got[v] as u32, want[v] as u32));
                    }
                }
            }
            Out::Cdf(a) => {
                let q = query_at(pos, voc);
                let w = ints::cdf_query(want, lut, q, &mut scratch);
                total += 1;
                if a[i] != w {
                    differ += 1;
                    if first.is_none() {
                        let g = a[i];
                        first = Some(format!("{}, CDF answer to {q:?}: GPU token {} [{}, {}), CPU token {} [{}, {})", place(), g.token, g.lo, g.hi, w.token, w.lo, w.hi));
                    }
                }
            }
        }
    }
    first.map(|f| (f, differ, total))
}

/// What the closing check compares with, per position of the test sequence: a hash of the
/// CPU reference's logits and the answer to that position's CDF query. Kept for the rest of
/// the process per model and options (about 24 bytes per position: 4 KB for the 167
/// positions of the default settings, instead of the 33 MB of the logits themselves).
pub(crate) struct Digest {
    rows: Vec<u64>,
    cdf: Vec<CdfAnswer>,
}

fn row_hash(l: &[i32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    l.hash(&mut h);
    h.finish()
}

impl Digest {
    fn of(r: &Reference, voc: usize, lut: &[u32]) -> Digest {
        let mut scratch = Vec::new();
        let row = |p: usize| &r.logits[p * voc..(p + 1) * voc];
        Digest { rows: (0..r.len).map(|p| row_hash(row(p))).collect(), cdf: (0..r.len).map(|p| ints::cdf_query(row(p), lut, query_at(p, voc), &mut scratch)).collect() }
    }

    fn matches(&self, c: &Call, out: &Out, voc: usize) -> bool {
        c.rows.iter().enumerate().all(|(i, row)| {
            let pos = row.pos as usize;
            match out {
                Out::Logits(l) => row_hash(&l[i * voc..(i + 1) * voc]) == self.rows[pos],
                Out::Cdf(a) => a[i] == self.cdf[pos],
            }
        })
    }
}

/// Digests of this process: (model, attention variant, window, sinks) -> digest.
static DIGESTS: Mutex<Vec<(String, Arc<Digest>)>> = Mutex::new(Vec::new());

fn digest_key(model_key: &str, o: &BackendOpts) -> String {
    format!("{model_key} | att16 {} | window {} | sinks {}", o.att16, o.window, o.sinks)
}

fn cached_digest(key: &str, positions: usize) -> Option<Arc<Digest>> {
    DIGESTS.lock().unwrap().iter().find(|(k, d)| k == key && d.rows.len() >= positions).map(|(_, d)| d.clone())
}

fn store_digest(key: &str, r: &Reference, voc: usize, lut: &[u32]) {
    let d = Arc::new(Digest::of(r, voc, lut));
    let mut all = DIGESTS.lock().unwrap();
    all.retain(|(k, _)| k != key);
    all.push((key.to_string(), d));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sequence_is_fixed_and_in_range() {
        let voc = 49152;
        let toks: Vec<u32> = (0..200).map(|p| token_at(p, voc)).collect();
        assert!(toks.iter().all(|&t| (t as usize) < voc));
        // not a constant or a short cycle
        assert!(toks.iter().collect::<BTreeSet<_>>().len() > 190);
        assert_eq!(toks[..4], [token_at(0, voc), token_at(1, voc), token_at(2, voc), token_at(3, voc)]);
        for p in 0..200 {
            match query_at(p, voc) {
                CdfQuery::Encode(t) => assert!(p % 2 == 0 && (t as usize) < voc),
                CdfQuery::Decode(v) => assert!(p % 2 == 1 && v < 1 << 24),
            }
        }
        assert!(reference_len() > prefill_rows() && prefill_rows() > tn_gpu::att_chunk());
    }
}
