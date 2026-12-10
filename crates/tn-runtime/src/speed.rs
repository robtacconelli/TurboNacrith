//! A short measurement of a device, for time estimates before a run.

use crate::provider::{EngineInfo, LocalProvider};
use anyhow::Result;
use std::time::{Duration, Instant};
use tn_codec::pipeline::{EngineReq, ModelProvider};
use tn_codec::{Params, Progress};
use tn_model::ints::{CdfAnswer, CdfQuery};
use tn_model::Row;

/// What [`benchmark`] measured.
#[derive(Clone, Debug)]
pub struct Speed {
    /// the engine that was measured (what `auto` chose, its limits, its device memory)
    pub engine: EngineInfo,
    /// seconds to get the model and the engine ready (near 0 when the provider had them)
    pub load_secs: f64,
    /// `load_secs` includes downloading the model: it says nothing about later loads
    pub load_included_download: bool,
    /// Tokens per second when compressing (the model evaluates full batches of one stream),
    /// with the attention window full, as in all but the first 2048 tokens of a stream.
    pub compress_tokens_per_sec: f64,
    /// The same for the first batch of a stream (almost no context). Short texts never fill
    /// the window, so they run nearer to this rate; on a slow graphics chip it can be
    /// several times the full-window rate.
    pub compress_tokens_per_sec_start: f64,
    /// (streams stepped together, seconds per decoding step) with the attention window
    /// full. One step decodes one token of each stream.
    pub decode_step_secs: Vec<(usize, f64)>,
    /// The same at the start of a stream (almost no context). Steps get slower as the window
    /// fills: little on a GPU, up to a factor of two on a CPU with several streams.
    pub decode_step_secs_start: Vec<(usize, f64)>,
    /// the window length the figures refer to
    pub window: usize,
}

impl Speed {
    /// Estimated seconds to decode a block: `streams` streams, the longest with
    /// `longest_stream_tokens` tokens (both are in the block list of `inspect_file`).
    /// A block takes as many steps as its longest stream has tokens.
    pub fn decode_secs(&self, streams: usize, longest_stream_tokens: u64) -> f64 {
        let streams = streams.max(1);
        let largest = self.decode_step_secs.last().map(|x| x.0).unwrap_or(1).max(1);
        // more streams than were measured together are stepped in several groups
        let groups = streams.div_ceil(largest) as f64;
        let n = streams.min(largest);
        let (full, start) = (step_at(&self.decode_step_secs, n), step_at(&self.decode_step_secs_start, n));
        // the step time grows from `start` to `full` over the first `window` tokens
        let w = self.window.max(1) as f64;
        let l = longest_stream_tokens as f64;
        let ramp = l.min(w);
        let ramp_secs = ramp * (start + (start + (full - start) * ramp / w)) / 2.0;
        groups * (ramp_secs + (l - ramp) * full)
    }
}

/// Step time for `n` streams from measurements at a few counts (linear in between).
fn step_at(list: &[(usize, f64)], n: usize) -> f64 {
    let Some(&(n0, t0)) = list.first() else { return 0.0 };
    if n <= n0 {
        return t0;
    }
    for pair in list.windows(2) {
        let ((a, ta), (b, tb)) = (pair[0], pair[1]);
        if n <= b {
            return ta + (tb - ta) * (n - a) as f64 / (b - a) as f64;
        }
    }
    list.last().unwrap().1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_interpolates_streams_and_context() {
        let engine = EngineInfo { name: "x".into(), is_gpu: true, max_seqs: 32, max_batch: 256, device_bytes: 0, self_test: crate::SelfTest::NotGpu };
        // the figures measured on the RTX 5060 (ms per step, window full / start of a stream)
        let s = Speed {
            engine,
            load_secs: 0.0,
            load_included_download: false,
            compress_tokens_per_sec: 3600.0,
            compress_tokens_per_sec_start: 5000.0,
            decode_step_secs: vec![(1, 0.0051), (8, 0.0079), (32, 0.0169)],
            decode_step_secs_start: vec![(1, 0.0037), (8, 0.0057), (32, 0.0095)],
            window: 2048,
        };
        // alice29: 1 stream of 41,933 tokens decoded in 230 s, 10 streams of 4,194 in 32.6 s,
        // 32 streams of 1,311 in 15.1 s, 8 streams of 5,242 in 38.3 s
        for (streams, longest, real) in [(1usize, 41_933u64, 230.0f64), (10, 4_194, 32.6), (32, 1_311, 15.1), (8, 5_242, 38.3)] {
            let est = s.decode_secs(streams, longest);
            assert!((est / real - 1.0).abs() < 0.15, "{streams} streams: estimated {est:.1} s, measured {real} s");
        }
        // more streams than one group: two groups of 32
        assert!((s.decode_secs(64, 100) / s.decode_secs(32, 100) - 2.0).abs() < 1e-9);
        assert_eq!(step_at(&[], 4), 0.0);
    }
}

/// Stream counts measured (those the engine offers).
const COUNTS: [usize; 3] = [1, 8, 32];
/// Time spent per measurement.
const SLICE: Duration = Duration::from_millis(250);
/// Decoding steps timed at least, however slow the device.
const MIN_STEPS: u32 = 5;

/// Measure the device of `prov` with the default settings: a few decoding steps at 1, 8 and
/// 32 streams, at the start of a stream and with the attention window full, and one
/// compression batch. Takes about a second on a GPU and several seconds on a CPU, plus the
/// model load if the provider has not loaded it yet (`prog` shows that phase and can cancel).
///
/// The window is not really filled (that would take as long as compressing 64 KB of text
/// per stream): the steps are run at positions beyond the window on an empty cache, which
/// costs the same time. Other load on the machine changes CPU figures by a factor of two.
pub fn benchmark(prov: &mut LocalProvider, prog: &Progress) -> Result<Speed> {
    let p = Params::default();
    let load_included_download = !prov.model_present();
    let t0 = Instant::now();
    prog.set_phase(tn_codec::Phase::LoadingModel);
    prov.select(None)?;
    prog.check()?;
    // positions up to 3 windows are used below
    let far = 3 * p.window as u32;
    let req = EngineReq { window: p.window, sinks: p.sinks, att16: p.att16, max_seqs: *COUNTS.last().unwrap(), max_batch: 256, max_pos: 4 * p.window };
    let mut engine = prov.engine(&req)?;
    let load_secs = t0.elapsed().as_secs_f64();
    let info = prov.last_engine().cloned().expect("an engine was just made");
    let vocab = engine.vocab as u32;
    let run = (|| -> Result<(f64, f64, Vec<(usize, f64)>, Vec<(usize, f64)>)> {
        let mut answers = vec![CdfAnswer::default(); engine.max_batch.max(engine.max_seqs)];
        let (mut full, mut start) = (Vec::new(), Vec::new());
        for &n in COUNTS.iter().filter(|&&n| n <= engine.max_seqs) {
            for (first_pos, list) in [(0u32, &mut start), (far, &mut full)] {
                engine.backend.reset();
                let (mut steps, mut pos, mut timed) = (0u32, first_pos, Duration::ZERO);
                // the first step of a size pays one-time costs: not timed
                while steps < MIN_STEPS || timed < SLICE {
                    prog.check()?;
                    let rows: Vec<Row> = (0..n as u32).map(|i| Row { seq: i, pos, token: (1000 + 7919 * i + 31 * pos) % vocab }).collect();
                    let queries: Vec<CdfQuery> = (0..n as u32).map(|i| CdfQuery::Decode((i * 524_287 + pos * 65_521) & 0xff_ffff)).collect();
                    let t = Instant::now();
                    engine.backend.forward_cdf(&rows, &queries, &mut answers[..n])?;
                    if pos > first_pos {
                        timed += t.elapsed();
                        steps += 1;
                    }
                    pos += 1;
                }
                list.push((n, timed.as_secs_f64() / steps as f64));
            }
        }
        // compression: consecutive positions of one stream, one full batch each: an untimed
        // one first (one-time costs of this batch size), then the first batch of a stream
        // (almost no context) and a batch beyond the window (full context)
        let b = engine.max_batch;
        let (mut rate_start, mut rate) = (0.0, 0.0);
        for (call, first_pos) in [(0u32, 0u32), (1, 0), (2, far)] {
            prog.check()?;
            engine.backend.reset();
            let rows: Vec<Row> = (0..b as u32).map(|i| Row { seq: 0, pos: first_pos + i, token: (2000 + 131 * i) % vocab }).collect();
            let queries: Vec<CdfQuery> = (0..b as u32).map(|i| CdfQuery::Encode((3000 + 17 * i) % vocab)).collect();
            let t = Instant::now();
            engine.backend.forward_cdf(&rows, &queries, &mut answers[..b])?;
            let r = b as f64 / t.elapsed().as_secs_f64().max(1e-9);
            match call {
                1 => rate_start = r,
                2 => rate = r,
                _ => {}
            }
        }
        Ok((rate, rate_start, full, start))
    })();
    // the engine goes back to the provider whether or not the measurement was cancelled
    if run.is_ok() || run.as_ref().is_err_and(tn_codec::is_cancelled) {
        engine.backend.reset();
        prov.recycle(engine);
    }
    let (compress_tokens_per_sec, compress_tokens_per_sec_start, decode_step_secs, decode_step_secs_start) = run?;
    prog.set_phase(tn_codec::Phase::Done);
    Ok(Speed { engine: info, load_secs, load_included_download, compress_tokens_per_sec, compress_tokens_per_sec_start, decode_step_secs, decode_step_secs_start, window: p.window })
}
