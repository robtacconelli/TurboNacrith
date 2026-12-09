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
    /// Tokens per second when compressing (the model evaluates full batches of one stream),
    /// with the attention window full, as in all but the first 2048 tokens of a stream.
    pub compress_tokens_per_sec: f64,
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
        let pick = |list: &[(usize, f64)]| -> (usize, f64) {
            // the measured count at or above `streams`, else the largest one (used in several groups)
            list.iter().copied().find(|&(n, _)| n >= streams).or(list.last().copied()).unwrap_or((1, 0.0))
        };
        let (n, full) = pick(&self.decode_step_secs);
        let (_, start) = pick(&self.decode_step_secs_start);
        let groups = streams.max(1).div_ceil(n.max(1)) as f64;
        // the step time grows from `start` to `full` over the first `window` tokens
        let w = self.window.max(1) as f64;
        let l = longest_stream_tokens as f64;
        let ramp = l.min(w);
        let ramp_secs = ramp * (start + (start + (full - start) * ramp / w)) / 2.0;
        groups * (ramp_secs + (l - ramp) * full)
    }
}

/// Stream counts measured (those the engine offers).
const COUNTS: [usize; 3] = [1, 8, 32];
/// Time spent per measurement.
const SLICE: Duration = Duration::from_millis(250);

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
    let run = (|| -> Result<(f64, Vec<(usize, f64)>, Vec<(usize, f64)>)> {
        let mut answers = vec![CdfAnswer::default(); engine.max_batch.max(engine.max_seqs)];
        let (mut full, mut start) = (Vec::new(), Vec::new());
        for &n in COUNTS.iter().filter(|&&n| n <= engine.max_seqs) {
            for (first_pos, list) in [(0u32, &mut start), (far, &mut full)] {
                engine.backend.reset();
                let (mut steps, mut pos, mut timed) = (0u32, first_pos, Duration::ZERO);
                // the first step of a size pays one-time costs: not timed
                while steps < 3 || timed < SLICE {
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
        // compression: consecutive positions of one stream, full batches; the second batch is timed
        engine.backend.reset();
        let b = engine.max_batch;
        let mut rate = 0.0;
        for call in 0..2u32 {
            prog.check()?;
            let rows: Vec<Row> = (0..b as u32).map(|i| Row { seq: 0, pos: far + call * b as u32 + i, token: (2000 + 131 * i) % vocab }).collect();
            let queries: Vec<CdfQuery> = (0..b as u32).map(|i| CdfQuery::Encode((3000 + 17 * i) % vocab)).collect();
            let t = Instant::now();
            engine.backend.forward_cdf(&rows, &queries, &mut answers[..b])?;
            rate = b as f64 / t.elapsed().as_secs_f64().max(1e-9);
        }
        Ok((rate, full, start))
    })();
    // the engine goes back to the provider whether or not the measurement was cancelled
    if run.is_ok() || run.as_ref().is_err_and(tn_codec::is_cancelled) {
        engine.backend.reset();
        prov.recycle(engine);
    }
    let (compress_tokens_per_sec, decode_step_secs, decode_step_secs_start) = run?;
    prog.set_phase(tn_codec::Phase::Done);
    Ok(Speed { engine: info, load_secs, compress_tokens_per_sec, decode_step_secs, decode_step_secs_start, window: p.window })
}
