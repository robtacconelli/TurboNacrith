//! Speed, time-left and "how long will this take" maths. Pure functions of numbers and of a
//! clock value passed in, so everything here is tested without a window or a model.

use crate::backend::Calibration;
use std::collections::VecDeque;

/// Average bytes of English text per token of the model (alice29: 152,089 bytes / 41,933 tokens).
pub const BYTES_PER_TOKEN: f64 = 3.6;
/// A block gets one stream per this many tokens (tn-codec default).
pub const MIN_STREAM_TOKENS: f64 = 4096.0;
/// Original bytes per block (tn-codec default).
pub const BLOCK_BYTES: f64 = (4u64 << 20) as f64;
/// Rough speed of the general-purpose compressor on non-text data, bytes per second.
pub const BINARY_COMPRESS_BPS: f64 = 1.0e6;
pub const BINARY_EXTRACT_BPS: f64 = 100.0e6;
/// The stream count the cached extraction speed refers to.
pub const REFERENCE_STREAMS: u64 = 32;

/// One reading of a running job.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Sample {
    /// clock, seconds
    pub t: f64,
    pub done_bytes: u64,
    pub tokens: u64,
    /// seconds inside the model / in the coder / in the rest of the host work
    pub model_secs: f64,
    pub coder_secs: f64,
    pub host_secs: f64,
}

impl Sample {
    pub fn work_secs(&self) -> f64 {
        self.model_secs + self.coder_secs + self.host_secs
    }
}

/// Where the working time goes: shares that add up to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    pub model: f32,
    pub coder: f32,
    pub host: f32,
}

/// Smoothed speed of a running job from its recent readings.
#[derive(Clone, Debug)]
pub struct RateTracker {
    /// seconds of history used for "current" speed
    pub window: f64,
    samples: VecDeque<Sample>,
    first: Option<Sample>,
    /// speed history for the small chart: one point per `spark_step` seconds
    spark: VecDeque<f32>,
    spark_step: f64,
    last_spark_t: f64,
}

impl Default for RateTracker {
    fn default() -> Self {
        RateTracker::new(5.0)
    }
}

pub const SPARK_POINTS: usize = 90;

impl RateTracker {
    pub fn new(window: f64) -> RateTracker {
        RateTracker { window, samples: VecDeque::new(), first: None, spark: VecDeque::new(), spark_step: 0.5, last_spark_t: f64::NEG_INFINITY }
    }

    /// Forget everything (a new phase starts counting from zero).
    pub fn reset(&mut self) {
        self.samples.clear();
        self.first = None;
        // the chart continues across phases
    }

    pub fn push(&mut self, s: Sample) {
        if let Some(last) = self.samples.back() {
            if s.t <= last.t {
                return; // the clock did not move
            }
            if s.done_bytes < last.done_bytes {
                // counters went back: a new phase began without `reset`
                self.reset();
            }
        }
        if self.first.is_none() {
            self.first = Some(s);
        }
        self.samples.push_back(s);
        while self.samples.len() > 2 && s.t - self.samples[1].t >= self.window {
            self.samples.pop_front();
        }
        if s.t - self.last_spark_t >= self.spark_step {
            self.last_spark_t = s.t;
            self.spark.push_back(self.bytes_per_sec().unwrap_or(0.0) as f32);
            while self.spark.len() > SPARK_POINTS {
                self.spark.pop_front();
            }
        }
    }

    fn span(&self) -> Option<(Sample, Sample)> {
        let last = *self.samples.back()?;
        let old = *self.samples.front()?;
        if last.t - old.t >= 0.5 {
            return Some((old, last));
        }
        // too little recent history: the average since the start
        let first = self.first?;
        if last.t - first.t >= 0.25 {
            Some((first, last))
        } else {
            None
        }
    }

    /// Current speed in bytes of the original per second.
    pub fn bytes_per_sec(&self) -> Option<f64> {
        let (a, b) = self.span()?;
        Some((b.done_bytes - a.done_bytes) as f64 / (b.t - a.t))
    }

    pub fn tokens_per_sec(&self) -> Option<f64> {
        let (a, b) = self.span()?;
        Some(b.tokens.saturating_sub(a.tokens) as f64 / (b.t - a.t))
    }

    /// Average speed since the first reading.
    pub fn average_bytes_per_sec(&self) -> Option<f64> {
        let (first, last) = (self.first?, *self.samples.back()?);
        if last.t - first.t < 0.25 {
            return None;
        }
        Some((last.done_bytes - first.done_bytes) as f64 / (last.t - first.t))
    }

    /// Seconds until `total` bytes are done. Uses the recent speed, tempered by the average so
    /// that one slow or fast moment does not swing the answer.
    pub fn eta_secs(&self, total_bytes: u64) -> Option<f64> {
        let last = self.samples.back()?;
        if total_bytes == 0 {
            return None;
        }
        if last.done_bytes >= total_bytes {
            return Some(0.0);
        }
        let recent = self.bytes_per_sec()?;
        let rate = match self.average_bytes_per_sec() {
            Some(avg) if avg > 0.0 => 0.7 * recent + 0.3 * avg,
            _ => recent,
        };
        if rate <= 0.0 {
            return None;
        }
        Some((total_bytes - last.done_bytes) as f64 / rate)
    }

    /// Where the recent working time went (model / coder / reading and writing).
    pub fn split(&self) -> Option<Split> {
        let (a, b) = self.span()?;
        let share = |m: f64, c: f64, h: f64| {
            let total = m + c + h;
            if total <= 1e-6 {
                return None;
            }
            Some(Split { model: (m / total) as f32, coder: (c / total) as f32, host: (h / total) as f32 })
        };
        // recent readings first; with no recent change, the totals
        share(b.model_secs - a.model_secs, b.coder_secs - a.coder_secs, b.host_secs - a.host_secs).or_else(|| share(b.model_secs, b.coder_secs, b.host_secs))
    }

    pub fn spark(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.spark.iter().copied()
    }

    pub fn last(&self) -> Option<Sample> {
        self.samples.back().copied()
    }
}

// ---- before a job starts ----------------------------------------------------------------------

/// How much slower (or faster) extracting is than compressing, for a file whose blocks have
/// `streams` streams. From the measured decode tables of the engine (README "Speed"): the
/// decoder steps all streams of a block together, so few streams mean slow extraction.
/// A rough guide until a real extraction on this device has been timed.
///
/// The CPU row is from the README before the CPU kernel pass (315 tok/s compressing, 12.9 ms
/// per token at one stream). The README after it (985 tok/s, 8.0 ms) would give 0.127 at one
/// stream; the row is kept because, applied to the compression rate `tn_runtime::benchmark`
/// measures, it gave 0.81, 0.97, 0.62 and 1.5 times the real time of four extractions through
/// this program (0.127 would have given 1.6, 1.9, 1.2 and 2.9 times), all on a busy machine
/// whose speed moved several-fold between the runs: to be settled on a quiet one.
pub fn extract_factor(streams: u64, gpu: bool) -> f64 {
    // (streams, extract speed / compress speed)
    const GPU: [(f64, f64); 5] = [(1.0, 0.066), (8.0, 0.358), (16.0, 0.555), (32.0, 0.657), (64.0, 0.775)];
    const CPU: [(f64, f64); 5] = [(1.0, 0.246), (8.0, 0.84), (16.0, 0.96), (32.0, 0.97), (64.0, 0.92)];
    let table = if gpu { &GPU } else { &CPU };
    let n = (streams.max(1)) as f64;
    if n <= table[0].0 {
        return table[0].1;
    }
    for w in table.windows(2) {
        let ((n0, f0), (n1, f1)) = (w[0], w[1]);
        if n <= n1 {
            let x = (n.ln() - n0.ln()) / (n1.ln() - n0.ln());
            return f0 + x * (f1 - f0);
        }
    }
    table[table.len() - 1].1
}

/// Streams a block of a file with `text_bytes` of text gets when compressed with at most `max_streams`.
pub fn expected_streams(text_bytes: u64, max_streams: usize) -> u64 {
    let block_text = (text_bytes as f64).min(BLOCK_BYTES);
    let tokens = block_text / BYTES_PER_TOKEN;
    ((tokens / MIN_STREAM_TOKENS).floor() as u64).clamp(1, max_streams.max(1) as u64)
}

/// The work in one file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    /// bytes of the original
    pub bytes: u64,
    /// share of it that is text for the model, 0..=1
    pub text_fraction: f32,
    /// streams per block (extract: from the file; compress: see [`expected_streams`])
    pub streams: u64,
}

impl Load {
    pub fn text_bytes(&self) -> f64 {
        self.bytes as f64 * self.text_fraction.clamp(0.0, 1.0) as f64
    }
}

/// Extraction speed on text for a file with `streams` streams.
pub fn extract_bps(cal: &Calibration, streams: u64, gpu: bool) -> f64 {
    // best: what a job with this many streams (or the nearest count) really did on this device
    let near = cal.extract_points.iter().min_by(|a, b| stream_distance(a.0, streams).total_cmp(&stream_distance(b.0, streams)));
    if let Some(&(n, bps)) = near {
        return bps * extract_factor(streams, gpu) / extract_factor(n, gpu);
    }
    match cal.extract_bps {
        // measured with REFERENCE_STREAMS: scale to this file's stream count
        Some(measured) => measured * extract_factor(streams, gpu) / extract_factor(REFERENCE_STREAMS, gpu),
        None => cal.compress_bps * extract_factor(streams, gpu),
    }
}

fn stream_distance(a: u64, b: u64) -> f64 {
    ((a.max(1) as f64).ln() - (b.max(1) as f64).ln()).abs()
}

/// Whether the extraction speed for `streams` streams has been seen on this device (same
/// count, or within a factor of 1.5).
pub fn extract_is_learned(cal: &Calibration, streams: u64) -> bool {
    cal.extract_points.iter().any(|p| stream_distance(p.0, streams) <= 1.5f64.ln())
}

/// Remember how fast an extraction (or the double-check after compressing) really was.
pub fn learn_extract(cal: &mut Calibration, text_bytes: u64, secs: f64, streams: u64) {
    if text_bytes < 1_000 || secs < 1.0 {
        return;
    }
    let bps = text_bytes as f64 / secs;
    match cal.extract_points.iter_mut().find(|p| p.0 == streams) {
        Some(p) => p.1 = 0.5 * p.1 + 0.5 * bps,
        None => {
            cal.extract_points.push((streams, bps));
            cal.extract_points.sort_by_key(|p| p.0);
        }
    }
}

/// How far the real time may be above the estimate: 1.0 = trust it. Small inputs and
/// extraction at a stream count this device has not done yet are the uncertain cases
/// (measured: a 3 KB file took 1.8x its first estimate).
pub fn uncertainty(files: &[Load], cal: &Calibration, decodes: bool) -> f64 {
    let text: f64 = files.iter().map(|f| f.text_bytes()).sum();
    if text <= 0.0 {
        return 1.0;
    }
    let mut up: f64 = 1.0;
    if text < 64_000.0 {
        up = 1.5;
    }
    if decodes && files.iter().any(|f| f.text_bytes() > 0.0 && !extract_is_learned(cal, f.streams)) {
        // not yet confirmed by a real extraction on this device
        up = 2.0;
    }
    up
}

/// Step time for `n` streams from measurements at a few counts (linear in between).
fn step_at(list: &[(u64, f64)], n: u64) -> f64 {
    let Some(&(n0, t0)) = list.first() else { return 0.0 };
    if n <= n0 {
        return t0;
    }
    for w in list.windows(2) {
        let ((a, ta), (b, tb)) = (w[0], w[1]);
        if n <= b {
            return ta + (tb - ta) * (n - a) as f64 / (b - a).max(1) as f64;
        }
    }
    list[list.len() - 1].1
}

/// Whether the measured decoding step times can carry an estimate for `streams` streams.
///
/// On a graphics card: whenever they were measured (at least five steps each). Slow chips
/// fit few steps into the benchmark's time slice, but the alternative, the decode table, is
/// a ratio taken on one fast card and was several times off on an integrated chip.
/// On the CPU engine the four real comparisons so far (3 KB, one stream, a busy machine) had
/// the step-time model at 0.35, 4.0, 1.5 and 5.8 times the real time, while the compression
/// rate of the same benchmark with the decode table gave 0.81, 0.97, 0.62 and 1.5 times; so
/// the CPU keeps the table until that is understood.
pub fn steps_usable(cal: &Calibration, _streams: u64, gpu: bool) -> bool {
    gpu && !cal.decode_steps.is_empty()
}

/// Seconds to decode `text_bytes` of text stored with `streams` streams per block.
///
/// 1. If an extraction at about this stream count has been timed on this device: its speed.
/// 2. Else, where they can be trusted ([`steps_usable`]), from the measured step times: a
///    block takes as many steps as its longest stream has tokens, each step as long as
///    stepping `streams` streams together takes (the rule of
///    `tn_runtime::Speed::decode_secs`).
/// 3. Else from the compression speed and the engine's published decode table.
pub fn decode_text_secs(cal: &Calibration, text_bytes: f64, streams: u64, gpu: bool) -> f64 {
    if text_bytes <= 0.0 {
        return 0.0;
    }
    let streams = streams.max(1);
    if extract_is_learned(cal, streams) || !steps_usable(cal, streams, gpu) {
        return text_bytes / extract_bps(cal, streams, gpu).max(1.0);
    }
    let largest = cal.decode_steps.last().map(|x| x.0).unwrap_or(1).max(1);
    let groups = streams.div_ceil(largest) as f64;
    let n = streams.min(largest);
    let full = step_at(&cal.decode_steps, n);
    let start = if cal.decode_steps_start.is_empty() { full } else { step_at(&cal.decode_steps_start, n) };
    let window = cal.window.max(1) as f64;
    let block_secs = |block_text: f64| {
        // tokens of the longest stream: the text of a block is cut into equal streams
        let l = block_text / BYTES_PER_TOKEN / streams as f64;
        let ramp = l.min(window);
        let ramp_secs = ramp * (start + (start + (full - start) * ramp / window)) / 2.0;
        groups * (ramp_secs + (l - ramp) * full)
    };
    let blocks = (text_bytes / BLOCK_BYTES).floor();
    blocks * block_secs(BLOCK_BYTES) + block_secs(text_bytes - blocks * BLOCK_BYTES)
}

/// Seconds of model work to compress `text_bytes` of text, `streams` streams per block.
///
/// The cost of a token grows with the context it attends to: from the start-of-stream rate
/// to the full-window rate over the first `window` tokens of each stream, constant after.
/// A text of a few kilobytes never leaves that ramp. Without a start rate: the full-window
/// rate throughout.
pub fn compress_text_secs(cal: &Calibration, text_bytes: f64, streams: u64) -> f64 {
    if text_bytes <= 0.0 {
        return 0.0;
    }
    let full = 1.0 / cal.compress_bps.max(1.0);
    let start = match cal.compress_bps_start {
        Some(s) if s > cal.compress_bps && cal.window > 0 => 1.0 / s,
        _ => return text_bytes * full,
    };
    let window_bytes = cal.window as f64 * BYTES_PER_TOKEN;
    let streams = streams.max(1) as f64;
    let block_secs = |block_text: f64| {
        let l = block_text / streams;
        let ramp = l.min(window_bytes);
        let ramp_secs = ramp * (start + (start + (full - start) * ramp / window_bytes)) / 2.0;
        streams * (ramp_secs + (l - ramp) * full)
    };
    let blocks = (text_bytes / BLOCK_BYTES).floor();
    blocks * block_secs(BLOCK_BYTES) + block_secs(text_bytes - blocks * BLOCK_BYTES)
}

/// Loading time charged when the model is still loaded on the device from the measurement
/// or an earlier job of this session.
pub const WARM_SETUP_SECS: f64 = 1.0;

/// `cal` for an estimate on a device whose model is already loaded.
pub fn warmed(cal: &Calibration) -> Calibration {
    let mut c = cal.clone();
    c.setup_secs = c.setup_secs.min(WARM_SETUP_SECS);
    c
}

/// Seconds to compress `files` one after another (the model is loaded once).
pub fn compress_secs(files: &[Load], cal: &Calibration, verify: bool, gpu: bool) -> f64 {
    let mut t = if files.iter().any(|f| f.text_bytes() > 0.0) { cal.setup_secs } else { 0.0 };
    for f in files {
        let text = f.text_bytes();
        let binary = f.bytes as f64 - text;
        t += compress_text_secs(cal, text, f.streams) + binary / BINARY_COMPRESS_BPS;
        if verify {
            t += decode_text_secs(cal, text, f.streams, gpu) + binary / BINARY_EXTRACT_BPS;
        }
    }
    t
}

/// Seconds to extract `files` (sizes of the originals) one after another.
pub fn extract_secs(files: &[Load], cal: &Calibration, gpu: bool) -> f64 {
    let mut t = if files.iter().any(|f| f.text_bytes() > 0.0) { cal.setup_secs } else { 0.0 };
    for f in files {
        let text = f.text_bytes();
        t += decode_text_secs(cal, text, f.streams, gpu) + (f.bytes as f64 - text) / BINARY_EXTRACT_BPS;
    }
    t
}

/// Fold the speed a finished job really had into the cached numbers (half old, half new).
/// Jobs with little text are ignored: their timing says nothing about the model's speed.
pub fn learn(cal: &mut Calibration, compress: bool, text_bytes: u64, work_secs: f64, setup_secs: f64, streams: u64, gpu: bool) {
    if setup_secs > 0.0 {
        cal.setup_secs = 0.5 * cal.setup_secs + 0.5 * setup_secs;
    }
    if text_bytes < 16_000 || work_secs < 1.0 {
        return;
    }
    let bps = text_bytes as f64 / work_secs;
    if compress {
        // half old, half new: both rates move by the same factor, so the shape of the
        // context ramp is kept (without a start rate this is the plain average of the rates)
        let predicted = compress_text_secs(cal, text_bytes as f64, streams);
        let k = 0.5 + 0.5 * predicted / work_secs;
        cal.compress_bps *= k;
        if let Some(s) = &mut cal.compress_bps_start {
            *s *= k;
        }
    } else {
        // store as the speed at REFERENCE_STREAMS
        let at_ref = bps * extract_factor(REFERENCE_STREAMS, gpu) / extract_factor(streams, gpu);
        cal.extract_bps = Some(match cal.extract_bps {
            Some(old) => 0.5 * old + 0.5 * at_ref,
            None => at_ref,
        });
    }
}

#[cfg(test)]
mod range_tests {
    use super::*;

    fn cal() -> Calibration {
        Calibration { device_key: "k".into(), device_label: "CPU".into(), compress_bps: 632.0, compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0, tokens_per_sec: 175.0, setup_secs: 2.5, measured_unix: 0, app_version: String::new() }
    }

    #[test]
    fn a_real_extraction_teaches_the_speed_at_its_stream_count() {
        // the measured case: 3072 bytes in one stream took 40.6 s where the table promised 19.8 s
        let mut c = cal();
        let tiny = [Load { bytes: 3072, text_fraction: 1.0, streams: 1 }];
        let first = extract_secs(&tiny, &c, false);
        assert!((first - 22.3).abs() < 0.5, "{first}");
        assert_eq!(uncertainty(&tiny, &c, true), 2.0, "never extracted with 1 stream here: say so");
        learn_extract(&mut c, 3072, 40.6, 1);
        let second = extract_secs(&tiny, &c, false);
        assert!((second - 43.1).abs() < 0.5, "{second}");
        assert_eq!(uncertainty(&tiny, &c, true), 1.5, "learned, but still a small file");
        // other stream counts are scaled from the nearest one seen
        assert!(extract_bps(&c, 8, false) > 3.0 * extract_bps(&c, 1, false));
        assert!(!extract_is_learned(&c, 8));
        // a large text at a learned count is trusted
        learn_extract(&mut c, 500_000, 800.0, 32);
        let big = [Load { bytes: 2_000_000, text_fraction: 1.0, streams: 32 }];
        assert_eq!(uncertainty(&big, &c, true), 1.0);
        assert_eq!(uncertainty(&[Load { bytes: 2_000_000, text_fraction: 0.0, streams: 1 }], &c, true), 1.0, "no text, no doubt");
    }

    #[test]
    fn measured_step_times_drive_the_first_extraction_estimate_on_a_graphics_card() {
        let mut c = cal();
        // one stream: 6 ms per step with the window full, 3 ms at the start; 32 streams: 20 ms / 10 ms
        c.decode_steps = vec![(1, 0.006), (8, 0.009), (32, 0.020)];
        c.decode_steps_start = vec![(1, 0.003), (8, 0.005), (32, 0.010)];
        c.window = 2048;
        // 853 tokens in one stream: the step time rises from 3 ms towards 6 ms
        let tokens = 3072.0 / BYTES_PER_TOKEN;
        let end = 0.003 + 0.003 * tokens / 2048.0;
        let want = tokens * (0.003 + end) / 2.0;
        let got = decode_text_secs(&c, 3072.0, 1, true);
        assert!((got - want).abs() < 0.001, "{got} vs {want}");
        // 32 streams on 1 MB: each stream is 1e6 / 3.6 / 32 = 8681 tokens long
        let l = 1.0e6 / BYTES_PER_TOKEN / 32.0;
        let want = 2048.0 * (0.010 + 0.020) / 2.0 + (l - 2048.0) * 0.020;
        let got = decode_text_secs(&c, 1.0e6, 32, true);
        assert!((got - want).abs() < 0.05, "{got} vs {want}");
        // 64 streams are stepped in two groups of 32
        assert!((decode_text_secs(&c, 1.0e6, 64, true) / decode_text_secs(&c, 0.5e6, 32, true) - 2.0).abs() < 0.01);
        let tiny = [Load { bytes: 3072, text_fraction: 1.0, streams: 1 }];
        assert_eq!(uncertainty(&tiny, &c, true), 2.0, "measured, not yet confirmed by a real extraction");

        // the CPU engine keeps the decode table: its measured steps did not predict real runs
        let table = 3072.0 / (c.compress_bps * extract_factor(1, false));
        assert!((decode_text_secs(&c, 3072.0, 1, false) - table).abs() < 1e-9);
        // slow steps (an integrated chip) are used all the same: the table is a ratio from one fast card
        let mut slow = c.clone();
        slow.decode_steps = vec![(1, 0.290), (8, 0.425), (32, 0.979)];
        slow.decode_steps_start = vec![(1, 0.100), (8, 0.200), (32, 0.400)];
        assert!(steps_usable(&slow, 1, true));
        let end = 0.100 + 0.190 * tokens / 2048.0;
        assert!((decode_text_secs(&slow, 3072.0, 1, true) - tokens * (0.100 + end) / 2.0).abs() < 1e-6);

        // a real extraction at this stream count wins over everything
        learn_extract(&mut c, 3072, 40.6, 1);
        assert!((decode_text_secs(&c, 3072.0, 1, true) - 40.6).abs() < 0.1);
    }

    #[test]
    fn too_short_runs_teach_nothing() {
        let mut c = cal();
        learn_extract(&mut c, 500, 30.0, 1);
        learn_extract(&mut c, 50_000, 0.4, 32);
        assert!(c.extract_points.is_empty());
    }
}

/// The plain-words comparison shown before a job starts.
pub fn speed_sentence(cal: &Calibration) -> String {
    let per_mb = 1.0e6 / cal.compress_bps.max(1.0);
    format!(
        "On {} this works through about {} of text per second, so 1 MB of text takes about {}. A zip program would need less than a second: TurboNacrith trades time for much smaller files.",
        cal.device_label,
        crate::fmt::size(cal.compress_bps.round() as u64),
        crate::fmt::duration_words(per_mb)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cal(compress_bps: f64) -> Calibration {
        Calibration { device_key: "k".into(), device_label: "Test GPU — Vulkan".into(), compress_bps, compress_bps_start: None, extract_bps: None, extract_points: Vec::new(), decode_steps: Vec::new(), decode_steps_start: Vec::new(), window: 0, tokens_per_sec: compress_bps / BYTES_PER_TOKEN, setup_secs: 4.0, measured_unix: 0, app_version: "t".into() }
    }

    fn s(t: f64, done: u64) -> Sample {
        Sample { t, done_bytes: done, tokens: done / 4, model_secs: t * 0.9, coder_secs: t * 0.04, host_secs: t * 0.06 }
    }

    #[test]
    fn steady_rate_and_eta() {
        let mut r = RateTracker::new(5.0);
        assert_eq!(r.bytes_per_sec(), None);
        assert_eq!(r.eta_secs(1000), None);
        for i in 0..=20 {
            r.push(s(i as f64 * 0.5, i * 500)); // 1000 bytes/s
        }
        assert!((r.bytes_per_sec().unwrap() - 1000.0).abs() < 1e-6);
        assert!((r.tokens_per_sec().unwrap() - 250.0).abs() < 1e-6);
        assert!((r.average_bytes_per_sec().unwrap() - 1000.0).abs() < 1e-6);
        // 10,000 done of 100,000 at 1000 B/s
        assert!((r.eta_secs(100_000).unwrap() - 90.0).abs() < 1e-6);
        assert_eq!(r.eta_secs(10_000), Some(0.0));
        assert_eq!(r.eta_secs(0), None);
        let sp = r.split().unwrap();
        assert!((sp.model - 0.9).abs() < 1e-4 && (sp.coder - 0.04).abs() < 1e-4 && (sp.host - 0.06).abs() < 1e-4, "{sp:?}");
        assert!((s(2.0, 0).work_secs() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn recent_speed_follows_a_slowdown_but_eta_is_tempered() {
        let mut r = RateTracker::new(5.0);
        for i in 0..=10 {
            r.push(s(i as f64, i * 1000)); // 1000 B/s for 10 s
        }
        for i in 1..=10 {
            r.push(s(10.0 + i as f64, 10_000 + i * 100)); // then 100 B/s for 10 s
        }
        let recent = r.bytes_per_sec().unwrap();
        assert!((recent - 100.0).abs() < 1e-6, "{recent}");
        let avg = r.average_bytes_per_sec().unwrap();
        assert!((avg - 550.0).abs() < 1e-6, "{avg}");
        // 0.7 * 100 + 0.3 * 550 = 235 B/s for the 9,000 bytes left
        let eta = r.eta_secs(20_000).unwrap();
        assert!((eta - 9000.0 / 235.0).abs() < 1e-6, "{eta}");
    }

    #[test]
    fn early_readings_use_the_average_and_stalls_give_no_eta() {
        let mut r = RateTracker::new(5.0);
        r.push(s(0.0, 0));
        r.push(s(0.1, 100));
        assert_eq!(r.bytes_per_sec(), None); // too early to say
        r.push(s(0.3, 300));
        assert!((r.bytes_per_sec().unwrap() - 1000.0).abs() < 1e-6);
        // the clock standing still adds nothing
        r.push(s(0.3, 900));
        assert!((r.bytes_per_sec().unwrap() - 1000.0).abs() < 1e-6);
        // a stalled job
        let mut r = RateTracker::new(5.0);
        for i in 0..=20 {
            r.push(s(i as f64, 500));
        }
        assert_eq!(r.bytes_per_sec(), Some(0.0));
        assert_eq!(r.eta_secs(1000), None);
    }

    #[test]
    fn counters_going_back_start_a_new_phase() {
        let mut r = RateTracker::new(5.0);
        for i in 0..=10 {
            r.push(s(i as f64, i * 1000));
        }
        r.push(Sample { t: 11.0, done_bytes: 0, ..Default::default() });
        r.push(Sample { t: 12.0, done_bytes: 300, ..Default::default() });
        assert!((r.bytes_per_sec().unwrap() - 300.0).abs() < 1e-6);
        assert!(r.spark().len() >= 10);
    }

    #[test]
    fn spark_is_bounded() {
        let mut r = RateTracker::new(5.0);
        for i in 0..1000 {
            r.push(s(i as f64, i * 10));
        }
        assert_eq!(r.spark().len(), SPARK_POINTS);
    }

    #[test]
    fn extract_factor_table() {
        assert!((extract_factor(1, true) - 0.066).abs() < 1e-9);
        assert!((extract_factor(32, true) - 0.657).abs() < 1e-9);
        assert!((extract_factor(1000, true) - 0.775).abs() < 1e-9);
        let mid = extract_factor(4, true);
        assert!(mid > 0.066 && mid < 0.358);
        // monotone on the GPU
        let mut prev = 0.0;
        for n in 1..=64 {
            let f = extract_factor(n, true);
            assert!(f >= prev);
            prev = f;
        }
        assert!((extract_factor(0, false) - 0.246).abs() < 1e-9);
    }

    #[test]
    fn stream_counts() {
        assert_eq!(expected_streams(1000, 32), 1);
        assert_eq!(expected_streams(152_089, 32), 10); // alice29: 41,933 tokens / 4096
        assert_eq!(expected_streams(10_000_000, 32), 32);
        assert_eq!(expected_streams(10_000_000, 8), 8);
        assert_eq!(expected_streams(0, 32), 1);
    }

    #[test]
    fn short_texts_compress_nearer_to_the_start_of_stream_rate() {
        // an integrated chip: 566 bytes/s with the window full, 2,400 at the start of a stream
        let mut c = cal(566.0);
        c.compress_bps_start = Some(2400.0);
        c.window = 2048;
        c.setup_secs = 0.0;
        // 4.8 KB in one stream: the context reaches 1,333 of 2,048 tokens
        let small = [Load { bytes: 4800, text_fraction: 1.0, streams: 1 }];
        let (s0, s1) = (1.0 / 2400.0, 1.0 / 566.0);
        let end = s0 + (s1 - s0) * 4800.0 / (2048.0 * BYTES_PER_TOKEN);
        let want = 4800.0 * (s0 + end) / 2.0;
        let got = compress_secs(&small, &c, false, true);
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        assert!(got < 0.6 * 4800.0 / 566.0, "well under the full-window figure: {got}");
        // a long text in one stream: the ramp is a small part, the full-window rate rules
        let long = [Load { bytes: 1_000_000, text_fraction: 1.0, streams: 1 }];
        let t = compress_secs(&long, &c, false, true);
        assert!(t > 0.99 * 1.0e6 / 566.0 - 10.0 && t < 1.0e6 / 566.0, "{t}");
        // many streams: each one starts with an empty context again
        let many = [Load { bytes: 1_000_000, text_fraction: 1.0, streams: 32 }];
        assert!(compress_secs(&many, &c, false, true) < t);
        // without a start rate, or a start rate that is not faster: the plain rate
        c.compress_bps_start = Some(500.0);
        assert!((compress_secs(&small, &c, false, true) - 4800.0 / 566.0).abs() < 1e-9);
        // a real job moves both rates by the same factor
        let mut l = cal(1000.0);
        l.compress_bps_start = Some(3000.0);
        l.window = 2048;
        let predicted = compress_text_secs(&l, 100_000.0, 1);
        learn(&mut l, true, 100_000, predicted / 2.0, 0.0, 1, true);
        assert!((l.compress_bps - 1500.0).abs() < 1e-6 && (l.compress_bps_start.unwrap() - 4500.0).abs() < 1e-6);
    }

    #[test]
    fn a_loaded_model_is_not_charged_its_loading_time_again() {
        let mut c = cal(6000.0);
        c.setup_secs = 40.0;
        let one = [Load { bytes: 6000, text_fraction: 1.0, streams: 1 }];
        assert!((compress_secs(&one, &c, false, true) - 41.0).abs() < 1e-9);
        assert!((compress_secs(&one, &warmed(&c), false, true) - (1.0 + WARM_SETUP_SECS)).abs() < 1e-9);
        c.setup_secs = 0.3;
        assert_eq!(warmed(&c).setup_secs, 0.3);
    }

    #[test]
    fn compress_estimate() {
        let c = cal(6000.0);
        // 600 KB of pure text: 100 s + 4 s setup
        let one = [Load { bytes: 600_000, text_fraction: 1.0, streams: 32 }];
        assert!((compress_secs(&one, &c, false, true) - 104.0).abs() < 1e-6);
        // with the double-check: + 600,000 / (6000 * 0.657)
        let v = compress_secs(&one, &c, true, true);
        assert!((v - (104.0 + 600_000.0 / (6000.0 * 0.657))).abs() < 1e-6, "{v}");
        // binary data needs no model: no setup, about 1 MB/s
        let bin = [Load { bytes: 5_000_000, text_fraction: 0.0, streams: 1 }];
        assert!((compress_secs(&bin, &c, false, true) - 5.0).abs() < 1e-6);
        // two files: setup once
        let two = [one[0], one[0]];
        assert!((compress_secs(&two, &c, false, true) - 204.0).abs() < 1e-6);
        assert_eq!(compress_secs(&[], &c, false, true), 0.0);
    }

    #[test]
    fn extract_estimate_and_learning() {
        let mut c = cal(6000.0);
        let f = [Load { bytes: 600_000, text_fraction: 1.0, streams: 32 }];
        let t = extract_secs(&f, &c, true);
        assert!((t - (4.0 + 600_000.0 / (6000.0 * 0.657))).abs() < 1e-6);
        // one stream is far slower
        let slow = extract_secs(&[Load { streams: 1, ..f[0] }], &c, true);
        assert!(slow > 9.0 * t, "{slow} vs {t}");
        // a real extraction with 32 streams at 5000 B/s replaces the guess
        learn(&mut c, false, 600_000, 120.0, 6.0, 32, true);
        assert!((c.extract_bps.unwrap() - 5000.0).abs() < 1e-6);
        assert!((c.setup_secs - 5.0).abs() < 1e-9);
        assert!((extract_secs(&f, &c, true) - (5.0 + 120.0)).abs() < 1e-6);
        // compress speed is blended half and half
        learn(&mut c, true, 800_000, 100.0, 0.0, 32, true);
        assert!((c.compress_bps - 7000.0).abs() < 1e-6);
        // tiny jobs teach nothing
        learn(&mut c, true, 2000, 0.2, 0.0, 1, true);
        assert!((c.compress_bps - 7000.0).abs() < 1e-6);
    }

    #[test]
    fn speed_sentence_is_plain() {
        let t = speed_sentence(&cal(6000.0));
        assert!(t.contains("6.0 KB") && t.contains("3 minutes") && t.contains("Test GPU"), "{t}");
    }
}
