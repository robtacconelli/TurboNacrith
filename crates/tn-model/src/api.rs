//! Backend-independent API.
use anyhow::Result;

/// One token to append: sequence id, absolute position, token id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Row {
    pub seq: u32,
    pub pos: u32,
    pub token: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct BackendOpts {
    /// attention window: at most `window` keys per query. While pos < window: keys 0..=pos.
    /// Afterwards (with sinks > 0): the `sinks` first positions (re-rotated to sit just before
    /// the window) + the last `window - sinks` positions. With sinks == 0: plain sliding window.
    pub window: usize,
    /// attention sinks (StreamingLLM-style); see `window`
    pub sinks: usize,
    /// numerics-1 attention variant: false = int8 Q/K/V + 16-bit P (recommended),
    /// true = int16 Q/K/V + 15-bit P with int64 QK accumulation
    pub att16: bool,
    /// most rows of one sequence in one forward call
    pub max_batch: usize,
    /// number of sequence slots (seq ids 0..max_seqs)
    pub max_seqs: usize,
}

impl Default for BackendOpts {
    fn default() -> Self {
        BackendOpts { window: 2048, sinks: 4, att16: false, max_batch: 1024, max_seqs: 1 }
    }
}

pub trait Backend {
    fn name(&self) -> String;
    /// Forget every sequence.
    fn reset(&mut self);
    /// Append `rows` (each row's K/V is written before any row of the call
    /// attends, so a call may contain consecutive positions of a sequence).
    /// If `out` is given it receives n x vocab logits in Q16 (natural-log units).
    fn forward(&mut self, rows: &[Row], out: Option<&mut [i32]>) -> Result<()>;
    /// Same as `forward`, but instead of the logits returns, per row, the answer to the coder's
    /// query on the 2^24 CDF of that row's prediction (`ints::cdf_query`, bit-identical on every
    /// backend). Only 3 integers per row leave the device.
    fn forward_cdf(&mut self, rows: &[Row], queries: &[crate::ints::CdfQuery], out: &mut [crate::ints::CdfAnswer]) -> Result<()> {
        let _ = (rows, queries, out);
        anyhow::bail!("forward_cdf not supported by {}", self.name())
    }
    /// The backend as its concrete type, for code that knows it (the GPU self-test of
    /// `tn-runtime`). `None` by default.
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }
}

/// The keys a query at `pos` attends to: (number of sink keys, first ring position).
/// Keys are sink 0..ns-1 (effective RoPE positions lo-ns..lo-1) followed by positions lo..=pos.
pub fn key_range(pos: usize, window: usize, sinks: usize) -> (usize, usize) {
    if pos < window {
        (0, 0)
    } else if sinks > 0 {
        (sinks, pos + 1 - (window - sinks))
    } else {
        (0, pos + 1 - window)
    }
}
