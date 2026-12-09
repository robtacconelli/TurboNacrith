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
    /// attention window (keys pos-window+1 ..= pos)
    pub window: usize,
    /// most rows of one sequence in one forward call
    pub max_batch: usize,
    /// number of sequence slots (seq ids 0..max_seqs)
    pub max_seqs: usize,
}

impl Default for BackendOpts {
    fn default() -> Self {
        BackendOpts { window: 2048, max_batch: 1024, max_seqs: 1 }
    }
}

pub trait Backend {
    fn name(&self) -> String;
    /// Forget every sequence.
    fn reset(&mut self);
    /// Append `rows` (each row's K/V is written before any row of the call
    /// attends, so a call may contain consecutive positions of a sequence).
    /// If `out` is given it receives n x vocab log2-probabilities in Q16.
    fn forward(&mut self, rows: &[Row], out: Option<&mut [i32]>) -> Result<()>;
}
