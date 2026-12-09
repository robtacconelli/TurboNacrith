//! A fake "model" for tests: deterministic logits from a rolling hash of each sequence's
//! tokens. It has the properties the pipeline relies on (per-sequence state, batch
//! invariance) and none of the cost, so container / pipeline logic can be tested in
//! milliseconds. Not a compressor: its predictions are noise with a few likely tokens.

use anyhow::{bail, Result};
use tn_model::ints::{self, CdfAnswer, CdfQuery};
use tn_model::{Backend, Row};

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub struct MockBackend {
    pub vocab: usize,
    pub max_batch: usize,
    state: Vec<(u64, u32)>, // per sequence: hash of the tokens fed so far, next position
    lut: Vec<u32>,
    /// refuse `forward_cdf` (to test the host-CDF path)
    pub no_device_cdf: bool,
    /// number of forward calls (tests look at batching)
    pub calls: usize,
}

impl MockBackend {
    pub fn new(vocab: usize, max_seqs: usize, max_batch: usize) -> MockBackend {
        MockBackend { vocab, max_batch, state: vec![(0, 0); max_seqs], lut: cdf_lut(), no_device_cdf: false, calls: 0 }
    }

    fn row(&mut self, r: &Row, out: &mut [i32]) -> Result<()> {
        let Some(st) = self.state.get_mut(r.seq as usize) else { bail!("mock: sequence {} out of range", r.seq) };
        if r.pos == 0 {
            *st = (0x1234_5678, 0);
        }
        if r.pos != st.1 {
            bail!("mock: sequence {} fed position {} but expected {}", r.seq, r.pos, st.1);
        }
        st.0 = mix(st.0 ^ (r.token as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
        st.1 += 1;
        let h = st.0;
        for (j, o) in out.iter_mut().enumerate() {
            // noise in [-4, 4) nat
            *o = ((mix(h ^ (j as u64).wrapping_mul(0xD6E8FEB86659FD93)) >> 45) as i32) - (1 << 18);
        }
        // a few strongly predicted tokens, the previous token among them
        let v = self.vocab as u64;
        out[(h % v) as usize] += 12 << 16;
        out[((h >> 20) % v) as usize] += 10 << 16;
        out[r.token as usize % self.vocab] += 11 << 16;
        Ok(())
    }
}

/// The vocabulary softmax table of numerics-1 (same integers as `tn_model::tables`).
pub fn cdf_lut() -> Vec<u32> {
    tn_model::tables::Tables::new(10000.0, 64, 0).voc_exp2
}

impl Backend for MockBackend {
    fn name(&self) -> String {
        "mock".into()
    }
    fn reset(&mut self) {
        self.state.iter_mut().for_each(|s| *s = (0, 0));
    }
    fn forward(&mut self, rows: &[Row], out: Option<&mut [i32]>) -> Result<()> {
        if rows.len() > self.max_batch.max(self.state.len()) {
            bail!("mock: too many rows");
        }
        self.calls += 1;
        let voc = self.vocab;
        let mut scratch = vec![0i32; voc];
        match out {
            Some(o) => {
                for (r, lg) in rows.iter().zip(o.chunks_mut(voc)) {
                    self.row(r, lg)?;
                }
            }
            None => {
                for r in rows {
                    self.row(r, &mut scratch)?;
                }
            }
        }
        Ok(())
    }
    fn forward_cdf(&mut self, rows: &[Row], queries: &[CdfQuery], out: &mut [CdfAnswer]) -> Result<()> {
        if self.no_device_cdf {
            bail!("forward_cdf not supported by mock");
        }
        let voc = self.vocab;
        let mut lg = vec![0i32; rows.len() * voc];
        self.forward(rows, Some(&mut lg))?;
        let mut scratch = Vec::new();
        for ((o, l), &q) in out.iter_mut().zip(lg.chunks(voc)).zip(queries) {
            *o = ints::cdf_query(l, &self.lut, q, &mut scratch);
        }
        Ok(())
    }
}

/// `ModelProvider` over the mock backend and a real `tokenizer.json`.
pub struct MockProvider {
    pub tokenizer_path: std::path::PathBuf,
    tk: Option<std::sync::Arc<crate::tokens::TextTokenizer>>,
    /// capacities offered to the pipeline (it must cope with less than it asks for)
    pub max_batch: usize,
    pub max_seqs: usize,
    pub device_cdf: bool,
    pub id: crate::container::ModelId,
    /// requests seen (tests)
    pub requests: Vec<crate::pipeline::EngineReq>,
}

impl MockProvider {
    pub fn new(tokenizer_path: &std::path::Path) -> MockProvider {
        MockProvider {
            tokenizer_path: tokenizer_path.to_path_buf(),
            tk: None,
            max_batch: 64,
            max_seqs: 8,
            device_cdf: true,
            id: crate::container::ModelId { repo: "mock/mock".into(), revision: "0".repeat(40), weights_sha256: [0xAB; 32] },
            requests: Vec::new(),
        }
    }
}

impl crate::pipeline::ModelProvider for MockProvider {
    fn select(&mut self, want: Option<&crate::container::Header>) -> Result<crate::pipeline::ModelInfo> {
        if let Some(h) = want {
            if h.model != self.id {
                bail!("the file needs model {} revision {}, which is not available", h.model.repo, h.model.revision);
            }
        }
        Ok(crate::pipeline::ModelInfo { id: self.id.clone(), tokenizer_sha256: [0xCD; 32], bos: 0 })
    }
    fn tokenizer(&mut self) -> Result<std::sync::Arc<crate::tokens::TextTokenizer>> {
        if self.tk.is_none() {
            self.tk = Some(std::sync::Arc::new(crate::tokens::TextTokenizer::from_file(&self.tokenizer_path)?));
        }
        Ok(self.tk.clone().unwrap())
    }
    fn engine(&mut self, req: &crate::pipeline::EngineReq) -> Result<crate::pipeline::Engine> {
        self.requests.push(req.clone());
        let vocab = self.tokenizer()?.vocab();
        let (max_seqs, max_batch) = (req.max_seqs.min(self.max_seqs).max(1), req.max_batch.min(self.max_batch).max(1));
        let mut be = MockBackend::new(vocab, max_seqs, max_batch);
        be.no_device_cdf = !self.device_cdf;
        Ok(crate::pipeline::Engine { backend: Box::new(be), name: "mock".into(), max_seqs, max_batch, vocab, cdf_lut: std::sync::Arc::new(cdf_lut()), device_cdf: self.device_cdf })
    }
}
