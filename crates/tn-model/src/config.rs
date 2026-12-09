use anyhow::{bail, Context, Result};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub hidden: usize,
    pub mlp: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rope_theta: f64,
    pub rms_eps: f64,
}

impl ModelConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(dir.join("config.json")).context("config.json")?;
        let v: serde_json::Value = serde_json::from_str(&txt)?;
        let gu = |k: &str| -> Result<usize> {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).with_context(|| format!("config: {k}"))
        };
        let gf = |k: &str| -> Result<f64> { v.get(k).and_then(|x| x.as_f64()).with_context(|| format!("config: {k}")) };
        let theta = gf("rope_theta").or_else(|_| {
            v.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(|x| x.as_f64()).context("rope_theta")
        })?;
        let c = ModelConfig {
            n_layers: gu("num_hidden_layers")?,
            hidden: gu("hidden_size")?,
            mlp: gu("intermediate_size")?,
            n_heads: gu("num_attention_heads")?,
            n_kv: gu("num_key_value_heads")?,
            head_dim: gu("hidden_size")? / gu("num_attention_heads")?,
            vocab: gu("vocab_size")?,
            rope_theta: theta,
            rms_eps: gf("rms_norm_eps")?,
        };
        if v.get("rope_interleaved").and_then(|x| x.as_bool()).unwrap_or(false) {
            bail!("interleaved RoPE not supported");
        }
        if !v.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(true) {
            bail!("untied embeddings not supported");
        }
        // The kernels are written for these shapes (multiples of 4/64); keep the checks explicit.
        if c.head_dim != 64 || c.hidden % 64 != 0 || c.mlp % 64 != 0 || c.n_heads % c.n_kv != 0 {
            bail!("unsupported shape {c:?}");
        }
        Ok(c)
    }
    pub fn q_dim(&self) -> usize { self.n_heads * self.head_dim }
    pub fn kv_dim(&self) -> usize { self.n_kv * self.head_dim }
    pub fn qkv_dim(&self) -> usize { self.q_dim() + 2 * self.kv_dim() }
}
