//! Minimal safetensors reader (BF16/F16/F32 -> f32, exact widening).
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn load(path: &Path) -> Result<HashMap<String, Tensor>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() < 8 { bail!("short file"); }
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + hlen])?;
    let base = 8 + hlen;
    let mut out = HashMap::new();
    for (name, meta) in header.as_object().context("header")? {
        if name == "__metadata__" { continue; }
        let dtype = meta["dtype"].as_str().context("dtype")?;
        let shape: Vec<usize> = meta["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let offs = meta["data_offsets"].as_array().context("offsets")?;
        let (s, e) = (offs[0].as_u64().unwrap() as usize + base, offs[1].as_u64().unwrap() as usize + base);
        let raw = &bytes[s..e];
        let data: Vec<f32> = match dtype {
            "BF16" => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "F16" => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            _ => bail!("unsupported dtype {dtype} for {name}"),
        };
        out.insert(name.clone(), Tensor { shape, data });
    }
    Ok(out)
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        let v = m as f32 * (1.0 / 16777216.0); // exact: m * 2^-24
        return if s != 0 { -v } else { v };
    }
    if e == 31 { return f32::from_bits(s | 0x7f80_0000 | (m << 13)); }
    f32::from_bits(s | (((e - 15 + 127) as u32) << 23) | (m << 13))
}
