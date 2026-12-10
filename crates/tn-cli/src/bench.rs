//! `tn bench`: throughput measurements.
use anyhow::Result;
use clap::Subcommand;
use std::path::Path;
use std::time::Instant;
use tn_model::{BackendOpts, Row};

#[derive(Subcommand)]
pub enum BenchCmd {
    /// compress + decompress a file in memory for several stream counts: sizes, bpb, times
    Codec {
        file: std::path::PathBuf,
        /// comma-separated stream counts (per block, upper bound)
        #[arg(long = "stream-counts", default_value = "1,8,32")]
        stream_counts: String,
        /// auto | cpu | gpu | gpu:<adapter name substring>
        #[arg(long, default_value = "auto")]
        device: String,
        /// decompress on another device (cross-backend check)
        #[arg(long)]
        decode_device: Option<String>,
        #[command(flatten)]
        codec: crate::codec_cmd::CodecOpts,
        /// only compress
        #[arg(long)]
        no_decode: bool,
        /// keep the .tnc files in this folder
        #[arg(long)]
        save: Option<std::path::PathBuf>,
    },
    /// batched prefill-style evaluation of a file: tokens/s
    Prefill {
        file: std::path::PathBuf,
        #[arg(long, default_value = "gpu:nvidia")]
        backend: String,
        #[arg(long, default_value_t = 1024)]
        batch: usize,
        /// positions to evaluate
        #[arg(long, default_value_t = 8192)]
        n: usize,
        #[arg(long, default_value_t = 2048, value_parser = crate::parse_window)]
        window: usize,
        /// attention sinks kept when the window slides
        #[arg(long, default_value_t = 4)]
        sinks: usize,
        /// numerics-1 attention variant: int16 Q/K/V + 15-bit P (default: int8 + 16-bit P)
        #[arg(long)]
        att16: bool,
        /// read the full log-prob rows back to the host
        #[arg(long)]
        readback: bool,
    },
    /// decode: N sequences, one token each per step, after a prefilled context
    Decode {
        file: std::path::PathBuf,
        #[arg(long, default_value = "gpu:nvidia")]
        backend: String,
        /// comma-separated stream counts
        #[arg(long, default_value = "1,8,16,32")]
        seqs: String,
        /// context positions prefilled per sequence before timing
        #[arg(long, default_value_t = 1024)]
        context: usize,
        #[arg(long, default_value_t = 64)]
        steps: usize,
        #[arg(long, default_value_t = 2048, value_parser = crate::parse_window)]
        window: usize,
        /// attention sinks kept when the window slides
        #[arg(long, default_value_t = 4)]
        sinks: usize,
        /// numerics-1 attention variant: int16 Q/K/V + 15-bit P (default: int8 + 16-bit P)
        #[arg(long)]
        att16: bool,
        /// read the logit rows back each step
        #[arg(long, action = clap::ArgAction::Set, default_value_t = true)]
        readback: bool,
        /// instead of the logits, answer one coder query per stream on the device (forward_cdf)
        #[arg(long)]
        cdf: bool,
    },
}

pub fn run(model: &Path, cmd: BenchCmd) -> Result<()> {
    match cmd {
        BenchCmd::Codec { .. } => unreachable!("handled in main"),
        BenchCmd::Prefill { file, backend, batch, n, window, sinks, att16, readback } => {
            let ids = crate::tokenize(model, &file)?;
            let mut rows = crate::rows_for(&ids, 0);
            rows.truncate(n);
            let m = crate::load_model(model, 65536)?;
            let voc = m.cfg.vocab;
            let mut be = crate::make_backend(&backend, m.clone(), BackendOpts { window, sinks, att16, max_batch: batch, max_seqs: 1 })?;
            let mut buf = if readback { vec![0i32; batch * voc] } else { Vec::new() };
            // warm-up (pipeline compilation, allocation)
            be.forward(&rows[..batch.min(rows.len())], None)?;
            be.reset();
            let t = Instant::now();
            for c in rows.chunks(batch) {
                be.forward(c, if readback { Some(&mut buf) } else { None })?;
            }
            let dt = t.elapsed().as_secs_f64();
            println!(
                "prefill {}: {} positions, batch {batch}, window {window}, readback {readback}: {:.3} s, {:.0} tokens/s",
                be.name(),
                rows.len(),
                dt,
                rows.len() as f64 / dt
            );
        }
        BenchCmd::Decode { file, backend, seqs, context, steps, window, sinks, att16, readback, cdf } => {
            let ids = crate::tokenize(model, &file)?;
            let m = crate::load_model(model, 65536)?;
            let voc = m.cfg.vocab;
            for ns in seqs.split(',').map(|s| s.parse::<usize>().unwrap()) {
                let pre = 256usize;
                let mut be = crate::make_backend(&backend, m.clone(), BackendOpts { window, sinks, att16, max_batch: pre.max(ns), max_seqs: ns })?;
                // prefill each sequence with a different slice of the text
                for s in 0..ns {
                    let off = s * 997 % (ids.len() - context - steps - 1);
                    let rows: Vec<Row> = (0..context).map(|p| Row { seq: s as u32, pos: p as u32, token: ids[off + p] }).collect();
                    for c in rows.chunks(pre) {
                        be.forward(c, None)?;
                    }
                }
                let mut buf = vec![0i32; ns * voc];
                let mut ans = vec![tn_model::ints::CdfAnswer::default(); ns];
                let t = Instant::now();
                for st in 0..steps {
                    let rows: Vec<Row> = (0..ns)
                        .map(|s| {
                            let off = s * 997 % (ids.len() - context - steps - 1);
                            Row { seq: s as u32, pos: (context + st) as u32, token: ids[off + context + st] }
                        })
                        .collect();
                    if cdf {
                        let q: Vec<tn_model::ints::CdfQuery> = rows.iter().map(|r| tn_model::ints::CdfQuery::Decode(r.token * 341 % (1 << 24))).collect();
                        be.forward_cdf(&rows, &q, &mut ans)?;
                    } else {
                        be.forward(&rows, if readback { Some(&mut buf) } else { None })?;
                    }
                }
                let dt = t.elapsed().as_secs_f64();
                println!(
                    "decode {}: {ns} streams, context {context}, {steps} steps, {}: {:.3} ms/step, {:.3} ms/token",
                    be.name(),
                    if cdf { "cdf query" } else if readback { "logit readback" } else { "no readback" },
                    dt * 1e3 / steps as f64,
                    dt * 1e3 / (steps * ns) as f64
                );
            }
        }
    }
    Ok(())
}
