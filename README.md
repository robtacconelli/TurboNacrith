# turbonacrith-rs

This is the portable successor of the TurboNacrith compression engine, currently at the **prototype** stage.
It runs SmolLM2-135M using only integer arithmetic, on the GPU through wgpu (WGSL compute over Vulkan, Metal or DX12) and on the CPU.
Every backend produces **bit-identical** next-token logits, and from them the same coded CDF (2^24 counts), whatever the vendor, driver, OS or batch split.
That property is what an arithmetic-coding compressor needs so that a file made on one machine decodes on any other.

This phase proves feasibility and measures speed. The compressor itself (ensemble + arithmetic coder) is not in this repo yet.

- Design and determinism rules: [docs/DESIGN.md](docs/DESIGN.md)
- Integer scheme: `numerics-1-draft`, the study's scheme in [docs/NUMERICS.md](docs/NUMERICS.md) (W8A16 GEMMs, int8 or int16 attention) with the operation order pinned in its last section. It is not frozen.
- File format draft (not frozen): [docs/FORMAT.md](docs/FORMAT.md)

## Build

```sh
. /work/rust/env.sh          # RUSTUP_HOME / CARGO_HOME / TMPDIR on /work (this machine)
cargo build --release                    # binary: target/release/tn
```

The model folder holds the Hugging Face files `config.json`, `model.safetensors` (BF16) and `tokenizer.json`. The default is
`/work/basalt-models/smollm2-135m`; override it with `--model DIR` or `TN_MODEL_DIR`.
Weights are quantized when the model is loaded (about 2 s).

## Run

```sh
tn adapters                                   # wgpu adapters (e.g. NVIDIA Vulkan, llvmpipe = lavapipe)
tn info                                       # numerics version + hash of every model integer and table
tn tokens alice29.txt                         # 41,933 tokens (bytes, CRLF kept; same ids as Python tokenizers)
tn logits alice29.txt --backend gpu:nvidia --n 2048 --out lg.i32   # Q16 logits [n, 49152]; prints cdf/raw bpb
tn check prims                                # integer primitives: GPU vs Rust, every adapter, both dot4 modes
tn check matmul                               # int8 GEMM: CPU scalar / AVX2 / GPU small+tiled / dp4 vs manual
tn check forward alice29.txt --n 300          # full model: backends x batch splits x 2-stream decode, bitwise
tn bench prefill alice29.txt --backend gpu:nvidia --batch 1024
tn bench decode  alice29.txt --backend gpu:nvidia --seqs 1,8,16,32,64   # add --att16 for the int16-attention variant
```

Backends: `cpu-scalar` (reference loops), `cpu-simd` (AVX2 matmul, rayon), `gpu[:name-substring][:manual]`
(`:manual` replaces `dot4I8Packed` with manual unpacking). Example: `gpu:llvmpipe` selects lavapipe.

## Status

See the end of this file for the measured numbers.

- Tokenizer: alice29 gives 41,933 tokens with ids identical to the Python `tokenizers` output.
- Integer primitives and GEMMs (W8A16 production path, W8A8 test path): bit-identical on NVIDIA RTX 5060 (Vulkan), lavapipe,
  CPU scalar and CPU AVX2, with both `dot4I8Packed` and manual dot4. That is 1M random primitive inputs and 2,061 GEMM
  comparisons (batch 1-1024, random data with full int8/int16 ranges, and real layers), with 0 mismatches.
- Full forward pass on CPU and GPU, with a sliding window plus 4 attention sinks, a per-sequence ring KV cache and multi-sequence
  batches. It is bit-identical across cpu-scalar, cpu-simd, NVIDIA (dp4 and manual) and lavapipe, for every batch split
  (1/7/37/64/300, irregular composition), in 2-stream interleaved decode, and when the window wraps (window 64).
- Two attention variants of numerics-1, both bit-exact: `att8` (default) and `att16` (`--att16`).
- Quality, full alice29 (window 2048, 4 sinks, LLM only, no ensemble). Cost under the coded 2^24 CDF:
  - att8: 0.92571 bpb;
  - att16: 0.92503 bpb.
  The CPU and NVIDIA logits are identical over all 41,934 positions.
- The `.tnc` header/block structures and the version registry are in `tn-model/src/format.rs` (draft v0).

Not done yet: the ensemble and arithmetic coder, model download, the full `.tnc` container, and Metal / DX12 / AMD / Intel
testing (planned in DESIGN.md).

## Speed (numerics-1, 2026-12-09, after the first kernel pass)

Hardware: an RTX 5060 through wgpu/Vulkan. Decode uses context 1024 and `forward_cdf`: the 2^24 CDF and the coder query
run on the device, so only 3 integers per stream are read back. Prefill reads 8192 positions in batches of 1024, with window
2048 + 4 sinks. Everything was timed under the GPU lock. Numbers are the median of 3 repeats; rare 1.7x outliers are
probably GPU clock states. Raw logs are in turbonacrith-research/raw/2026-12-09_rust-gpu-speed/.

| | GPU att8 | GPU att16 | first version (att8) | CUDA float engine (target) |
|---|---|---|---|---|
| prefill tok/s | 5,920 | 3,730 | 1,654 | ~12,000 |
| decode N=1, ms/token | 4.2-5.4 | 4.2-4.7 | 9.17 | 1.26 |
| decode N=8 | 0.95 | 0.88 | 1.69 | |
| decode N=16 | 0.59 | 0.59 | 1.09 | |
| decode N=32 | 0.41 | 0.47 | 0.92 | |
| decode N=48 | 0.32 | 0.36 | | 0.27 |
| decode N=64 | 0.27 | 0.32 | 0.78 | |
| decode N=128 | 0.19 | | | 0.09 |

What changed:
- Split attention: one workgroup per (row, KV group, 128-key chunk), so the 3 query heads share each K/V load.
- A GEMV kernel for up to 16 rows, and a generated register-tiled 64x64 dot4 GEMM above that.
- The on-device CDF.
- Thread counts tuned per batch size.

Single-stream decode is latency-bound. Each step is about 360 dependent dispatches of about 10 us each: 12 per layer plus
the head. WGSL has no grid-wide synchronisation, so the CUDA-style persistent kernel is not possible. Fusing RMSNorm into
the GEMV prologue (TN_FUSE_MAX) saved the dispatches but cost the same time in redundant work, so it is off by default.
CPU (Ryzen 7 5700, AVX2), indicative numbers on a busy machine after the CPU pass:
- prefill: 985 tok/s, up from 315;
- decode: 8.0 ms/token at N=1, 1.9 at N=8, 1.6 at N=16, 1.5 at N=32 (the best N).

The CPU limits are DRAM bandwidth for N=1 (134 MB of int8 weights per pass) and the scalar per-score attention work
for batches.

KV cache per stream (window 2048): att8 25.1 MB, att16 48.7 MB.
