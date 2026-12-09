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
tn bench decode  alice29.txt --backend gpu:nvidia --seqs 1,8,16,32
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
- Quality (sanity check): alice29 first 513 positions vs float64: CE 3.806 vs 3.798 bits/token (+0.21%), top-1 agreement 94.4%.
  Full alice29 (window 2048, 4 sinks): 3.352 bits/token, 0.924 bits per byte (LLM only, no ensemble).
- The `.tnc` header/block structures and the version registry are in `tn-model/src/format.rs` (draft v0).

Not done yet: the ensemble and arithmetic coder, model download, the file format, and Metal / DX12 / AMD / Intel testing (planned in DESIGN.md).
