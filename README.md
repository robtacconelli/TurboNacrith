# turbonacrith-rs

This is the portable successor of the TurboNacrith compression engine, currently at the **prototype** stage:
`tn compress` / `tn decompress` work end to end, and the file format is a draft.
It runs SmolLM2-135M using only integer arithmetic, on the GPU through wgpu (WGSL compute over Vulkan, Metal or DX12) and on the CPU.
Every backend produces **bit-identical** next-token logits, and from them the same coded CDF (2^24 counts), whatever the vendor, driver, OS or batch split.
That property is what an arithmetic-coding compressor needs so that a file made on one machine decodes on any other.

The compressor (`tn-codec`) codes text with the model alone (no n-gram, mixer or skip) through an integer range coder,
and stores what is not text with Brotli. A `.tnc` file is byte-identical whichever backend wrote it.

- Design, determinism rules and the library API for front ends (`tn-runtime`, `tn-codec`): [docs/DESIGN.md](docs/DESIGN.md)
- Integer scheme: `numerics-1-draft`, the study's scheme in [docs/NUMERICS.md](docs/NUMERICS.md) (W8A16 GEMMs, int8 or int16 attention) with the operation order pinned in its last section. It is not frozen.
- File format draft v0 revision 3 (not frozen): [docs/FORMAT.md](docs/FORMAT.md); range coder: [docs/CODER.md](docs/CODER.md)

## Build

```sh
. /work/rust/env.sh          # RUSTUP_HOME / CARGO_HOME / TMPDIR on /work (this machine)
cargo build --release                    # binary: target/release/tn
```

The model folder holds the Hugging Face files `config.json`, `model.safetensors` (BF16) and `tokenizer.json`.
It is taken from `--model-dir DIR`, else `$TURBONACRITH_MODEL_DIR` (set by `env.sh` on this machine), else the per-user
cache directory (`~/.cache/turbonacrith/models/...` on Linux), where the model is downloaded from Hugging Face on first
use: pinned revision, SHA-256 of every file checked after download and again on every run. `tn model list | path |
download | verify` shows and manages it. An explicitly given folder is never downloaded into behind your back: if files
are missing there, `tn` says so. Weights are quantized when the model is loaded (about 2 s).

## Compress

```sh
tn compress book.txt                          # -> book.txt.tnc   (-o FILE, --force, --quiet)
tn decompress book.txt.tnc                    # -> book.txt       (checks every block and the BLAKE3 of the whole file)
tn compress project/                          # a folder (or several inputs with -o) -> project.tnc, a tar-style archive
tn decompress project.tnc -o somewhere/       # extracts below somewhere/ (default: the current folder)
tn info book.txt.tnc --blocks                 # header, sizes, per-block layout, archive listing; verifies checksums
tn devices                                    # values for --device
tn bench codec alice29.txt --device gpu --decode-device cpu --stream-counts 1,8,32   # sizes, times, cross-backend round trip
tn golden check tests/golden                  # golden files: decode + re-encode on cpu and every wgpu adapter
```

- `--device auto|cpu|gpu|gpu:<adapter name>`: `auto` takes the GPU unless the only adapter is a software rasterizer.
- `--streams N` (default 32) and `--min-stream-tokens T` (default 4096): a block is split into one stream per T tokens,
  at most N. Streams are decoded together, so more streams decode faster; each stream start costs about 30 bytes
  on English text. `--streams 1` gives the smallest file and the slowest decompression.
- `--block-size` (default 4M): blocks are independent, memory is bounded by the block.
- `--att16`: the int16 attention variant (slightly better, slower, twice the KV memory). Recorded in the header.
- `--adaptive-head[=K]`: optional per-stream logit bias learned online (NUMERICS.md appendix A). Off by default.
- Any input round-trips: invalid UTF-8, binary, mixed, empty. Text is coded with the model only where the tokens
  reproduce the bytes exactly; the rest is stored with Brotli or raw.
- Archives use the same `.tnc` extension (the header says which). The files are coded as one stream, so small text
  files share model context instead of each paying a cold start; the file table (paths, sizes, times, modes,
  per-file checksums) is at the end of the file and can be listed without the model. Extraction never writes
  outside the destination folder and never through a symbolic link.
- Errors name the place: "truncated file: payload of block 3 (original bytes 12582912..16777216)", "not a .tnc file",
  "unsupported .tnc format version 9", and so on. A failed run leaves no partial output file.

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
- Compressor: range coder, `.tnc` container (draft v0 revision 3) with archives, multi-stream blocks, model download, CLI.
  CPU-made and GPU-made files are byte-identical, and each decodes on the other (alice29 with 1, 8 and 32 streams,
  sample texts, binary and mixed files; lavapipe on small files). Golden files in `tests/golden` decode and re-encode
  identically on cpu, NVIDIA and lavapipe (`cargo test -p tn-cli`).

Not done yet: Metal / DX12 / AMD / Intel testing (planned in DESIGN.md), freezing the format and the numerics.

Tests: `cargo test --release -p tn-codec -p tn-cli` (needs `TURBONACRITH_MODEL_DIR`; the golden test takes about
4 minutes because of lavapipe; `TN_GOLDEN_DEVICES=cpu,gpu:nvidia` restricts it).

## Speed (numerics-1, 2026-12-09)

Hardware: RTX 5060 through wgpu/Vulkan, and a Ryzen 7 5700 with 16 threads. Decode reads back the full logit row every step,
with context 1024. Prefill uses batch 1024 and window 2048 + 4 sinks. Raw logs and details are in the research notebook.

| | GPU att8 | GPU att16 | CPU att8 | CUDA engine (reference) |
|---|---|---|---|---|
| prefill tok/s | 1654 | 1389 | 315 | ~12,000 (alice in ~3.5 s) |
| decode N=1, ms/token | 9.17 | 12.08 | 12.9 | 1.26 |
| decode N=8 | 1.69 | 2.09 | 3.78 | |
| decode N=16 | 1.09 | 1.19 | 3.31 | |
| decode N=32 | 0.92 | 0.97 | 3.28 | |
| decode N=64 | 0.78 | 0.83 | 3.44 | ~0.27 at N=48 |

KV cache per stream (window 2048): att8 25.1 MB, att16 48.7 MB. These WGSL kernels are first versions: simple GEMM,
one workgroup per (row, head) for attention, and about 270 dispatches per step. They are far from what the hardware can do.
