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
tn compress book.txt                          # -> book.txt.tnc   (-o FILE, --force, --quiet, --verify)
tn decompress book.txt.tnc                    # -> book.txt       (checks every block and the BLAKE3 of the whole file)
tn compress project/                          # a folder (or several inputs with -o) -> project.tnc, a tar-style archive
tn decompress project.tnc -o somewhere/       # extracts below somewhere/ (default: the current folder)
tn info book.txt.tnc --blocks                 # header, sizes, per-block layout, archive listing; verifies checksums
tn devices                                    # values for --device; --speed measures each one for a few seconds
tn bench codec alice29.txt --device gpu --decode-device cpu --stream-counts 1,8,32   # sizes, times, cross-backend round trip
tn golden check tests/golden                  # golden files: decode + re-encode on cpu and every wgpu adapter
scripts/check_fresh_clone.sh                  # the same from a fresh git clone (finds files that were never committed)
scripts/bench_suite.sh --dry-run              # the timing session: files x devices x stream counts x repetitions -> JSON lines + summary
```

- `--device auto|cpu|gpu|gpu:<adapter name>|gpu#<n>`: `auto` takes the GPU unless the only adapter is a software
  rasterizer. If the GPU has too little free memory for all streams of a block, fewer are decoded together (slower).
- `--verify`: decode the result again and compare before keeping it (costs a full decompression).
- `--no-meta` (archives): store no modification times, permission bits or attributes. The archive then depends only
  on names and contents and is byte-identical on every system. Without it, an archive stores the times and what the
  writing system has (Unix modes or Windows attributes); modes and attributes are not translated into each other,
  so read-only and executable bits do not cross between Windows and Unix.
- `--stats-json FILE` (compress and decompress): sizes, bpb, tokens, engine, wall, model-load and coding times and the
  model / range coder / host split as one JSON object; `scripts/bench_suite.sh` builds its records from it.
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

Tests: `cargo test --release -p tn-codec -p tn-cli -p tn-runtime` (needs `TURBONACRITH_MODEL_DIR`; the golden test
takes about 7 minutes because of the scalar CPU kernels and lavapipe; `TN_GOLDEN_DEVICES=cpu,gpu:nvidia` restricts
it). `cargo test --release -p tn-runtime --test gpu_errors -- --ignored` fills the memory of the GPU to check that
running out of it is an error and not a crash.

## Compression results (2026-12-09)

Sizes are deterministic: the file is byte-identical whichever device wrote it (NVIDIA through Vulkan, the CPU,
lavapipe), and every row below was decoded on another device than the one that wrote it. LLM only, int8 attention,
window 2048 + 4 sinks. bpb = file bytes x 8 / original bytes, for the whole `.tnc` file.

| input | bytes | streams | `.tnc` bytes | bpb | token streams alone | xz -9e |
|---|---|---|---|---|---|---|
| alice29.txt | 152,089 | 1 | 17,943 | 0.9438 | 17,599 | 48,536 |
| | | 8 | 18,163 | 0.9554 | 17,793 | |
| | | 10 (default rule) | 18,253 | 0.9601 | 17,876 | |
| | | 32 | 19,028 | 1.0009 | 18,562 | |
| enwik8, first 1 MB | 1,000,000 | 1 | 104,737 | 0.8379 | 104,393 | |
| | | 32 (default rule) | 105,869 | 0.8470 | 105,402 | |
| | | 64 | 107,066 | 0.8565 | 106,472 | |
| sample_50k.txt | 51,200 | 2 (default rule) | 4,367 | 0.6823 | 4,023 | 18,072 |
| sample_3k.txt | 3,072 | 1 | 584 | 1.5208 | 247 | 1,600 |
| 300 KB of an ELF binary | 300,000 | 1 | 40,477 | 1.0794 | 686 + 39,423 Brotli | 35,740 |
| text + binary + random, mixed | 144,196 | 5 | 24,094 | 1.3367 | 8,362 + 15,355 Brotli | 44,700 |
| folder: 10 files, 5 folders, 1 link | 101,477 | 4 | 14,123 | 1.1134 | 7,973 + 5,379 Brotli | 27,644 (tar + xz) |

Reference, 1 stream, raw stream: the CUDA float engine gives 17,572 B on alice29 with the LLM alone, the integer
engine 17,599 B (+0.15 %, the price of bit-exact portability). The container adds 344 B (header 226 B). Each extra
stream costs about 30 B. The optional adaptive head gains at most 0.63 % (k=4; 0.10 % at k=10) on alice29 and on 1 MB of enwik8 and needs the
logits on the host (compression about 3 times slower on the GPU), so it is off by default.

Timings, **indicative only**: they were taken on a machine shared with other jobs, CPU figures vary by a factor
of two with the load. Official timings come from one session of `scripts/bench_suite.sh` on an idle machine.
alice29.txt, wall time of the `tn` command including about 2 s of model load, RTX 5060 (Vulkan) and Ryzen 7 5700
(16 threads):

| streams | GPU compress | GPU decompress | CPU compress | CPU decompress |
|---|---|---|---|---|
| 1 | 11.8 s | 3m52s | 3m36s | 16m10s |
| 8 | 11.0 s | 40.8 s | 4m30s | 7m39s |
| 10 (default rule) | 9.8 s | 34.8 s | 3m46s | 6m01s |
| 32 | 7.0 s | 18.0 s | 2m02s | 4m04s |

enwik8 first 1 MB on the GPU: compress 55 to 70 s; decompress 4m44s with 8 streams, 2m16s with 32, 1m28s with 64.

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
Recording those dispatches on the host is itself a good part of a step, so calls of up to 64 rows are submitted
in chunks of 60 dispatches and the device starts on the first layers while the rest is recorded (TN_SUBMIT_CHUNK=0
turns this off). Indicative, one run each: N=1 4.05-4.18 -> 3.54 ms/token, N=8 0.81 -> 0.73-0.74, N=32 0.374 -> 0.353.
A one-workgroup-per-row attention kernel (about 2x slower: one workgroup runs on one SM) and SwiGLU fused into the
neighbouring GEMVs (no gain) were tried and removed.
CPU (Ryzen 7 5700, AVX2), indicative numbers on a busy machine after the CPU pass:
- prefill: 985 tok/s, up from 315;
- decode: 8.0 ms/token at N=1, 1.9 at N=8, 1.6 at N=16, 1.5 at N=32 (the best N).

The CPU limits are DRAM bandwidth for N=1 (134 MB of int8 weights per pass) and the scalar per-score attention work
for batches.

KV cache per stream (window 2048): att8 25.1 MB, att16 48.7 MB.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The method comes from
[Nacrith-GPU](https://github.com/robtacconelli/Nacrith-GPU) through TurboNacrith. The SmolLM2-135M model
(HuggingFaceTB/SmolLM2-135M, Apache License 2.0) is not distributed with this software: it is downloaded on first use.
