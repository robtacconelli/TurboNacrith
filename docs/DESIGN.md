# Design: portable bit-exact SmolLM2 engine (Rust + wgpu + CPU)

## Goal

A file compressed on any machine must decompress on any other machine:
Windows, Linux or macOS; NVIDIA, AMD, Intel or Apple GPU; or CPU only.
The arithmetic coder needs the *identical* probability distribution on both sides, so the model output must be bit-identical
across vendors, drivers, shader compilers, operating systems and the CPU path.

## Why integers

We cannot control how a driver's shader compiler treats floating point: FMA contraction, reassociation, fast-math, denormal
flushing and transcendental accuracy all differ between vendors and versions. The rule is:

> **No floating point in anything that affects the probabilities.** Every value from the token embedding to the output logits and the CDF
> is an integer, and every rounding step is written out in code.

Integer addition and multiplication are exact (we never overflow: every range is bounded and documented in `ints.rs`).
Integer max and sum are associative and commutative, so **any reduction order, tiling, split-K, warp/wavefront size or thread
count gives the same bits**. A backend therefore only has to evaluate the same integer expression, not reproduce an
evaluation order. This is the key difference from basalt-smol, which is bit-exact only on one GPU type: its fp32
results depend on a fixed reduction order.

Floating point appears in only two places, both on the CPU at model load time, both using only IEEE-754 basic operations
(which every conforming platform evaluates identically; Rust does not contract to FMA and uses SSE2/NEON, never x87):
1. weight quantization (`round(w*127/max|w|)` from BF16 values; exact f64);
2. table generation (exp2, SiLU, RoPE) with our own exp/ln/sin/cos in `detmath.rs`. The platform libm is never used.
The resulting integers are hashed (`tn info`). A CI check of this hash on every platform catches any deviation.

The scheme is `numerics-1-draft`: [NUMERICS.md](NUMERICS.md) (from the quality study), with the exact operation order pinned in its last section and in `tn-model/src/ints.rs`. The CDF is computed on the host from the integer logits by `ints::cdf_counts`, the same code for every backend.

## Architecture

```
crates/
  tn-model   config, safetensors (BF16/F16/F32), quantization -> QModel, tables,
             ints.rs = the definition of every integer operation (scalar Rust)
  tn-cpu     CPU backend: scalar reference + AVX2 (vpmaddwd) matmul, rayon threads
  tn-gpu     wgpu backend: WGSL kernels (shaders/*.wgsl), each a line-by-line mirror of ints.rs
  tn-codec   the compressor: range coder (rc.rs), .tnc container (container.rs), text/binary
             segmentation, exact tokenization, pipeline (compress / decompress), adaptive head.
             Depends only on the `Backend` trait, not on a backend.
  tn-runtime what a front end needs around tn-codec: model registry / download / verification
             (model_store.rs), device list (`devices()`) and `LocalProvider` (device selection,
             engine reuse). The CLI and the GUI both sit on it.
  tn-cli     `tn` binary: compress, decompress, info, model, golden, devices, tokens, logits, check, bench, adapters
```

Library API for front ends (see the crate docs of `tn-runtime` for a complete example):
- `tn_codec::files::{compress_file, decompress_file, inspect_file}`: path to path. The output appears under its name only
  when the run succeeded (`.part` + rename); an error or a cancellation leaves nothing behind.
- `tn_codec::files::{compress_paths, extract_archive, read_header, read_ends}`: `compress_paths` takes one file or any
  number of files and folders (then it writes an archive); `read_header` tells a single file from an archive;
  `read_ends` returns the file table without the model; `extract_archive` extracts below a folder and removes what it
  created if it fails or is cancelled.
- `tn_codec::Progress`: shared state of a run. `snapshot()` (or a callback via `set_callback`) gives the phase
  (scanning, downloading model, loading model, compressing, decoding, verifying, done), bytes and tokens done / total,
  blocks, model steps, and where the time went (model, coder, host I/O, load) in nanoseconds. `cancel()` stops the run
  at the next model call (one decoding step, or one batch when encoding); the run returns the error `Cancelled`
  (`tn_codec::is_cancelled(&err)`).
- `tn_runtime::devices()`: `auto`, the CPU and every wgpu adapter with name, backend and kind; pass a `DeviceInfo::id`
  to `LocalProvider::new` / `with_hooks`. `Hooks` routes messages and model-download progress to the application.
- `tn_runtime::model_store::{status, install}`: is the model installed, how many bytes a download would fetch, fetch it.

API (`tn_model::Backend`): `forward(rows: &[Row{seq,pos,token}], out)` appends tokens to per-sequence KV caches and
returns n x 49152 logits (Q16, natural-log units). Rows of a call may belong to different sequences (multi-stream decode)
or be consecutive positions of one sequence (prefill). All K/V of a call is written before any row attends.
Attention: while `pos < W` a query sees keys `0..=pos`. After that it sees `S` attention sinks (positions 0..S-1) plus the last
`W-S` positions (default W=2048, S=4, as basalt-smol). The K/V ring buffer has `W + max_batch` slots per sequence, and RoPE is applied at absolute
positions. Sink K is kept before RoPE on the Q.16 grid (i32) and, at query time, rotated to the positions just before the
window and quantized exactly like a fresh key (sink rule A in NUMERICS.md).
Two numerics-1 attention variants exist, both bit-exact. `att8` (default) uses int8 Q/K/V, 16-bit P, and dot4I8Packed for QK.
`att16` uses int16 Q/K/V, 15-bit P, an emulated i64 QK accumulator, and a KV cache twice the size. The variant must be
recorded in the file header once the format is frozen. Without sinks the model collapses once the window slides (alice29: 4.90 instead of 3.35 bits/token).

GPU pipeline per forward call (one command buffer, one submit): embed, then per layer
`rmsnorm_quant -> gemm(qkv) -> qkv_post (rope+quant, K/V write) -> attention -> rowquant -> gemm(o, +res) ->
rmsnorm_quant -> gemm(gate|up) -> swiglu_quant -> gemm(down, +res)`, then `rmsnorm_quant -> gemm(head) -> logsoftmax`.
GEMMs are W8A16: int8 weights x int16 activations. On the GPU each int16 is stored as two signed int8 planes,
`hi = x>>8` and `lo = (x&255)-128`, so `sum w*x = 256 sum(w hi) + sum(w lo) + 128 sum(w)`: two `dot4I8Packed` per word,
exact i32 partials, an exact i64 total, and a precomputed per-row weight sum.
`gemm_small` (4 columns x 8 rows per workgroup, K split over 16 lanes) is used up to 16 rows and `gemm_tiled` (64x64 tiles)
above. Both are exact, so the switch point does not change results.

`dot4I8Packed` (WGSL packed_4x8_integer_dot_product) is used when the instance reports it. Otherwise a manual
sign-extend-and-multiply `dot4` is substituted. Both are the same integer function by definition, and checks run both.

## Compression pipeline (tn-codec)

Formats: [FORMAT.md](FORMAT.md) (container), [CODER.md](CODER.md) (range coder).

```
compress:    read a block (<= block size, cut at a newline)
             -> segment: text (valid UTF-8) / binary             segment.rs
             -> tokenize the text and check that the token bytes reproduce it exactly;
                what does not survive goes to binary              tokens.rs
             -> split the tokens into N contiguous streams
             -> per stream: BOS, then batched model calls (prefill), counts, range coder
             -> binary bytes: Brotli or raw                       blob.rs
             -> block = metadata + checksums + payload
decompress:  scan the whole file (structure + payload checksums) before loading the model
             -> per block: all streams advance one token per model call (N rows per call)
             -> rebuild the bytes from the segments, check xxh3 per block and BLAKE3 at the end
```

- The predictor is the LLM alone: counts = `cdf_counts(logits)`. With no adaptive head the counts and the coder query
  are computed on the device (`Backend::forward_cdf`): encoding asks for the interval of the known token, decoding sends
  the coder's target (a function of the coder state only) and gets back the token and its interval. No logit row is
  read back.
- The optional adaptive head (NUMERICS.md appendix A) needs the full logit row on the host and makes the rows of a stream
  sequential on the encoder side as well.
- Losslessness never depends on the tokenizer library: a token is defined as a byte string, and the decoder only
  concatenates byte strings.
- Memory is bounded by the block size (default 4 MiB of input per block) plus the KV caches (25 MB per stream on the
  GPU with int8 attention). Compression writes sequentially; decompression needs a seekable input for the scan.
- `ModelProvider` (pipeline.rs) is the seam between the codec and the application: it resolves the model named in a
  header (registry: repository, revision, SHA-256), and builds an engine for a request (window, sinks, attention
  variant, number of sequences, rows per call). The CLI implements it with model download, device selection and engine
  reuse; tests implement it with a deterministic mock model.

## Batch invariance

A token's output depends only on its own row and on the K/V entries of its own sequence at positions `pos-W+1..=pos`:
- every row operation (norm, quantization, SiLU, RoPE, log-softmax) reads only its row;
- GEMM rows are independent, and their exact integer sums do not depend on tiling or batch size;
- per-token K/V entries are a deterministic function of the token's row, whichever call produced them;
- attention for a query reduces over its own window with exact integer sums.
So splitting a text into calls of any size, mixing sequences in a batch, or decoding one token at a time all give identical
bits. `tn check forward` verifies this (splits 1/7/64/300 with irregular composition, plus a 2-sequence interleaved decode).

## Keeping backends identical

- One definition: `ints.rs`. The CPU calls it directly. WGSL mirrors it function by function, emulating u64 as `vec2<u32>`
  and never relying on shifts of 32 or more bits (WGSL masks the shift amount, Rust forbids it). Integer division is only
  done by non-zero values.
- `tn check prims`: about 1M random and edge-case inputs through every primitive on each adapter, compared with Rust.
- `tn check matmul`: CPU scalar vs CPU SIMD vs every adapter x {dot4I8Packed, manual} x {small, tiled}, on random data
  (full int8 range) for batch 1-1024 and on real weight matrices.
- `tn check forward`: full model across backends and batch splits, compared bitwise (hash plus element count).
- lavapipe (Mesa's software Vulkan, `llvmpipe`) is used as a second, completely different Vulkan implementation on this machine.

## Cross-platform test plan (later)

| target | path | what to run |
| --- | --- | --- |
| macOS arm64 (Apple GPU) | wgpu Metal (naga MSL) | `tn check prims/matmul/forward`, compare hashes with the Linux reference |
| macOS arm64 CPU | NEON (portable i16 path auto-vectorizes to smlal; add explicit `sdot` kernel) | same |
| Windows x64 NVIDIA/AMD/Intel | wgpu DX12 (naga HLSL, `dot4add_i8packed` on SM6.4) and Vulkan | same |
| Linux AMD (RADV), Intel (ANV) | wgpu Vulkan | same; note wave64 is irrelevant (exact sums) |
| CPU only, any OS | tn-cpu | same |

CI: a golden file per numerics version holding the hash of the model + tables, of the primitive outputs on a fixed
seed, and of the full output on a fixed text prefix. Every platform job must reproduce all three. Cross-decode test:
compress on platform A, decompress on platform B, for every pair in the matrix (once the coder exists).

Watch points: WGSL integer overflow wraps (we never overflow); `countLeadingZeros`, `dot4I8Packed` and arithmetic `>>` on
i32 are fully specified; the 16 KiB workgroup memory minimum (attention uses 8 KiB for W <= 2048 plus 4 KiB);
`max_storage_buffer_binding_size` (lavapipe 128 MiB limits the full logit output to about 680 rows per call; DX12 and Metal
limits must be checked); buffer counts per stage (qkv_post and attention use 9 storage buffers; K/V buffers can be merged if
an adapter allows only 8).

## File format versioning (idea)

The stream header carries `model id` (e.g. `HuggingFaceTB/SmolLM2-135M`), `revision` (commit hash of the HF files,
checked against the safetensors SHA-256 on download), `numerics version` (e.g. `numerics-1-draft`, later `numerics-1`; bumped whenever
any output bit can change), plus the window and other stream parameters. A decoder refuses a stream whose numerics
version it does not implement; old numerics versions stay supported as long as their files must decode.
The model + tables hash can be stored too as a cheap end-to-end guard.

## Performance notes

See README.md for measured numbers. The main levers left:
- GEMM: `gemm_tiled` is a plain 64x64 tile with 4x4 per thread. Larger register tiles and double buffering would help.
- attention: one workgroup per (row, head) re-reads K/V for each of the 3 query heads of a KV group. Grouping them, and
  i32 partial sums instead of the 64-bit adds, are both easy wins.
- decode: about 300 dispatches per step and a host round trip per step. Batching streams already amortizes the weight reads.
