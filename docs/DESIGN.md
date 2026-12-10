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
1. weight quantization (`round_ha((w*127)/max|w|)` from BF16 values; correctly rounded f64, no FMA);
2. table generation (exp2, SiLU, RoPE) with our own exp/ln/sin/cos in `detmath.rs`. The platform libm is never used.
The resulting integers are hashed into the model fingerprint (`tn info`), which a test pins (CI runs it with the model on
every system). `tn check rope` pins the RoPE rows of every position below 2^24 (a CI gate).

The scheme is `numerics-1`: [NUMERICS.md](NUMERICS.md), section "numerics-1 (frozen)", and `tn-model/src/ints.rs`. The CDF
is defined by `ints::cdf_counts`. The GPU computes it on the device, the CPU engine with `cdf_query_fast`; both must
equal the definition (`tn check cdf`).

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
- `compress_file_with` / `compress_paths_with` take `WriteOptions { overwrite, verify, no_metadata }` (build it with
  `..Default::default()`; `no_metadata` leaves times, modes and attributes out of an archive so that it is the same on
  every system). `Params::default().creator` is the library's own `CREATOR` string: front ends leave it, so the same
  input gives the same bytes from every program. With `verify` the unfinished
  output is decoded again before it gets its name (block checksums, BLAKE3 of the whole content, and the checksum of
  every file of an archive); a mismatch removes it. `PartFile::part_path()` is public for callers that do their own check.
- `tn_codec::files::probe(paths)`: estimated split into text (for the model) and other data (for Brotli), and how much
  of the other data is already dense (compressed or encrypted), from at most three 64 KiB samples per file.
- `tn_codec::Progress`: shared state of a run. `snapshot()` (or a callback via `set_callback`) gives the phase
  (scanning, downloading model, loading model, compressing, decoding, verifying, done), bytes and tokens done / total,
  blocks, model steps, the pass (1 during the read-back check), for archives the file at the current position
  (`entry_index`, `entry_count`, `entry_path`), and where the time went (model, coder, host I/O, load) in nanoseconds.
  `cancel()` stops the run at the next model call (one decoding step, or one batch when encoding); the run returns the
  error `Cancelled`. `reset()` makes the object ready for another run.
  The time split is real on every device, and with the default settings it reads about 100 % model: the search of the
  coder's interval in the CDF is done by the backend (inside the model call), so the host range coder costs tens of
  nanoseconds per token against milliseconds for the model step.
- Errors are `anyhow::Error` carrying typed values; never match message text. `tn_runtime::error_kind(&err)` returns
  `Cancelled`, `Codec(&CodecError)` (output exists, unsafe archive entry, duplicate input, archive / single-file mix-up,
  entry checksum), `Format(&FormatError)` (not a `.tnc`, unsupported version, truncated, corrupt), `Model(&ModelError)`
  (unknown, missing, mismatch, download), `Gpu(&GpuError)` (out of memory, device lost, device error, no such adapter, wrong results), `Io`, `Other`.
  Messages are neutral; the CLI adds its own hints (`--force`, `tn model download`).
- GPU failures are errors, not panics: `tn_gpu::Gpu` installs wgpu's uncaptured-error and device-lost callbacks and every
  later call on that device returns the recorded `GpuError`. When an engine does not fit in device memory,
  `LocalProvider` halves the number of streams stepped together until it does (decoding then runs in several groups);
  only if one stream does not fit is `GpuError::OutOfMemory` returned. The provider stays usable after an error.
- **GPU self-test** (`tn_runtime::selftest`). Before a GPU engine is handed out for the first time in a process, a
  fixed token sequence runs through it and through the CPU backend, the reference of the numerics, and every logit
  and every CDF answer must be identical. The calls are chosen from the engine's own dispatch lists
  (`GpuBackend::kernels_for`) so that every compiled pipeline a call of any row count can reach runs once: position
  0 alone (a device that gets everything wrong is refused after one row), a prefill up to position
  `att_chunk() + 7` (two attention chunks), decoding calls of 1, 2, 3 and 5 rows (`gemm_v1/2/4/8` and the small
  attention kernels; `gemm_tiled` and the 64-thread attention kernels come from the prefill) and one call with
  the CDF on the device: 7 calls, 152 rows. The CPU reference is computed on another thread while the engine is
  created. Positions past the attention window (ring wrap-around, sinks) are not exercised. A mismatch is
  `GpuError::WrongResults` (adapter, graphics API, first difference); an adapter that failed is refused at once
  for the rest of the process, one that passed is not tested again unless a later engine can reach a pipeline the
  test did not run. To give the prefill one call, a GPU engine made while a test is due has at least that many
  rows per call. `TN_GPU_SELFTEST=0` turns it off (diagnosis only). Added time, indicative: about 0.1 s on the
  RTX 5060, about 2 s on lavapipe.
- **Closing check** (`ModelProvider::closing_check`, `selftest::closing_check`). A device can pass the test and go
  wrong later in the same job (GitHub's Intel macOS runner did: zeros or a stall after a pass), so `compress` runs
  the same test again on its engine after the last block and before the end record is written, whatever passed
  before. It compares with a digest of the CPU reference kept per model and options for the process (a 64-bit
  hash of each position's logits and that position's CDF answer: about 4 KB, instead of the 33 MB of logits); only
  to name a difference it computes the full reference again. A failure is `GpuError::WrongResultsLater`, recorded
  like an opening failure; the output is not kept (`files::PartFile` removes the `.part`). With `auto` or
  `set_cpu_fallback` the provider then moves to the CPU, and the file-level entry points (`files::compress_*`,
  `decompress_file`, `extract_archive*`, `test_file`) do the whole job again once when
  `ModelProvider::redo_elsewhere` says so; `compress` alone cannot (its input is a stream) and returns the error,
  after which the provider hands out CPU engines. Decompression has no closing check: every payload, every
  decoded block and the whole content are checked against their checksums before the output is kept (a
  `.part` is renamed, extracted files stay, only after the run succeeded), so wrong numbers cannot produce kept
  output; when a block fails its checksum, `decompress` runs the check to report a device that went wrong
  instead of a damaged file. Not covered: an error that comes and goes between the two tests, positions past the
  window, a device that hangs (no time limit; the job must be cancelled). Added time per compression,
  indicative: about 0.06 s on the RTX 5060, 1.9 s on lavapipe.
- **Device rules.** An explicitly chosen GPU (`gpu`, `gpu:<name>`, `gpu#<n>`) returns its error. `auto` takes the
  GPU unless the only adapter is a software rasterizer, and falls back to the CPU, saying why in one line
  (`Hooks::say`), when the adapter probe fails, when the engine cannot be created (after the retries with fewer
  streams) or when the self-test fails. `LocalProvider::set_cpu_fallback` gives a GPU picked on the user's behalf
  (the desktop app's Automatic) the same fallback; `take_fallback()` tells the application what happened.
- `tn_runtime::devices()`: `auto`, the CPU and every wgpu adapter with name, backend and kind; pass a `DeviceInfo::id`
  to `LocalProvider::new` / `with_hooks`. Ids are `gpu:<adapter name>`, or `gpu#<n>` (position in the list) when a name
  alone is ambiguous (one card listed under two APIs, two equal cards). `Hooks` routes messages and model-download progress to the application;
  `LocalProvider::set_progress` points the download at the `Progress` of the next run. `LocalProvider` is `Send` (build
  it anywhere, use it from one thread at a time); `last_engine()` tells what `auto` chose, the real batch limits, the
  device memory the engine's buffers take and what the self-test did (`SelfTest`).
- `tn_runtime::benchmark(&mut provider, &progress)` (`tn devices --speed`): compression rate and decoding step time at
  1, 8 and 32 streams, at the start of a stream and with the attention window full, measured in about a second on a
  GPU and several seconds on a CPU; `Speed::decode_secs(streams, longest_stream_tokens)` turns it into an estimate
  for a block.
- `tn_runtime::model_store::{status, install}`: is the model installed, how many bytes a download would fetch, fetch it.
- `tn_codec::RECOMMENDED_STREAMS` (32, the default upper bound of streams per block) with the measurement behind it in
  its documentation; `pipeline::stream_count` is the rule the encoder applies (one stream per 4096 tokens up to the bound).

API (`tn_model::Backend`): `forward(rows: &[Row{seq,pos,token}], out)` appends tokens to per-sequence KV caches and
returns n x 49152 logits (Q16, natural-log units). Rows of a call may belong to different sequences (multi-stream decode)
or be consecutive positions of one sequence (prefill). All K/V of a call is written before any row attends.
Attention: while `pos < W` a query sees keys `0..=pos`. After that it sees `S` attention sinks (positions 0..S-1) plus the last
`W-S` positions (default W=2048, S=4, as basalt-smol). The K/V ring buffer has `W + max_batch` slots per sequence, and RoPE is applied at absolute
positions. Sink K is kept before RoPE on the Q.16 grid (i32) and, at query time, rotated to the positions just before the
window and quantized exactly like a fresh key (sink rule A in NUMERICS.md).
RoPE positions are not bounded. `Tables::rope_at(p)` is defined for every p as
round_ha(2^14 (cos, sin)(p * inv_freq_i)), using the deterministic detmath sincos. The f64 operation sequence is the
definition (NUMERICS.md, "Tables"); it differs from the exactly rounded formula in 649 entries, all at positions
>= 1,890,373. Rows below `rope_max_pos` come from a
table, and the rest are computed. The GPU receives each call's RoPE rows ([n][1 + S][64]: the row's own position plus its
sinks' effective positions) together with the rows, so no table grows on the device. Positions restart at 0 in every block,
since blocks reset all state, so the format needs no rebasing rule.
Coder interface: `Backend::forward_cdf` answers `Encode(token)` / `Decode(target)` queries on the 2^24 CDF
(`ints::cdf_query` = `cdf_counts` + a scan in token order). The GPU computes the counts and the query on the device and
returns 3 u32 per row. `tn check cdf` checks it against the host reference.
wgpu: one `Instance` per process is shared by all `Gpu` objects. Creating ~15 instances made the NVIDIA Vulkan adapter
disappear from enumeration.
Two numerics-1 attention variants exist, both bit-exact. `att8` (default) uses int8 Q/K/V, 16-bit P, and dot4I8Packed for QK.
`att16` uses int16 Q/K/V, 15-bit P, an emulated i64 QK accumulator, and a KV cache twice the size. The file header records
the variant; format version 1 allows only `att8`, and `att16` writes draft files. Without sinks the model collapses once the window slides (alice29: 4.90 instead of 3.35 bits/token).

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

CI on every system: the model fingerprint test (`numerics_pins`), `tn check rope`, and the golden files decoded and
re-encoded on the CPU. The primitive outputs and the forward hashes on a fixed text prefix are checked by
`scripts/check_all.sh` on the development machine; CI runs `tn check prims` on the runner's adapter as information only. Cross-decode test:
compress on platform A, decompress on platform B, for every pair in the matrix (once the coder exists).

Watch points: WGSL integer overflow wraps (we never overflow); `countLeadingZeros`, `dot4I8Packed` and arithmetic `>>` on
i32 are fully specified; the 16 KiB workgroup memory minimum (attention uses 8 KiB for W <= 2048 plus 4 KiB);
`max_storage_buffer_binding_size` (lavapipe 128 MiB limits the full logit output to about 680 rows per call; DX12 and Metal
limits must be checked); buffer counts per stage (qkv_post and attention use 9 storage buffers; K/V buffers can be merged if
an adapter allows only 8).

## File format versioning

The file header carries the format version, the numerics version, the model (repository, revision, SHA-256 of the
weights), the SHA-256 of the tokenizer, and the window and other stream parameters ([FORMAT.md](FORMAT.md)). Format
version 1 is frozen and pairs with numerics-1 (docs/NUMERICS.md): files of format version 1 stay readable by every
later release. Any change to how bits are produced or interpreted gets a new format or numerics version. A decoder
refuses a version it does not implement; old versions stay supported as long as their files must decode. Draft
files (format version 0, `numerics-1-draft`) of 0.1.0-preview.1 still open in this release but carry no promise.
The model fingerprint (`tn info`, pinned in docs/NUMERICS.md) is not stored in files; a test pins it.

## Performance notes

See [DEVELOPMENT.md](DEVELOPMENT.md) for measured numbers (indicative). The main levers left:
- GEMM: `gemm_tiled` is a plain 64x64 tile with 4x4 per thread. Larger register tiles and double buffering would help.
- attention: one workgroup per (row, head) re-reads K/V for each of the 3 query heads of a KV group. Grouping them, and
  i32 partial sums instead of the 64-bit adds, are both easy wins.
- decode: about 300 dispatches per step and a host round trip per step. Batching streams already amortizes the weight reads.
