# Development notes

## Layout

| crate | what |
|---|---|
| `tn-model` | model loading and quantization, the integer arithmetic (`ints.rs`, `detmath.rs`), the `Backend` trait |
| `tn-cpu` | CPU backend: portable scalar code and AVX2 kernels (x86-64), rayon |
| `tn-gpu` | GPU backend: WGSL compute kernels through wgpu 31 (Vulkan, Metal, DirectX 12) |
| `tn-codec` | range coder, segmentation, the `.tnc` container, archives, the compression pipeline |
| `tn-runtime` | what a front end needs: model registry and download, device list, engine provider, build information |
| `tn-cli` | the `tn` binary |
| `tn-gui` | the desktop app `turbonacrith-gui` (egui / eframe 0.38) |
| `vendor/` | egui-wgpu and egui_kittest 0.38.0 with the wgpu requirement raised to 31 (see vendor/README.md) |

Design and determinism rules: [DESIGN.md](DESIGN.md). Integer scheme: [NUMERICS.md](NUMERICS.md). File format:
[FORMAT.md](FORMAT.md), range coder: [CODER.md](CODER.md). Desktop app: [GUI.md](GUI.md).

## Building

Rust stable (developed with 1.100). `Cargo.lock` is committed; use `--locked` for reproducible dependency versions.

```sh
cargo build --release -p tn-cli      # target/release/tn
cargo build --release -p tn-gui      # target/release/turbonacrith-gui
```

- **Linux**: a C compiler (`cc`) and `cmake` (for `aws-lc-sys`, the TLS library of the model download). The GUI
  loads X11 / Wayland libraries at run time; the Vulkan loader (`libvulkan1`) and a driver are needed for the GPU.
- **Windows**: the MSVC toolchain (Visual Studio Build Tools, "Desktop development with C++"), CMake and NASM for
  `aws-lc-sys`. `--features tn-cli/static-dxc,tn-gui/static-dxc` links Microsoft's DXC shader compiler for
  DirectX 12 (the release build does this). Cross-building on Linux with MinGW: [WINDOWS_BUILD.md](WINDOWS_BUILD.md).
- **macOS**: Xcode command line tools. `--target x86_64-apple-darwin` builds the Intel version on an Apple Silicon Mac.

`tn --version` shows the release name and commit: `TN_BUILD_VERSION` (the tag, set by the release workflow; default
`<package version>-dev`) and `TN_BUILD_COMMIT` (default `git rev-parse HEAD`). They are not written into files:
the creator string in a `.tnc` header is `tn <package version>`, and the pinned sample hash in
`scripts/smoke-test.sh` depends on it: a change of the package version changes that hash. The golden files are
written by `tn golden make`, which sets the creator to `tn golden`, so they do not depend on it.

## Tests

```sh
cargo test --workspace --release        # without the model: everything that needs it is skipped with a note
tn model download                       # fills the per-user cache once (or set TURBONACRITH_MODEL_DIR)
cargo test --workspace --release        # now also the golden files, the pipeline tests with the real tokenizer,
                                        # and the GUI's end-to-end test on the CPU
TN_GOLDEN_DEVICES=cpu cargo test --release -p tn-cli   # golden test on some devices only (default: cpu + every adapter)
cargo test --release -p tn-runtime --test gpu_errors -- --ignored   # fills the GPU memory: out of memory must be an error
cargo test --release -p tn-runtime --test selftest   # GPU self-test and closing check failure paths (injected faults); TN_GOLDEN_DEVICES picks the GPUs
```

The GUI's window tests render offscreen through wgpu, so they need a working adapter (on Linux without a GPU: Mesa's
lavapipe, `mesa-vulkan-drivers`). `scripts/gui-test.sh` runs them with lavapipe and also rewrites
`docs/screenshots/*.png`.

The full bit-exactness check set is `scripts/check_all.sh` (see [scripts/README.md](../scripts/README.md)). CI runs
the tests and the golden check on Linux, Windows and macOS for every push (`.github/workflows/ci.yml`).

## Golden files

`tests/golden/v1/` and `tests/golden/draft/` hold small `.tnc` files with their originals (each folder's `MANIFEST`
gives the flags). `tn golden check tests/golden` checks both folders: it decodes each file and re-encodes each
original on every device; every byte must match.

- `v1/`: format version 1. These files are frozen: they never change, and every later release must decode them.
  `long-en` is one stream of 3,059 tokens, so the window of 2048 slides and the sinks are used. `archive-meta` (times,
  modes, attributes, an empty folder, a symbolic link) and `extensions` (unknown optional sections, a block metadata
  extension) are built by hand by `cargo test -p tn-codec --test golden_v1` (marked `--hand-built`; `TN_WRITE_GOLDEN=1`
  writes them) and need no model; `tn golden check` decodes them and the test compares their bytes.
- `draft/`: the files of 0.1.0-preview.1 (format version 0), bytes unchanged. `--draft-format` in the MANIFEST makes
  `tn golden` write format version 0 with the frozen settings, so that these originals still re-encode to the same
  bytes; it is not a `tn compress` option. They show that draft files still open; they carry no promise.

`tn golden make DIR` rewrites a folder's files; never use it to make a failing platform pass, and never on `v1/`.

## State of the engine (2026-12-09)

- Tokenizer: alice29 gives 41,933 tokens with ids identical to the Python `tokenizers` output.
- Integer primitives and GEMMs (W8A16 production path, W8A8 test path): bit-identical on NVIDIA RTX 5060 (Vulkan),
  lavapipe, CPU scalar and CPU AVX2, with both `dot4I8Packed` and manual dot4: 1M random primitive inputs and
  2,061 GEMM comparisons (batch 1-1024, random data with full int8/int16 ranges, and real layers), 0 mismatches.
- Full forward pass on CPU and GPU, sliding window plus 4 attention sinks, a per-sequence ring KV cache and
  multi-sequence batches: bit-identical across cpu-scalar, cpu-simd, NVIDIA (dp4 and manual) and lavapipe, for every
  batch split (1/7/37/64/300, irregular composition), in 2-stream interleaved decode, and when the window wraps.
- Quality, full alice29 (window 2048, 4 sinks, LLM only), cost under the coded 2^24 CDF: att8 0.92571 bpb,
  att16 0.92503 bpb.
- Compressor: CPU-made and GPU-made files are byte-identical and each decodes on the other (alice29 with 1, 8 and
  32 streams, sample texts, binary and mixed files; lavapipe on small files). Files made on a Windows PC (Intel Iris
  Plus, Vulkan) are byte-identical to the Linux ones.
- Reference, 1 stream, raw token stream: a CUDA float engine gives 17,572 B on alice29 with the LLM alone, the integer
  engine 17,599 B (+0.15 %, the price of bit-exact portability). The container adds 344 B (header 226 B). Each extra
  stream costs about 30 B. The optional adaptive head gains at most 0.63 % (k=4; 0.10 % at k=10) on alice29 and on
  1 MB of enwik8 and needs the logits on the host, so it is off by default (not in format version 1: it writes draft files).

## Speed notes [INDICATIVE]

Every timing below was taken on a development machine shared with other jobs (Ryzen 7 5700, RTX 5060 through
Vulkan); CPU figures varied by a factor of two with the load. They show orders of magnitude and the effect of
changes, nothing more. Official timings would come from one session of `scripts/bench_suite.sh` on an idle machine;
none has been run yet.

alice29.txt, wall time of the `tn` command including about 2 s of model load:

| streams | GPU compress | GPU decompress | CPU compress | CPU decompress |
|---|---|---|---|---|
| 1 | 11.8 s | 3m52s | 3m36s | 16m10s |
| 8 | 11.0 s | 40.8 s | 4m30s | 7m39s |
| 10 (default rule) | 9.8 s | 34.8 s | 3m46s | 6m01s |
| 32 | 7.0 s | 18.0 s | 2m02s | 4m04s |

Engine on the GPU (decode with context 1024 and the CDF on the device; prefill of 8192 positions in batches of 1024):

| | GPU att8 | GPU att16 | first version (att8) | CUDA float engine (reference) |
|---|---|---|---|---|
| prefill tok/s | 5,920 | 3,730 | 1,654 | ~12,000 |
| decode N=1, ms/token | 4.2-5.4 | 4.2-4.7 | 9.17 | 1.26 |
| decode N=8 | 0.95 | 0.88 | 1.69 | |
| decode N=32 | 0.41 | 0.47 | 0.92 | |
| decode N=64 | 0.27 | 0.32 | 0.78 | |
| decode N=128 | 0.19 | | | 0.09 |

- Single-stream decode is latency-bound: each step is about 360 dependent dispatches of about 10 us (12 per layer plus
  the head). WGSL has no grid-wide synchronisation, so a CUDA-style persistent kernel is not possible. Calls of up to
  64 rows are submitted in chunks of 60 dispatches so that the device starts while the rest is recorded
  (`TN_SUBMIT_CHUNK=0` turns this off).
- Kernels: split attention (one workgroup per row, KV group and 128-key chunk, so the 3 query heads share each K/V
  load); a GEMV kernel for up to 16 rows and a generated register-tiled 64x64 dot4 GEMM above; the CDF on the device.
  Tried and removed: a one-workgroup-per-row attention kernel (about 2x slower) and SwiGLU fused into the GEMVs (no
  gain); RMSNorm fused into the GEMV prologue (`TN_FUSE_MAX`) is off by default (no gain).
- CPU (AVX2): prefill about 1,000 tok/s; decode 8 ms/token at N=1, about 1.5 at N=32. The limits are DRAM bandwidth
  for N=1 (134 MB of int8 weights per pass) and the per-score attention work for batches. ARM CPUs run the portable
  scalar code (no NEON kernels yet).
- KV cache per stream (window 2048): att8 25.1 MB, att16 48.7 MB.
