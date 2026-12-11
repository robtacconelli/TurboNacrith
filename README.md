# TurboNacrith

TurboNacrith is a lossless compressor for text. A small language model (SmolLM2-135M) predicts each next token
from the text before it, and a range coder stores only how surprising the actual token was. On plain English
text the files come out about two to three times smaller than with zip or 7z (alice29.txt, 152,089 bytes:
18,257 bytes, against 54,191 with gzip -9 and 48,536 with xz -9e; zip and 7z use the same methods as gzip and
xz). It runs on any GPU (through Vulkan, Metal or DirectX 12) or on the CPU, and the model is computed with
**integer arithmetic only**: every device produces bit-identical predictions, so a `.tnc` file made on one
machine decodes on any other. It is slow by design (kilobytes per second) and is meant for text you want to
keep small, not for everyday zipping.

> **Preview (0.2.0-preview.2).** Files are written in **format version 1, which is frozen: every later
> release will open them.** Draft files made with the first preview (0.1.0-preview.1, format version 0) still
> open in this release, without that promise. `tn info` says which one a file is. The program itself is a
> preview: keep your originals.

![The desktop app: a file manager that compresses](docs/screenshots/01-explorer-light.png)

| | |
|---|---|
| ![Inside an archive](docs/screenshots/05-inside-archive-dark.png) | ![A running job](docs/screenshots/14-compressing-light.png) |

## Download and first run

Ready-to-run builds for Windows (x86-64), macOS (Apple Silicon and Intel) and Linux (x86-64) are on the
[Releases page](https://github.com/robtacconelli/TurboNacrith/releases). Each package holds the command-line
program `tn`, the desktop app `turbonacrith-gui`, a README.txt for that system, the licences, and is listed in
`SHA256SUMS`. There is no installer: unpack and run.

- **Windows** (`turbonacrith-<version>-windows-x86_64.zip`): the programs are not signed, so SmartScreen
  probably shows "Windows protected your PC": click *More info*, then *Run anyway*.
- **macOS** (`-macos-arm64.zip` or `-macos-x86_64.zip`): contains `TurboNacrith.app`. It is not notarized
  (ad-hoc signature only), so macOS refuses to open it at first. Open it once, then go to *System Settings ->
  Privacy & Security* and click *Open Anyway*; or remove the download quarantine in Terminal with
  `xattr -dr com.apple.quarantine <unpacked folder>`. Nobody has run it on a real Mac yet (see Status).
- **Linux** (`-linux-x86_64.tar.gz`): needs glibc 2.35 or newer (Ubuntu 22.04 and later, Debian 12, ...).
  For the GPU, a Vulkan driver (Mesa or NVIDIA).

**The model is downloaded on first use.** The first compression or extraction fetches SmolLM2-135M (about
270 MB) from Hugging Face at a pinned revision, checks its SHA-256, and keeps it in the per-user cache
(`~/.cache/turbonacrith`, `~/Library/Caches/turbonacrith` or `%LOCALAPPDATA%\turbonacrith\cache`). The model
files are checked again on every run, because a `.tnc` file can only be decoded with exactly the model it was
made with. To use a folder you already have, pass `--model-dir` or set `TURBONACRITH_MODEL_DIR`;
`tn model download` fetches the model ahead of time.

## Quick start

**Desktop app.** Start `turbonacrith-gui` (on macOS `TurboNacrith.app`). It works like a file-manager
archiver: browse to your files, select them and press *Add*. Before a job starts it tells you how long it will
take on the chosen device; while it runs you can watch and cancel it. A `.tnc` file opens like a folder, and
*Extract* gets files back (all or the selected ones). `turbonacrith-gui --demo` tries the interface with
simulated compression, without the model. More: [docs/GUI.md](docs/GUI.md).

**Command line.**

```sh
tn compress book.txt                 # -> book.txt.tnc
tn decompress book.txt.tnc           # -> book.txt (every block and the whole-file BLAKE3 are verified)
tn compress my-folder                # a folder becomes one archive: my-folder.tnc
tn decompress my-folder.tnc -o out/  # extract below out/
tn info book.txt.tnc                 # what is in a file; works without the model
tn devices                           # what --device can be: auto, cpu, gpu:<name>
tn compress book.txt --device cpu
```

All options, the model commands and the developer commands: [docs/CLI.md](docs/CLI.md).

## How it works

**Model plus range coder.** The text is split into tokens with SmolLM2's tokenizer. For each position the model
gives a probability for each of the 49,152 possible next tokens; these are turned into an integer cumulative
distribution with 2^24 counts, and a range coder ([docs/CODER.md](docs/CODER.md)) writes the actual token with
about -log2(p) bits. A well-predicted token costs a fraction of a bit. Decompression runs the same model on the
same prefix, gets the same distribution and reads the token back. Parts of the input that are not text the
tokenizer reproduces exactly (binary data, invalid UTF-8) are stored with Brotli or raw, so any file round-trips.

**Identical bytes everywhere.** An arithmetic coder only works if both sides compute exactly the same
distribution. Floating point does not give that across GPUs, drivers and shader compilers (fused multiply-add,
reassociation, fast-math and transcendental functions differ). TurboNacrith therefore runs the whole model in
integers: 8-bit weights, 16-bit activations, integer softmax and normalisation with every rounding step written
out, and integer lookup tables for exp, SiLU and RoPE generated with its own deterministic math functions. Integer sums do not depend on the order of
evaluation, so any tiling, thread count or batch split gives the same bits. The same integer expressions run as
WGSL compute shaders on the GPU (wgpu) and as scalar or AVX2 code on the CPU. The cost of this, measured on
alice29.txt with one stream, is 0.15 % of file size against a floating-point CUDA engine.
A GPU that still gets integers wrong would write files no other machine can read. So a GPU runs a self-test
before its first job (a short fixed token sequence goes through the GPU and through the CPU code, and every output
must be identical) and the same test again after each compression, before the file is kept. A GPU that fails
either is refused and nothing it computed is kept; `auto` then uses the CPU and does the job again. Indicative
cost: the first test about 0.1 s on the RTX 5060 and 2 s on lavapipe, once per process; the one after each
compression about 0.06 s and 1.9 s. Not covered: an error that comes and goes between the two tests, positions
past the attention window, and a device that hangs (there is no time limit yet: the job has to be cancelled, and
nothing wrong is written). `tn decompress` checks every block and the whole content against their checksums
before it keeps the output, so reading a file back on the CPU (`tn decompress FILE --device cpu`, or the app's
Test with the CPU) is the full check of a file you intend to keep as the only copy; `tn compress --verify` reads it
back on the same device.
Details: [docs/DESIGN.md](docs/DESIGN.md), [docs/NUMERICS.md](docs/NUMERICS.md).

**Streams.** Predicting token after token is sequential, which makes decompression slow. A block of text is
therefore cut into up to 32 streams (one per 4,096 tokens by default) that are decoded side by side in one
batch on the GPU. Each stream start costs about 30 bytes, because the model starts without context;
`--streams 1` gives the smallest file and the slowest decompression.

**Archives and the container.** A folder (or several files) becomes one archive: the files are coded as one
stream of content so that small files share context, and a file table with paths, sizes, times, permissions and
per-file checksums sits at the end, readable without the model. Extraction never writes outside the destination
folder. Every `.tnc` file carries the model's repository, revision and SHA-256, the numerics version, the
settings, checksums per block and a BLAKE3 of the whole content ([docs/FORMAT.md](docs/FORMAT.md)).

## Sizes

Whole `.tnc` files of format version 1, including all headers, written with 0.2.0-preview.1. The sizes are exact
and do not depend on the device: in the benchmark session the CPU and an NVIDIA GPU (Vulkan) wrote byte-identical
files for all 15 inputs tried on both with default settings, and each file was decoded on the other device.
bpb = file bytes x 8 / original bytes. The last column is the smallest of gzip -9, bzip2 -9, xz -9e, zstd -19,
zstd --ultra -22 and brotli -q 11 on the same input.

| input | bytes | streams | `.tnc` bytes | bpb | best general-purpose |
|---|---|---|---|---|---|
| alice29.txt (Canterbury corpus) | 152,089 | 1 | 17,947 | 0.944 | bzip2: 43,202 |
| | | 10 (default rule) | 18,257 | 0.960 | |
| | | 32 | 19,032 | 1.001 | |
| lcet10.txt (Canterbury corpus) | 426,754 | 23 (default rule) | 48,047 | 0.901 | bzip2: 107,706 |
| enwik8, first 1 MB | 1,000,000 | 1 | 104,741 | 0.838 | brotli: 281,012 |
| | | 32 (default rule) | 105,873 | 0.847 | |
| | | 64 | 107,070 | 0.857 | |
| enwik8, first 10 MB | 10,000,000 | default rule | 1,137,202 | 0.910 | brotli: 2,704,839 |
| enwik8, all 100 MB | 100,000,000 | default rule | 11,220,623 | 0.898 | xz: 24,831,648 |
| a 50 KB English text | 51,200 | 2 (default rule) | 4,371 | 0.683 | |
| a 3 KB English text | 3,072 | 1 | 588 | 1.531 | |
| C source (sqlite btree.c) | 400,947 | 32 (default rule) | 40,933 | 0.817 | bzip2: 80,547 |
| German prose (Die Verwandlung) | 145,983 | 13 (default rule) | 30,322 | 1.662 | bzip2: 45,142 |
| Italian verse (Divina Commedia) | 597,903 | 32 (default rule) | 168,010 | 2.248 | bzip2: 177,462 |
| a tar of text and binary files | 143,360 | 9 (default rule) | 24,346 | 1.359 | xz: 33,752 |
| ptt5 (Canterbury corpus, a fax image) | 513,216 | none (binary) | 41,209 | 0.642 | xz: 39,860 |

The model was trained mostly on English: other languages gain less (the Italian text is only 5 % smaller than
bzip2), and a file with no text is stored with Brotli plus about 340 bytes of container, so xz can be smaller.
A text of a few bytes is stored without the model; the container alone is about 330 bytes. The one-stream row of
enwik8 needs `--streams 1 --max-stream-tokens 1048576`.

What each choice costs, measured on alice29.txt and the first 1 MB of enwik8 (whole files unless said):

| change against the default | alice29.txt | enwik8, 1 MB |
|---|---|---|
| no attention sinks (cost of the model's predictions) | +46 % | +55 % |
| window 1024 / 512 / 256 instead of 2048 (same) | +1.1 / +2.8 / +5.6 % | +1.6 / +3.5 / +6.4 % |
| one stream for the whole file | -1.70 % | -1.07 % |
| integer arithmetic instead of the float model, one stream | +0.15 % | +0.21 % |
| 16-bit attention (`--att16`, draft format) | -0.04 % | -0.05 % |
| adaptive head (`--adaptive-head`, draft format), best of 3 settings | +0.09 % | -0.03 % |
| container (header, block records, checksums) | 381 bytes, 2.1 % | 471 bytes, 0.44 % |

## Speed

Slow by design. Measured in a benchmark session on an otherwise idle machine (Ryzen 7 5700, RTX 5060 8 GB through
Vulkan, Linux, 0.2.0-preview.1, default settings): wall time including about 2 s of model set-up, median of 3
runs, spread below 1 %; the 100 MB file ran once.

| input | GPU compress | GPU decompress | CPU compress | CPU decompress |
|---|---|---|---|---|
| alice29.txt, 152 KB | 8.8 s | 30.7 s | 43.7 s | 77.7 s |
| enwik8, first 1 MB | 54.0 s | 129.0 s | 306.9 s | 496.7 s |
| enwik8, all 100 MB | 1 h 36 min | 3 h 46 min | not run | not run |

On that GPU, text of 100 KB and more compresses at about 14 to 24 KB/s and decompresses at about 4 to 8.5 KB/s.
The CPU (AVX2, 16 threads on 8 cores) is 5 to 6 times slower at compressing and 2.5 to 4 times slower at
decompressing; a processor without AVX2 runs the portable code, about 10 times slower again. zip-style tools are
thousands of times faster. Decompression is the slow direction, and more streams make it faster and the file
slightly larger: alice29.txt decodes in 188 s as one stream, 31 s with the default 10 streams and 15.5 s with 32
streams (4.2 % larger). Other machines will differ. Per-configuration numbers and the engine's details:
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Status and limits

- **Format version 1, frozen.** Files of format version 1 (numerics-1 (docs/NUMERICS.md), the language model
  alone, 8-bit attention, window 2048 with 4 sinks) stay readable by every later release
  ([docs/FORMAT.md](docs/FORMAT.md), section 7). `--att16` and `--adaptive-head` are outside it: they write draft
  files (format version 0), as do all files of 0.1.0-preview.1. Draft files open in this release but carry no
  promise. The promise covers decoding: a later release may write other, equally valid bytes for the same input.
- **Verified bit-identical**: Linux CPU (portable scalar code and AVX2), an NVIDIA RTX 5060 (Vulkan) and lavapipe
  (Mesa's software Vulkan) on every check of the project's test set; files made on a real Windows PC (Intel Iris
  Plus graphics, Vulkan) are byte-identical to the Linux files.
- **On GitHub's CI machines** (0.2.0-preview.1): on the CPU, the 19 golden files (10 of format version 1, 9
  draft) decode, the 17 made by the program re-encode identically, and the reference sample compressed to the same
  701 bytes on Linux x86-64, Windows x86-64 (AVX2), macOS on Apple Silicon (portable scalar code) and macOS on
  Intel. Metal: the 19 golden files are identical on the Apple Silicon machine's GPU, a virtual GPU ("Apple
  Paravirtual device") rather than a physical Mac (for 0.1.0-preview.1 also with the x86-64 package under Rosetta
  2). GitHub's Intel macOS runner has a virtual GPU (Apple Paravirtual device) that returns zeros, at once or
  later in the same job, or stalls; the self-test refused it whenever it had gone wrong, and one earlier run
  stalled until it was cancelled. No physical Intel Mac has been tried: on an Intel
  Mac prefer `--device cpu` until one has.
- **Known problem: DirectX 12.** On Microsoft's software adapter (WARP, the Windows CI machine) the engine does not
  run with either shader compiler: a build with FXC crashed at the first forward pass, and with DXC, as in the
  Windows release, a pipeline fails to compile and the device is reported as not usable; the primitives check
  there has 0 mismatches over 1,048,576 inputs. On one Intel Iris Plus the DirectX 12 device hung with an FXC
  build; Vulkan on that same chip is byte-identical. Whether DXC helps on that chip is not known. The desktop app
  lists a card through Vulkan when it has a Vulkan driver. If a device hangs or fails, choose the CPU and please
  report it.
- **Never run**: a physical Mac, AMD GPUs, ARM CPUs on Linux or Windows. ARM CPUs (Apple Silicon included) have
  no hand-written vector kernels yet: the portable scalar code runs there, slower but exact by construction.
- Large inputs are slow, above all to decompress on a CPU. Memory is bounded by the block size (4 MiB by default).
- No installer, no file associations, unsigned binaries.

## Building from source

Rust stable (developed with 1.100) on every system; `cargo build --release --locked -p tn-cli -p tn-gui` gives
`target/release/tn` and `target/release/turbonacrith-gui`.

- **Linux**: a C compiler and CMake (for `aws-lc-sys`, the TLS library of the model download); the Vulkan loader
  for GPU use.
- **Windows**: the MSVC toolchain, CMake and NASM; add `--features tn-cli/static-dxc,tn-gui/static-dxc` to link
  the DXC shader compiler for DirectX 12 as the release does. Cross-compiling from Linux: [docs/WINDOWS_BUILD.md](docs/WINDOWS_BUILD.md).
- **macOS**: the Xcode command line tools.

`cargo test --workspace --release` runs without the model (tests that need it are skipped with a note) and runs
fully once the model is installed. Tests, golden files and the check scripts: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md),
[scripts/README.md](scripts/README.md).

## Relation to Nacrith-GPU

TurboNacrith takes its compression method from [Nacrith-GPU](https://github.com/robtacconelli/Nacrith-GPU)
(paper: [arXiv:2602.19626](https://arxiv.org/abs/2602.19626)): SmolLM2-135M as the next-token predictor, a
2^24-precision cumulative distribution, arithmetic coding of several token streams, and the split of the input
into text and binary runs. New here are the integer-only inference engine with identical results on every device,
the Rust implementation for CPU and any GPU, the `.tnc` container with archives, and the desktop app. The file
format is new and does not read Nacrith files. See [NOTICE](NOTICE).

## Documentation

| | |
|---|---|
| [docs/CLI.md](docs/CLI.md) | command-line reference, environment variables |
| [docs/GUI.md](docs/GUI.md) | the desktop app |
| [docs/DESIGN.md](docs/DESIGN.md) | architecture, determinism rules, library API for front ends |
| [docs/NUMERICS.md](docs/NUMERICS.md) | the integer arithmetic `numerics-1` (frozen) and how its tables are built |
| [docs/FORMAT.md](docs/FORMAT.md) | the `.tnc` container, format version 1 (frozen), and the draft version 0 |
| [docs/CODER.md](docs/CODER.md) | the range coder |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | building, tests, golden files, engine state and speed notes |
| [docs/WINDOWS_BUILD.md](docs/WINDOWS_BUILD.md) | the Linux cross-build for Windows; diagnosing a GPU device that stops |
| [CHANGELOG.md](CHANGELOG.md) | releases |

## Licence and credits

TurboNacrith is licensed under the Apache License 2.0: [LICENSE](LICENSE), [NOTICE](NOTICE).

- [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by Hugging Face (HuggingFaceTB), Apache
  License 2.0. The model is not distributed with this software; it is downloaded on first use.
- [wgpu](https://github.com/gfx-rs/wgpu) for GPU compute on Vulkan, Metal and DirectX 12;
  [egui / eframe](https://github.com/emilk/egui) for the desktop app; the Hugging Face
  [tokenizers](https://github.com/huggingface/tokenizers) crate; and the other Rust crates in `Cargo.lock`.
  The release packages include their licences in THIRD-PARTY-LICENSES.
