# Changelog

## 0.1.0-preview.1 (2026-12)

First public preview.

> **Preview: the file format is draft version 0 and not frozen.** Files made with this version may not open in
> later versions. Keep your originals.

### What is in it

- `tn`, the command-line program: compress and decompress files and folders (archives), `info`, `devices`,
  model management (`tn model download | verify | path | list`), golden-file checks and developer commands.
- `turbonacrith-gui`, a desktop app in the manner of a file-manager archiver: browse folders and the inside of
  `.tnc` files, Add / Extract / Test / Info / Delete, a time estimate before every job, progress and cancel.
- An integer-only inference engine for SmolLM2-135M (`numerics-1-draft`, W8A16, int8 attention by default) with
  bit-identical results on the CPU (portable code and AVX2) and on GPUs through wgpu (Vulkan, Metal, DirectX 12).
- The `.tnc` container, draft version 0 revision 3: multi-stream blocks, text/binary segmentation with Brotli for
  non-text, per-block checksums, whole-content BLAKE3, archives with a file table.
- The model is downloaded on first use from Hugging Face at a pinned revision and verified by SHA-256.
- Release packages for Linux x86-64, Windows x86-64 and macOS (Apple Silicon and Intel), each smoke-tested on its
  platform before upload (CPU compression of a fixed sample must give the Linux reference bytes).

### Verified

- Bit-identical output on Linux CPU (scalar and AVX2), NVIDIA RTX 5060 (Vulkan) and lavapipe (software Vulkan),
  for every check of the project's test set.
- Files made on a real Windows PC (Intel Iris Plus, Vulkan) are byte-identical to the Linux files.
- CI on every change: tests, and decode + re-encode of the golden files on the CPU, on Linux, Windows and macOS
  (Apple Silicon).

### Known problems and limits

- DirectX 12 on an Intel Iris Plus never finished measuring the device (most likely the FXC shader compiler of the
  earlier test build). The Windows release links DXC instead; not yet tried on that machine.
- Never run: a real Mac (Metal), AMD GPUs, ARM CPUs other than GitHub's macOS machines. ARM CPUs run the portable
  scalar code (no NEON kernels): slower, same results.
- Slow by design: kilobytes per second on a GPU, much slower on a CPU, decompression slower than compression.
- Unsigned binaries (SmartScreen and Gatekeeper warnings), no installer, no file associations.

### Decided for the future format version 1 (not applied in this release)

- The predictor is the language model alone (the optional adaptive head goes).
- 8-bit attention only (the int16 variant goes).
- At most 32 streams per block by default.
