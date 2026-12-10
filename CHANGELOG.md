# Changelog

## Unreleased

### Desktop app: no more silent exits; a window on PCs without a graphics card

- The app keeps a log (`turbonacrith-gui.log` in its settings folder, with the previous start's log
  next to it): start stages, adapters, drawing mode, first frame, panics with a backtrace and, on
  Windows, crashes with the module they happened in. A failed start or a panic is shown in a message
  box that names the log.
- New drawing mode `software`: the processor draws the window, without a graphics driver. It is used
  automatically when the only graphics adapters are software rasterisers (such as the Microsoft Basic
  Render Driver), after a start that crashed before its window was ready, and when the graphics card
  cannot open the window. `--renderer gpu|software` or `TURBONACRITH_RENDERER` forces one. See
  docs/GUI.md.
- CI and the release workflow now start the packaged app on every platform and check that it draws,
  stays up and closes cleanly.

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
- A GPU self-test before a GPU engine is first used in a process: a short fixed token sequence through the GPU
  and the CPU code, every logit and CDF answer compared. A GPU that gives other results is refused (`--device
  auto` and the app's Automatic then use the CPU and say why); `tn devices --speed` and the app's device
  measurement report it as not usable. About 0.1 s on an RTX 5060, about 2 s on lavapipe (indicative).
  `TN_GPU_SELFTEST=0` skips it, for diagnosis only.
- A closing check: the same test again after each compression on a GPU, before the end of the file is written.
  If it fails, nothing is kept (no file, no `.part`); an explicitly chosen GPU ends with an error, `auto` and the
  app's Automatic do the job again on the CPU. About 0.06 s on an RTX 5060, about 1.9 s on lavapipe
  (indicative). Decompression needs no closing check: every block and the whole content are checked against
  their checksums before the output is kept; when a block fails its checksum on a GPU, the check runs to tell a
  device that went wrong from a damaged file.
- `auto` falls back to the CPU when the GPU engine cannot be created (for example a shader compiler error).

### Verified

- Bit-identical output on Linux CPU (scalar and AVX2), NVIDIA RTX 5060 (Vulkan) and lavapipe (software Vulkan),
  for every check of the project's test set.
- Files made on a real Windows PC (Intel Iris Plus, Vulkan) are byte-identical to the Linux files.
- CI on every change: tests, and decode + re-encode of the golden files on the CPU, on Linux, Windows and macOS
  (Apple Silicon and Intel): 9 of 9 identical on each, and the reference sample gives the same 697 bytes.
- Metal on GitHub's Apple Silicon machine (a virtual GPU, "Apple Paravirtual device", not a physical Mac): the 9
  golden files are identical, also with the x86-64 package under Rosetta 2.

### Known problems and limits

- GitHub's Intel macOS runner has a virtual GPU (Apple Paravirtual device) that computes correctly at first and
  returns zeros or stalls later in the same job; the self-test refused it whenever it had gone wrong, and one run
  stalled until it was cancelled (`tn check prims` there: 29,033,077 of 34,603,008 outputs differ). No physical
  Intel Mac has been tried: on an Intel Mac prefer `--device cpu` until one has.
- The GPU checks do not cover an error that comes and goes between the test before a job and the one after it,
  positions past the attention window, or a device that hangs: there is no time limit yet, the job has to be
  cancelled (nothing wrong is written). Reading a file back with `tn decompress` on the CPU (or the app's Test) is
  the full check of a file kept as the only copy; `--verify` reads it back on the same device.
- DirectX 12 on Microsoft's software adapter (WARP) does not run the engine with either shader compiler: FXC crashed
  at the first forward pass; with DXC, as released, a pipeline fails to compile and the device is reported as not
  usable. The primitives check there: 0 mismatches over 1,048,576 inputs.
- DirectX 12 on an Intel Iris Plus hung with an FXC build; Vulkan on that chip is byte-identical. The Windows
  release links DXC; not yet tried on that machine.
- Never run: a physical Mac, AMD GPUs, ARM CPUs other than GitHub's macOS machines. ARM CPUs run the portable
  scalar code (no NEON kernels): slower, same results.
- Slow by design: kilobytes per second on a GPU, much slower on a CPU, decompression slower than compression.
- Unsigned binaries (SmartScreen and Gatekeeper warnings), no installer, no file associations.

### Decided for the future format version 1 (not applied in this release)

- The predictor is the language model alone (the optional adaptive head goes).
- 8-bit attention only (the int16 variant goes).
- At most 32 streams per block by default.
