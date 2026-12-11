# Changelog

## 0.2.0-preview.2 (2026-12)

A fix of the desktop app's start. The `.tnc` format (version 1) and the numerics (`numerics-1`) are unchanged:
files are the same as those of 0.2.0-preview.1 except for the creator string in the header (`tn 0.2.0-preview.2`).

### Desktop app

- A Windows 11 PC with an Intel HD Graphics 2500, whose only graphics driver is an OpenGL 4.0 driver from 2013,
  could not start 0.2.0-preview.1 cleanly: the window was drawn through OpenGL, its first frame never appeared,
  and after 3 s wgpu stopped with an internal error ("wait_indefinitely() should never timeout"). The app then
  started again in software mode and worked, but the first window stayed on the screen, white and "Not
  responding", until the app was closed.
- The window is no longer drawn through OpenGL unless `--renderer gpu` is given: the `gpu` drawing mode needs a
  graphics card with a Vulkan, Metal or DirectX 12 driver. Otherwise the processor draws the window (`software`
  mode), which is what that PC now gets at once. On Linux this also applies to older graphics cards that have
  only OpenGL.
- When the `gpu` window fails (it cannot be opened, the graphics stack panics, or the device is lost), the app
  starts again in software mode and the failed process ends at once, so no dead window is left behind. A window
  that stops drawing while it starts (10 s without a frame) is treated the same way. A hard crash (Windows) ends
  the process at once after it is logged.
- The log says how far a failed window got (frames begun, first frame presented or not, start confirmed or not)
  and writes stacks as module+offset, which can be turned into function names with a build that has symbols.
- The start test of every CI run and of every release package now also makes the `gpu` window fail on purpose
  (a panic after the first frame, and a hang) and checks the restart: the first process is gone within 5 s and
  one window is left.

### Other

- The reference sample of the smoke test (`tests/golden/v1/streams.orig`, default settings) is 701 bytes as
  before, with a new SHA-256 because of the creator string: `8e4b7b25...43513b29` (the same bytes on the CPU, an
  NVIDIA card and lavapipe on Linux).

## 0.2.0-preview.1 (2026-12)

The `.tnc` file format is frozen as **format version 1**. Files of format version 1 stay readable by every later
release. Draft files from 0.1.0-preview.1 (format version 0) still open in this release but carry no promise.

### Format version 1

- Format version 1 with numerics `numerics-1`: the language model alone, 8-bit attention, window 2048 with 4 sinks.
  The default settings write it. [docs/FORMAT.md](docs/FORMAT.md) is its normative description, with the limits a
  reader must accept, the model table (repository, revision, SHA-256 of the files, and of the derived token table),
  the extension points, and what changed from the draft.
- `--att16` and `--adaptive-head` are not part of it: they write draft files (format version 0,
  `numerics-1-draft`), and compress prints a warning line. `tn info` and the app's file details say whether a file
  is the frozen format or a draft.
- Stricter reading of version 1 files: shortest-form varints, reserved flag bits 0, no explicit single-file
  CONTENT section, nothing after a Brotli stream, every byte of a coder stream read, modes and attributes in range.
  Draft files are read as before.
- Limits: blocks at most 64 MiB (`--block-size` above 64M is refused), windows above 2048 are refused for every
  version (with 65,536 equal keys the AVX2 and portable CPU code gave different results). The writer checks the
  header and the end record against the limits before it writes them. Reading reserves memory only for bytes that
  are present, not for sizes a file claims.
- The promise covers decoding. Re-encoding the golden originals to the same bytes is checked for each release but
  depends on library versions and writer policy.
- The model is pinned by repository, revision and SHA-256 and checked on every run. It is downloaded from the
  model authors' repository; a mirror under the project's control is planned and not in place yet.

### Numerics `numerics-1`

- [docs/NUMERICS.md](docs/NUMERICS.md) has the frozen definition: the pinned operation order, the load-time rounding
  rules, and the exact floating-point sequence that builds the tables. The rotary position values are defined by
  that sequence, not by the closed formula: for positions from 1,890,373 up, 649 of the values below position 2^24
  differ by 1 from the exactly rounded formula. `tn check rope` hashes the rows of every position below 2^24 against
  a pinned value (a gate on every build system).
- Removed: the environment variable `TN_SINK_RULE`, which made the CPU use a second sink rule that the GPU never
  had. A file written with it would not decode elsewhere. No other environment variable changes results.
- Pinned in tests: a fingerprint of the quantized model and its tables (`tn info` prints it), and the SHA-256 of
  the calibration data compiled into the program.
- The output of the frozen configuration is unchanged: the forward hashes and the draft golden files are identical
  before and after these changes.
- 32-bit x86 without SSE2 is refused at build time (its floating point rounds differently).

### Desktop app

- A PC that has only a software graphics device (such as the Microsoft Basic Render Driver) showed a white
  window that closed after a few seconds with 0.1.0-preview.1 (one report; not reproduced on the build systems,
  cause unknown). New drawing mode `software`: the processor draws the window, without a graphics driver. It is
  used automatically when the only graphics adapters are software ones, after a start that crashed before its
  window was ready, and when the graphics card cannot open the window. `--renderer gpu|software` or
  `TURBONACRITH_RENDERER` forces one. See [docs/GUI.md](docs/GUI.md). Not yet confirmed on the PC of the report.
- The app keeps a log (`turbonacrith-gui.log` in its settings folder, with the previous start's log next to it):
  start stages, adapters, drawing mode, first frame, panics with a backtrace and, on Windows, crashes with the
  module they happened in. A failed start or a panic is shown in a message box that names the log.
- CI and the release workflow now start the packaged app on every platform and check that it draws, stays up
  and closes cleanly.

### Fixes

- Archive extraction: a symbolic link whose target passes through another link (`d/up -> ..`, then
  `esc -> d/up/..`) could point outside the destination. Such a link is now skipped with a warning (all versions).

### Tests

- Golden files in two folders: `tests/golden/v1` (frozen; among them one stream of 3,059 tokens, and two hand-built
  files with archive metadata, a symbolic link, unknown optional sections and a block extension) and
  `tests/golden/draft` (the files of 0.1.0-preview.1, bytes unchanged, still decoded and re-encoded).
- Tests for each refusal of version 1, for small hostile files that claim huge sizes, for the token table's
  SHA-256, and for the escape through a link.
- The reference sample (`tests/golden/v1/streams.orig`, default settings, CPU) is now 701 bytes, SHA-256
  `12ff090df9ce233da3dd3425b7fc5463223969457776c64fdfbe52fe29381f84` (697 bytes in 0.1.0-preview.1: a longer
  creator string, a shorter numerics name). Measured on Linux (CPU, NVIDIA Vulkan, lavapipe); not yet on the
  other CI systems.

### Known limits

- Archive names that differ only in Unicode normalization (NFC and NFD, as macOS file systems treat them) are not
  recognized as the same name: with `--force` the second can replace the first file on such a file system.
  Nothing outside the destination is affected.
- The other limits of 0.1.0-preview.1 below still apply, except that the format is no longer a draft.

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
