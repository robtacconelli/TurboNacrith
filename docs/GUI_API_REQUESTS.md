# What the GUI still needs from tn-codec / tn-runtime / tn-gpu

State: branch `gui` with `codec` merged up to 3069cb2 (archives). The GUI uses the real API
for everything it covers (`tn_runtime::devices`, `LocalProvider::with_hooks`,
`model_store::{status, install}`, `tn_codec::Progress`, `pipeline::{compress,
compress_content, decompress}`, `files::{inspect_file, read_ends, extract_archive}`,
`archive::{collect, ArchiveSource}`). Each item below names the workaround now in
`crates/tn-gui/src/backend/real.rs` and the API that would replace it. Ordered by how much
the user notices.

1. **Typed errors.** Library errors are `anyhow` text, some with CLI wording
   (`"... exists (use --force to overwrite)"`). The GUI matches substrings in
   `errors.rs::from_text` to choose the explanation: "exists (use --force", "unsafe archive
   entry", "refusing to extract through", "cannot be created on windows", "two inputs are
   both named", "which this build does not know", out-of-memory and device-lost words.
   Wanted: an error enum (or `downcast`-able types like `FormatError`) for: output exists
   (with the path), unsafe archive entry (with the entry), duplicate top-level name, model
   missing / mismatch / download failed, GPU out of memory, GPU device lost.
2. **GPU out-of-memory and device loss as errors, not panics.** wgpu's uncaptured-error
   handler panics; the GUI wraps every run in `catch_unwind` and reads the panic text.
   Wanted: `Result::Err(GpuError::OutOfMemory { wanted_bytes })` / `DeviceLost`, with the
   provider still usable (or clearly poisoned) afterwards.
3. **Current file of an archive in `Progress`.** `Snapshot` has bytes / tokens / blocks only.
   Wanted: `entry_index`, `entry_count` and the current entry path, for compress and
   extract, so the card can say "letter.txt (3 of 12)".
4. **Decode speed at a stream count, and a calibration helper.** The GUI measures the
   device by compressing a built-in text into `io::sink()` and cancelling after about one
   second of steps, then guesses extraction speed from the README's decode table until a
   real extraction has been timed (first estimates were 1.8x off for a 3 KB file).
   Wanted: `tn_runtime::benchmark(provider, &Progress) -> Speed { compress_tokens_per_sec,
   decode_step_secs: [(streams, secs)], load_secs }`, cancellable.
5. **Device memory really allocated.** The GUI mirrors `GpuBackend::new`'s buffer sizes in
   `gpu_memory_estimate()` (weights + KV cache per sequence + activations).
   Wanted: `Engine::device_bytes()` or `Backend::device_bytes()`.
6. **The device chosen for `auto`, and the engine's real batch limits.** Read today through
   a `ModelProvider` wrapper (`Tap`) that watches `EngineReq` and the engine name.
   Wanted: `LocalProvider::device() -> DeviceInfo`, `Engine::{max_batch, max_seqs}`.
7. **`Send` for the provider.** `LocalProvider` holds `Box<dyn Backend>` without `Send`, so
   the GUI builds its backend on the worker thread through a factory closure. Wanted:
   `Backend: Send` (or a note that providers are thread-affine by design).
8. **Per-run `Progress` for model download.** `Hooks.progress` is fixed when the provider is
   made, while a `Progress` is per run and its cancel flag is sticky. Workaround: call
   `model_store::install` with the job's own `Progress` before the run. Wanted:
   `LocalProvider::set_progress(Arc<Progress>)` or `Progress::reset()`.
9. **Verify before commit, for files and archives.** `files::compress_file` /
   `compress_paths` rename the `.part` file themselves; the GUI's "double-check" must read
   the part file back first, so it repeats `compress_paths`' body with its own part file.
   Wanted: `Params { verify: bool }` (or public `PartFile::part_path()`).
10. **A cheap `probe(path)`.** Text / other-data byte split of a file or folder without
    compressing (the GUI samples three 64 KB pieces through `segment::segment`), plus
    "already compressed" detection (the GUI has an extension and magic-number list).
11. **Adapter ids.** `gpu:<adapter name>` cannot tell one card listed under two APIs apart,
    and a name with `:` is ambiguous. Wanted: ids with backend and index.
12. **Recommended stream count as a constant** (`tn_codec::RECOMMENDED_STREAMS`) with the
    measurement behind it, so Settings can mark it "recommended" without the GUI making
    the claim. The GUI default is 32.
13. **Time split on the CPU engine.** In every CPU run through the GUI the split read
    100% model, 0% coder, 0% host (`model_ns` equal to the sum). If coder and host time are
    not measured on the CPU path, the bar is misleading there; please confirm or fix.
