# What the GUI still needs from tn-codec / tn-runtime / tn-gpu

State: branch `gui` with `codec` merged up to aa076b2. Of the 13 requests of the first
round, these are adopted and their workarounds are gone from `crates/tn-gui`: typed errors
(`tn_runtime::error_kind`; no text is matched any more), GPU errors as `Err(GpuError)`
with the provider reducing the streams it steps together, the current archive entry in
`Snapshot`, the device measurement (`tn_runtime::benchmark`), device memory
(`EngineInfo::device_bytes`), `LocalProvider::set_progress`, `WriteOptions { verify }`
with `compress_paths_with` (the GUI's copy of `compress_paths`, its own part file and its
own verify pass are deleted), `files::probe` (the extension list is deleted),
`RECOMMENDED_STREAMS`, device ids that tell two APIs of one card apart (`gpu#<n>`). The
GUI no longer sets a creator string: its files are byte-identical to the command-line
tool's (tested in `tests/real_e2e.rs`).

What is left, ordered by how much the user notices:

1. **Decode step times of `benchmark` against a real extraction (CPU).** Four comparisons,
   CPU engine, 3 KB of text in one stream (657 tokens), on a machine busy with other work
   (load average 16 to 26 on 16 threads), so indicative only. Runs 1 to 3 on codec
   aa076b2, run 4 on 327826b:

   | run | `decode_step_secs_start` / `decode_step_secs` at 1 stream | `Speed::decode_secs(1, 657)` | real extraction | compress rate x decode table (0.246 at 1 stream) |
   |---|---|---|---|---|
   | 1 | 18 ms / 27 ms | 12.9 s | 36.6 s (56 ms per token) | 29.7 s |
   | 2 | 150 ms / 290 ms | 113 s | 28.6 s (44 ms per token) | 27.7 s |
   | 3 | 94 ms / 203 ms | 73 s | 49.9 s (76 ms per token) | 30.7 s |
   | 4 | 62 ms / 11 ms | 35.4 s | 6.1 s (9.3 ms per token) | 9.0 s |

   Step-time model / real: 0.35, 4.0, 1.5, 5.8. Table / real: 0.81, 0.97, 0.62, 1.5.
   The machine's speed itself moved by a factor of five to eight between runs (compression
   rate reported by `benchmark`: 117, 125, 113, 387 tokens/s), so none of this measures
   the engine; it shows that the step times of one 250 ms slice are the less steady of the
   two inputs (a step of 50 to 300 ms is timed three to five times; in run 4 the start of
   a stream came out slower than the full window). Wanted: the comparison on a quiet
   machine, CPU and GPU; a longer slice or a minimum step count on slow engines; the
   number of steps timed in `Speed`. Until then the GUI uses the step times only on a
   graphics card and only when at least ten steps fitted into the slice
   (`estimate::steps_usable`), the compression rate with its decode table otherwise, and
   shows a range up to twice the figure until one real extraction has been timed on the
   device. The GPU path of this rule has not been compared with a real extraction (the
   card was in use). The GUI's CPU decode table still has the ratio of the README before
   the CPU pass (0.246 at one stream; the README now implies 0.127): see
   `estimate::extract_factor`.
2. **Time split on the CPU engine.** CPU runs through the GUI still read 100% model, 0%
   coder, 0% host (`model_ns` equal to the sum). If coder and host time are not measured
   on the CPU path, the "Where the time goes" bar is misleading there.
3. **Engine facts in `Snapshot`.** `last_engine()` cannot be read while the pipeline holds
   the provider, so the GUI keeps a small `ModelProvider` wrapper (`Tap`) to see, during
   the run, the engine's device memory and whether it steps fewer streams than asked
   (`Engine::max_seqs < EngineReq::max_seqs`; today the reduction is otherwise only a
   line through `Hooks::say`). Wanted: `Snapshot { device_bytes, seqs_requested,
   seqs_granted }`, or a callback on the provider when an engine is handed out.
4. **Times of the two passes of a verified write.** With `WriteOptions::verify` the
   counters start again for the second pass; the GUI catches the last snapshot of pass 0
   in a progress callback to report the compression time and speed. Wanted:
   `CompressStats { write_secs, verify_secs }` (or per-pass snapshots).
5. **A device id that survives a change of the adapter list and names the API.**
   `gpu#<n>` is valid only while the list does not change; the GUI saves its own choice
   ("<name> — <backend>") and looks the id up again at each start. Wanted: `gpu:<backend>:
   <name>` accepted by `LocalProvider`.
6. **`auto` on Windows.** The runtime's `auto` is "first GPU", which may be the DirectX 12
   entry. The GUI never passes `auto` (it resolves "Automatic" itself and prefers Vulkan);
   the command-line tool may want the same rule until DirectX 12 is verified.
