# `tn` command-line reference

`tn --help` and `tn <command> --help` list every option; this page explains the ones that
matter and the developer commands.

## Compress and decompress

```sh
tn compress book.txt                          # -> book.txt.tnc   (-o FILE, --force, --quiet, --verify)
tn decompress book.txt.tnc                    # -> book.txt       (checks every block and the BLAKE3 of the whole file)
tn compress project/                          # a folder (or several inputs with -o) -> project.tnc, a tar-style archive
tn decompress project.tnc -o somewhere/       # extracts below somewhere/ (default: the current folder)
tn info book.txt.tnc --blocks                 # header, sizes, per-block layout, archive listing; verifies checksums
tn devices                                    # values for --device; --speed measures each one for a few seconds
tn --version                                  # release, commit, and the file format this build writes
```

- `--device auto|cpu|gpu|gpu:<adapter name>|gpu#<n>`: `auto` takes the GPU unless the only adapter is a software
  rasterizer. If the GPU has too little free memory for all streams of a block, fewer are decoded together (slower,
  same bytes). Every GPU engine first runs a short self-test against the CPU code (once per process; indicative:
  about 0.1 s on an RTX 5060, about 2 s on lavapipe); a GPU that gives other results is refused: an explicitly
  chosen one ends the run with an error that names the adapter and the first difference, `auto` says why in one
  line and runs on the CPU. `auto` also uses the CPU when the GPU engine cannot be created. After each
  compression on a GPU the test runs again (the closing check, about 0.06 s / 1.9 s) before the end of the file is
  written; if it fails, no file is written: an explicit GPU ends with "the GPU stopped computing correctly during
  the job, ...", `auto` says so in one line and compresses again on the CPU. A device that hangs is not stopped
  (no time limit yet): cancel with Ctrl+C; nothing is written.
- `--verify`: decode the result again and compare before keeping it (costs a full decompression). It decodes on
  the same device; `tn decompress FILE --device cpu` (which checks every block and the BLAKE3 of the whole
  content) is the full check of a file you keep as the only copy.
- `--no-meta` (archives): store no modification times, permission bits or attributes. The archive then depends only
  on names and contents and is byte-identical on every system. Without it, an archive stores the times and what the
  writing system has (Unix modes or Windows attributes); modes and attributes are not translated into each other,
  so read-only and executable bits do not cross between Windows and Unix.
- `--stats-json FILE` (compress and decompress): sizes, bpb, tokens, engine, wall, model-load and coding times and the
  model / range coder / host split as one JSON object; `scripts/bench_suite.sh` builds its records from it.
- `--streams N` (default 32) and `--min-stream-tokens T` (default 4096): a block is split into one stream per T tokens,
  at most N. Streams are decoded together, so more streams decode faster; each stream start costs about 30 bytes
  on English text. `--streams 1` gives the smallest file and the slowest decompression.
- `--block-size` (default 4M, at most 64M, the largest block of format version 1): blocks are independent, memory is
  bounded by the block.
- `--att16`: the int16 attention variant (0.04 % smaller on alice29 with default settings, 0.07 % as one stream; slower, twice the KV memory). Not in
  format version 1: the output is a draft file (format version 0, no compatibility promise), and compress prints
  one warning line saying so.
- `--adaptive-head[=K]`: optional per-stream logit bias learned online (NUMERICS.md appendix A). Off by default.
  Not in format version 1 either: draft file and warning as for `--att16`.
- Without these two options the output is format version 1, which every later release reads
  ([FORMAT.md](FORMAT.md), section 7). `tn info` shows the format version of a file and whether it is frozen or a
  draft. Draft files of 0.1.0-preview.1 still decompress.
- Any input round-trips: invalid UTF-8, binary, mixed, empty. Text is coded with the model only where the tokens
  reproduce the bytes exactly; the rest is stored with Brotli or raw.
- Archives use the same `.tnc` extension (the header says which). The files are coded as one stream, so small text
  files share model context instead of each paying a cold start; the file table (paths, sizes, times, modes,
  per-file checksums) is at the end of the file and can be listed without the model. Extraction never writes
  outside the destination folder and never through a symbolic link.
- Errors name the place: "truncated file: payload of block 3 (original bytes 12582912..16777216)", "not a .tnc file",
  "unsupported .tnc format version 9", and so on. A failed run leaves no partial output file.

## The model

The model folder holds the Hugging Face files `config.json`, `model.safetensors` (BF16) and `tokenizer.json` of
HuggingFaceTB/SmolLM2-135M at a pinned revision. It is taken from `--model-dir DIR`, else `$TURBONACRITH_MODEL_DIR`,
else the per-user cache directory (`~/.cache/turbonacrith/models/...` on Linux, `~/Library/Caches/turbonacrith/...`
on macOS, `%LOCALAPPDATA%\turbonacrith\cache\...` on Windows), where the model is downloaded from Hugging Face on
first use: pinned revision, SHA-256 of every file checked after download and again on every run.
`tn model list | path | download | verify` shows and manages it. An explicitly given folder is never downloaded
into behind your back: if files are missing there, `tn` says so (`tn model download --model-dir DIR` fills it).
`HF_ENDPOINT` points the download at a mirror. Weights are quantized when the model is loaded (a second or two).

## Checks and benchmarks

```sh
tn golden check tests/golden                  # golden files: decode + re-encode on cpu and every wgpu adapter
tn golden check tests/golden --devices cpu    # only some devices (comma-separated values of --device)
tn bench codec alice29.txt --device gpu --decode-device cpu --stream-counts 1,8,32   # sizes, times, cross-backend round trip
tn adapters                                   # wgpu adapters (e.g. NVIDIA Vulkan, llvmpipe = lavapipe)
tn info                                       # numerics version + model fingerprint (every model integer and table)
tn tokens alice29.txt                         # 41,933 tokens (bytes, CRLF kept; same ids as Python tokenizers)
tn logits alice29.txt --backend gpu:nvidia --n 2048 --out lg.i32   # Q16 logits [n, 49152]; prints cdf/raw bpb
tn check prims                                # integer primitives: GPU vs Rust, every adapter, both dot4 modes
tn check matmul                               # int8 GEMM: CPU scalar / AVX2 / GPU small+tiled / dp4 vs manual
tn check forward alice29.txt --n 300          # full model: backends x batch splits x 2-stream decode, bitwise
tn check cdf alice29.txt                      # the coded CDF answers on every backend
tn check rope                                 # RoPE rows of every position below 2^24 against the pinned hash
tn bench prefill alice29.txt --backend gpu:nvidia --batch 1024
tn bench decode  alice29.txt --backend gpu:nvidia --seqs 1,8,16,32,64   # add --att16 for the int16-attention variant
```

Backends of the developer commands: `cpu-scalar` (reference loops), `cpu-simd` (AVX2 matmul on x86-64, rayon),
`gpu[:name-substring][:manual]` (`:manual` replaces `dot4I8Packed` with manual unpacking). Example: `gpu:llvmpipe`
selects lavapipe.

The `logits hash` that `tn logits` prints is chained over the forward calls: h = XXH3-64(h as 8 bytes, then the
call's logits), starting from 0. It changes with `--batch` even when the logits are the same. Compare runs with the
same `--batch`, compare the `--out` files, or use `tn check forward`, whose hash covers all logits at once.

## Environment variables

| variable | effect |
|---|---|
| `TURBONACRITH_MODEL_DIR` | model folder (same as `--model-dir`) |
| `HF_ENDPOINT` | Hugging Face mirror for the model download |
| `TN_BACKENDS` | comma list of `vulkan`, `dx12`, `metal`, `gl`: the graphics APIs whose adapters are listed (default Vulkan, Metal, DirectX 12) |
| `TN_GPU_VERBOSE=1` | same as `tn devices --verbose`: every GPU setup stage with its time on stderr (also for the GUI), including the self-test's calls and result |
| `TN_GPU_SELFTEST=0` | for diagnosis only: skip the GPU self-test and the closing check. It exists because a GPU that computes integers wrongly (one did on a CI machine) writes files no other machine can decode; with the test off nothing catches that. Use it only to look at such a device, never for files you keep |
| `WGPU_DX12_COMPILER` | `fxc`, `dxc` (a `dxcompiler.dll` next to the program) or `staticdxc` (built in, Windows release builds): the DirectX 12 shader compiler (read by wgpu; default: the built-in DXC if present, else a `dxcompiler.dll`, else FXC) |
| `TURBONACRITH_CONFIG_DIR` | where the desktop app keeps `gui.json` |

See [WINDOWS_BUILD.md](WINDOWS_BUILD.md) for diagnosing a GPU device that stops (DirectX 12 in particular).
