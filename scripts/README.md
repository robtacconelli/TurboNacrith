# scripts/

Developer scripts. None of them is needed to build or use TurboNacrith. They read every machine-specific
setting from the environment (defaults in brackets; `common.sh` holds the shared ones):

| variable | meaning |
|---|---|
| `TN_DEV_ENV` | optional file sourced first: toolchain paths, `TMPDIR`, `TURBONACRITH_MODEL_DIR`, ... [none] |
| `TURBONACRITH_MODEL_DIR` | the model folder [the per-user cache that `tn model download` fills] |
| `CARGO_TARGET_DIR` | cargo's target folder [`target/`] |
| `TN_BIN` | the `tn` binary [`$CARGO_TARGET_DIR/release/tn`] |
| `TN_TEST_TEXT` | alice29.txt of the Canterbury corpus (152,089 bytes); `ALICE` is accepted too [none: scripts that need it stop] |
| `TN_CHECK_GPUS` | GPU backends `check_all.sh` compares, comma-separated [`gpu` = the first adapter; `none` = CPU only] |
| `TN_GPU` | the GPU backend the timing scripts use [`gpu`] |
| `TN_GPU_LOCK` | lock file: GPU and timing work runs under `flock` on it when set [none] |
| `TN_GUI_TARGET_DIR` | separate target folder for `gui-test.sh` [`$CARGO_TARGET_DIR`] |
| `TURBONACRITH_TEST_DIR` | where the GUI tests make their files [`$TMPDIR/tn-gui-test`] |
| `TN_TEST_SAMPLE` | text file for the GUI's end-to-end test, at least 2,000 bytes [`tests/golden/v1/streams.orig`] |
| `XTOOLS`, `TN_WINE_ROOT`, `TN_WIN_EXE_DIR`, `TN_WIN_MODEL_DIR` | Xvfb/xdotool location, Wine work folder, Windows build, model folder for Wine (see the scripts) |

## Checks (used regularly)

| script | what |
|---|---|
| `check_all.sh [--quick]` | the full bit-exactness and regression set: primitives, GEMMs, forward passes against pinned hashes, CDFs, golden files on every device, cargo tests, fresh-clone golden check, GUI tests. One PASS/FAIL line per check |
| `check_fresh_clone.sh` | the golden check from a fresh `git clone` (finds files that were never committed) |
| `smoke-test.sh [TN] [DIR]` | version, CPU compression of a fixed sample that must give the Linux reference bytes, round trip; used by CI and on every release package |
| `ci-tests.sh` | the `cargo test` step of CI; on Windows without the GUI window suites (flow, screens), which CI runs there in a separate step, single-threaded (the runner renders with WARP) |
| `gui-test.sh [cargo test args]` | the tn-gui tests without a display (offscreen wgpu; lavapipe when installed); rewrites `docs/screenshots/*.png` |

Example (placeholders in angle brackets):

```sh
TN_DEV_ENV=<toolchain env file> TURBONACRITH_MODEL_DIR=<model folder> TN_TEST_TEXT=<path>/alice29.txt \
TN_CHECK_GPUS=gpu:<GPU name>,gpu:llvmpipe TN_GPU_LOCK=<lock file> CARGO_TARGET_DIR=<target folder> \
TN_GUI_TARGET_DIR=<target folder for the GUI tests> scripts/check_all.sh
```

## Builds

| script | what |
|---|---|
| `build-windows.sh` | cross-compile `tn.exe` and `turbonacrith-gui.exe` on Linux with MinGW-w64 (docs/WINDOWS_BUILD.md) |
| `package-windows.sh` | zip of that cross-build (the release packages come from `.github/workflows/release.yml`) |
| `wine-session.sh` | run the Windows build under Wine on a virtual X display |
| `xvfb-session.sh` | run the Linux GUI on a virtual X display and drive it with xdotool |

## Benchmarks (development record; timings from them are indicative)

| script | what |
|---|---|
| `bench_suite.sh` | the scripted timing session: files x devices x stream counts x repetitions -> JSON lines + summary (`--help`) |
| `bench_n1.sh`, `gpu_bench.sh`, `cpu_bench.sh`, `dec_quick.sh`, `final_speed.sh` | engine prefill/decode timings used during kernel work (`gpu_bench.sh` and some others read `nvidia-smi`) |
| `gpu_sweep.sh`, `gpu_cfg_sweep.sh` | sweeps of kernel thresholds (`TN_SMALL_MAX`, `TN_GEMV_MAX`, `TN_ATT_CH`) |
