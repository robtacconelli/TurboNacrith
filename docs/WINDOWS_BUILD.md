# Windows build (x86-64): cross-compiled on Linux, smoke-tested under Wine

Status: **record of the first Windows build** (a feasibility build, before the first
release). The release packages are now built natively for `x86_64-pc-windows-msvc` by
GitHub Actions (`.github/workflows/release.yml`); CI runs the tests and the CPU golden check
on a Windows runner. This document describes the Linux cross-build to
`x86_64-pc-windows-gnu`, which still works for development, and what was found with it under
Wine and on the first real Windows PC.

The build was made on the development branch of that time (gui + codec merged); the GUI
compiled against the merged codec without any edit.

## Reproduce

Tools used: rustc / cargo 1.100.1, target `x86_64-pc-windows-gnu`; MinGW-w64 GCC 13-win32
(Ubuntu package `gcc-mingw-w64-x86-64-win32` 13.2.0); `cmake` is installed here (the
`cmake` crate is a build dependency of `aws-lc-sys`; whether its build used CMake was not
checked); Wine 10.0 (Ubuntu `wine64`, 64-bit only, no `wine32`).

```sh
rustup target add x86_64-pc-windows-gnu
scripts/build-windows.sh -p tn-cli
scripts/build-windows.sh -p tn-gui
# -> ${CARGO_TARGET_DIR:-target}/x86_64-pc-windows-gnu/release/{tn.exe,turbonacrith-gui.exe}
scripts/package-windows.sh        # -> dist/turbonacrith-windows-x64-PREVIEW.zip
scripts/wine-session.sh run "$CARGO_TARGET_DIR/x86_64-pc-windows-gnu/release/tn.exe" --help   # under Wine
```

- `.cargo/config.toml` sets the linker (`x86_64-w64-mingw32-gcc`) and
  `-C target-feature=+crt-static` for this target only.
- `scripts/build-windows.sh` runs `cargo build --release --target x86_64-pc-windows-gnu`
  with `CARGO_PROFILE_RELEASE_DEBUG=0` and `CARGO_PROFILE_RELEASE_STRIP=symbols` (the
  workspace profile has `debug = 1`; without these the executables carry line tables).
- Both crates built on the first attempt. The target directory is 1.5 GB after both.

Result: `tn.exe` 21.4 MB (console subsystem), `turbonacrith-gui.exe` 33.4 MB (GUI
subsystem: `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` was already
in `tn-gui/src/main.rs`).

### DLL dependencies

`x86_64-w64-mingw32-objdump -p FILE.exe | grep 'DLL Name'` lists only Windows system
DLLs. No `libgcc_s_seh-1.dll`, `libwinpthread-1.dll` or `libstdc++-6.dll`.

- `tn.exe`: api-ms-win-core-synch-l1-2-0, api-ms-win-core-winrt-error-l1-1-0,
  bcryptprimitives, combase, gdi32, kernel32, msvcrt, ntdll, oleaut32, opengl32, rpcrt4,
  setupapi, shell32, user32, userenv, ws2_32.
- `turbonacrith-gui.exe`: the same plus dwmapi, imm32, ole32, propsys, uiautomationcore,
  uxtheme.

`+crt-static` was set from the first build; whether the build needs it was not tested.
wgpu loads `vulkan-1.dll`, `d3d12.dll`, `dxgi.dll` and the HLSL compiler
(`d3dcompiler_47.dll`) at run time, so they do not appear in the import table.

### C code in the dependency tree

Compiled by the MinGW compiler through the `cc` crate, no manual step: `blake3`
(assembly), `aws-lc-sys` (C and assembly; TLS for the model download: `ureq` -> `rustls`
-> `aws-lc-rs`). `tokenizers` is used without its C/C++ features (`onig`, `esaxx` C++).

## Changes (to upstream)

No Rust source file had to change. The `cfg(windows)` code in `tn-codec/src/archive.rs`
(file attributes, read-only on extraction) and the `cfg(not(unix))` branches compiled as
written.

| file | change | reason | goes to |
|---|---|---|---|
| `.cargo/config.toml` (new) | linker and `+crt-static` for `x86_64-pc-windows-gnu` | cross-linking with MinGW; single `.exe` | main |
| `scripts/build-windows.sh` (new) | the build command | reproducible build without debug info | main / gui |
| `scripts/package-windows.sh` (new) | makes the zip | packaging | gui |
| `scripts/wine-session.sh` (new) | Xvfb `:98` + Wine with every path in one folder, xdotool, screenshots | Wine tests | gui |
| `.gitignore` | `!tests/golden/**` | see next row | **codec** |
| `tests/golden/archive.dir/src/blob.bin` (added) | the file exists in the codec worktree but `*.bin` in `.gitignore` kept it out of git | `tn golden check` reports `archive: decode DIFFERS, encode DIFFERS` on every fresh checkout (found here because this worktree is a fresh checkout; not a Windows problem) | **codec** |
| `dist/README.txt`, `docs/WINDOWS_BUILD.md`, Wine screenshots (since removed: they showed the earlier GUI) | documentation | | gui |
| `.gitignore` | `/dist/*.zip` | the 23 MB zip is not committed (its SHA-256 is, in `dist/`) | gui |

The repository has no `LICENSE` file (the manifests say Apache-2.0), so the zip has none.

## Package

`dist/turbonacrith-windows-x64-PREVIEW.zip` (23,191,010 B, SHA-256
`08b441a54a551165d296afd9df61a44fb011d8400b50ef15a1238b5391918b0c`) holds one folder with
`tn.exe` (21,414,912 B, SHA-256 `30011070d6cf34df08d0a4530bee8acc613cec8c4becd182e241339f29373040`),
`turbonacrith-gui.exe` (33,388,544 B, SHA-256
`2676fae56bc9765024bb0b8eb151811880e18900b276eda075c35e1050fdbd95`) and `README.txt`.
These are the files the Wine tests below ran. A rebuild gives other hashes (the build is
not reproducible bit for bit, and the zip stores file times).

## Tested under Wine

Wine 10.0, with the prefix, `HOME` and the XDG directories redirected into one work folder
(see `scripts/wine-session.sh`); model from the Linux model folder through `Z:` unless stated. Linux reference:
`tn` built from this same tree (`cargo build --release -p tn-cli`,
`$CARGO_TARGET_DIR/release/tn`). Host: Ryzen 7 5700, RTX 5060 (driver 580.159.03).
No speeds were measured (shared machine, and Wine). The sizes and the 9 golden files are those of the draft format
of 0.1.0-preview.1, the release these tests ran on; format version 1 files are a few bytes larger (alice29.txt:
18,257 B) and the golden set now has 19 files.

| test | result |
|---|---|
| `tn.exe --help`, `info tests\golden\text-en.tnc` | OK |
| `tn.exe compress sample_3k.txt --device cpu` (3,072 B) | 584 B, **byte-identical** to the Linux build (SHA-256 `de3e12d3…7360`); also identical to the codec worker's binary `tn-694ecb0` |
| `tn.exe decompress` of that file, `--device cpu` | equals the input |
| `tn.exe compress alice29.txt --device cpu` (152,089 B, 41,933 tokens, 10 streams) | 18,253 B, **byte-identical** to the Linux build (SHA-256 `83a77a98…ffc3`) |
| `tn.exe golden check tests\golden --devices cpu,cpu-scalar` | all 9 golden files (made on Linux) decode, and their originals re-encode to the same bytes, on both CPU engines |
| `tn.exe devices` / `adapters` without a display | CPU only (Wine has no graphics driver without a display) |
| the same on the virtual display `:98` | NVIDIA GeForce RTX 5060 (Vulkan, through winevulkan), llvmpipe (Vulkan), "NVIDIA GeForce GTX 470" (Dx12: Wine's vkd3d) |
| `tn.exe compress sample_3k.txt --device "gpu:NVIDIA GeForce RTX 5060"` | 584 B, **byte-identical** to the CPU files; decompress on the same device equals the input |
| `tn.exe golden check tests\golden --devices "gpu:NVIDIA GeForce RTX 5060"` | all 9 decode and re-encode identically on the card (Vulkan, `dot4I8Packed`) |
| `tn.exe compress alice29.txt --device "gpu:NVIDIA GeForce RTX 5060"` | 18,253 B, **byte-identical** to the Linux CPU file |
| `--device "gpu:NVIDIA GeForce GTX 470"` (Dx12 over vkd3d) | **fails**: `error: request_device: Parent device is lost` (clean error, exit code 1, no output file). vkd3d logs `spirv_compiler_get_descriptor_binding Could not find descriptor binding` just before. Says little about Direct3D 12 on Windows: both the D3D12 runtime and the HLSL compiler are Wine's |
| first use without a model folder (`tn.exe compress` with `TURBONACRITH_MODEL_DIR` unset) | downloads the three files over HTTPS into `C:\users\<user>\AppData\Local\turbonacrith\cache\models\smollm2-135m-93efa2f0`, SHA-256 verified; output identical to the other files; `tn.exe model verify` OK |
| folder archive made by `tn.exe`, extracted by Linux `tn`; and the reverse | both trees equal the source (`diff -r`). The two archives differ in size (972 B / 1,012 B) because one stores Windows attributes and the other Unix modes; block payloads and the BLAKE3 of the content are the same. A read-only file comes out writable on the other system, an executable bit is lost on the way through Windows |
| `turbonacrith-gui.exe` on the virtual display | window draws; Add files opens Wine's file dialog through `rfd` and the typed path is added; device list shows the three graphics devices and the CPU; Compress on "CPU — 16 threads": calibration, estimate, Start, Done. The 594 B result decodes with Linux `tn` to the input (10 B larger than the CLI's file: creator string "TurboNacrith 0.1.0" against "tn 0.1.0") |

What this establishes: the Windows build of the integer engine (scalar and AVX2), the
tokenizer, the range coder, Brotli and the container writer produce the same bytes as the
Linux build, and the WGSL kernels run unchanged through wgpu's Vulkan backend as built for
Windows. Wine runs the real PE code on the host CPU and passes Vulkan calls to the host
driver, so the compiled code is tested; Windows itself (kernel, file system, drivers) is not.

## Only testable on real Windows

- **DirectX 12 path**: wgpu's Dx12 backend with Microsoft's runtime and FXC
  (`d3dcompiler_47.dll`): shader translation naga -> HLSL -> FXC for every kernel, compile
  times, and above all bit-identity of the results (`tn check`, `tn golden check`).
  `tn-gpu` asks for `Backends::PRIMARY`, so a card appears twice (Vulkan and Dx12); which
  one "auto" takes, and whether Dx12 should be offered at all before it passes the golden
  check, needs deciding there.
- **Real GPU drivers**: NVIDIA, AMD and Intel Windows drivers (Vulkan and Dx12), laptops
  with two adapters, driver timeouts (TDR, 2 s by default) on long compute dispatches,
  out-of-memory behaviour.
- **Native file dialogs** (`rfd` uses IFileOpenDialog; under Wine it is Wine's
  implementation), folder picker, save dialogs.
- **Drag and drop** onto the window; starting the GUI with file arguments from Explorer.
- **Model download into `%LOCALAPPDATA%`** on Windows: proxy settings, antivirus scanning
  the 269 MB file, the rename at the end of the download while a scanner holds the file.
  The TLS roots are compiled in (`webpki-roots`), not read from the Windows certificate
  store: a network that re-signs HTTPS with its own root would refuse the download.
- **Windows attributes in archives**: read-only, hidden, system, archive bits read through
  `MetadataExt::file_attributes` and read-only set back on extraction; reparse points,
  junctions and symbolic links (creating links needs a privilege; links are skipped on
  Windows today); names that Windows refuses (`CON`, trailing dots, `:`), case-insensitive
  collisions inside an archive made on Linux.
- **SmartScreen / unsigned executables**: both files are unsigned; expect the "Windows
  protected your PC" dialog and possible antivirus false positives.
- **Long paths** (> 260 characters): the executables have no manifest, so no
  `longPathAware`; `std::fs` adds the `\\?\` prefix for absolute paths in most calls, but
  this needs a test. Also UNC paths and non-ASCII user names.
- High-DPI scaling, dark mode, window icon (there is none), taskbar behaviour, the console
  window when `tn.exe` is double-clicked.
- Speed. Nothing was timed here.

## Finding where a GPU device stops (DirectX 12 in particular)

First real Windows result (Intel Iris Plus, integrated): the Vulkan entry works and its files
are byte-identical to Linux; the DirectX 12 entry of the same chip stays at "measuring this
device" with no error. To see the stage at which it stops, run `tn.exe` in a terminal:

    set TN_BACKENDS=dx12
    tn.exe devices --speed --verbose

- `TN_BACKENDS` (comma list of `vulkan`, `dx12`, `metal`, `gl`) restricts the graphics APIs
  whose adapters are listed (default: Vulkan, Metal, DirectX 12). This renumbers `gpu#<n>`.
- `--verbose` (or `TN_GPU_VERBOSE=1` for the GUI) prints each stage to stderr with the
  elapsed time: instance, adapter enumeration, the adapter chosen, device creation, each
  kernel (WGSL check, then pipeline creation; on DirectX 12 the HLSL compiler runs inside
  pipeline creation), buffers, and the first forward pass per batch size. The last line
  printed shows where the device stopped.
- HLSL compiler: our x86_64-pc-windows-gnu build has no `static-dxc`: wgpu 31 pulls in
  `mach-dxcompiler-rs` only for `target_env = "msvc"`. wgpu's default (`Auto`) therefore
  loads `dxcompiler.dll` if Windows finds it (the exe's folder first), and otherwise uses FXC
  (`d3dcompiler_47.dll`). FXC is known to be very slow on large compute shaders with loops.
  To compare the compilers without rebuilding (`WGPU_DX12_COMPILER` and `WGPU_DEBUG` are read
  by wgpu):
  - `set WGPU_DX12_COMPILER=fxc`: force FXC;
  - `set WGPU_DX12_COMPILER=dxc` with `dxcompiler.dll` (DXC release 1.8.2502 or newer, x64)
    placed next to `tn.exe`: use DXC;
  - `set WGPU_DEBUG=1` with FXC: wgpu passes `D3DCOMPILE_SKIP_OPTIMIZATION`, which shows
    whether FXC's optimizer is the slow part. The integer results must not change; check
    with `tn.exe golden check` before trusting such a device.
- Wine is no substitute here. With vkd3d, `request_device` already fails while wgpu compiles
  one of its own internal shaders ("Parent device is lost"), before any of ours.

## What a native MSVC build in GitHub Actions would add

- A `windows-latest` runner builds `x86_64-pc-windows-msvc` and **runs the test suite on
  real Windows** (`cargo test` for tn-codec, tn-cpu, tn-runtime; the GUI's kittest tests):
  the CPU golden check and the archive tests would then run on NTFS with the Windows
  kernel on every push. Runners have no GPU: wgpu finds only WARP ("Microsoft Basic Render
  Driver", Dx12 in software), which is still a real FXC + D3D12 run of the kernels and
  would answer the bit-identity question for the Dx12 path, slowly.
- The MSVC target is the one Windows users and tools expect: PDB debug information, the
  UCRT instead of the old `msvcrt.dll`, no MinGW runtime; `aws-lc-sys` then needs NASM
  (or its prebuilt-NASM option) and CMake on the runner.
- An embedded manifest and resources (icon, version information, `longPathAware`, DPI
  awareness) through a build script, and code signing if a certificate is available
  (removes the SmartScreen warning once the certificate has reputation).
- Release artefacts built on a clean machine from a tag, with hashes, for x64 and
  `aarch64-pc-windows-msvc`.
- A cross-OS byte-identity job: compress the same corpus on the Linux, Windows and macOS
  runners and compare the `.tnc` hashes.
