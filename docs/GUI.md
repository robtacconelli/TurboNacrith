# TurboNacrith desktop app (v0)

A 7-Zip-style window for people who do not use a terminal: put files in a list, press
Compress or Extract, see how long it will take before it starts, watch it, cancel it.
Crate `crates/tn-gui`, binary `turbonacrith-gui`, one executable, no web runtime.

Screenshots: `docs/screenshots/*.png` (drawn without a display from the test suite, light
and dark) and `docs/screenshots/real-window/` (the real binary on a virtual X display).

## Design

- **Toolkit**: egui / eframe 0.38 drawing through wgpu 31, the same wgpu as the engine
  (`tn-gpu`). egui 0.38 is published against wgpu 30, so `egui-wgpu` and `egui_kittest` are
  vendored with a five-line patch (`vendor/README.md`).
- **Layers** (`crates/tn-gui/src`):
  - `backend/mod.rs`: the adapter trait `CodecBackend` (`devices`, `calibrate`, `run`,
    `tools`) and the shared `Live` state a job writes and the window reads (phase, bytes,
    time split, device memory, cancel flag).
  - `backend/real.rs`: the real thing over `tn-codec` + `tn-runtime`.
    `backend/mock.rs`: a simulation with the same behaviour (phases, progress, cancel,
    errors, stand-in output files) for `--demo`, tests and screenshots.
  - `worker.rs`: one worker thread owns the backend; commands in, events out.
  - `jobs.rs`: queue and state machine (waiting, running, done, failed, cancelled), one job
    at a time. `estimate.rs`: speed, time left, time estimate before the start, learning
    from finished jobs. `files.rs`: what a list entry is (text / other data / mixed /
    folder / `.tnc`), output names, never-overwrite names. `errors.rs`: every failure as
    title + what happened + what to do. `config.rs`: settings file.
  - `app.rs`: everything a button does, without drawing. `ui/`: drawing only.
- **Words**: the main view says KB per second, time left, "smart text compression" and
  "standard compression". Tokens per second, engine and stream details appear only with
  "Show technical details". Tooltips carry the technical names (neural, Brotli).
- **Honesty about time**: the first Compress on a device loads the model and measures the
  device for about a second; the confirmation then says "This will take about 4 minutes"
  with the device's speed in plain words and the comparison with zip. Small inputs and
  the first extraction on a device show a range ("20 to 40 seconds"). Real speeds of
  finished jobs replace the measurement (per device, kept in the settings file).
- **Never overwrite silently**: an existing result opens "This file already exists" with
  Keep both (a new name such as `book (2).txt.tnc`, or a new folder for an archive),
  Replace, Cancel. Outputs are written as `<name>.part` and renamed when complete;
  Cancel and errors remove them.

## Screens

| File | What it shows |
|---|---|
| `01-empty` | empty list with the drop zone and the plain-words explanation |
| `02-files` | text files, a photo, a folder (one row) and a `.tnc` in the list |
| `03-confirm` | "Compress 2 files?" with the estimate and one file / one each |
| `04-compressing` | progress card, and the device panel: device in use, speed now, streams, graphics memory (estimate), where the time goes, speed sparkline |
| `05-finished` | finished cards; the results join the list |
| `06-error`, `07-error-details` | a failed job (graphics card out of memory) and its explanation |
| `08-settings` | streams, device, double-check, model folder, theme |
| `09-info` | double-click on a `.tnc`: sizes, model, numerics version, streams, checksums |
| `10-confirm-archive` | several items into one `.tnc`, with the "will not get smaller" warning for already-compressed data |
| `11-info-archive` | the file table of an archive |
| `12-already-exists` | the Keep both / Replace question |
| `13-confirm-extract` | extracting an archive: where it goes, time as a range |

## Real and simulated

Real (`RealBackend`): device list (`tn_runtime::devices`), model status and download with
progress (`model_store`), compress and extract of single files and of archives (folders,
several items), the double-check pass before a new file is kept, progress, phase, time
split and cancel from `tn_codec::Progress`, `.tnc` information without the model
(`inspect_file`, `read_ends`), the device measurement.

Estimated, not measured: "Graphics memory used" (computed from the model's shapes, as
`tn-gpu` allocates them). Extraction time before the first extraction on a device (from the
engine's published decode table).

Simulated only: the `--demo` mode and the test suite's backend. Not built: system-wide GPU
utilisation (`device::SystemGpuStats` is a trait with a no-op default; NVML and sysfs are
marked TODO, the row is hidden while nothing provides it).

What is still missing in the libraries is listed in `docs/GUI_API_REQUESTS.md`.

## Running it

```
cargo build -p tn-gui --release
turbonacrith-gui                  # the app
turbonacrith-gui --demo           # simulated compression, no model needed
turbonacrith-gui FILES...         # start with these files and folders in the list
```

- **Linux**: X11 or Wayland, Vulkan (or GL through wgpu). File dialogs use the desktop
  portal (`rfd`); drag and drop works where the compositor delivers it.
- **Windows**: `cargo build -p tn-gui --release` gives `turbonacrith-gui.exe`
  (DirectX 12 or Vulkan through wgpu, no console window in release builds).
- **macOS**: the same build gives a Metal app binary; bundling as `.app` is a later step.
- Only the Linux build has been made and run so far (see "Not verified").
- Settings: the platform's config folder (`directories` crate), file `gui.json`;
  `TURBONACRITH_CONFIG_DIR` overrides the folder. The model folder is the one from
  Settings, else `TURBONACRITH_MODEL_DIR`, else the runtime's cache with automatic
  download.

## Tests

`scripts/gui-test.sh` (no display needed; the window is drawn by the software Vulkan
driver through `egui_kittest`):

- `--lib`: 46 unit tests (job state machine, estimate and time-left maths, config, file
  kinds and names, error wording, devices, GPU memory estimate).
- `--test flow`: 5 click-through tests in the drawn window on the simulated backend.
- `--test real_e2e`: the app's logic on the real CPU engine with the real model: text
  file and folder archive compressed, listed, extracted, compared byte for byte; a
  damaged file refused.
- `--test screens`: renders the screenshots.

`scripts/xvfb-session.sh` runs the real binary on a local virtual X display (Xvfb and
xdotool unpacked without root under `/work/rust/xtools`) for clicks and
screenshots; `stop` ends it.

## Not verified

- Windows and macOS builds; a release build; the native file dialogs; drag and drop in a
  real window (the code path is exercised only through `App::add_paths`).
- Which graphics adapter draws the window under Xvfb (the window appears and the engine
  lists and uses the NVIDIA card; the process held 158 MiB on that card before any job).
- A real model download and a real out-of-memory on the graphics card.
- File names outside the built-in font (CJK, emoji) show as boxes.

## Later phases

- Per-file progress inside an archive, picking single entries to extract.
- File association for `.tnc` and "Open with"; right-click "Compress with TurboNacrith"
  in Explorer / Finder / file managers.
- Installers, `.app` / MSIX / AppImage packaging, code signing and notarisation.
- Localisation (all strings are in `ui/` and `errors.rs`, `jobs.rs`, `files.rs`), system
  font fallback for non-Latin file names, screen-reader pass (AccessKit is enabled).
- System GPU utilisation and memory (NVML by `dlopen`, sysfs on Linux, no shelling out).
- Pause / resume, a queue that survives restarts, "shut down when done".
- Keyboard: Enter / Escape defaults in dialogs, full tab order.
