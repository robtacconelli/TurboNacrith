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
  - `backend/real.rs`: the real thing over `tn-codec` + `tn-runtime`, with no settings of
    its own beyond the stream count: a file made by the window has the same bytes as one
    made by the command-line tool (checked in `tests/real_e2e.rs`).
    `backend/mock.rs`: a simulation with the same behaviour (phases, progress, cancel,
    errors, stand-in output files) for `--demo`, tests and screenshots.
  - `worker.rs`: one worker thread owns the backend; commands in, events out. Folders
    added to the list and `.tnc` files are read on short-lived threads, so a big folder
    or a slow disk never freezes the window (the row says "Looking…"; Compress or Extract
    chosen meanwhile goes on by itself when the look is over).
  - `jobs.rs`: queue and state machine (waiting, running, done, failed, cancelled), one job
    at a time. `estimate.rs`: speed, time left, time estimate before the start, learning
    from finished jobs. `files.rs`: what a list entry is (text / other data / mixed /
    folder / `.tnc`, measured by `tn_codec::files::probe`, no extension lists), output
    names, never-overwrite names. `errors.rs`: every failure as title + what happened +
    what to do, chosen by the error's type (`tn_runtime::error_kind`), never by its text. `config.rs`: settings file.
  - `app.rs`: everything a button does, without drawing. `ui/`: drawing only.
- **Words**: the main view says KB per second, time left, "smart text compression" and
  "standard compression". Tokens per second, engine and stream details appear only with
  "Show technical details". Tooltips carry the technical names (neural, Brotli).
- **Honesty about time**: the first Compress on a device loads the model and measures the
  device (`tn_runtime::benchmark`: one compression batch and a few decoding steps at 1, 8
  and 32 streams); the confirmation then says "This will take about 4 minutes" with the
  device's speed in plain words and the comparison with zip. Small inputs show a range,
  and so does extraction until one real extraction has been timed on the device ("20 to
  40 seconds"). The first extraction estimate comes from the measured compression rate
  and the engine's decode table on the CPU, and from the measured decoding step times on
  a graphics card (`estimate::steps_usable` says why: on the CPU the step times gave 0.35,
  4.0, 1.5 and 5.8 times the real time in the four comparisons made, on a busy machine,
  while the table gave 0.81, 0.97, 0.62 and 1.5 times). Real speeds of finished jobs replace the measurement
  (per device and graphics API, kept in the settings file).
- **Devices**: one entry per card and graphics API ("NVIDIA GeForce RTX 5060 — Vulkan",
  "… — DirectX 12"). "Automatic" takes the best card through Vulkan when it is offered
  that way (DirectX 12 is not verified yet and is used only when chosen or when it is all
  there is). When a card's memory is short the runtime steps fewer streams together; the
  job card then says "Running with fewer streams at a time (8 instead of 32) … A little
  slower, same result."
- **Keyboard**: Enter presses a dialog's highlighted button (Start, Keep both, Close,
  Done, OK); Escape or a click outside closes the dialog without doing anything.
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
| `14-archive-progress` | an archive job: "File 1 of 5: Moby Dick.txt", and the note shown when the card steps fewer streams than asked |
| `15-devices-two-backends` | the device list of a machine that offers each card through Vulkan and DirectX 12 |
| `real-window/y*.png` | the real binary under Xvfb on the CPU engine: start, device list, confirmation, archive made, extract confirmation, after Escape, extracting ("File 2 of 4: Letters/a.txt"), done |

## Real and simulated

Real (`RealBackend`): device list (`tn_runtime::devices`), model status and download with
progress (`LocalProvider::set_progress`), compress and extract of single files and of
archives (`files::compress_paths_with`, `decompress_file`, `extract_archive`), the
double-check pass before a new file is kept (`WriteOptions::verify`), progress, phase,
current file, time split and cancel from `tn_codec::Progress`, `.tnc` information without
the model (`inspect_file`, `read_ends`), the device measurement (`tn_runtime::benchmark`),
graphics memory held by the engine (`EngineInfo::device_bytes`), what a list entry holds
(`files::probe`), errors by type (`tn_runtime::error_kind`).

Still a wrapper of the GUI's own: `Tap` in `backend/real.rs` stands between the pipeline
and the provider to see each engine as it is handed out (its device memory, and whether it
steps fewer streams than asked); `RealBackend::guarded` keeps a panic in the libraries
from taking the window down (out-of-memory and lost devices no longer panic: they arrive
as `GpuError` and get their own explanation).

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

- `--lib`: 44 unit tests (job state machine, estimate and time-left maths, config, file
  kinds and names through `probe`, error explanations by type, devices and backends).
- `--test flow`: 5 click-through tests in the drawn window on the simulated backend
  (including the background folder look, Enter and Escape in dialogs).
- `--test real_e2e`: the app's logic on the real CPU engine with the real model: text
  file and folder archive compressed, compared byte for byte with what `tn-codec` writes
  on its own for the same input, listed, extracted, compared byte for byte; the current
  file reported during the archive job; a damaged file refused.
- `--test screens`: renders the 30 screenshots.

`scripts/xvfb-session.sh` runs the real binary on a local virtual X display (Xvfb and
xdotool unpacked without root under `/work/rust/xtools`) for clicks and
screenshots; `stop` ends it. (`do` gives the window the keyboard focus first: without a
window manager key presses go nowhere otherwise.)

## Not verified

- Windows and macOS builds; a release build; the native file dialogs; drag and drop in a
  real window (the code path is exercised only through `App::add_paths`).
- The DirectX 12 entries: the list, the labels and the Vulkan preference are tested with
  a made-up device list; no machine with two graphics APIs has run it.
- The "fewer streams" note with a real card (tested with the simulated backend; the real
  path reads `Engine::max_seqs` against the request).
- Which graphics adapter draws the window under Xvfb (the window appears and the engine
  lists the NVIDIA card; this round's real-window run used the CPU engine because the
  card was in use by a benchmark).
- A real model download and a real out-of-memory on the graphics card.

## Fonts

No font is bundled beyond egui's own (Ubuntu Light, 1,194 code points: Latin, Greek and
Cyrillic, checked with fontTools; no Arabic, Hebrew, CJK, Thai or Devanagari; plus its
symbol and emoji subsets). File names in other scripts show as boxes. A fallback with wide
coverage means CJK, and a CJK font is of the order of 10 to 20 MB (figure from memory, no
such font is on the build machine), which is not small; the small
candidates (DejaVu Sans, 0.76 MB on this machine) add Arabic, Hebrew, Armenian and Georgian
but not CJK. So nothing was bundled. The next step is to load one of the system's own
fonts as a fallback at start (no size cost); it needs a Windows and a macOS machine to
test, because a font file egui cannot parse stops the program.

## Later phases

- Picking single entries of an archive to extract.
- File association for `.tnc` and "Open with"; right-click "Compress with TurboNacrith"
  in Explorer / Finder / file managers.
- Installers, `.app` / MSIX / AppImage packaging, code signing and notarisation.
- Localisation (all strings are in `ui/` and `errors.rs`, `jobs.rs`, `files.rs`), system
  font fallback for non-Latin file names, screen-reader pass (AccessKit is enabled).
- System GPU utilisation and memory (NVML by `dlopen`, sysfs on Linux, no shelling out).
- Pause / resume, a queue that survives restarts, "shut down when done".
- Keyboard: full tab order, shortcuts for the toolbar.
