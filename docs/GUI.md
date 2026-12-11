# TurboNacrith desktop app

A file manager that compresses, in the manner of 7-Zip File Manager or WinRAR. You browse
your folders, select files, and press Add (compress), Extract, Test, Info or Delete. A
`.tnc` file opens like a folder. Before anything starts you see how long it will take;
while it runs you can watch it and cancel it.
Crate `crates/tn-gui`, binary `turbonacrith-gui`: one executable, no web runtime.

Screenshots: `docs/screenshots/*.png` are drawn without a display from the test suite, in
light and dark (`scripts/gui-test.sh --test screens`). The folder shown as `/home/anna` is a
test folder; nothing is really compressed (demo backend).

## The window

- **Menu bar**: File, Commands, Edit, View, Go, Tools, Help. Every command is also in the
  toolbar or the context menu.
- **Toolbar**: Add, Extract, Test, Info, Delete; Settings and About at the right.
- **Navigation bar**:
  - Back, Forward and Up buttons.
  - An editable address bar: Enter goes there, Escape puts back the current place, Ctrl+L
    puts the keyboard in it.
  - Refresh.
  - A **Places** menu: Home, Desktop, Documents, Downloads and "Computer (/)". On Windows
    it has "This PC" (the drive list) and each drive instead of "Computer (/)".
  - On Windows, Up from a drive root leads to the drive list.
- **The list**: one virtualised details table (`egui_extras::TableBuilder::rows`).
  - Columns: Name, Size, Type, Modified (local time). Click a column title to sort by it;
    click again to reverse the order. Folders always come first. Names sort naturally
    (`file2` before `file10`).
  - Selection: Ctrl-click, Shift-click, Ctrl+A, Escape to clear.
  - Keys:
    - arrows, PageUp/PageDown and Home/End move;
    - Shift extends the selection; Ctrl moves the cursor without selecting, and
      Ctrl+Space toggles the item under it;
    - Enter opens; Backspace or Alt+Up goes up; Alt+Left/Right go back and forward;
    - Delete deletes; F2 renames; F5 refreshes; Ctrl+Shift+N makes a new folder;
      Ctrl+Shift+C copies the path; Alt+Enter shows Properties;
    - typing the first letters of a name jumps to it.
  - 50,000 rows stay smooth: only the visible rows are laid out (checked by
    `flow::fifty_thousand_rows_draw_quickly` in the test harness with software rendering;
    any frame time from it is [INDICATIVE]).
  - Folders are read on a background thread, so a slow disk never freezes the window.
- **Context menu**, on a row:
  - Open: enters a folder, browses inside a `.tnc`, or hands any other file to its default
    program.
  - Open with default program (for a `.tnc` too).
  - Extract here, Extract to…, Test (for `.tnc` files).
  - Compress…, Info/Properties, Show in file manager, Copy path, Rename…, Delete….
  - On the empty space below the rows: New folder…, Refresh, Select all, Show in file
    manager, Copy path.
- **Status bar**: "3 of 21 selected, 1.2 MB", or "21 items, 4.5 MB" when nothing is
  selected; the last message; demo-mode and job indicators.
- **Device panel** (right; View › Device panel hides it), as before:
  - the device and the API it runs through;
  - while a job runs: the current speed, streams, graphics memory, where the time goes,
    and a sparkline;
  - the device's measured speed.
- **Progress panel** (bottom; only shown while there are jobs):
  - one card per job, with Cancel, the progress bar, bytes, speed, time so far, time left
    and the file being processed;
  - finished cards say "Compressed to 12% of its size (from 121.5 KB to 14.1 KB) in 0:26".
- **Hidden files**: names starting with a dot on Unix; the hidden or system attribute on
  Windows. Off by default; switch them on with View › Show hidden files or in Settings.
- **Links** are shown as links (with their target in a tooltip). Opening one goes to its
  target. A listing never follows links into subfolders, so there are no loops.
- **Odd names**: names that are not valid UTF-8 are shown with replacement characters, but
  every operation uses the real path. A folder that cannot be read gets a plain-words
  message, and the list stays where it was.
- **Drag and drop**: dropping one `.tnc` file browses it. Dropping anything else opens
  "Add to archive" for what was dropped.
- **Command line**: `turbonacrith-gui <path>` starts in that folder, inside that `.tnc`,
  or in the folder of that file with the file selected. Without a path it starts in the
  last folder shown, else in the home folder. `--demo` uses the simulated backend.

## Inside a `.tnc` file

- **Listing.** Opening a `.tnc` reads only its header, block list and file table
  (`inspect_file(path, false)`). Nothing is decoded and no model is loaded.
- **Address and Up.** The address shows `…/notes.tnc/Letters/2019`, and Up leaves the
  archive one level at a time.
- **Folders.** Folders inside show the summed size of what they hold. Folders that are
  only implied by paths are shown too.
- **Single-file `.tnc`.** It shows its one file, named after the `.tnc` without the
  extension (the header stores no name).
- **Archive facts.** A strip above the list gives the number of files, original size →
  compressed size (ratio), the stream count, the model, and "damaged" if the structure
  says so. It also has buttons for Extract all / Extract selected…, Test and Info.
  - No per-entry packed size is shown: the content is one stream cut into 4 MiB blocks, so
    one file has no size of its own in the `.tnc`.
- **Opening a file inside** ("Open (extract and view)") extracts that one entry to a
  temporary folder, as a job with progress, then hands it to its default program. The
  temporary folder is removed when the app ends.
- **Extract.** Extract with entries selected extracts only those entries, and only the
  blocks that hold them are decoded (`tn_codec::extract_archive_selected`). With nothing
  selected it extracts everything.

## Dialogs

- **Add to archive.**
  - The items, with their size and whether they are text.
  - "One `.tnc` file for everything" or "One `.tnc` file per item".
  - Archive name (`.tnc` is added if missing), Save in (editable, with Browse…; a relative
    path counts from the first item's folder).
  - Device: Automatic or each device with its API.
  - Streams, with the trade-off explained in words with the numbers; the default is
    `tn_codec::RECOMMENDED_STREAMS`.
  - Double-check (verify), and Store modification dates and permissions (`no_metadata`
    when off).
  - "If the archive exists": Ask me first / Keep both / Replace / Skip.
  - The "will not get smaller" warning for already-compressed data, and the time estimate.
    The estimate stays visible below the scrolling options.
- **Extraction path and options.**
  - Destination: editable, with Browse… and a Recent menu (the last 10 destinations are
    remembered). The default is the archive's folder.
  - "Into a new folder named after the archive": on by default when the archive holds
    more than one thing at its top level.
  - "If a file exists": Ask me first / Keep both / Replace / Skip.
  - "Open the destination when finished".
  - Scope: "Only …" with "Extract everything instead" when entries were chosen.
  - Device and time estimate.
- **Test.** Decodes everything and checks it against the checksums. Nothing is written
  (`tn_codec::test_file`). The result is "Tested: complete and undamaged", or an error
  that names the damaged block.
- **Never overwrite silently.**
  - With "Ask me first", Start first works out everything that is in the way: the output
    files, and for archives every chosen entry against the disk. If anything is, it lists
    them and offers Keep both, Skip, Replace, Back and Cancel.
  - Keep both writes `book (2).txt` (the codec's `ExtractOptions::rename_existing`, or
    `files::unique_path` for single files and new archives).
  - Skip extracts only the entries that are not in the way.
  - Replace overwrites, but only once the new file is complete (`.part` then rename).
- **Delete.**
  - "Move 3 items to the Trash?". The trash is the `trash` crate, called on a background
    thread.
  - If the trash cannot be used, the app says why and asks a second time before deleting
    permanently. Nothing is deleted without that second answer.
- **Rename (F2) and New folder.** Names that are taken, empty or invalid are refused in
  the dialog. A change of case only is allowed.
- **Info and Properties.**
  - Info for a `.tnc` shows contents, condition, how it was made, and its checksums; every
    payload checksum is read. "File format" says "version 1 (frozen: every later release opens
    it)" or, for a draft file, "version 0 (draft: no compatibility promise)".
  - Properties for anything else shows its type, folder, size, date and link target.
- **Settings** add, compared with the previous version:
  - Show hidden files;
  - Show the device panel;
  - **Show experimental graphics backends** (see below).

## Devices, and a measurement that never returns

- **DirectX 12 entries.** These come from a real Windows PC with an Intel Iris Plus,
  where the DirectX 12 entry stayed at "measuring" for ever.
  - A DirectX 12 entry is hidden when the same card (matched by adapter name) is also
    listed through Vulkan.
  - DirectX 12 is shown only for cards without Vulkan, labelled "DirectX 12
    (experimental)". The Settings toggle "Show experimental graphics backends" (off by
    default) lists everything.
  - Automatic never picks an experimental entry: it takes a real card through Vulkan,
    else the CPU.
  - A saved choice that is now hidden falls back to Automatic, and the app says so.
  - Code: `device::is_experimental`, `hidden_by_default`, `shown_devices`, `menu_label`.
- **A card that fails the GPU self-test** (it computes wrong results; see DESIGN.md):
  - Chosen by hand, its measurement or job ends with "This graphics card cannot be used".
  - With Automatic, the CPU runs the measurement or job instead (`LocalProvider::set_cpu_fallback`),
    and its figures are stored as the CPU's.
  - Either way the card is dropped from the device list for the session, the app says why in
    a notice, and a saved choice of it becomes Automatic. The same happens when Automatic had
    to give up a card whose engine could not be created.
  - A card that passes before a job but fails the closing check after it ("This graphics card stopped working
    correctly"): chosen by hand, the job fails and no file is written; with Automatic the job is done again on
    the CPU (the live line then shows the CPU). Test:
    `real_e2e::real_gpu_that_goes_wrong_during_a_job_writes_nothing`.
  - Code: `RealBackend::after_run`, `CodecBackend::take_notices` / `take_devices_changed`,
    `Event::Notice`. Test: `real_e2e::real_wrong_gpu_is_refused_and_automatic_measures_the_cpu`
    (injected fault; needs the model and a GPU, a real one for the Automatic part).
- **The measuring box** (in the dialog and in the device panel):
  - It shows the elapsed time, a Cancel button and a "Use another device" menu.
  - After 60 s without any visible progress (phase, bytes, download) it says in plain
    words that the driver may be stuck. It suggests the Vulkan entry or the CPU.
  - The device panel shows no buttons while a dialog is open over it.
- **Cancel when the engine does not stop.** An engine creation blocked inside a driver
  cannot be interrupted:
  - Cancel first asks the measurement to stop. If the worker has not answered within 2 s,
    the app gives up on that worker thread (and the backend and provider inside it). It
    starts a fresh one from the same factory (`Worker::restart`) and asks for the device
    list again.
  - Whatever the old thread reports later is dropped.
  - No job starts while a stopped measurement is still letting go.
- **Exit while hung.** Closing the window does not wait for a measurement. It cancels jobs
  (waiting at most 15 s for a running one to remove its partial output), removes the view
  folder and saves the settings.
- **Test.** The mock backend has `hang_on` (a device whose measurement never returns and
  ignores Cancel). The test `flow::a_measurement_that_never_returns_does_not_trap_the_user`
  checks:
  - the stuck note appears after 60 s;
  - "Use another device" restarts the worker and measures the CPU;
  - a job then runs;
  - shutdown takes under 2 s while a second measurement hangs.

## Design

- **Toolkit**: egui / eframe 0.38, drawing through wgpu 31 (the same wgpu as `tn-gpu`).
  `egui-wgpu` and `egui_kittest` are vendored with a small patch (`vendor/README.md`).
- **Layers** (`crates/tn-gui/src`):
  - `location.rs`: places (`Drives`, `Dir`, `Archive{file, inner}`), Up, the address text,
    and address parsing. Parsing handles quotes, `file://` with percent decoding, `c:` →
    `C:\`, UNC paths, separators, `~`, relative paths, and archive-inner paths
    (`…/notes.tnc/sub`).
  - `browse.rs`: list rows. It covers folder listing (links not followed, hidden files,
    lossy names), archive listing from the file table, the drive list (GetLogicalDrives,
    GetDriveTypeW, GetDiskFreeSpaceExW), natural sort, and "folders first" sorting.
  - `explorer.rs`: the list state without drawing: the view order, selection, cursor and
    anchor, history, type-to-find and `scroll_to`.
  - `shell.rs`: the `Shell` trait (open, reveal, trash). `SystemShell` uses the `open`
    crate, `explorer /select,` on Windows, `open -R` on macOS, and the `trash` crate.
    `FakeShell` is for tests: it logs calls and moves files into the test tree's own
    "trash". Also here: `delete_permanently` and name checks.
  - `worker.rs`: a worker thread owns the backend, built by a reusable factory, and
    `restart` replaces it. Listings, `.tnc` reads, scans and trash calls run on
    short-lived threads, and their events survive a restart.
  - `app.rs`: everything a button does, without drawing. It holds:
    - `Plan` (the dialog's choices, with `dest_dir`, `named_output`, `extract_target`,
      `outputs`, `blocked`), `Exists` (the overwrite policies), and conflict detection;
    - the job specs, with `select`/`base`, `rename_existing` and `no_metadata`;
    - after a job: refresh the list and select the result, or open the destination.
  - `ui/`: drawing only. `mod.rs` holds the layout, the keyboard and the `Cmd` dispatch;
    `panels.rs` the bars, list, context menu, progress and device panels; `dialogs.rs` the
    dialogs.
  - Unchanged in role: `backend/` (real and mock), `jobs.rs`, `estimate.rs` (including
    main's time-estimate fix, `warm_device`), `errors.rs`, `config.rs`, `files.rs`.
- **The mock backend** stores the real bytes (packed with `tn_codec::blob`, with an xxh3
  checksum). Extraction in the click-through tests can therefore be compared byte for
  byte, and a damaged stand-in fails Test.

## Real and simulated

Real (`RealBackend`):
- compress, with `WriteOptions { overwrite, verify, no_metadata }`;
- extract: whole archives, selected entries (`extract_archive_selected`) and keep-both
  (`rename_existing`); single files, with the parent folder created;
- Test (`test_file`);
- listing (`inspect_file(path, false)`, falling back to `read_ends`), and Info
  (`inspect_file(path, true)`);
- the device measurement and model status, as before.

Library changes made for this (additive; the format and the numerics are unchanged):
- `tn_codec::extract_archive_selected` and `tn_codec::test_file`;
- `pipeline::decompress_blocks` (decodes a subset of blocks);
- `archive::select_entries`, `blocks_for`, `RangeFilter`, `free_name`;
- `ExtractOptions::rename_existing` and `ExtractReport::renamed`.

## Drawing the window, the log, and crashes at start

A Windows PC without a graphics card (only the Microsoft Basic Render Driver, "WARP") showed a
white window, and the app closed a few seconds later without any message. This section is what
was built so that this cannot happen silently, and so that such a PC gets a working window.

- **Two drawing modes.**
  - `gpu`: eframe with wgpu on Vulkan, Metal or DirectX 12 (OpenGL only when `gpu` is forced,
    see below). The adapter is chosen by `gfx::pick`: one that can present to the window;
    hardware before software; discrete, then integrated; Vulkan or Metal, then DirectX 12, then
    OpenGL.
  - `software`: the CPU draws the window and softbuffer copies it to the screen (GDI on
    Windows, X11 or Wayland shared memory on Linux, Core Graphics on macOS). No graphics API and no
    graphics driver are involved. It uses `egui_software_backend`, vendored and ported to egui 0.38
    (vendor/README.md). Not in this mode: screen-reader support (AccessKit).
- **The choice at start** (`start.rs`, `main.rs`):
  - `--renderer gpu|software`, or the environment variable `TURBONACRITH_RENDERER`, forces one.
  - Otherwise the app lists the graphics adapters first (`gfx::probe`, the same listing as
    `tn devices`; no device is created). The window is drawn in `gpu` mode only when a
    hardware adapter on **Vulkan, Metal or DirectX 12** exists. Otherwise in `software` mode,
    with the reason in the log: all adapters are software rasterisers (WARP, llvmpipe,
    lavapipe, SwiftShader), there are none, or the only hardware path is OpenGL (`drawing mode:
    software (only an OpenGL device can draw: ...)`).
  - **No OpenGL for the window unless forced.** wgpu's OpenGL backend on an old driver hung in
    the first frame and then panicked (the field case below). In automatic mode eframe's wgpu
    instance is created without the OpenGL backend, and a window that only a software adapter
    could draw is refused (the app then restarts in `software` mode, which does the same work
    without a driver). `--renderer gpu` allows both; `WGPU_BACKEND=gl` with it selects OpenGL.
    On Linux this means that a machine whose only hardware path is OpenGL (older Intel GPUs
    without Vulkan, Nouveau without Vulkan) gets `software` mode; llvmpipe and lavapipe were
    software already. Windows PCs whose graphics card has neither a DirectX 12 nor a Vulkan
    driver (Intel before Haswell, for example) get `software` mode too.
- **When the `gpu` window fails** (`rescue.rs`; only when its mode was chosen automatically):
  - it cannot be opened, a panic ends it, or it hangs while starting (below): the app starts
    itself again with `--renderer software`, which says why in the status bar for 40 s. The
    failed process then ends at once (`TerminateProcess` on Windows, `_exit` elsewhere): no
    destructors, no waiting for the new process. A panic of the UI thread does this from the
    panic hook, before anything is unwound, so nothing is torn down on a device that no longer
    responds. Failures before the start is confirmed (below) also make this build of the app
    use `software` mode from then on; failures after it (a lost device during a session) only
    restart, and a job that was running is stopped (its `.part` file stays).
  - **The start-up watchdog**: from the moment the `gpu` window opens until its start is
    confirmed, the window draws at least once a second, and a watchdog thread expects a new
    frame at least every 10 s. If none comes (and no file dialog or message box is open; time
    the machine spends asleep does not count), the window is taken as hung and the app restarts
    in `software` mode as above. It is off when `gpu` mode is forced, and with
    `TURBONACRITH_GUI_WATCHDOG=0`.
  - Once a fatal failure has been logged (a panic of the UI thread) the process has 8 s to
    unwind before the watchdog thread ends it; after the window has closed normally it has
    10 s. A message box that waits for the user is not cut short.
  - Panics elsewhere (in the app's own code after the start, or in `software` mode) end the app
    with a message box, as before.
- **The crash marker.** A crash inside a driver (an access violation) cannot be caught by the
  app. So at start the app writes `turbonacrith-gui.starting` in its settings folder, with the
  mode it tries. The file is removed when the window has been up for 10 s after its first
  presented frame (the start is then "confirmed"), or when the app ends normally. If the next
  start finds the file, that start died early: the mode is remembered in
  `turbonacrith-gui.avoid` (for this build of the app), the window is drawn in `software` mode,
  and the status bar says so for 40 s. A crash does not restart the app at once (the process
  may be damaged); the next start does the rest.
- **The log**: `turbonacrith-gui.log` in the settings folder (`%APPDATA%\turbonacrith\config` on
  Windows, `~/.config/turbonacrith` on Linux, `~/Library/Application Support/turbonacrith` on
  macOS, or `TURBONACRITH_CONFIG_DIR`).
  - The previous start's log is kept as `turbonacrith-gui.previous.log`.
  - It records: version and commit, the arguments, the CPU features, the adapters found, the
    drawing mode and why, the window created, the adapter and surface format, the first frame,
    the first frame presented, the start confirmed, and the end. Warnings and errors of eframe,
    egui-wgpu and wgpu are added.
  - A failure of the window says how far it got: `the window failed (gpu mode; 1 frame begun,
    none presented, start not yet confirmed): ...`.
  - A panic is written with the stack as `module+offset` return addresses
    (`turbonacrith-gui.exe+0x1a2b3c ...`). Release builds have no symbols; a build of the same
    commit with symbols (same toolchain, `CARGO_PROFILE_RELEASE_STRIP=none`) turns the offsets
    of `turbonacrith-gui` into function names: on Windows with WinDbg (`ln
    turbonacrith_gui+0x1a2b3b`), or for a MinGW build `x86_64-w64-mingw32-addr2line -f -C -e
    turbonacrith-gui.exe 0x<ImageBase + offset - 1>` (ImageBase from `objdump -p`, usually
    0x140000000); on Linux `addr2line -f -C -e turbonacrith-gui 0x<offset - 1>`. That the
    layout of a rebuilt binary matches the released one was not checked. Rust's own backtrace
    with names is added in debug builds and with `RUST_BACKTRACE=1` (resolving names can take
    seconds). On Windows an unhandled exception (an access violation, say) is written with its
    code, the module it happened in (for example `d3d10warp.dll+0x...`) and the stack; then the
    process ends at once with the exception's code.
  - Every line is written to the file at once. The log stops taking ordinary lines at 1 MiB.
  - `TURBONACRITH_GUI_LOG=debug` adds the libraries' debug messages.
- **Message boxes.** When the window cannot be opened, or a panic ends the app, a native message
  box says what happened and where the log is (MessageBoxW on Windows; `rfd` on macOS, and on
  Linux through `zenity` when it is installed, else the text goes to stderr and the log only).
  `TURBONACRITH_GUI_NO_DIALOGS=1` turns them off (the start tests use it).
- **The start test** (`.github/scripts/gui-start.ps1` on Windows, `gui-start.sh` elsewhere; in
  `ci.yml`, in `release.yml` on every package, and in `gui-start.yml`):
  - the app starts, presents a frame, and the frame is read back and has more than a few
    colours (`TURBONACRITH_GUI_CHECK=1` writes `drawn-frame check: ... drawn` to the log; in
    `software` mode the check is always made);
  - it is still running after 20 to 40 s;
  - it ends with exit code 0 when asked: on Windows by a close request to its window
    (`WM_CLOSE`), elsewhere by the hidden option `--exit-after <seconds>`.
  - **the restart** (`GUI_START_EXPECT=restart` / `-Expect restart`): the `gpu` window is
    made to fail with the hidden switch `TURBONACRITH_GUI_TEST_GPU_FAIL` (with it the automatic
    choice is `gpu` on any adapter, software ones included): `1` no adapter, `panic:<s>` a panic
    at the first frame after `s` seconds, `hang:<s>` the UI thread stops there, `lost:<s>` the
    window's wgpu device is destroyed there. The test checks that the first process logged the
    failure, started the `software` one, and was gone within 5 s of the failure with exit code
    0; that exactly one app process (on Linux: one app window, `xwininfo`) is left; and that it
    draws, tells the user why and ends cleanly. `ci.yml` and `release.yml` run `panic:3` (as on
    the PC with the old OpenGL driver: a first frame, then a panic) and `hang:3` on Windows,
    Linux and macOS.
  - `gui-start.yml` also crashes the app on purpose at its first frame
    (`TURBONACRITH_GUI_TEST_CRASH=1`, a write to address 0) and checks the crash note, the exit
    code 0xC0000005 and the next start in `software` mode with the notice; and it runs the
    restart with `1` (before drawing) and `lost:12` (after the start was confirmed).

What was observed (GitHub runners, 2026-12-10):
- Windows runner (only WARP, Windows build 10.0.26100, release-style build with the static DXC):
  the app before this change did not crash there. `--demo` and the normal start drew their
  window through DirectX 12 on WARP, stayed up for 40 s and closed with exit code 0. So the
  crash seen on the PC was not reproduced. What differs on that PC is not known; its CPU has no
  AVX2, the runner's has.
- With this change, on the same runner: the automatic choice is `software` and draws; `gpu`
  forced draws on WARP; the forced crash leaves the crash note and the marker, and the next
  start uses `software` and tells the user.
- macOS runner: `gpu` (Metal, "Apple Paravirtual device") and `software` both draw; a `gpu`
  window that fails before drawing (test variable) is followed by a `software` start.
- Linux runner (Ubuntu 22.04, Xvfb, Mesa lavapipe): the automatic choice is `software`; `gpu`
  forced draws on lavapipe. winit needs `libxkbcommon-x11` on X11 (without it the start panics,
  now with a log entry and a message).
- Time to draw a frame in `software` mode, 1180x760, from the log [INDICATIVE]: 2 to 10 ms on the
  runners and on the development machine, up to 28 ms for an early frame on the Linux runner.
- Not tried: a real PC without a graphics card, and a CPU without AVX2 or SSE4.1.

The field case of 0.2.0-preview.1 (2026-12-10; the log of both starts was sent): a Windows 11 PC
with an Intel HD Graphics 2500 (Ivy Bridge, a CPU with AVX but no AVX2) whose only graphics
driver is an OpenGL 4.0 driver from 2013; DirectX 12 had only WARP.
- What happened: the automatic choice was `gpu`, and the window was drawn through wgpu's
  OpenGL backend on the Intel adapter (the only hardware adapter that could present). The
  first frame began at 0.68 s and was never presented. At 3.07 s wgpu-core panicked in
  `Surface::take_presentation` ("wait_indefinitely() should never timeout"): it waits for the
  device before (re)configuring or dropping the surface, and the OpenGL backend caps that
  "indefinite" wait at `i32::MAX` ns (about 2.1 s) and reports a failed wait as a timeout
  (wgpu-hal 31, `gles/fence.rs`). So the GPU work of the first frame did not finish within
  2.1 s (or the wait failed). The unwinding then took until 7.39 s (probably `glFinish` in the
  queue's destructor; not verified), and the app started itself again in `software` mode,
  which worked.
- The white "(Not responding)" window that stayed next to the working one: the first process
  waited for the new one (`Command::status`) instead of ending, and on Windows winit destroys a
  window by a posted message that only a running event loop handles. The first window was
  therefore never destroyed and never answered Windows again until the user closed the new
  window. Now the first process ends right after starting the new one (and a panic restarts
  before anything is unwound).
- The cause is wgpu's OpenGL backend on that 2013 driver. It is avoided by not drawing the
  window through OpenGL at all (the rule above): that PC now starts in `software` mode
  directly. Not yet re-tested on that PC.
- The log line said "before its first frame" although a first frame had begun (it had not
  been presented); the stack was useless (`<unknown>` frames of a stripped build). Both are
  fixed (see "The log").

Tested here (Linux, Xvfb, Mesa lavapipe and llvmpipe; 2026-12-11), with the switch above: a
panic at 3 s, a hang at 3 s (restart at 13 s), no adapter, and a device destroyed at 3 s and at
12 s (after the start was confirmed: egui-wgpu then panics with "Failed to create staging
buffer", which counts as a graphics failure): each time the first process was gone 0.03 to 0.16
s after the failure it logged, one window was left, and the `software` window drew and ended
normally. `--renderer gpu` with `WGPU_BACKEND=gl` drew through OpenGL (llvmpipe).

Compute on a software adapter: the app's device list and automatic choice do not use a software
adapter; the user can still pick one by hand. On the Windows runner the release build (static
DXC) refuses WARP with a clean error ("DXC compile error: Internal Compiler error" in pipeline
`att_score`, device "not usable"); no crash. Builds with FXC crashed there at the first forward
pass (earlier CI runs). A measurement in a separate process, which would contain such a crash,
is not built.

## Running it

```
cargo build -p tn-gui --release
turbonacrith-gui [PATH]           # the app, starting in PATH (folder, .tnc or file)
turbonacrith-gui --demo [PATH]    # simulated compression, no model needed
turbonacrith-gui --renderer software   # the CPU draws the window (see above); or gpu
```

- **Linux**: X11 or Wayland, Vulkan. File dialogs use the desktop portal (`rfd`).
- **Windows**: native build with the MSVC toolchain (`cargo build --release -p tn-gui`), or
  cross-compiled on Linux with `scripts/build-windows.sh -p tn-gui` (docs/WINDOWS_BUILD.md).
  It has run on one real Windows PC (Intel Iris Plus, Vulkan) and under Wine.
- Settings live in `gui.json` in the platform's config folder (`TURBONACRITH_CONFIG_DIR`
  overrides it). New fields: `show_hidden`, `show_experimental_backends`, `last_folder`,
  `recent_destinations`, `sort`, `sort_ascending`, `show_device_panel`, `store_metadata`.

## Shell integration (not built)

What it would need:
- **Windows**:
  - a ProgID `TurboNacrith.tnc` under `HKCU\Software\Classes` with
    `shell\open\command = "…\turbonacrith-gui.exe" "%1"`, an icon, and `.tnc` →
    ProgID;
  - context-menu verbs under `*\shell` and `Directory\shell`, such as "Compress with
    TurboNacrith" running `turbonacrith-gui.exe --add "%1"` (an `--add` flag that opens
    the dialog does not exist yet). Several selected files would need a single-instance
    handoff (named pipe) or `MultiSelectModel=Player`;
  - Windows 11's top-level menu needs an `IExplorerCommand` COM server in a sparse MSIX
    package;
  - installer: MSIX or Inno Setup.
- **Linux**:
  - a `.desktop` file with `MimeType=application/x-turbonacrith;`, and a shared-mime-info
    XML matching the magic bytes and the `*.tnc` glob;
  - service menus: Nautilus scripts or Python extensions, Dolphin `ServiceMenus/*.desktop`,
    Thunar custom actions.
- **macOS**: an `.app` bundle with `CFBundleDocumentTypes`/`UTExportedTypeDeclarations`
  for `.tnc`, and a Finder Quick Action or Share extension; signing and notarisation.

## Tests

`scripts/gui-test.sh` needs no display: `egui_kittest` draws through the software Vulkan
driver.

- `--lib`: 84 unit tests. They cover address parsing (Unix and Windows forms, archive
  insides), places and Up, listing (links, hidden, non-UTF-8), archive listing, natural
  order and sorting, selection, cursor, history, type-to-find (including 50,000 rows),
  destination names and plan outputs, device filtering, config, jobs, estimates, errors
  and the shell.
- `--test flow`: 9 click-through tests in the drawn window, on temporary trees with the
  simulated backend:
  - browse → select → Add → job → the new `.tnc` appears selected → Enter opens it → into
    a folder → select two entries → Extract → Browse… → the files exist with the right
    bytes, nothing else is written, and the destination is remembered;
  - the conflict flows: Keep both, Skip, Replace;
  - delete to the fake trash, then trash unavailable → second question → permanent delete;
  - rename and new folder;
  - keys, type-to-find, hidden files, header sort, address bar, back and forward;
  - viewing a file inside an archive, Test of a good and a damaged file, temporary files
    removed at exit;
  - drag and drop (as `App::drop_paths`);
  - cancel;
  - the hung measurement;
  - 50,000 rows.
- `--test real_e2e`: the app's logic on the real CPU engine with the real model:
  - a text file and a folder archive are compressed, and compared byte for byte with what
    `tn-codec` writes alone;
  - they are extracted and compared;
  - inside the archive, one entry is browsed to and extracted, and it is the only file
    written;
  - Test passes;
  - a damaged file fails with a plain-words "damaged" error.
- `--test screens`: renders the screenshots below.

- `--lib` also covers the start logic: the choice of the drawing mode (including OpenGL-only
  and software-only adapter sets), the crash marker and the modes to avoid, the frame
  bookkeeping (`start.rs`), the adapter choice and the window's backends (`gfx.rs`), the test
  switch and which panics count as graphics failures (`rescue.rs`), the log (rotation,
  filter, UTC time; `diag.rs`) and the drawn-frame check (`window.rs`).
- The start test of the real binary is `.github/scripts/gui-start.*` (see "Drawing the window").

`scripts/xvfb-session.sh` runs the real binary on Xvfb :99, driven with xdotool.
`scripts/wine-session.sh` runs the Windows build under Wine on :98.

## Screens

| File | What it shows |
|---|---|
| `01-explorer` | the main window: menu bar, toolbar, navigation bar, the list with a mixed selection, the device panel, the status bar |
| `02-menu` | the File menu |
| `03-context-menu` | right-click on a file |
| `04-add-to-archive` | "Add to archive" for two folders and a file |
| `05-inside-archive` | browsing `Old letters.tnc/Letters`, with the facts strip |
| `06-extract-dialog` | "Extraction path and options" for two chosen folders |
| `07-info` | Info of an archive |
| `08-already-exists` | the conflict list with Keep both / Skip / Replace / Back / Cancel |
| `09-delete` | "Move 2 items to the Trash?" |
| `10-settings` | Settings, with the hidden-files and experimental-backend toggles |
| `11-properties` | Properties of a photo |
| `12-error` | a damaged file explained |
| `13-hidden-files` | with hidden files shown |
| `14-compressing` | a running job: progress card, file 2 of 3, live speed, time split, sparkline |
| `15-finished` | a finished job: "Compressed to 12% of its size …"; the new file selected |
| `16-measuring-stuck` | a DirectX 12 measurement stuck for over a minute: elapsed time, plain words, Cancel / Use another device |
| `flow-*` | from the click-through tests (inside an archive, the extract dialog, conflict, delete, compressing, the stuck measurement, 50,000 rows) |

## Not verified

- The PC where the white window and the silent exit were seen: neither the cause there nor the
  `software` mode on it (see "Drawing the window").
- The PC with the Intel HD Graphics 2500 and its OpenGL 4.0 driver (the field case of
  0.2.0-preview.1): the new rule (`software` mode at once) and the immediate end of a failed
  window are tested on Linux and in the CI start tests, not on that PC. wgpu's OpenGL backend
  on Windows was not exercised here at all.
- The start-up watchdog on a slow machine: a start whose first frame takes more than 10 s
  (a very slow shader compilation, say) would be taken as hung and restarted in `software`
  mode.
- A real Windows machine (only Wine): the native dialogs, `explorer /select,`, the
  Recycle Bin through `trash`, hidden and system attributes on NTFS, long paths.
- The trash on any desktop: the tests use `FakeShell` only, so that no real file is ever
  moved. The real `trash` crate was not called on this machine.
- Drag and drop in a real window (only through `App::drop_paths`).
- macOS.
- Whether the measurement-hang fix helps on the Intel Iris Plus PC where the hang was seen. It is tested with the
  mock. The fix cannot make DirectX 12 work there; it lets the user leave it.

## Fonts

No font is bundled beyond egui's own (Ubuntu Light: Latin, Greek and Cyrillic). File names
in other scripts show as boxes in the app (the tests make a missing glyph a failure, which
is why the UI uses no arrow or triangle characters: the sort marks are painted).
