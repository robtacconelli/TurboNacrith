TurboNacrith for Linux (x86-64) - PREVIEW
=========================================

What it is
  TurboNacrith compresses plain text about two to three times smaller than zip or 7z by
  letting a small language model (SmolLM2-135M, run with integer arithmetic only) predict
  the text (measured: alice29.txt, 152,089 bytes -> 18,257 bytes; gzip -9 54,191, xz -9e
  48,536).
  It is slow by design: kilobytes per second, not megabytes. Anything that is not text is
  stored with ordinary compression (Brotli).

  tn                    command-line program
  turbonacrith-gui      desktop app (a file manager: select files, Add / Extract)

PREVIEW - please read
  * Files are written in .tnc format version 1, which is frozen: every later release
    will open them. Files made with the first preview (0.1.0-preview.1) are drafts
    (format version 0); they still open in this release but may not in later ones, and
    so may files made with --att16 or --adaptive-head. The program itself is a preview:
    keep your originals; do not use it as your only copy of anything.

Requirements
  x86-64 Linux with glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 or later and
  similar). At least 1 GB of free memory (more for large files). A graphics card with a
  Vulkan driver (Mesa for AMD and Intel, or the NVIDIA driver) makes it much faster;
  without one it runs on the processor (AVX2 is used when the processor has it). The
  desktop app needs X11 or Wayland.

The model (about 270 MB) is downloaded on first use
  The first compression or extraction downloads the model from huggingface.co
  (HuggingFaceTB/SmolLM2-135M, pinned revision, SHA-256 checked) into
      ~/.cache/turbonacrith/models/      ($XDG_CACHE_HOME when set)
  It needs an Internet connection once. To use a folder you already have (config.json,
  model.safetensors, tokenizer.json), set TURBONACRITH_MODEL_DIR or pass --model-dir.
  `tn model path`, `tn model download`, `tn model verify` show and manage it.

How to run
  Desktop app: ./turbonacrith-gui (or double-click it in a file manager). Browse to your
  files, select them and press Add; it shows how long the job will take before it
  starts. A .tnc file opens like a folder; select it (or entries inside it) and press
  Extract.

  Command line (in this folder, or copy tn to a folder on your PATH):
      ./tn compress report.txt                  -> report.txt.tnc
      ./tn decompress report.txt.tnc -o report-copy.txt
      ./tn compress my-folder -o my-folder.tnc  (a folder becomes an archive)
      ./tn info report.txt.tnc
      ./tn devices                              what --device can be (auto | cpu | gpu:NAME)
      ./tn compress report.txt --device cpu
      ./tn --version
      ./tn --help

The same file on every machine
  A .tnc file is byte-for-byte the same whichever processor or graphics card made it, on
  Linux, Windows or macOS, and each opens the others' files. A folder archive also stores
  file times and permissions; `--no-meta` leaves them out so that the archive depends
  only on names and contents.

What has been checked (at this release)
  * On the development machine: identical results on the processor (portable code and
    AVX2), an NVIDIA RTX 5060 (Vulkan) and Mesa's software Vulkan driver (lavapipe), for
    every check of the project's test set.
  * On GitHub's Ubuntu machines for every change: the test suite and the reference
    ("golden") files on the processor. These packages were compressed-and-checked there
    before upload.
  * Not tried yet: AMD graphics cards, Intel graphics on Linux, ARM processors.

Known limits
  * Extracting is much slower than compressing, above all on a processor; a graphics
    card is strongly recommended for anything beyond a few hundred kilobytes.
  * Windows attributes in archives made on Windows are not recreated on Linux.
  * No installer, no desktop entry, no file association for .tnc.
  * File names with characters outside the built-in font (CJK, emoji) show as boxes in
    the desktop app (the files themselves are handled correctly).

Source, documentation, problems: https://github.com/robtacconelli/TurboNacrith

License: Apache-2.0 (LICENSE, NOTICE). The licenses of the third-party Rust crates built
into these programs are in THIRD-PARTY-LICENSES.
