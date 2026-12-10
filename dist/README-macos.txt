TurboNacrith for macOS - PREVIEW
================================

What it is
  TurboNacrith compresses plain text about two to three times smaller than zip or 7z by
  letting a small language model (SmolLM2-135M, run with integer arithmetic only) predict
  the text (measured: alice29.txt, 152,089 bytes -> 18,257 bytes; gzip -9 54,191, xz -9e
  48,536).
  It is slow by design: kilobytes per second, not megabytes. Anything that is not text is
  stored with ordinary compression (Brotli).

  TurboNacrith.app      desktop app (a file manager: select files, Add / Extract)
  tn                    command-line program
  turbonacrith-gui      the desktop app's program, for starting it from a terminal

PREVIEW - please read
  * Files are written in .tnc format version 1, which is frozen: every later release
    will open them. Files made with the first preview (0.1.0-preview.1) are drafts
    (format version 0); they still open in this release but may not in later ones, and
    so may files made with --att16 or --adaptive-head. The program itself is a preview:
    keep your originals; do not use it as your only copy of anything.
  * macOS support is the least tested part of this preview: nobody has run it on a Mac
    yet. It was built and tested only on GitHub's macOS machines (see "What has been
    checked").
  * The programs are not notarized by Apple (they carry only an ad-hoc signature), so
    macOS refuses to open them at first ("Apple could not verify ... is free of malware"
    or "cannot be opened because the developer cannot be verified"). Either:
      - try to open TurboNacrith.app once, then open System Settings -> Privacy & Security,
        scroll down and click "Open Anyway" (on older macOS: Control-click the app, Open);
      - or, in Terminal, remove the download quarantine from the unpacked folder:
            xattr -dr com.apple.quarantine /path/to/the/unpacked/folder

Requirements
  macOS 11 or later. The arm64 package is for Apple Silicon (M1 and later), the x86_64
  package for Intel Macs. At least 1 GB of free memory (more for large files). The
  graphics processor is used through Metal; without it the program runs on the processor.

The model (about 270 MB) is downloaded on first use
  The first compression or extraction downloads the model from huggingface.co
  (HuggingFaceTB/SmolLM2-135M, pinned revision, SHA-256 checked) into
      ~/Library/Caches/turbonacrith/models/
  It needs an Internet connection once. To use a folder you already have (config.json,
  model.safetensors, tokenizer.json), set TURBONACRITH_MODEL_DIR or pass --model-dir.
  `tn model path`, `tn model download`, `tn model verify` show and manage it.

How to run
  Desktop app: open TurboNacrith.app (you can move it to Applications). Browse to your
  files, select them and press Add; it shows how long the job will take before it
  starts. A .tnc file opens like a folder; select it (or entries inside it) and press
  Extract.

  Command line (Terminal, in this folder):
      ./tn compress report.txt                  -> report.txt.tnc
      ./tn decompress report.txt.tnc -o report-copy.txt
      ./tn compress my-folder -o my-folder.tnc  (a folder becomes an archive)
      ./tn info report.txt.tnc
      ./tn devices                              what --device can be (auto | cpu | gpu:NAME)
      ./tn compress report.txt --device cpu
      ./tn --version
      ./tn --help

The same file on every machine
  A .tnc file is meant to be byte-for-byte the same whichever processor or graphics card
  made it, on macOS, Linux or Windows, and each opens the others' files. A folder archive
  also stores file times and permissions; `--no-meta` leaves them out so that the archive
  depends only on names and contents.

What has been checked (at this release)
  * On GitHub's Apple Silicon macOS machines, on the processor: the test suite, and the
    reference ("golden") files made on Linux decode and re-encode to the same bytes.
    These packages were compressed-and-checked there before upload.
  * The Metal graphics path: see the release notes for what the automated run on GitHub's
    (virtual) Mac showed. It has not been tried on a real Mac.
  * Apple processors have no hand-written vector kernels in this preview: the portable
    code runs there, slower than on a PC processor with AVX2, with the same results.

Known limits
  * Extracting is much slower than compressing, above all on a processor.
  * Windows attributes in archives made on Windows are not recreated on macOS.
  * No installer, no file association for .tnc, no Finder integration.
  * File names with characters outside the built-in font (CJK, emoji) show as boxes in
    the desktop app (the files themselves are handled correctly).

Source, documentation, problems: https://github.com/robtacconelli/TurboNacrith

License: Apache-2.0 (LICENSE, NOTICE). The licenses of the third-party Rust crates built
into these programs are in THIRD-PARTY-LICENSES.
