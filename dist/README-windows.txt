TurboNacrith for Windows (x86-64) - PREVIEW
===========================================

What it is
  TurboNacrith compresses plain text about two to three times smaller than zip or 7z by
  letting a small language model (SmolLM2-135M, run with integer arithmetic only) predict
  the text (measured: alice29.txt, 152,089 bytes -> 18,257 bytes; gzip -9 54,191, xz -9e
  48,536).
  It is slow by design: kilobytes per second, not megabytes. Anything that is not text is
  stored with ordinary compression (Brotli).

  tn.exe                command-line program
  turbonacrith-gui.exe  desktop app (a file manager: select files, Add / Extract)

PREVIEW - please read
  * Files are written in .tnc format version 1, which is frozen: every later release
    will open them. Files made with the first preview (0.1.0-preview.1) are drafts
    (format version 0); they still open in this release but may not in later ones, and
    so may files made with --att16 or --adaptive-head. The program itself is a preview:
    keep your originals; do not use it as your only copy of anything.
  * The programs are not signed. Windows SmartScreen will probably warn ("Windows
    protected your PC"): click "More info", then "Run anyway". Some antivirus products
    flag unsigned programs they have not seen before.

Requirements
  Windows 10 or 11, 64-bit (x86-64). No installer and no extra DLLs. At least 1 GB of
  free memory (more for large files). A graphics card with a Vulkan driver makes it much
  faster; without one it runs on the processor (AVX2 is used when the processor has it).

The model (about 270 MB) is downloaded on first use
  The first compression or extraction downloads the model from huggingface.co
  (HuggingFaceTB/SmolLM2-135M, pinned revision, SHA-256 checked) into
      %LOCALAPPDATA%\turbonacrith\cache\models\
  It needs an Internet connection once. To use a folder you already have (config.json,
  model.safetensors, tokenizer.json), set TURBONACRITH_MODEL_DIR or pass --model-dir.
  `tn model path`, `tn model download`, `tn model verify` show and manage it.

How to run
  Desktop app: double-click turbonacrith-gui.exe. Browse to your files, select them and
  press Add; it shows how long the job will take before it starts. A .tnc file opens like
  a folder; select it (or entries inside it) and press Extract.

  Command line (cmd or PowerShell, in this folder):
      tn compress report.txt                    -> report.txt.tnc
      tn decompress report.txt.tnc -o report-copy.txt
      tn compress my-folder -o my-folder.tnc    (a folder becomes an archive)
      tn info report.txt.tnc
      tn devices                                what --device can be (auto | cpu | gpu:NAME)
      tn compress report.txt --device cpu
      tn --version
      tn --help

The same file on every machine
  A .tnc file is byte-for-byte the same whichever processor or graphics card made it, on
  Windows, Linux or macOS, and each opens the others' files. A folder archive also stores
  file times and attributes; `--no-meta` leaves them out so that the archive depends only
  on names and contents.

What has been checked (at this release)
  * Files made on a real Windows PC (Intel Iris Plus graphics, through Vulkan) are
    byte-identical to the Linux files from the same input.
  * The test suite and the reference ("golden") files pass on the processor on GitHub's
    Windows machines for every change; these packages were compressed-and-checked there
    before upload.

Known limits
  * DirectX 12: on the one Intel chip tried, the DirectX 12 device never finished its
    speed measurement. These programs include Microsoft's newer DXC shader compiler,
    which may or may not change that; it has not been tried on that machine. The app
    lists a card under Vulkan when it has a Vulkan driver; if a graphics device hangs or
    gives an error, choose the processor (app: Device -> CPU; command line:
    --device cpu) and please report it.
  * Not tried yet: AMD graphics cards, Windows on ARM.
  * Extracting is much slower than compressing, above all on a processor; a graphics
    card is strongly recommended for anything beyond a few hundred kilobytes.
  * Unix permissions and symbolic links in archives made on Linux or macOS are not
    recreated on Windows; the Windows read-only attribute is not recreated elsewhere.
  * No installer, no file association for .tnc, no Explorer right-click entry.
  * File names with characters outside the built-in font (CJK, emoji) show as boxes in
    the desktop app (the files themselves are handled correctly).

Source, documentation, problems: https://github.com/robtacconelli/TurboNacrith

License: Apache-2.0 (LICENSE, NOTICE). The licenses of the third-party Rust crates built
into these programs are in THIRD-PARTY-LICENSES.
