TurboNacrith for Windows (x64) - PREVIEW build
==============================================

What it is
  TurboNacrith compresses text files far smaller than zip-style programs by letting a
  small language model (SmolLM2-135M, integer arithmetic only) predict the text. It is
  slow by design: kilobytes per second, not megabytes. Anything that is not text is
  stored with ordinary compression (Brotli).

  tn.exe                command-line program
  turbonacrith-gui.exe  desktop app (drag files in, Compress / Extract)

PREVIEW - please read
  * This build was cross-compiled on Linux (Rust target x86_64-pc-windows-gnu, MinGW-w64)
    and has so far been run ONLY under Wine 10 on Linux. It has NOT been run on a real
    Windows machine yet.
  * The .tnc file format is a draft (format version 0, numerics-1-draft). Files made with
    this preview may not open with later versions. Do not use it as your only copy of
    anything.
  * The programs are not signed. Windows SmartScreen will probably warn ("Windows
    protected your PC"): More info -> Run anyway. Some antivirus products flag unsigned
    programs they have not seen before.

Requirements
  Windows 10 or 11, 64-bit (x86-64). No installer and no extra DLLs: each .exe is a
  single file. At least 1 GB of free memory (more for large files). A graphics card
  with a Vulkan or DirectX 12 driver makes it much faster; without one it runs on the
  processor (AVX2 is used when the processor has it).

The model (about 270 MB) is downloaded on first use
  The first compression or extraction downloads the model from huggingface.co
  (HuggingFaceTB/SmolLM2-135M, pinned revision, SHA-256 checked) into
      %LOCALAPPDATA%\turbonacrith\cache\models\
  It needs an Internet connection once. To use a folder you already have (config.json,
  model.safetensors, tokenizer.json), set TURBONACRITH_MODEL_DIR or pass --model-dir.
  `tn model path`, `tn model download`, `tn model verify` show and manage it.

How to run
  Desktop app: double-click turbonacrith-gui.exe. Add files or folders, press Compress;
  it shows how long the job will take before it starts. To get a file back, add the
  .tnc file and press Extract.

  Command line (cmd or PowerShell, in this folder):
      tn compress report.txt                 -> report.txt.tnc
      tn decompress report.txt.tnc -o report-copy.txt
      tn compress my-folder -o my-folder.tnc    (a folder becomes an archive)
      tn info report.txt.tnc
      tn devices                             what --device can be (auto | cpu | gpu:NAME)
      tn compress report.txt --device cpu
      tn --help

Files are the same as on Linux
  A .tnc file made here is byte-for-byte the file the Linux build makes from the same
  input with the same settings, whether the processor or a graphics card did the work,
  and each build opens the other's files. (Checked under Wine: see "Tested".) A folder
  archive made on Windows differs from one made on Linux only in the stored file
  attributes; the compressed content is identical.

Tested (under Wine 10 on Linux only)
  * tn.exe: help, info, devices, model download into %LOCALAPPDATA%, compress and
    decompress on the processor and on an NVIDIA card through Vulkan, the nine reference
    ("golden") files, folder archives in both directions between Linux and Windows.
  * turbonacrith-gui.exe: the window draws; Add files (file dialog), device choice,
    Compress on the processor; the result opened with the Linux build.

Known limits / not tested
  * Nothing has been tried on real Windows: DirectX 12, real graphics drivers (NVIDIA,
    AMD, Intel), drag and drop, the Windows file dialogs, high-DPI screens, paths longer
    than 260 characters, antivirus interference.
  * Under Wine the DirectX 12 device failed to start ("Parent device is lost"); Wine's
    DirectX 12 is an emulation, so this says little about real Windows. If a graphics
    device gives an error, choose the processor (GUI: Device -> CPU; command line:
    --device cpu) and please report it.
  * Extracting is much slower than compressing, above all on a processor; a graphics
    card is strongly recommended for anything beyond a few hundred kilobytes. No
    speeds were measured for this preview.
  * Unix permissions and symbolic links in archives made on Linux are not recreated on
    Windows; the Windows read-only attribute is not recreated on Linux.
  * No installer, no file association for .tnc, no Explorer right-click entry.
  * File names with characters outside the built-in font (CJK, emoji) show as boxes in
    the desktop app (the files themselves are handled correctly).

License: Apache-2.0 (declared in the source tree; third-party notices are not bundled
in this preview).
