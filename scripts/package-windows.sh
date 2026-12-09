#!/usr/bin/env bash
# Pack the Windows preview: dist/turbonacrith-windows-x64-PREVIEW.zip with tn.exe,
# turbonacrith-gui.exe (when built) and dist/README.txt. Prints sizes and SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
EXE_DIR=${TN_WIN_EXE_DIR:-${CARGO_TARGET_DIR:-target}/x86_64-pc-windows-gnu/release}
NAME=turbonacrith-windows-x64-PREVIEW
python3 - "$EXE_DIR" "dist/$NAME.zip" "$NAME" <<'PY'
import os, sys, zipfile
exe_dir, out, name = sys.argv[1:4]
files = [(os.path.join(exe_dir, 'tn.exe'), 'tn.exe'), (os.path.join(exe_dir, 'turbonacrith-gui.exe'), 'turbonacrith-gui.exe'), ('dist/README.txt', 'README.txt'), ('LICENSE', 'LICENSE.txt')]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for src, arc in files:
        if os.path.exists(src):
            z.write(src, f'{name}/{arc}')
        else:
            print(f'not packed (missing): {src}')
PY
( cd dist && sha256sum "$NAME.zip" >"$NAME.zip.sha256" )
ls -l "dist/$NAME.zip" "$EXE_DIR/tn.exe" "$EXE_DIR/turbonacrith-gui.exe" 2>/dev/null | awk '{print $5, $9}'
sha256sum "dist/$NAME.zip" "$EXE_DIR/tn.exe" "$EXE_DIR/turbonacrith-gui.exe" 2>/dev/null
