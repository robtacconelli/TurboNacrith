#!/usr/bin/env bash
# Pack the Windows build made on Linux (docs/WINDOWS_BUILD.md):
# dist/turbonacrith-windows-x64-PREVIEW.zip with tn.exe, turbonacrith-gui.exe (when built),
# README.txt (dist/README-windows.txt with CRLF line ends), LICENSE and NOTICE.
# Prints sizes and SHA-256. The release packages are made by .github/workflows/release.yml.
set -euo pipefail
cd "$(dirname "$0")/.."
EXE_DIR=${TN_WIN_EXE_DIR:-${CARGO_TARGET_DIR:-target}/x86_64-pc-windows-gnu/release}
NAME=turbonacrith-windows-x64-PREVIEW
python3 - "$EXE_DIR" "dist/$NAME.zip" "$NAME" <<'PY'
import os, sys, zipfile
exe_dir, out, name = sys.argv[1:4]
files = [(os.path.join(exe_dir, 'tn.exe'), 'tn.exe'), (os.path.join(exe_dir, 'turbonacrith-gui.exe'), 'turbonacrith-gui.exe'),
         ('dist/README-windows.txt', 'README.txt'), ('LICENSE', 'LICENSE.txt'), ('NOTICE', 'NOTICE.txt')]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for src, arc in files:
        if not os.path.exists(src):
            print(f'not packed (missing): {src}')
        elif arc.endswith('.txt'):
            text = open(src, 'rb').read().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
            z.writestr(f'{name}/{arc}', text)
        else:
            z.write(src, f'{name}/{arc}')
PY
( cd dist && sha256sum "$NAME.zip" >"$NAME.zip.sha256" )
ls -l "dist/$NAME.zip" "$EXE_DIR/tn.exe" "$EXE_DIR/turbonacrith-gui.exe" 2>/dev/null | awk '{print $5, $9}'
sha256sum "dist/$NAME.zip" "$EXE_DIR/tn.exe" "$EXE_DIR/turbonacrith-gui.exe" 2>/dev/null
