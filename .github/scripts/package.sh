#!/usr/bin/env bash
# Make one release package from a finished build (called by .github/workflows/release.yml).
#   package.sh <os: linux|windows|macos> <target triple> <package name> <out dir>
# Expects THIRD-PARTY-LICENSES in the repository root. Writes <out>/<name>.tar.gz or .zip
# and <out>/<name>.<ext>.sha256.
set -euo pipefail
OS=$1 TARGET=$2 NAME=$3 OUT=$4
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=$ROOT/target/$TARGET/release
STAGE=$(mktemp -d)/$NAME
mkdir -p "$STAGE" "$OUT"

crlf() { python3 -c 'import sys; d=open(sys.argv[1],"rb").read().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n"); open(sys.argv[2],"wb").write(d)' "$1" "$2"; }

case "$OS" in
  windows)
    cp "$BIN/tn.exe" "$BIN/turbonacrith-gui.exe" "$STAGE/"
    crlf "$ROOT/dist/README-windows.txt" "$STAGE/README.txt"
    crlf "$ROOT/LICENSE" "$STAGE/LICENSE.txt"
    crlf "$ROOT/NOTICE" "$STAGE/NOTICE.txt"
    crlf "$ROOT/THIRD-PARTY-LICENSES" "$STAGE/THIRD-PARTY-LICENSES.txt"
    ;;
  linux|macos)
    cp "$BIN/tn" "$BIN/turbonacrith-gui" "$STAGE/"
    chmod 755 "$STAGE/tn" "$STAGE/turbonacrith-gui"
    cp "$ROOT/dist/README-$OS.txt" "$STAGE/README.txt"
    cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$ROOT/THIRD-PARTY-LICENSES" "$STAGE/"
    ;;
  *) echo "package.sh: unknown os $OS" >&2; exit 2 ;;
esac

if [ "$OS" = macos ]; then
  # a minimal application bundle around the GUI binary, ad-hoc signed (not notarized)
  APP=$STAGE/TurboNacrith.app
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
  cp "$BIN/turbonacrith-gui" "$APP/Contents/MacOS/turbonacrith-gui"
  VER=${TN_PACKAGE_VERSION:-0.1.0}
  cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>TurboNacrith</string>
  <key>CFBundleDisplayName</key><string>TurboNacrith</string>
  <key>CFBundleIdentifier</key><string>io.github.robtacconelli.turbonacrith</string>
  <key>CFBundleExecutable</key><string>turbonacrith-gui</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${VER%%-*}</string>
  <key>CFBundleVersion</key><string>${VER}</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.utilities</string>
</dict>
</plist>
EOF
  codesign --force --sign - "$STAGE/tn"
  codesign --force --sign - "$STAGE/turbonacrith-gui"
  codesign --force --sign - "$APP"
  codesign --verify --verbose "$APP"
fi

cd "$(dirname "$STAGE")"
case "$OS" in
  linux)
    FILE=$NAME.tar.gz
    tar --owner=0 --group=0 -czf "$OUT/$FILE" "$NAME" ;;
  windows)
    FILE=$NAME.zip
    7z a -tzip -mx=9 "$(cygpath -w "$OUT/$FILE")" "$NAME" >/dev/null ;;
  macos)
    FILE=$NAME.zip
    ditto -c -k --keepParent "$NAME" "$OUT/$FILE" ;;
esac
cd "$OUT"
if command -v sha256sum >/dev/null 2>&1; then sha256sum "$FILE" > "$FILE.sha256"; else shasum -a 256 "$FILE" > "$FILE.sha256"; fi
cat "$FILE.sha256"
ls -l "$FILE"
