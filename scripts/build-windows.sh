#!/usr/bin/env bash
# Cross-compile tn.exe and turbonacrith-gui.exe for Windows x86-64 on Linux (MinGW-w64).
# Needs: rustup target add x86_64-pc-windows-gnu; x86_64-w64-mingw32-gcc on PATH.
#   scripts/build-windows.sh [extra cargo args]     e.g. -p tn-cli
# Linker and static CRT are set in .cargo/config.toml. Debug info is left out (the workspace
# profile has debug = 1, which makes the .exe several times larger).
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_STRIP=symbols
if [ $# -eq 0 ]; then set -- -p tn-cli -p tn-gui; fi
exec cargo build --release --target x86_64-pc-windows-gnu "$@"
