#!/usr/bin/env bash
# Run the Windows build under Wine on a LOCAL virtual X display (:98, never an SSH-forwarded
# one). Everything Wine writes stays below $TN_WINE_ROOT (prefix, HOME, caches; default
# $TMPDIR/tn-wine). Xvfb/xdotool from PATH or $XTOOLS/usr/bin. The model folder for the
# Windows programs: $TN_WIN_MODEL_DIR, else $TURBONACRITH_MODEL_DIR as a Z: path.
#   wine-session.sh xstart               start Xvfb :98
#   wine-session.sh run <exe> [args...]  run a Windows program in the foreground
#   wine-session.sh gui [args...]        start turbonacrith-gui.exe in the background (log: $WORK/gui.log)
#   wine-session.sh do <xdotool args...> e.g. do mousemove 268 40 click 1
#   wine-session.sh shot <file.png> [id] screenshot of the whole display, or of one X window (Wine's
#                                        own dialogs come out black in the whole-display dump)
#   wine-session.sh stop                 stop Wine and Xvfb
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${TN_WINE_ROOT:-${TMPDIR:-/tmp}/tn-wine}
XTOOLS=${XTOOLS:-}
XBIN=${XTOOLS:+$XTOOLS/usr/bin/}
WORK=${TN_WINE_WORK:-$ROOT/tmp/win-x}
EXE_DIR=${TN_WIN_EXE_DIR:-${CARGO_TARGET_DIR:-$REPO/target}/x86_64-pc-windows-gnu/release}
DISP=:98
unset XAUTHORITY WAYLAND_DISPLAY
export DISPLAY=$DISP
export WINEPREFIX=$ROOT/wineprefix HOME=$ROOT/winehome WINEARCH=win64
export XDG_CACHE_HOME=$HOME/cache XDG_CONFIG_HOME=$HOME/config XDG_DATA_HOME=$HOME/data
export WINEDEBUG=${WINEDEBUG:--all}
export WINEDLLOVERRIDES="mscoree,mshtml=;winemenubuilder.exe=d"
export TMPDIR=$ROOT/tmp
mkdir -p "$TMPDIR"
if [ -n "${TN_WIN_MODEL_DIR:-}" ]; then export TURBONACRITH_MODEL_DIR=$TN_WIN_MODEL_DIR
elif [ -n "${TURBONACRITH_MODEL_DIR:-}" ]; then export TURBONACRITH_MODEL_DIR="Z:${TURBONACRITH_MODEL_DIR//\//\\}"; fi
XLIB=${XTOOLS:+$XTOOLS/usr/lib/x86_64-linux-gnu}
mkdir -p "$WORK" "$HOME"
case "${1:-}" in
xstart)
    LD_LIBRARY_PATH=$XLIB setsid "${XBIN}Xvfb" $DISP -screen 0 1280x800x24 -nolisten tcp >"$WORK/xvfb.log" 2>&1 &
    for _ in $(seq 50); do [ -e /tmp/.X11-unix/X98 ] && break; python3 -c 'import time; time.sleep(0.1)'; done
    ps -eo pid,args | awk '$2 ~ /Xvfb$/ && $3 == ":98" {print $1}' >"$WORK/xvfb.pid"
    ;;
run)
    shift
    exec wine "$@"
    ;;
gui)
    shift
    setsid wine "$EXE_DIR/turbonacrith-gui.exe" "$@" >"$WORK/gui.log" 2>&1 &
    echo $! >"$WORK/gui.pid"
    ;;
do)
    shift
    LD_LIBRARY_PATH=$XLIB "${XBIN}xdotool" "$@"
    ;;
shot)
    if [ -n "${3:-}" ]; then xwd -id "$3" -silent -display $DISP -out "$WORK/shot.xwd"; else xwd -root -silent -display $DISP -out "$WORK/shot.xwd"; fi
    python3 - "$WORK/shot.xwd" "$2" <<'PY'
import struct, sys, zlib
d = open(sys.argv[1], 'rb').read()
h = struct.unpack('>25I', d[:100])
header_size, width, height, bpp, bytes_per_line, ncolors = h[0], h[4], h[5], h[11], h[12], h[19]
assert bpp in (24, 32), bpp
step = bpp // 8
off = header_size + ncolors * 12
raw = bytearray()
for y in range(height):
    row = d[off + y * bytes_per_line: off + y * bytes_per_line + width * step]
    rgb = bytearray(width * 3)
    rgb[0::3], rgb[1::3], rgb[2::3] = row[2::step], row[1::step], row[0::step]  # BGR(X) -> RGB
    raw += b'\0' + rgb
def chunk(t, b):
    return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b))
open(sys.argv[2], 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(bytes(raw), 6)) + chunk(b'IEND', b''))
PY
    ;;
stop)
    wineserver -k 2>/dev/null || true
    [ -f "$WORK/xvfb.pid" ] && kill "$(cat "$WORK/xvfb.pid")" 2>/dev/null || true
    rm -f "$WORK/xvfb.pid" "$WORK/gui.pid"
    ;;
*)
    sed -n 2,13p "$0"
    ;;
esac
