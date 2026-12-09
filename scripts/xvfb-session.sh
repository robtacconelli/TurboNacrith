#!/usr/bin/env bash
# Run the real app on a LOCAL virtual X display (never an SSH-forwarded one) and drive it
# with xdotool. Xvfb and xdotool are unpacked (no root) under $XTOOLS.
#   xvfb-session.sh start [app args...]   start Xvfb :99 and the app (stays in the foreground)
#   xvfb-session.sh do <xdotool args...>  e.g. do mousemove 268 40 click 1
#   xvfb-session.sh shot <file.png>       screenshot of the whole display
#   xvfb-session.sh stop                  stop the app and Xvfb
set -euo pipefail
XTOOLS=${XTOOLS:-/work/rust/xtools}
WORK=${TN_X_WORK:-/work/rust/tmp/tn-gui-x}
DISP=:99
unset XAUTHORITY WAYLAND_DISPLAY
export DISPLAY=$DISP
export LD_LIBRARY_PATH=$XTOOLS/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p "$WORK"
case "${1:-}" in
start)
    shift
    source /work/rust/env.sh
    export TURBONACRITH_CONFIG_DIR=$WORK/config TMPDIR=$WORK/tmp
    mkdir -p "$TURBONACRITH_CONFIG_DIR" "$TMPDIR"
    "$XTOOLS/usr/bin/Xvfb" $DISP -screen 0 1280x800x24 -nolisten tcp >"$WORK/xvfb.log" 2>&1 &
    echo $! >"$WORK/xvfb.pid"
    trap 'kill $(cat "$WORK/xvfb.pid") 2>/dev/null || true' EXIT
    for _ in $(seq 50); do [ -e /tmp/.X11-unix/X99 ] && break; "$XTOOLS/usr/bin/xdotool" sleep 0.1 2>/dev/null || true; done
    # no VK_ICD_FILENAMES: the window falls back to the software Vulkan driver (the NVIDIA
    # driver cannot present to Xvfb) while the engine still finds the NVIDIA card
    /work/rust/target-gui/debug/turbonacrith-gui "$@" >"$WORK/app.log" 2>&1 &
    echo $! >"$WORK/app.pid"
    wait "$(cat "$WORK/app.pid")" || true
    ;;
do)
    shift
    # there is no window manager: give the window the keyboard, or key presses go nowhere
    "$XTOOLS/usr/bin/xdotool" search --name TurboNacrith windowfocus >/dev/null 2>&1 || true
    "$XTOOLS/usr/bin/xdotool" "$@"
    ;;
shot)
    xwd -root -silent -display $DISP -out "$WORK/shot.xwd"
    python3 - "$WORK/shot.xwd" "$2" <<'PY'
import struct, sys
from PIL import Image
d = open(sys.argv[1], 'rb').read()
h = struct.unpack('>25I', d[:100])
header_size, width, height, bpp, bytes_per_line, ncolors = h[0], h[4], h[5], h[11], h[12], h[19]
assert bpp == 32, bpp
off = header_size + ncolors * 12
img = Image.frombuffer('RGBA', (width, height), d[off:off + bytes_per_line * height], 'raw', 'BGRA', bytes_per_line, 1).convert('RGB')
img.save(sys.argv[2])
PY
    ;;
stop)
    for f in app xvfb; do [ -f "$WORK/$f.pid" ] && kill "$(cat "$WORK/$f.pid")" 2>/dev/null || true; rm -f "$WORK/$f.pid"; done
    ;;
*)
    sed -n 2,8p "$0"
    ;;
esac
