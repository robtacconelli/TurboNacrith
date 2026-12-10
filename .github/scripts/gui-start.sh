#!/usr/bin/env bash
# Start the desktop app on a Linux (inside xvfb-run) or macOS runner and check that it draws,
# stays up and ends cleanly (counterpart of gui-start.ps1 for Windows).
#
#   gui-start.sh <app> <name> <out dir> <seconds> [app args...]
#
# The app gets --exit-after <seconds> (it closes its own window then). It must end with exit
# code 0 within 60 s after that, and its log must show the first frame presented, a drawn
# frame ("drawn-frame check ... drawn") and a normal end. Writes <out>/<name>/ (log, output,
# screenshot) and appends PASS/FAIL to <out>/results.txt. Exit code 1 on FAIL.
set -u
APP=$1 NAME=$2 OUT=$3 SECS=$4
shift 4
D=$OUT/$NAME
mkdir -p "$D/config"
export TURBONACRITH_CONFIG_DIR=$D/config TURBONACRITH_GUI_NO_DIALOGS=1 TURBONACRITH_GUI_CHECK=1
echo "=== $NAME: $APP --exit-after $SECS $*"
"$APP" --exit-after "$SECS" "$@" >"$D/output.txt" 2>&1 &
PID=$!
LIMIT=$((SECS + 60))
T=0
SHOT=0
while kill -0 "$PID" 2>/dev/null && [ "$T" -lt "$LIMIT" ]; do
  sleep 1
  T=$((T + 1))
  if [ "$SHOT" = 0 ] && [ "$T" -ge 6 ]; then
    SHOT=1
    if [ "$(uname)" = Darwin ]; then
      screencapture -x "$D/screen.png" 2>/dev/null || true
    elif command -v import >/dev/null; then
      import -window root "$D/screen.png" 2>/dev/null || true
    fi
  fi
done
if kill -0 "$PID" 2>/dev/null; then
  kill -9 "$PID" 2>/dev/null
  wait "$PID" 2>/dev/null
  CODE=killed
else
  wait "$PID"
  CODE=$?
fi
LOG=$D/config/turbonacrith-gui.log
OK=1
R="$NAME: exit code $CODE after $T s"
[ "$CODE" = 0 ] || OK=0
for pat in 'first frame presented' 'drawn-frame check: .*: drawn' 'ended normally'; do
  grep -q -- "$pat" "$LOG" 2>/dev/null || { OK=0; R="$R; MISSING in the log: '$pat'"; }
done
MODE=$(grep -o 'drawing mode: [a-z]*' "$LOG" 2>/dev/null | head -1)
CHECK=$(grep -o 'drawn-frame check: .*' "$LOG" 2>/dev/null | head -1)
FIRST=$(grep -o 'first frame: [^;]*' "$LOG" 2>/dev/null | head -1)
R="$R; $MODE; $FIRST; $CHECK"
if [ "$OK" = 1 ]; then R="PASS $R"; else R="FAIL $R"; fi
echo "$R" | tee -a "$OUT/results.txt"
echo "----- log"
cat "$LOG" 2>/dev/null | head -200
echo "----- output"
head -50 "$D/output.txt"
[ "$OK" = 1 ]
