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
#
# GUI_START_EXPECT=restart: the gpu window is made to fail (TURBONACRITH_GUI_TEST_GPU_FAIL, see
# crates/tn-gui/src/rescue.rs). The first process must then start the app again in software
# mode and be gone within GUI_START_END_SECS (default 5) of the failure it logged, with exit
# code 0. Afterwards exactly one app process is left (and, where xwininfo exists, one app
# window): the new one, which must draw, tell the user why, and end normally.
# GUI_START_FIRST_LOG='regex': must be found in the first process's log (what failed, and when).
set -u
APP=$1 NAME=$2 OUT=$3 SECS=$4
shift 4
EXPECT=${GUI_START_EXPECT:-alive}
END_SECS=${GUI_START_END_SECS:-5}
D=$OUT/$NAME
rm -rf "$D"
mkdir -p "$D/config"
export TURBONACRITH_CONFIG_DIR=$D/config TURBONACRITH_GUI_NO_DIALOGS=1 TURBONACRITH_GUI_CHECK=1
LOG=$D/config/turbonacrith-gui.log
PREV=$D/config/turbonacrith-gui.previous.log
now() { python3 -c 'import time; print(f"{time.time():.2f}")' 2>/dev/null || date +%s; }
# awk does the arithmetic (no bc on every runner)
calc() { awk "BEGIN { print ($1) }"; }   # parentheses: without them BSD awk reads "<" as a redirection
shot() {
  if [ "$(uname)" = Darwin ]; then
    screencapture -x "$1" 2>/dev/null || true
  elif command -v import >/dev/null; then
    import -window root "$1" 2>/dev/null || true
  fi
}
# the app's processes: those with this settings folder (Linux), or all of them (macOS runner)
app_pids() {
  if [ -d /proc/self ]; then
    for e in /proc/[0-9]*/environ; do
      p=${e#/proc/}
      p=${p%/environ}
      x=$(readlink "/proc/$p/exe" 2>/dev/null) || continue
      [ "${x##*/}" = turbonacrith-gui ] || continue
      if tr '\0' '\n' <"$e" 2>/dev/null | grep -qx "TURBONACRITH_CONFIG_DIR=$D/config"; then echo "$p"; fi
    done
  else
    ps -A -o pid=,comm= | awk '$2 ~ /turbonacrith-gui$/ {print $1}'
  fi
}
echo "=== $NAME: $APP --exit-after $SECS $*   (expect $EXPECT${TURBONACRITH_GUI_TEST_GPU_FAIL:+; TURBONACRITH_GUI_TEST_GPU_FAIL=$TURBONACRITH_GUI_TEST_GPU_FAIL})"
T0=$(now)
"$APP" --exit-after "$SECS" "$@" >"$D/output.txt" 2>&1 &
PID=$!
OK=1

if [ "$EXPECT" = restart ]; then
  # 1. the first process ends soon after its failure
  while kill -0 "$PID" 2>/dev/null && [ "$(calc "$(now) - $T0 < 60")" = 1 ]; do sleep 0.1; done
  T1=$(now)
  if kill -0 "$PID" 2>/dev/null; then
    kill -9 "$PID" 2>/dev/null
    wait "$PID" 2>/dev/null
    CODE=killed
  else
    wait "$PID"
    CODE=$?
  fi
  GONE=$(calc "$T1 - $T0")
  # the new process moves the first log aside when it starts
  for _ in $(seq 50); do grep -q 'started again in software mode' "$PREV" 2>/dev/null && break; sleep 0.1; done
  FAIL_AT=$(grep -o '^\[ *[0-9.]*s\] the window failed' "$PREV" 2>/dev/null | head -1 | grep -o '[0-9][0-9.]*' | head -1)
  CHILD=$(grep -o 'started again in software mode (process [0-9]*)' "$PREV" 2>/dev/null | grep -o '[0-9][0-9]*' | tail -1)
  R="$NAME: first process exit code $CODE, gone ${GONE} s after its start"
  [ "$CODE" = 0 ] || OK=0
  if [ -z "$FAIL_AT" ] || [ -z "$CHILD" ]; then
    OK=0
    R="$R; MISSING in the first log: the failure or the restart"
  else
    LAG=$(calc "$GONE - $FAIL_AT")
    R="$R, failure logged at $FAIL_AT s: gone $LAG s after it (limit $END_SECS s); new process $CHILD"
    [ "$(calc "$LAG <= $END_SECS")" = 1 ] || { OK=0; R="$R (TOO LATE)"; }
  fi
  if [ -n "${GUI_START_FIRST_LOG:-}" ] && ! grep -Eq -- "$GUI_START_FIRST_LOG" "$PREV" 2>/dev/null; then
    OK=0
    R="$R; MISSING in the first log: '$GUI_START_FIRST_LOG'"
  fi
  # 2. one process and one window are left: the new one
  sleep 2
  PIDS=$(app_pids | sort -n | tr '\n' ' ')
  N=$(echo "$PIDS" | wc -w | tr -d ' ')
  R="$R; app processes now: $N ($PIDS)"
  if [ "$N" != 1 ] || [ -z "$CHILD" ] || [ "${PIDS// /}" != "$CHILD" ]; then OK=0; R="$R (WRONG)"; fi
  if [ "$(uname)" != Darwin ] && command -v xwininfo >/dev/null && [ -n "${DISPLAY:-}" ]; then
    NW=$(xwininfo -root -children 2>/dev/null | grep -c 'TurboNacrith')
    R="$R; app windows: $NW"
    [ "$NW" = 1 ] || { OK=0; R="$R (WRONG)"; }
  fi
  shot "$D/screen.png"
  # 3. the new process draws and ends by itself (it got the same --exit-after)
  T=0
  while [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null && [ "$T" -lt $((SECS + 60)) ]; do sleep 1; T=$((T + 1)); done
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
    kill -9 "$CHILD" 2>/dev/null
    OK=0
    R="$R; the new process did NOT end (killed)"
  fi
  PATS=('drawing mode: software \(forced' 'told the user: The graphics card' 'first frame presented' 'drawn-frame check: .*: drawn' 'ended normally')
else
  LIMIT=$((SECS + 60))
  T=0
  SHOT=0
  while kill -0 "$PID" 2>/dev/null && [ "$T" -lt "$LIMIT" ]; do
    sleep 1
    T=$((T + 1))
    if [ "$SHOT" = 0 ] && [ "$T" -ge 6 ]; then
      SHOT=1
      shot "$D/screen.png"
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
  R="$NAME: exit code $CODE after $T s"
  [ "$CODE" = 0 ] || OK=0
  PATS=('first frame presented' 'drawn-frame check: .*: drawn' 'ended normally')
fi

for pat in "${PATS[@]}"; do
  grep -Eq -- "$pat" "$LOG" 2>/dev/null || { OK=0; R="$R; MISSING in the log: '$pat'"; }
done
MODE=$(grep -o 'drawing mode: [a-z]*' "$LOG" 2>/dev/null | head -1)
CHECK=$(grep -o 'drawn-frame check: .*' "$LOG" 2>/dev/null | head -1)
FIRST=$(grep -o 'first frame: [^;]*' "$LOG" 2>/dev/null | head -1)
R="$R; $MODE; $FIRST; $CHECK"
if [ "$OK" = 1 ]; then R="PASS $R"; else R="FAIL $R"; fi
echo "$R" | tee -a "$OUT/results.txt"
for f in "$PREV" "$LOG"; do
  [ -f "$f" ] || continue
  echo "----- $(basename "$f")"
  head -200 "$f"
done
echo "----- output"
head -50 "$D/output.txt"
[ "$OK" = 1 ]
