#!/usr/bin/env bash
# CI probe: what the GPU self-test (before the job) and the closing check (after it) say about
# the runner's first adapter, and what `--device auto` does with the reference sample.
# Informative: prints one RESULT line for the log and the job summary; the exit code is the
# smoke test's (auto must give the reference bytes, from the GPU if it passed both checks,
# else from the CPU).
#   .github/scripts/selftest-probe.sh TN OUTDIR    (needs the model: TURBONACRITH_MODEL_DIR)
#
# Each of the two commands gets its own time limit (TN_PROBE_LIMIT seconds, default 300), well
# inside the step's: a device that stalls is stopped here, so the RESULT line and the job
# summary still say how far it got.
set -uo pipefail
TN=$1
OUT=$2
LIMIT=${TN_PROBE_LIMIT:-300}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$OUT"

# run "$@" for at most LIMIT seconds (macOS has no `timeout`); status 124 when it was stopped
limited() {
  "$@" &
  local pid=$! waited=0
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$waited" -ge "$LIMIT" ]; then
      # the smoke test's own tn process too (no pkill on Windows: the step's limit remains)
      pkill -P "$pid" 2>/dev/null
      kill "$pid" 2>/dev/null
      sleep 3
      pkill -9 -P "$pid" 2>/dev/null
      kill -9 "$pid" 2>/dev/null
      wait "$pid" 2>/dev/null
      return 124
    fi
    sleep 1
    waited=$((waited + 1))
  done
  wait "$pid"
}

LOG=$OUT/selftest-gpu0-verbose.log
limited env TN_GPU_VERBOSE=1 "$TN" compress "$ROOT/tests/golden/v1/streams.orig" -o "$OUT/selftest.tnc" --device 'gpu#0' --force >"$LOG" 2>&1
code=$?
{
  grep -E "adapter '|self-test|^error" "$LOG"
  if [ "$code" = 124 ]; then echo "stopped after $LIMIT s without finishing"; else echo "exit code $code"; fi
  if grep -q "closing self-test FAILED" "$LOG"; then
    echo "RESULT: passed the self-test before the job, refused by the closing check after it: $(grep -m1 '^error' "$LOG")"
  elif grep -q "closing self-test passed" "$LOG"; then
    echo "RESULT: self-test passed before and after the job"
  elif grep -q "self-test FAILED\|gives wrong results" "$LOG"; then
    echo "RESULT: refused by the self-test: $(grep -m1 '^error' "$LOG")"
  elif grep -q "self-test passed" "$LOG" && [ "$code" = 124 ]; then
    echo "RESULT: self-test passed, then the job stalled (stopped after $LIMIT s; nothing was written)"
  elif grep -q "self-test passed" "$LOG"; then
    echo "RESULT: self-test passed, no closing check result (exit code $code; see $(basename "$LOG"))"
  else
    echo "RESULT: no self-test result (the engine did not get that far; exit code $code; see $(basename "$LOG"))"
  fi
} 2>&1 | tee "$OUT/selftest.log"

limited env TN_SMOKE_DEVICE=auto "$ROOT/scripts/smoke-test.sh" "$TN" "$OUT/smoke-auto" >"$OUT/smoke-auto.log" 2>&1
code=$?
[ "$code" = 124 ] && echo "SMOKE (auto) STOPPED after $LIMIT s without finishing" >>"$OUT/smoke-auto.log"
cat "$OUT/smoke-auto.log"
exit "$code"
