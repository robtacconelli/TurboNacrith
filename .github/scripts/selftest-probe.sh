#!/usr/bin/env bash
# CI probe: what the GPU self-test says about the runner's first adapter, and what `--device auto`
# does with the reference sample. Informative: prints one RESULT line for the log and the job
# summary; the exit code is the smoke test's (auto must give the reference bytes, from the GPU if
# it passed the self-test, else from the CPU).
#   .github/scripts/selftest-probe.sh TN OUTDIR    (needs the model: TURBONACRITH_MODEL_DIR)
set -uo pipefail
TN=$1
OUT=$2
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$OUT"
LOG=$OUT/selftest-gpu0-verbose.log
TN_GPU_VERBOSE=1 "$TN" compress "$ROOT/tests/golden/streams.orig" -o "$OUT/selftest.tnc" --device 'gpu#0' --force >"$LOG" 2>&1
code=$?
{
  grep -E "adapter '|self-test|^error" "$LOG"
  echo "exit code $code"
  if grep -q "self-test passed" "$LOG"; then
    echo "RESULT: self-test passed"
  elif grep -q "gives wrong results" "$LOG"; then
    echo "RESULT: refused by the self-test: $(grep -m1 '^error' "$LOG")"
  else
    echo "RESULT: no self-test result (the engine did not get that far; see $(basename "$LOG"))"
  fi
} 2>&1 | tee "$OUT/selftest.log"
TN_SMOKE_DEVICE=auto "$ROOT/scripts/smoke-test.sh" "$TN" "$OUT/smoke-auto" 2>&1 | tee "$OUT/smoke-auto.log"
