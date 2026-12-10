#!/bin/bash
# Full bit-exactness and regression check set (no timings). Prints one line per check; exit 1 on any failure.
#   scripts/check_all.sh [--quick]   (--quick: skip cpu-scalar and the second GPU in the forward checks, and the GUI tests)
#
# Needs the model (TURBONACRITH_MODEL_DIR or the per-user cache) and TN_TEST_TEXT = alice29.txt.
#   TN_CHECK_GPUS  comma-separated GPU backends to compare (default: gpu = the first adapter;
#                  "none" = CPU only). The first one is also used for the longer runs.
#   TN_DEV_ENV, CARGO_TARGET_DIR, TN_BIN: see scripts/common.sh. tn is built first if needed.
. "$(dirname "$0")/common.sh"
tn_need_text
A=$TN_TEST_TEXT
T=$TN_BIN
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
GPUS=${TN_CHECK_GPUS:-gpu}; [ "$GPUS" = none ] && GPUS=
GPU1=${GPUS%%,*}
# join the non-empty arguments with commas
cl() { local o='' x; for x in "$@"; do [ -n "$x" ] && o=${o:+$o,}$x; done; echo "$o"; }
fail=0
ok() { if [ $1 = 0 ]; then echo "PASS $2"; else echo "FAIL $2"; fail=1; fi; }
o=$(cargo build --release -p tn-cli 2>&1); ok $? "build $T"
BE=$(cl cpu-simd cpu-scalar "$GPUS"); [ $QUICK = 1 ] && BE=$(cl cpu-simd "$GPU1")
o=$($T check prims 2>&1); echo "$o" | grep -q "mismatches [1-9]\|rror"; ok $((1-$?)) "prims: $(echo "$o" | grep -c 'mismatches 0') adapters x dot4 paths clean"
o=$($T check matmul 2>&1 | tail -1); echo "$o" | grep -q " 0 mismatches"; ok $? "matmul: $o"
declare -A PIN=(["--window 2048"]=e078a6df71474d9f ["--window 64"]=66bd2c3d79fd62db ["--att16 --window 2048"]=4f52fe8e6b36da2b ["--att16 --window 64"]=0cdfa57e59cf9ba2)
for k in "--window 2048" "--window 64" "--att16 --window 2048" "--att16 --window 64"; do
  o=$($T check forward $A --n 300 $k --sinks 4 --backends $BE --splits 1,37,300 2>&1)
  echo "$o" | grep -q "all forward outputs bit-identical" && echo "$o" | grep -q "hash ${PIN[$k]} reference"; ok $? "forward n=300 $k: pinned ${PIN[$k]}, backends $BE"
done
declare -A PIN2=(["--window 700"]=fa5e687d1a90e3ab ["--att16 --window 700"]=121fb396e7c27ae3)
for k in "--window 700" "--att16 --window 700"; do
  o=$($T check forward $A --n 1100 $k --sinks 4 --backends $(cl cpu-simd "$GPU1") --splits 1,550 2>&1)
  echo "$o" | grep -q "all forward outputs bit-identical" && echo "$o" | grep -q "hash ${PIN2[$k]} reference"; ok $? "forward n=1100 $k (sinks + key split): pinned ${PIN2[$k]}"
done
o=$($T check rope 2>&1); ok $? "rope: $o"
o=$($T check cdf $A --backends $(cl cpu-simd cpu-scalar "$GPUS") 2>&1 | tail -1); [ "$o" = "all CDF answers identical" ]; ok $? "cdf att8: $o"
o=$($T check cdf $A --att16 --backends $(cl cpu-simd "$GPU1") 2>&1 | tail -1); [ "$o" = "all CDF answers identical" ]; ok $? "cdf att16: $o"
DEV=$(cl cpu cpu-scalar "$GPUS"); [ $QUICK = 1 ] && DEV=$(cl cpu "$GPU1")
o=$($T golden check tests/golden --devices $DEV 2>&1); echo "$o" | grep -q "DIFFERS\|failed\|rror"; ok $((1-$?)) "golden ($DEV): $(echo "$o" | grep -c 'decode OK') decodes OK"
o=$(TN_GOLDEN_DEVICES=${TN_GOLDEN_DEVICES:-$DEV} cargo test --release -p tn-model -p tn-cpu -p tn-gpu -p tn-codec -p tn-runtime -p tn-cli 2>&1); echo "$o" | grep -q "FAILED\|error\[\|panicked"; ok $((1-$?)) "cargo test: $(echo "$o" | grep -c 'test result: ok') suites ok"
o=$(scripts/check_fresh_clone.sh --tn "$T" 2>&1 | tail -3); echo "$o" | grep -qi "fail\|differ\|rror"; ok $((1-$?)) "fresh clone golden: $(echo "$o" | tail -1)"
if [ $QUICK = 0 ]; then o=$(scripts/gui-test.sh 2>&1); echo "$o" | grep -q "FAILED\|error\[\|panicked"; ok $((1-$?)) "gui tests: $(echo "$o" | grep -c 'test result: ok') suites ok"; fi
exit $fail
