#!/bin/bash
# Full bit-exactness and regression check set (no timings). Prints one line per check; exit 1 on any failure.
#   scripts/check_all.sh [--quick]   (--quick: skip cpu-scalar/lavapipe forward and GUI tests)
unset DISPLAY XAUTHORITY
. /work/rust/env.sh
cd "$(dirname "$0")/.."
A=${ALICE:-/work/basalt-smol/Nacrith-GPU/benchmark/alice29.txt}
T=target/release/tn
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
BE=cpu-simd,cpu-scalar,gpu:nvidia,gpu:llvmpipe; [ $QUICK = 1 ] && BE=cpu-simd,gpu:nvidia
fail=0
ok() { if [ $1 = 0 ]; then echo "PASS $2"; else echo "FAIL $2"; fail=1; fi; }
o=$($T check prims 2>&1); echo "$o" | grep -q "mismatches [1-9]\|rror"; ok $((1-$?)) "prims: $(echo "$o" | grep -c 'mismatches 0') adapters x dot4 paths clean"
o=$($T check matmul 2>&1 | tail -1); echo "$o" | grep -q " 0 mismatches"; ok $? "matmul: $o"
declare -A PIN=(["--window 2048"]=e078a6df71474d9f ["--window 64"]=66bd2c3d79fd62db ["--att16 --window 2048"]=4f52fe8e6b36da2b ["--att16 --window 64"]=0cdfa57e59cf9ba2)
for k in "--window 2048" "--window 64" "--att16 --window 2048" "--att16 --window 64"; do
  o=$($T check forward $A --n 300 $k --sinks 4 --backends $BE --splits 1,37,300 2>&1)
  echo "$o" | grep -q "all forward outputs bit-identical" && echo "$o" | grep -q "hash ${PIN[$k]} reference"; ok $? "forward n=300 $k: pinned ${PIN[$k]}, backends $BE"
done
for k in "--window 700" "--att16 --window 700"; do
  o=$($T check forward $A --n 1100 $k --sinks 4 --backends cpu-simd,gpu:nvidia --splits 1,550 2>&1)
  echo "$o" | grep -q "all forward outputs bit-identical"; ok $? "forward n=1100 $k (sinks + key split): $(echo "$o" | grep -o 'hash [0-9a-f]* reference')"
done
o=$($T check cdf $A --backends cpu-simd,cpu-scalar,gpu:nvidia,gpu:llvmpipe 2>&1 | tail -1); [ "$o" = "all CDF answers identical" ]; ok $? "cdf att8: $o"
o=$($T check cdf $A --att16 --backends cpu-simd,gpu:nvidia 2>&1 | tail -1); [ "$o" = "all CDF answers identical" ]; ok $? "cdf att16: $o"
DEV=cpu,cpu-scalar,gpu:nvidia,gpu:llvmpipe; [ $QUICK = 1 ] && DEV=cpu,gpu:nvidia
o=$($T golden check tests/golden --devices $DEV 2>&1); echo "$o" | grep -q "DIFFERS\|failed\|rror"; ok $((1-$?)) "golden ($DEV): $(echo "$o" | grep -c 'decode OK') decodes OK"
o=$(cargo test --release -p tn-model -p tn-cpu -p tn-gpu -p tn-codec -p tn-runtime -p tn-cli 2>&1); echo "$o" | grep -q "FAILED\|error\[\|panicked"; ok $((1-$?)) "cargo test: $(echo "$o" | grep -c 'test result: ok') suites ok"
o=$(scripts/check_fresh_clone.sh 2>&1 | tail -3); echo "$o" | grep -qi "fail\|differ\|rror"; ok $((1-$?)) "fresh clone golden: $(echo "$o" | tail -1)"
if [ $QUICK = 0 ]; then o=$(scripts/gui-test.sh 2>&1); echo "$o" | grep -q "FAILED\|error\[\|panicked"; ok $((1-$?)) "gui tests: $(echo "$o" | grep -c 'test result: ok') suites ok"; fi
exit $fail
