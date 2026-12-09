#!/bin/bash
# CPU timing (held under the shared GPU lock so no GPU job runs concurrently); prints load average
unset DISPLAY XAUTHORITY
. /work/rust/env.sh
cd "$(dirname "$0")/.."
A=/work/basalt-smol/Nacrith-GPU/benchmark/alice29.txt
T=target/release/tn
SEQS=${SEQS:-1,8,16,32}
flock /work/basalt-smol/.tmp/gpu-bench.lock bash -c "
date -u; git log --oneline | head -1; uptime
TN_PROFILE=1 $T bench prefill $A --backend cpu-simd --batch 512 --n 2048 $* 2>&1 | grep -E 'cpu n=|prefill' | tail -2
$T bench decode $A --backend cpu-simd --seqs $SEQS --context 1024 --steps 16 $* 2>&1 | grep decode | sed 's/.*: \([0-9]* streams\).*, \([0-9.]* ms\/token\)/\1 \2/'
uptime
"
