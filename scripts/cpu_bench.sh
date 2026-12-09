#!/bin/bash
# CPU timing (held under the shared GPU lock so no GPU job runs concurrently); prints load average
. "$(dirname "$0")/common.sh"  # TN_DEV_ENV, TN_BIN, TN_TEST_TEXT, TN_GPU, TN_GPU_LOCK
tn_need_text
A=$TN_TEST_TEXT
T=$TN_BIN
SEQS=${SEQS:-1,8,16,32}
tn_locked bash -c "
date -u; git log --oneline | head -1; uptime
TN_PROFILE=1 $T bench prefill $A --backend cpu-simd --batch 512 --n 2048 $* 2>&1 | grep -E 'cpu n=|prefill' | tail -2
$T bench decode $A --backend cpu-simd --seqs $SEQS --context 1024 --steps 16 $* 2>&1 | grep decode | sed 's/.*: \([0-9]* streams\).*, \([0-9.]* ms\/token\)/\1 \2/'
uptime
"
