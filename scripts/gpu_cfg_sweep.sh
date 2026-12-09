#!/bin/bash
# sweep GEMM threshold (GEMV for n <= G, tiled above) and attention chunk size, under the GPU lock
. "$(dirname "$0")/common.sh"  # TN_DEV_ENV, TN_BIN, TN_TEST_TEXT, TN_GPU, TN_GPU_LOCK
tn_need_text
A=$TN_TEST_TEXT
T=$TN_BIN
cp "$T" "${TMPDIR:-/tmp}/tn-sweep"; T=${TMPDIR:-/tmp}/tn-sweep
tn_locked bash -c "
date -u; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
for ch in 128 64; do for g in 4 8 16; do echo CH=\$ch G=\$g
TN_ATT_CH=\$ch TN_GEMV_MAX=\$g TN_SMALL_MAX=\$g $T bench decode $A --backend $TN_GPU --seqs 1,8,16,32,64,128 --context 1024 --steps 48 --cdf 2>&1 | grep decode | sed 's/.*: \([0-9]* streams\).*, \([0-9.]* ms\/token\)/\1 \2/'
done; done
TN_ATT_CH=128 TN_GEMV_MAX=8 TN_SMALL_MAX=8 $T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 2>&1 | grep prefill
TN_ATT_CH=64 TN_GEMV_MAX=8 TN_SMALL_MAX=8 $T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 2>&1 | grep prefill
"
