#!/bin/bash
# quick decode/prefill timing + per-kernel profile (under the GPU lock)
. "$(dirname "$0")/common.sh"  # TN_DEV_ENV, TN_BIN, TN_TEST_TEXT, TN_GPU, TN_GPU_LOCK
tn_need_text
A=$TN_TEST_TEXT
T=$TN_BIN
tn_locked bash -c "
date -u; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
$T bench decode $A --backend $TN_GPU --seqs 1,8,16,32,64,128 --context 1024 --steps 64 $* 2>&1 | grep decode
$T bench decode $A --backend $TN_GPU --seqs 1,64 --context 1024 --steps 64 --cdf $* 2>&1 | grep decode
$T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 $* 2>&1 | grep prefill
TN_GPU_PROF=1 $T bench decode $A --backend $TN_GPU --seqs 1,64 --context 1024 --steps 32 --cdf $* 2>&1 | grep -A20 ' 1 rows, 32\| 64 rows, 32' | grep -v '256 rows\|^--'
"
