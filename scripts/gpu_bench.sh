#!/bin/bash
# GPU timing suite. Waits for an idle GPU, then runs everything under the shared GPU lock.
. "$(dirname "$0")/common.sh"  # TN_DEV_ENV, TN_BIN, TN_TEST_TEXT, TN_GPU, TN_GPU_LOCK
tn_need_text
T=$TN_BIN
A=$TN_TEST_TEXT
idle=0
while [ $idle -lt 5 ]; do
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  if [ "$u" -lt 5 ]; then idle=$((idle+1)); else idle=0; fi
  sleep 1
done
tn_locked bash -c "
  date -u; nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm --format=csv
  $T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 2>&1 | grep prefill
  $T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 --readback 2>&1 | grep prefill
  $T bench prefill $A --backend $TN_GPU:manual --batch 1024 --n 8192 2>&1 | grep prefill
  $T bench prefill $A --backend $TN_GPU --batch 512 --n 8192 2>&1 | grep prefill
  $T bench prefill $A --backend $TN_GPU --batch 2048 --n 8192 2>&1 | grep prefill
  $T logits $A --backend $TN_GPU --batch 1024 2>&1 | grep positions
  $T bench decode $A --backend $TN_GPU --seqs 1,8,16,32,48 --context 1024 --steps 64 2>&1 | grep decode
  $T bench decode $A --backend $TN_GPU --seqs 1,32 --context 1024 --steps 64 --readback false 2>&1 | grep decode
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv; date -u
"
