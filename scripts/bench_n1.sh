#!/bin/bash
# numerics-1 speed suite, both attention variants, NVIDIA Vulkan then CPU, all under the GPU lock.
. "$(dirname "$0")/common.sh"  # TN_DEV_ENV, TN_BIN, TN_TEST_TEXT, TN_GPU, TN_GPU_LOCK
tn_need_text
T=$TN_BIN
A=$TN_TEST_TEXT
tn_locked bash -c "
date -u; git log --oneline | head -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime
for v in '' '--att16'; do
  echo == variant \${v:-att8}
  $T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 \$v 2>&1 | grep prefill
  $T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 --readback \$v 2>&1 | grep prefill
  $T bench decode $A --backend $TN_GPU --seqs 1,8,16,32,64 --context 1024 --steps 64 \$v 2>&1 | grep decode
  $T bench decode $A --backend $TN_GPU --seqs 1,64 --context 2048 --steps 64 \$v 2>&1 | grep decode
done
for v in '' '--att16'; do
  echo == CPU variant \${v:-att8}
  $T bench prefill $A --backend cpu-simd --batch 1024 --n 4096 \$v 2>&1 | grep prefill
  $T bench decode $A --backend cpu-simd --seqs 1,8,16,32,64 --context 1024 --steps 16 \$v 2>&1 | grep decode
done
date -u"
