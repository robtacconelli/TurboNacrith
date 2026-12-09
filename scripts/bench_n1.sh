#!/bin/bash
# numerics-1 speed suite, both attention variants, NVIDIA Vulkan then CPU, all under the GPU lock.
unset DISPLAY XAUTHORITY
. /work/rust/env.sh  # TMPDIR, TURBONACRITH_MODEL_DIR (never download into ~/.cache)
cd "$(dirname "$0")/.."
T=target/release/tn
A=${ALICE:-/work/basalt-smol/Nacrith-GPU/benchmark/alice29.txt}
flock /work/basalt-smol/.tmp/gpu-bench.lock bash -c "
date -u; git log --oneline | head -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime
for v in '' '--att16'; do
  echo == variant \${v:-att8}
  $T bench prefill $A --backend gpu:nvidia --batch 1024 --n 8192 \$v 2>&1 | grep prefill
  $T bench prefill $A --backend gpu:nvidia --batch 1024 --n 8192 --readback \$v 2>&1 | grep prefill
  $T bench decode $A --backend gpu:nvidia --seqs 1,8,16,32,64 --context 1024 --steps 64 \$v 2>&1 | grep decode
  $T bench decode $A --backend gpu:nvidia --seqs 1,64 --context 2048 --steps 64 \$v 2>&1 | grep decode
done
for v in '' '--att16'; do
  echo == CPU variant \${v:-att8}
  $T bench prefill $A --backend cpu-simd --batch 1024 --n 4096 \$v 2>&1 | grep prefill
  $T bench decode $A --backend cpu-simd --seqs 1,8,16,32,64 --context 1024 --steps 16 \$v 2>&1 | grep decode
done
date -u"
