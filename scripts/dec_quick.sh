#!/bin/bash
# quick decode/prefill timing + per-kernel profile (under the GPU lock)
unset DISPLAY XAUTHORITY
. /work/rust/env.sh  # TMPDIR, TURBONACRITH_MODEL_DIR (never download into ~/.cache)
cd "$(dirname "$0")/.."
A=/work/basalt-smol/Nacrith-GPU/benchmark/alice29.txt
T=target/release/tn
flock /work/basalt-smol/.tmp/gpu-bench.lock bash -c "
date -u; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
$T bench decode $A --backend gpu:nvidia --seqs 1,8,16,32,64,128 --context 1024 --steps 64 $* 2>&1 | grep decode
$T bench decode $A --backend gpu:nvidia --seqs 1,64 --context 1024 --steps 64 --cdf $* 2>&1 | grep decode
$T bench prefill $A --backend gpu:nvidia --batch 1024 --n 8192 $* 2>&1 | grep prefill
TN_GPU_PROF=1 $T bench decode $A --backend gpu:nvidia --seqs 1,64 --context 1024 --steps 32 --cdf $* 2>&1 | grep -A20 ' 1 rows, 32\| 64 rows, 32' | grep -v '256 rows\|^--'
"
