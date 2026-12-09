#!/bin/bash
# sweep GEMM threshold (GEMV for n <= G, tiled above) and attention chunk size, under the GPU lock
unset DISPLAY XAUTHORITY
. /work/rust/env.sh  # TMPDIR, TURBONACRITH_MODEL_DIR (never download into ~/.cache)
cd "$(dirname "$0")/.."
A=/work/basalt-smol/Nacrith-GPU/benchmark/alice29.txt
T=$PWD/target/release/tn
cp $T /tmp/scratch/tn-sweep; T=/tmp/scratch/tn-sweep
flock /work/basalt-smol/.tmp/gpu-bench.lock bash -c "
date -u; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
for ch in 128 64; do for g in 4 8 16; do echo CH=\$ch G=\$g
TN_ATT_CH=\$ch TN_GEMV_MAX=\$g TN_SMALL_MAX=\$g $T bench decode $A --backend gpu:nvidia --seqs 1,8,16,32,64,128 --context 1024 --steps 48 --cdf 2>&1 | grep decode | sed 's/.*: \([0-9]* streams\).*, \([0-9.]* ms\/token\)/\1 \2/'
done; done
TN_ATT_CH=128 TN_GEMV_MAX=8 TN_SMALL_MAX=8 $T bench prefill $A --backend gpu:nvidia --batch 1024 --n 8192 2>&1 | grep prefill
TN_ATT_CH=64 TN_GEMV_MAX=8 TN_SMALL_MAX=8 $T bench prefill $A --backend gpu:nvidia --batch 1024 --n 8192 2>&1 | grep prefill
"
