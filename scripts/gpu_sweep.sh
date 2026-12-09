#!/bin/bash
unset DISPLAY XAUTHORITY
. /work/rust/env.sh  # TMPDIR, TURBONACRITH_MODEL_DIR (never download into ~/.cache)
cd "$(dirname "$0")/.."
A=/work/basalt-smol/Nacrith-GPU/benchmark/alice29.txt
flock /work/basalt-smol/.tmp/gpu-bench.lock bash -c "
date -u; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
for sm in 16 32 64; do echo small_max=\$sm; TN_SMALL_MAX=\$sm target/release/tn bench decode $A --backend gpu:nvidia --seqs 32,48 --context 1024 --steps 32 2>&1 | grep decode; done
date -u"
