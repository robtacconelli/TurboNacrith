#!/bin/bash
# final speed table: 3 repeats each, att8 and att16, GPU lock held
. "$(dirname "$0")/common.sh"  # TN_DEV_ENV, TN_BIN, TN_TEST_TEXT, TN_GPU, TN_GPU_LOCK
tn_need_text
A=$TN_TEST_TEXT
T=$TN_BIN
tn_locked bash -c "
date -u; git log --oneline | head -1; nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,clocks.sm --format=csv,noheader
for v in '' '--att16'; do for rep in 1 2 3; do echo \"variant=\$v rep=\$rep\"
$T bench decode $A --backend $TN_GPU --seqs 1,8,16,32,48,64,128 --context 1024 --steps 64 --cdf \$v 2>&1 | grep decode | sed 's/.*: \([0-9]* streams\).*, \([0-9.]* ms\/token\)/\1 \2/'
$T bench prefill $A --backend $TN_GPU --batch 1024 --n 8192 \$v 2>&1 | grep prefill | sed 's/.*: //'
done; done
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,clocks.sm --format=csv,noheader
"
