#!/bin/bash
. "$(dirname "$0")/common.sh"  # TN_DEV_ENV, TN_BIN, TN_TEST_TEXT, TN_GPU, TN_GPU_LOCK
tn_need_text
A=$TN_TEST_TEXT
T=$TN_BIN
tn_locked bash -c "
date -u; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
for sm in 16 32 64; do echo small_max=\$sm; TN_SMALL_MAX=\$sm $T bench decode $A --backend $TN_GPU --seqs 32,48 --context 1024 --steps 32 2>&1 | grep decode; done
date -u"
