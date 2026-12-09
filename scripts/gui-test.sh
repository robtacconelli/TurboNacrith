#!/usr/bin/env bash
# Build and test the GUI crate without a display (the window tests render offscreen through wgpu).
#   scripts/gui-test.sh                 all tn-gui tests
#   scripts/gui-test.sh --test screens  only the screenshot renderer (writes docs/screenshots/*.png)
#
#   TN_GUI_TARGET_DIR      cargo target folder for these tests (default: $CARGO_TARGET_DIR, else target/)
#   TURBONACRITH_TEST_DIR  where the tests make their files (default: $TMPDIR/tn-gui-test)
#   VK_ICD_FILENAMES       Vulkan driver for the window (default: lavapipe when its ICD file exists)
#   TN_DEV_ENV: see scripts/common.sh. The real-model test needs TURBONACRITH_MODEL_DIR or the cache.
set -euo pipefail
. "$(dirname "$0")/common.sh"
export CARGO_TARGET_DIR=${TN_GUI_TARGET_DIR:-$TN_TARGET}
export TURBONACRITH_TEST_DIR=${TURBONACRITH_TEST_DIR:-${TMPDIR:-/tmp}/tn-gui-test}
export TURBONACRITH_CONFIG_DIR=$TURBONACRITH_TEST_DIR/config
export TMPDIR=$TURBONACRITH_TEST_DIR/tmp
mkdir -p "$TURBONACRITH_CONFIG_DIR" "$TMPDIR"
# the window is drawn by the software Vulkan driver; the engine tests pick their own device
LVP=/usr/share/vulkan/icd.d/lvp_icd.json
if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -f "$LVP" ]; then export VK_ICD_FILENAMES=$LVP; fi
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-6}
exec nice -n 10 cargo test -p tn-gui "$@"
