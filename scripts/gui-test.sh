#!/usr/bin/env bash
# Build and test the GUI crate without a display. Everything stays on /work.
#   scripts/gui-test.sh                 all tn-gui tests
#   scripts/gui-test.sh --test screens  only the screenshot renderer
set -euo pipefail
unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
source /work/rust/env.sh
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR=/work/rust/target-gui
export TURBONACRITH_TEST_DIR=/work/rust/tmp/tn-gui-test
export TURBONACRITH_CONFIG_DIR=$TURBONACRITH_TEST_DIR/config
export TMPDIR=$TURBONACRITH_TEST_DIR/tmp
mkdir -p "$TURBONACRITH_CONFIG_DIR" "$TMPDIR"
# the window is drawn by the software Vulkan driver; the engine tests pick their own device
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/lvp_icd.json}
exec nice -n 10 cargo test -j 6 -p tn-gui "$@"
