# Shared settings of the developer scripts (sourced, not run). Everything machine-specific
# comes from the environment; see scripts/README.md.
#
#   TN_DEV_ENV        optional file sourced first (toolchain paths, TMPDIR, TURBONACRITH_MODEL_DIR, ...)
#   CARGO_TARGET_DIR  cargo's target folder (default: target/ in the repository)
#   TN_BIN            the tn binary (default: $CARGO_TARGET_DIR/release/tn)
#   TN_TEST_TEXT      the standard test text, alice29.txt of the Canterbury corpus (ALICE is accepted too)
#   TN_GPU            the GPU backend the benchmark scripts time (default: gpu = the first adapter)
#   TN_GPU_LOCK       optional lock file: GPU and timing work runs under `flock $TN_GPU_LOCK` when set

unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
if [ -n "${TN_DEV_ENV:-}" ]; then
  # shellcheck disable=SC1090
  . "$TN_DEV_ENV"
fi
TN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$TN_ROOT" || exit 2
TN_TARGET=${CARGO_TARGET_DIR:-$TN_ROOT/target}
TN_BIN=${TN_BIN:-$TN_TARGET/release/tn}
TN_TEST_TEXT=${TN_TEST_TEXT:-${ALICE:-}}
TN_GPU=${TN_GPU:-gpu}

# The test text, or exit with a note when it is not set.
tn_need_text() {
  if [ -z "$TN_TEST_TEXT" ] || [ ! -f "$TN_TEST_TEXT" ]; then
    echo "$(basename "$0"): set TN_TEST_TEXT to alice29.txt (Canterbury corpus, 152,089 bytes)" >&2
    exit 2
  fi
}

# Run a command under the GPU lock when TN_GPU_LOCK is set, else directly.
tn_locked() {
  if [ -n "${TN_GPU_LOCK:-}" ]; then flock "$TN_GPU_LOCK" "$@"; else "$@"; fi
}
