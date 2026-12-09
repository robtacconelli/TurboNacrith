#!/usr/bin/env bash
# Cross-platform smoke test of a tn binary (used by CI and by the release workflow on every
# package): version, CPU compression of a fixed sample whose .tnc must be byte-identical to
# the reference made on Linux, and the round trip back to the original.
#
#   scripts/smoke-test.sh [TN] [WORKDIR]     TN default: tn on PATH; WORKDIR default: a temp folder
#
# Needs the model (TURBONACRITH_MODEL_DIR or the per-user cache; downloaded on first use).
# TN_SMOKE_DEVICE overrides the device (default cpu).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TN=${1:-tn}
WORK=${2:-$(mktemp -d "${TMPDIR:-/tmp}/tn-smoke.XXXXXX")}
DEVICE=${TN_SMOKE_DEVICE:-cpu}
mkdir -p "$WORK"

# tests/golden/streams.orig (2,600 B) compressed with default settings: 697 B, made on Linux
# (CPU AVX2, NVIDIA Vulkan and lavapipe give the same bytes). It depends on the creator
# string "tn 0.1.0" in the header, so it also catches a changed package version.
SAMPLE=$ROOT/tests/golden/streams.orig
WANT=0dfedfc6abc9b42997d729ea974e6b324e25b8d52ecd6bd5bc78e993cf378a3e

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

echo "== $TN --version"
"$TN" --version
echo "== compress $SAMPLE on $DEVICE"
"$TN" compress "$SAMPLE" -o "$WORK/sample.tnc" --device "$DEVICE" --force
GOT=$(sha256 "$WORK/sample.tnc")
echo "sha256 $GOT ($(wc -c <"$WORK/sample.tnc" | tr -d ' ') B)"
if [ "$GOT" != "$WANT" ]; then
  echo "SMOKE FAIL: the .tnc differs from the Linux reference $WANT" >&2
  exit 1
fi
echo "== decompress on $DEVICE"
"$TN" decompress "$WORK/sample.tnc" -o "$WORK/sample.out" --device "$DEVICE" --force
if ! cmp "$SAMPLE" "$WORK/sample.out"; then
  echo "SMOKE FAIL: the round trip does not give the original back" >&2
  exit 1
fi
echo "SMOKE OK: byte-identical to the Linux reference, round trip OK"
