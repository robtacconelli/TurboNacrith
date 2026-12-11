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

# tests/golden/v1/streams.orig (2,600 B) compressed with default settings: 701 B, format
# version 1, made on Linux (CPU AVX2, NVIDIA Vulkan and lavapipe give the same bytes). It
# depends on the creator string "tn 0.2.0-preview.2" in the header, so it also catches a
# changed package version. (0.2.0-preview.1 wrote 701 B with SHA-256 12ff090d...; release
# 0.1.0-preview.1 wrote 697 B, draft format 0.)
SAMPLE=$ROOT/tests/golden/v1/streams.orig
WANT=8e4b7b253adfeb90e1b5c338cb9b5927724b651d5596a663cc6be09f43513b29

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
