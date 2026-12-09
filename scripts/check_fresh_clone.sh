#!/usr/bin/env bash
# The golden check from a fresh `git clone` of this repository: what somebody who just
# cloned it will see. It catches files that exist in the working tree but are not committed
# (an ignore rule once kept tests/golden/archive.dir/src/blob.bin out, and the check passed
# here while failing on every other checkout).
#
#   scripts/check_fresh_clone.sh                 # clone HEAD, check the goldens with the tn already built
#   scripts/check_fresh_clone.sh --build         # also build tn from the clone (slow; shares the cargo target folder)
#   scripts/check_fresh_clone.sh --devices cpu   # devices for `tn golden check` (default: cpu; "all" = cpu and every adapter)
#   scripts/check_fresh_clone.sh --rev BRANCH    # another revision than HEAD
#
# Needs the model: TURBONACRITH_MODEL_DIR (or the per-user cache). Uncommitted changes are
# not part of a clone: the script says so when the working tree has some.
set -eu
unset DISPLAY XAUTHORITY
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD=0; DEVICES=cpu; REV=HEAD; TN=${TN:-}
while [ $# -gt 0 ]; do
  case "$1" in
    --build) BUILD=1; shift ;;
    --devices) DEVICES=$2; shift 2 ;;
    --rev) REV=$2; shift 2 ;;
    --tn) TN=$2; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "check_fresh_clone: unknown option $1" >&2; exit 2 ;;
  esac
done
TMP=$(mktemp -d "${TMPDIR:-/tmp}/tn-fresh-clone.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
[ -z "$(git -C "$ROOT" status --porcelain)" ] || echo "check_fresh_clone: note: the working tree has uncommitted or untracked files; they are not in the clone" >&2
git clone -q --no-hardlinks "$ROOT" "$TMP/clone"
git -C "$TMP/clone" checkout -q --detach "$(git -C "$ROOT" rev-parse "$REV")"
echo "check_fresh_clone: cloned $(git -C "$TMP/clone" rev-parse --short HEAD) into $TMP/clone ($(git -C "$TMP/clone" ls-files tests/golden | wc -l) golden files)"
if [ "$BUILD" = 1 ]; then
  ( cd "$TMP/clone" && CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target} cargo build --release -p tn-cli )
  TN=${CARGO_TARGET_DIR:-$ROOT/target}/release/tn
elif [ -z "$TN" ]; then
  if [ -n "${CARGO_TARGET_DIR:-}" ] && [ -x "$CARGO_TARGET_DIR/release/tn" ]; then TN=$CARGO_TARGET_DIR/release/tn; else TN=$ROOT/target/release/tn; fi
fi
[ -x "$TN" ] || { echo "check_fresh_clone: no tn binary at $TN (build it, or pass --build or --tn)" >&2; exit 2; }
if [ "$DEVICES" = all ]; then
  "$TN" golden check "$TMP/clone/tests/golden"
else
  "$TN" golden check "$TMP/clone/tests/golden" --devices "$DEVICES"
fi
echo "check_fresh_clone: OK"
