#!/usr/bin/env bash
# CI: `cargo test` for the whole workspace. On Windows the two GUI window suites (flow,
# screens) run in a separate CI step, single-threaded (also a gate): the runner renders them
# with WARP, and in a multi-threaded run their processes crashed there.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${RUNNER_OS:-}" = Windows ]; then
    cargo test --workspace --exclude tn-gui --release --locked --no-fail-fast
    cargo test -p tn-gui --release --locked --no-fail-fast --lib --bins --test real_e2e
else
    cargo test --workspace --release --locked --no-fail-fast
fi
