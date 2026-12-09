#!/usr/bin/env bash
# Release notes for version $1 (without the leading v): a fixed header with the preview warning
# and the packages, then the version's section of CHANGELOG.md. Prints Markdown.
set -euo pipefail
VERSION=$1
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SECTION=$(awk -v v="$VERSION" '
  /^## / { if (found) exit; if (index($0, "## " v " ") == 1 || $0 == "## " v) { found = 1; next } }
  found { print }' "$ROOT/CHANGELOG.md")
if [ -z "$SECTION" ]; then
  echo "release-notes.sh: no section for $VERSION in CHANGELOG.md" >&2
  exit 1
fi
cat <<EOF
> [!WARNING]
> **Preview.** The \`.tnc\` file format is **draft version 0 and not frozen**: files made with this release may
> not open in later versions. Keep your originals.

| package | for |
|---|---|
| \`turbonacrith-$VERSION-windows-x86_64.zip\` | Windows 10/11, x86-64 (unsigned: SmartScreen asks once) |
| \`turbonacrith-$VERSION-macos-arm64.zip\` | macOS 11+, Apple Silicon (ad-hoc signed, not notarized: allow it in Privacy & Security) |
| \`turbonacrith-$VERSION-macos-x86_64.zip\` | macOS 11+, Intel |
| \`turbonacrith-$VERSION-linux-x86_64.tar.gz\` | Linux x86-64, glibc 2.35+ |

Each package holds \`tn\` (command line), \`turbonacrith-gui\` (desktop app; on macOS also \`TurboNacrith.app\`),
README.txt, LICENSE, NOTICE and THIRD-PARTY-LICENSES. Check downloads against \`SHA256SUMS\`. The SmolLM2-135M
model (about 270 MB) is downloaded from Hugging Face on first use and verified by SHA-256. Every package was
unpacked and smoke-tested on its own platform by the release workflow before upload: CPU compression of a fixed
sample gave the byte-identical Linux reference file, and the round trip gave the original back (the macOS Intel
package ran under Rosetta 2 on an Apple Silicon runner).

$SECTION
EOF
