#!/bin/bash
# Build the CLI, then write contact sheets, metrics and index.html to
# tools/c2g/out/compare/ (see compare.py --help). darktable runs with the
# throwaway configdir /tmp/dt-c2g-test.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
make -s -C "$HERE" cli
python3 "$HERE/compare.py" "$@"
