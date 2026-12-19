#!/bin/bash
# build test_deblur_task against a darktable build tree (default build-container),
# with the compiler flags cmake uses for src/common/ai/restore_rgb.c
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUILD=${1:-$ROOT/build-container}
OUT=${2:-$BUILD/test_deblur_task}
flags=$(python3 - "$BUILD/compile_commands.json" <<'PY'
import json, shlex, sys
e = [e for e in json.load(open(sys.argv[1])) if e["file"].endswith("common/ai/restore_rgb.c")][0]
args = shlex.split(e["command"])[1:]
skip = {"-o", "-c"}
out, i = [], 0
while i < len(args):
    if args[i] in skip:
        i += 2
        continue
    if not args[i].endswith(".c") and args[i] != "-Dlib_darktable_EXPORTS":
        out.append(args[i])
    i += 1
print(shlex.join(out))
PY
)
eval cc $flags -o "$OUT" "$ROOT/tools/deblur/test_deblur_task.c" \
  -L"$BUILD/bin" -ldarktable -Wl,-rpath,"$BUILD/bin" \
  $(pkg-config --libs glib-2.0 gtk+-3.0 json-glib-1.0) -lm
echo "$OUT"
