#!/bin/bash
# install the local depth models for darktable's AI task "depth" (local
# use only; only Depth Pro can also be downloaded in preferences > AI)
#
#   install_ai_models.sh [--to DIR | --configdir DIR]         list the models
#   install_ai_models.sh [--to DIR] [--link] MODEL [MODEL...]  install them
#   install_ai_models.sh --configdir DIR [--copy] MODEL [MODEL...]
#
# --to DIR: the model folders go straight into DIR, by default
# ${XDG_DATA_HOME:-~/.local/share}/darktable/models, where darktable
# looks when plugins/ai/models_path is not set (also on macOS). the ONNX
# files are copied, so the source tree can be removed afterwards; --link
# symlinks them instead.
# --configdir DIR: a test configdir. the models go to DIR/models,
# symlinked unless --copy, and DIR/darktablerc gets
# plugins/ai/models_path and plugins/ai/enabled. run it while darktable
# is not running on that configdir.
#
# MODEL (tools/depthfocus/install_model.sh):
#   depthpro[-fp16]                downloaded to DEPTHPRO_SRC if missing
#   unidepth-{s,b,l}[-fp16|-int8]  from UNIDEPTH_SRC
# choose the model in the depth focus module.
#
# environment (defaults relative to the top of the source tree):
#   DEPTHPRO_SRC    Depth Pro download directory (models/depthpro-onnx)
#   UNIDEPTH_SRC    UniDepth exports (models/unidepth-v2)
#
# written for bash 3.2 and BSD tools as well (macOS)

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
export DEPTHPRO_SRC=${DEPTHPRO_SRC:-$ROOT/models/depthpro-onnx}
export UNIDEPTH_SRC=${UNIDEPTH_SRC:-$ROOT/models/unidepth-v2}

die() { echo "install_ai_models.sh: $*" >&2; exit 1; }

DIR=${XDG_DATA_HOME:-$HOME/.local/share}/darktable/models
CONFIGDIR=
LINK=
models=()
while [ $# -gt 0 ]; do
  case "$1" in
    --to) DIR=${2:?}; shift 2 ;;
    --configdir) CONFIGDIR=${2:?}; shift 2 ;;
    --copy) LINK=0; shift ;;
    --link) LINK=1; shift ;;
    -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) models+=("$1"); shift ;;
  esac
done
[ -n "$CONFIGDIR" ] && DIR=$CONFIGDIR/models
# copy into a real models folder, link into a test configdir
[ -n "$LINK" ] || { [ -n "$CONFIGDIR" ] && LINK=1 || LINK=0; }

# darktable model id of a model name, empty if unknown
model_id() {
  case "$1" in
    depthpro|depthpro-fp16) echo "depth-$1" ;;
    unidepth-[sbl]|unidepth-[sbl]-fp16|unidepth-[sbl]-int8)
      local size=${1#unidepth-} label prec=
      case $size in *-fp16) prec=-fp16 ;; *-int8) prec=-int8 ;; esac
      case ${size%%-*} in s) label=small ;; b) label=base ;; l) label=large ;; esac
      echo "depth-unidepth-v2-$label$prec" ;;
    *) echo "" ;;
  esac
}

# size of the files a model installs, empty if they are not there
source_size() {
  local files=()
  case "$1" in
    depthpro) files=("$DEPTHPRO_SRC/onnx/model.onnx" "$DEPTHPRO_SRC/onnx/model.onnx_data") ;;
    depthpro-fp16) files=("$DEPTHPRO_SRC/onnx/model_fp16.onnx") ;;
    unidepth-*)
      local size=${1#unidepth-} prec=fp32
      case $size in *-fp16) prec=fp16 ;; *-int8) prec=int8 ;; esac
      local d="$UNIDEPTH_SRC/vit${size%%-*}"
      files=("$d/image_dyn_$prec" "$d/cam_dyn_$prec") ;;
  esac
  local f
  for f in ${files[@]+"${files[@]}"}; do [ -e "$f" ] || return 0; done
  [ ${#files[@]} -gt 0 ] && du -chL "${files[@]}" | tail -n 1 | cut -f1
  return 0
}

if [ ${#models[@]} -eq 0 ]; then
  echo "models (installed means present in $DIR):"
  for name in depthpro depthpro-fp16 \
              unidepth-s unidepth-s-fp16 unidepth-s-int8 \
              unidepth-b unidepth-b-fp16 unidepth-b-int8 \
              unidepth-l unidepth-l-fp16 unidepth-l-int8; do
    id=$(model_id "$name")
    size=$(source_size "$name")
    if [ -z "$size" ]; then
      # Depth Pro is downloaded by the installer, the others need the local export
      case "$name" in depthpro*) size="(download)" ;; *) continue ;; esac
    fi
    state=
    [ -e "$DIR/$id/model.onnx" ] && state=", installed"
    printf '  %-16s %10s%s\n' "$name" "$size" "$state"
  done
  echo "install with: $(basename "$0") MODEL [MODEL...]"
  exit 0
fi

for m in "${models[@]}"; do
  [ -n "$(model_id "$m")" ] || die "unknown model $m (see --help)"
done

copy=()
[ "$LINK" = 1 ] || copy=(--copy)
if [ -n "$CONFIGDIR" ]; then
  "$ROOT/tools/depthfocus/install_model.sh" ${copy[@]+"${copy[@]}"} --configdir "$CONFIGDIR" "${models[@]}"
else
  "$ROOT/tools/depthfocus/install_model.sh" ${copy[@]+"${copy[@]}"} --models-dir "$DIR" "${models[@]}"
fi
