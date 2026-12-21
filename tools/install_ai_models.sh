#!/bin/bash
# install the local deblur and depth models for darktable's AI tasks
# "deblur" and "depth" (local use only; these models are not in any
# public model list)
#
#   install_ai_models.sh [--to DIR | --configdir DIR]         list the models
#   install_ai_models.sh [--to DIR] [--link] [--[no-]coreml] MODEL [MODEL...]
#   install_ai_models.sh --configdir DIR [--copy] [--[no-]coreml] MODEL [MODEL...]
#
# --to DIR: the model folders go straight into DIR, by default
# ${XDG_DATA_HOME:-~/.local/share}/darktable/models, where darktable
# looks when plugins/ai/models_path is not set (also on macOS). the ONNX
# files are copied, so the source tree can be removed afterwards; --link
# symlinks them instead.
# --configdir DIR: a test configdir. the models go to DIR/models,
# symlinked unless --copy, and DIR/darktablerc gets
# plugins/ai/models_path and plugins/ai/enabled; the first deblur model
# becomes the active one if none is set. run it while darktable is not
# running on that configdir.
# --coreml, --no-coreml: whether the deblur models get a fixed-size copy
# for CoreML (default on macOS; see tools/deblur/install_model.sh).
#
# MODEL, deblur (tools/deblur/install_model.sh, model id deblur-lakdnet-MODEL):
#   dpdd-l (recommended), lfdpdd-s[-fp16|-int8], dpdd-s, lfdof-s,
#   realj-s[-fp16], realj-l[-fp16] (motion blur)
# MODEL, depth (tools/depthfocus/install_model.sh):
#   depthpro[-fp16]                downloaded to DEPTHPRO_SRC if missing
#   unidepth-{s,b,l}[-fp16|-int8]  from UNIDEPTH_SRC
# choose the deblur model in the neural restore deblur tab or in
# preferences > AI, the depth model in the depth focus module.
#
# environment (defaults relative to the top of the source tree):
#   LAKDNET_MODELS  LaKDNet exports, ':'-separated (models/lakdnet)
#   DEPTHPRO_SRC    Depth Pro download directory (models/depthpro-onnx)
#   UNIDEPTH_SRC    UniDepth exports (models/unidepth-v2)
#   COREML_PYTHON   Python with onnx and onnxslim, for the CoreML copy
#
# written for bash 3.2 and BSD tools as well (macOS)

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
export LAKDNET_MODELS=${LAKDNET_MODELS:-$ROOT/models/lakdnet}
export DEPTHPRO_SRC=${DEPTHPRO_SRC:-$ROOT/models/depthpro-onnx}
export UNIDEPTH_SRC=${UNIDEPTH_SRC:-$ROOT/models/unidepth-v2}

die() { echo "install_ai_models.sh: $*" >&2; exit 1; }

DIR=${XDG_DATA_HOME:-$HOME/.local/share}/darktable/models
CONFIGDIR=
LINK=
coreml=()
models=()
while [ $# -gt 0 ]; do
  case "$1" in
    --to) DIR=${2:?}; shift 2 ;;
    --configdir) CONFIGDIR=${2:?}; shift 2 ;;
    --copy) LINK=0; shift ;;
    --link) LINK=1; shift ;;
    --coreml|--no-coreml) coreml=("$1"); shift ;;
    -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) models+=("$1"); shift ;;
  esac
done
[ -n "$CONFIGDIR" ] && DIR=$CONFIGDIR/models
# copy into a real models folder, link into a test configdir
[ -n "$LINK" ] || { [ -n "$CONFIGDIR" ] && LINK=1 || LINK=0; }

# task and darktable model id of a model name, empty task if unknown
model_id() {
  case "$1" in
    dpdd-l|dpdd-s|lfdof-s|lfdpdd-s|lfdpdd-s-fp16|lfdpdd-s-int8|realj-[sl]|realj-[sl]-fp16)
      echo "deblur deblur-lakdnet-$1" ;;
    depthpro|depthpro-fp16) echo "depth depth-$1" ;;
    unidepth-[sbl]|unidepth-[sbl]-fp16|unidepth-[sbl]-int8)
      local size=${1#unidepth-} label prec=
      case $size in *-fp16) prec=-fp16 ;; *-int8) prec=-int8 ;; esac
      case ${size%%-*} in s) label=small ;; b) label=base ;; l) label=large ;; esac
      echo "depth depth-unidepth-v2-$label$prec" ;;
    *) echo "" ;;
  esac
}

# size of the files a model installs, empty if they are not there
first_lakdnet() {  # first_lakdnet CHECKPOINT PRECISION
  local d
  IFS=: read -ra dirs <<< "$LAKDNET_MODELS"
  for d in "${dirs[@]}"; do
    [ -f "$d/$1/lakdnet_$1_$2.onnx" ] && { echo "$d/$1/lakdnet_$1_$2.onnx"; return; }
  done
}
source_size() {
  local files=()
  case "$1" in
    dpdd-l|dpdd-s|lfdof-s|lfdpdd-s*|realj-*)
      local ckpt=${1%-fp16}; ckpt=${ckpt%-int8}; ckpt=train_on_$(echo "$ckpt" | tr - _)
      local prec=fp32
      case "$1" in *-fp16) prec=fp16 ;; *-int8) prec=int8 ;; esac
      local f; f=$(first_lakdnet "$ckpt" "$prec")
      [ -n "$f" ] && files=("$f") ;;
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
  for entry in "dpdd-l deblur, recommended" "lfdpdd-s deblur, runner-up: faster" \
               "lfdpdd-s-fp16 deblur" "lfdpdd-s-int8 deblur" "dpdd-s deblur" "lfdof-s deblur" \
               "realj-s motion deblur" "realj-s-fp16 motion deblur" \
               "realj-l motion deblur" "realj-l-fp16 motion deblur" \
               "depthpro depth" "depthpro-fp16 depth" \
               "unidepth-s depth" "unidepth-s-fp16 depth" "unidepth-s-int8 depth" \
               "unidepth-b depth" "unidepth-b-fp16 depth" "unidepth-b-int8 depth" \
               "unidepth-l depth" "unidepth-l-fp16 depth" "unidepth-l-int8 depth"; do
    name=${entry%% *}; note=${entry#* }
    read -r _ id <<< "$(model_id "$name")"
    size=$(source_size "$name")
    if [ -z "$size" ]; then
      # Depth Pro is downloaded by the installer, the others need the local export
      case "$name" in depthpro*) size="(download)" ;; *) continue ;; esac
    fi
    state=
    [ -e "$DIR/$id/model.onnx" ] && state=", installed"
    printf '  %-16s %10s  %s%s\n' "$name" "$size" "$note" "$state"
  done
  echo "install with: $(basename "$0") MODEL [MODEL...]"
  exit 0
fi

deblur=()
depth=()
for m in "${models[@]}"; do
  read -r task _ <<< "$(model_id "$m")"
  case "$task" in
    deblur) deblur+=("$m") ;;
    depth) depth+=("$m") ;;
    *) die "unknown model $m (see --help)" ;;
  esac
done

copy=()
[ "$LINK" = 1 ] || copy=(--copy)
if [ ${#deblur[@]} -gt 0 ]; then
  if [ -n "$CONFIGDIR" ]; then
    "$ROOT/tools/deblur/install_model.sh" ${copy[@]+"${copy[@]}"} ${coreml[@]+"${coreml[@]}"} \
      "$CONFIGDIR" "${deblur[@]}"
  else
    "$ROOT/tools/deblur/install_model.sh" ${copy[@]+"${copy[@]}"} ${coreml[@]+"${coreml[@]}"} \
      --models-dir "$DIR" "${deblur[@]}"
  fi
fi
if [ ${#depth[@]} -gt 0 ]; then
  if [ -n "$CONFIGDIR" ]; then
    "$ROOT/tools/depthfocus/install_model.sh" ${copy[@]+"${copy[@]}"} --configdir "$CONFIGDIR" "${depth[@]}"
  else
    "$ROOT/tools/depthfocus/install_model.sh" ${copy[@]+"${copy[@]}"} --models-dir "$DIR" "${depth[@]}"
  fi
fi
