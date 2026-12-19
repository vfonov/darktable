#!/bin/bash
# copy LaKDNet defocus and motion deblurring models into the darktable models folder
# of this machine (local use only; these models are not in any public
# model list)
#
#   deploy_models.sh [--to DIR]                      list the models
#   deploy_models.sh MODEL [MODEL...] [--to DIR]     copy them
#
# DIR defaults to ${XDG_DATA_HOME:-~/.local/share}/darktable/models, where
# darktable looks when plugins/ai/models_path is not set. the ONNX file is
# copied, not linked, so the source tree can be removed afterwards. choose
# the model in the neural restore deblur tab or in preferences > AI.
#
# MODEL: as for install_model.sh (dpdd-l recommended, lfdpdd-s, ...).
# LAKDNET_MODELS overrides where the ONNX export is read from (default
# models/lakdnet, then LaKDNet/models/lakdnet at the top of the source
# tree; several directories separated by ':').

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
export LAKDNET_MODELS=${LAKDNET_MODELS:-$ROOT/models/lakdnet:$ROOT/LaKDNet/models/lakdnet}
DIR=${XDG_DATA_HOME:-$HOME/.local/share}/darktable/models
models=()
while [ $# -gt 0 ]; do
  case "$1" in
    --to) DIR=${2:?}; shift 2 ;;
    -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) models+=("$1"); shift ;;
  esac
done
if [ ${#models[@]} -eq 0 ]; then
  # the names install_model.sh knows, with the ONNX file each one copies
  echo "models in $LAKDNET_MODELS:"
  found=0
  for entry in "dpdd-l train_on_dpdd_l fp32 recommended" \
               "lfdpdd-s train_on_lfdpdd_s fp32 runner-up: faster" \
               "lfdpdd-s-fp16 train_on_lfdpdd_s fp16" \
               "lfdpdd-s-int8 train_on_lfdpdd_s int8" \
               "dpdd-s train_on_dpdd_s fp32" \
               "lfdof-s train_on_lfdof_s fp32" \
               "realj-s train_on_realj_s fp32 motion blur" \
               "realj-s-fp16 train_on_realj_s fp16 motion blur" \
               "realj-l train_on_realj_l fp32 motion blur" \
               "realj-l-fp16 train_on_realj_l fp16 motion blur"; do
    read -r name ckpt prec note <<< "$entry"
    f=
    IFS=: read -ra dirs <<< "$LAKDNET_MODELS"
    for dir in "${dirs[@]}"; do
      [ -f "$dir/$ckpt/lakdnet_${ckpt}_$prec.onnx" ] && { f=$dir/$ckpt/lakdnet_${ckpt}_$prec.onnx; break; }
    done
    [ -n "$f" ] || continue
    found=1
    state=
    [ -f "$DIR/deblur-lakdnet-$name/model.onnx" ] && state=", installed"
    printf '  %-14s %5s  %s%s\n' "$name" "$(du -hL "$f" | cut -f1)" "${note:-$prec}" "$state"
  done
  [ $found = 1 ] || echo "  none (set LAKDNET_MODELS)"
  echo "copy with: $(basename "$0") MODEL [MODEL...] (into $DIR)"
  exit 0
fi

"$HERE/install_model.sh" --copy --models-dir "$DIR" "${models[@]}"
