#!/bin/bash
# install depth models for darktable's AI task "depth" into a darktable
# configdir (local use only; of these models only Depth Pro can also be
# downloaded in preferences > AI)
#
#   install_model.sh [--configdir DIR] [--copy] MODEL [MODEL...]
#   install_model.sh --models-dir DIR [--copy] MODEL [MODEL...]
#
# DIR defaults to tools/depthfocus/work/dt-config, a throwaway configdir.
# --models-dir writes the model folders straight into DIR (for example
# ~/.local/share/darktable/models, the default when plugins/ai/models_path
# is empty) and touches no darktablerc; choose the model in the module
#
# MODEL is one of
#   depthpro[-fp16]               Depth Pro, onnx-community/DepthPro-ONNX
#                                 (Apple ASCL), downloaded if missing
#   unidepth-{s,b,l}[-fp16|-int8] UniDepth V2 ViT-S/B/L dynamic-shape exports
#                                 (CC BY-NC 4.0), from the local export
#
# models go to DIR/models/<model id>/ (config.json + ONNX files, symlinked
# unless --copy) and DIR/darktablerc gets plugins/ai/models_path=DIR/models
# and plugins/ai/enabled=TRUE. run it while darktable is not running on
# that configdir: darktable rewrites darktablerc on exit. the depth focus
# module lists every installed depth model and uses UniDepth (largest
# first) until another one is chosen there.
#
# where the files come from (UNIDEPTH_SRC/<vit>/<graph>_<precision>/):
#   depth-unidepth-v2-small  vits/   ViT-S
#   depth-unidepth-v2-base   vitb/   ViT-B
#   depth-unidepth-v2-large  vitl/   ViT-L
#     model.onnx       image_dyn_fp32/model.onnx  image only, dynamic shape
#     model_cam.onnx   cam_dyn_fp32/model.onnx    also takes the focal length
#     model_meta.json  image_dyn_fp32/model_meta.json
#   depth-depthpro       DEPTHPRO_SRC/onnx/model.onnx + model.onnx_data
#   depth-depthpro-fp16  DEPTHPRO_SRC/onnx/model_fp16.onnx -> model.onnx
#   config.json is written here (it carries the preprocessing bounds of
#   model_meta.json), so install with this script rather than by hand
#
# environment:
#   DEPTHPRO_SRC   Depth Pro download directory (default models/depthpro-onnx)
#   UNIDEPTH_SRC   UniDepth exports (default models/unidepth-v2)
#   both relative to the top of the darktable source tree, two levels above
#   this script

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
CONFIGDIR=$HERE/work/dt-config
COPY=0
MODELS_ONLY=
DEPTHPRO_SRC=${DEPTHPRO_SRC:-$ROOT/models/depthpro-onnx}
UNIDEPTH_SRC=${UNIDEPTH_SRC:-$ROOT/models/unidepth-v2}
DEPTHPRO_REPO=https://huggingface.co/onnx-community/DepthPro-ONNX
DEPTHPRO_COMMIT=feefb662b967b477367485dc4f133aeecd638ba4

die() { echo "install_model.sh: $*" >&2; exit 1; }
# absolute path with symlinks resolved, the target need not exist
# (realpath -m is GNU only; macOS has no -m, and no realpath before 13)
abspath() { python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$1"; }

models=()
while [ $# -gt 0 ]; do
  case "$1" in
    --configdir) CONFIGDIR=$2; shift 2 ;;
    --models-dir) MODELS_ONLY=$2; shift 2 ;;
    --copy) COPY=1; shift ;;
    -h|--help) sed -n '2,/^$/p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) models+=("$1"); shift ;;
  esac
done
[ ${#models[@]} -gt 0 ] || die "no model given (see --help)"

case "$(abspath "$CONFIGDIR")" in
  "$HOME/.config/darktable"|"$HOME/.config/darktable/"*) die "refusing to touch the real darktable configdir" ;;
esac
if [ -n "$MODELS_ONLY" ]; then
  MODELS_DIR=$(abspath "$MODELS_ONLY")
else
  MODELS_DIR=$(abspath "$CONFIGDIR/models")
fi
mkdir -p "$MODELS_DIR"

place() {  # place SRC DEST: symlink or copy one file
  [ -f "$1" ] || die "missing $1"
  rm -f "$2"
  if [ $COPY = 1 ]; then cp "$1" "$2"; else ln -s "$(abspath "$1")" "$2"; fi
}

fetch_depthpro() {  # fetch_depthpro FILE...: download missing files, pinned commit
  mkdir -p "$DEPTHPRO_SRC/onnx"
  for f in "$@"; do
    [ -s "$DEPTHPRO_SRC/$f" ] && continue
    echo "downloading $f"
    curl -fL --retry 3 -o "$DEPTHPRO_SRC/$f.part" "$DEPTHPRO_REPO/resolve/$DEPTHPRO_COMMIT/$f"
    mv "$DEPTHPRO_SRC/$f.part" "$DEPTHPRO_SRC/$f"
  done
}

write_config() {  # write_config DIR ID NAME DESCRIPTION ARCH LICENSE SOURCE ATTRIBUTES_JSON
  cat > "$1/config.json" <<EOF
{
  "id": "$2",
  "name": "$3",
  "description": "$4",
  "task": "depth",
  "arch": "$5",
  "backend": "onnx",
  "version": "1.0",
  "license": "$6",
  "source": "$7",
  "attributes": $8
}
EOF
}

# peak memory of one estimate in MB, the manifest's "memory_mb": [base,
# per megapixel] per ONNX Runtime CPU arena ("default", none "off"),
# measured with the CPU provider: peak RSS of test_depth_task on a
# 1536x1024 grid with a focal length, less the 40 MB of the process
# before the model loads, rounded up to 50 MB. the input size is fixed,
# so 0 per megapixel. darktable refuses to estimate when the system has
# not that much free
memory_json() {  # memory_json ID
  case $1 in
    depth-depthpro)                echo 14400 7900 ;;
    depth-depthpro-fp16)           echo 13100 7300 ;;
    depth-unidepth-v2-small)       echo 2200 1250 ;;
    depth-unidepth-v2-small-fp16)  echo 2300 1450 ;;
    depth-unidepth-v2-small-int8)  echo 1900 1050 ;;
    depth-unidepth-v2-base)        echo 3300 2050 ;;
    depth-unidepth-v2-base-fp16)   echo 3550 2450 ;;
    depth-unidepth-v2-base-int8)   echo 2600 1550 ;;
    depth-unidepth-v2-large)       echo 5600 4200 ;;
    depth-unidepth-v2-large-fp16)  echo 6250 4650 ;;
    depth-unidepth-v2-large-int8)  echo 3800 2350 ;;
  esac | while read -r on off; do
    echo "\"memory_mb\": { \"default\": [$on, 0], \"off\": [$off, 0] }"
  done
}

installed=()
for m in "${models[@]}"; do
  case "$m" in
    depthpro|depthpro-fp16)
      if [ "$m" = depthpro ]; then
        id=depth-depthpro; files=(onnx/model.onnx onnx/model.onnx_data); prec=fp32
      else
        id=depth-depthpro-fp16; files=(onnx/model_fp16.onnx); prec=fp16
      fi
      fetch_depthpro config.json preprocessor_config.json "${files[@]}"
      d="$MODELS_DIR/$id"; mkdir -p "$d"
      if [ $prec = fp32 ]; then
        # the graph names its external data file, keep that name
        place "$DEPTHPRO_SRC/onnx/model.onnx" "$d/model.onnx"
        place "$DEPTHPRO_SRC/onnx/model.onnx_data" "$d/model.onnx_data"
      else
        place "$DEPTHPRO_SRC/onnx/model_fp16.onnx" "$d/model.onnx"
      fi
      write_config "$d" "$id" "depth pro $prec" \
        "Apple Depth Pro metric depth, $prec, ONNX from onnx-community/DepthPro-ONNX" \
        depthpro "Apple ASCL" "$DEPTHPRO_REPO (commit $DEPTHPRO_COMMIT)" "{ $(memory_json $id) }"
      ;;
    unidepth-[sbl]|unidepth-[sbl]-fp16|unidepth-[sbl]-int8)
      size=${m#unidepth-}; size=${size%%-*}
      prec=fp32; [[ "$m" == *-fp16 ]] && prec=fp16; [[ "$m" == *-int8 ]] && prec=int8
      # no ${size^^}: bash 3.2 (macOS) has no case conversion
      case $size in s) vit=vits; label=small; SIZE=S ;; b) vit=vitb; label=base; SIZE=B ;; l) vit=vitl; label=large; SIZE=L ;; esac
      id=depth-unidepth-v2-$label; [ $prec != fp32 ] && id=$id-$prec
      src="$UNIDEPTH_SRC/$vit"
      [ -d "$src/image_dyn_$prec" ] || die "no UniDepth export in $src/image_dyn_$prec"
      d="$MODELS_DIR/$id"; mkdir -p "$d"
      img_file=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['file'])" "$src/image_dyn_$prec/model_meta.json")
      cam_file=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['file'])" "$src/cam_dyn_$prec/model_meta.json")
      place "$src/image_dyn_$prec/$img_file" "$d/model.onnx"
      place "$src/cam_dyn_$prec/$cam_file" "$d/model_cam.onnx"
      # external data, if an export has it, keeps its own name
      for x in "$src/image_dyn_$prec"/*.onnx_data "$src/image_dyn_$prec"/*.data; do
        [ -f "$x" ] && place "$x" "$d/$(basename "$x")"
      done
      cp "$src/image_dyn_$prec/model_meta.json" "$d/model_meta.json"
      read -r rlo rhi plo phi mult < <(python3 -c "
import json,sys;p=json.load(open(sys.argv[1]))['preprocessing']
print(*p['ratio_bounds'],*p['pixels_bounds'],p['shape_multiple'])" "$d/model_meta.json")
      write_config "$d" "$id" "unidepth v2 $label $prec" \
        "UniDepth V2 ViT-$SIZE metric depth with confidence, $prec" \
        unidepth-v2 "CC BY-NC 4.0" "https://github.com/lpiccinelli-eth/UniDepth" \
        "{ \"camera_model\": \"model_cam.onnx\", \"ratio_min\": $rlo, \"ratio_max\": $rhi, \"pixels_min\": $plo, \"pixels_max\": $phi, \"shape_multiple\": $mult, $(memory_json $id) }"
      ;;
    *) die "unknown model $m" ;;
  esac
  echo "installed $id in $d"
  installed+=("$id")
done

if [ -n "$MODELS_ONLY" ]; then
  echo "choose the depth model in the depth focus module"
  exit 0
fi

# darktablerc: models path, AI enabled
rc="$CONFIGDIR/darktablerc"
touch "$rc"
setkey() {  # setkey KEY VALUE
  if grep -q "^$1=" "$rc"; then
    # no sed -i: GNU and BSD sed disagree on its argument
    sed "s|^$1=.*|$1=$2|" "$rc" > "$rc.tmp" && mv "$rc.tmp" "$rc"
  else
    echo "$1=$2" >> "$rc"
  fi
}
setkey plugins/ai/models_path "$MODELS_DIR"
setkey plugins/ai/enabled true
