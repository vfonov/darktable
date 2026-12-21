#!/bin/bash
# install LaKDNet defocus and motion deblurring models for darktable's AI task
# "deblur" into a darktable configdir (local use only; these models are
# not in any public model list)
#
#   install_model.sh [--copy] [--active] CONFIGDIR MODEL [MODEL...]
#   install_model.sh [--copy] --models-dir DIR MODEL [MODEL...]
#
# CONFIGDIR: the models go to CONFIGDIR/models/<model id>/ and
# CONFIGDIR/darktablerc gets plugins/ai/models_path=CONFIGDIR/models and
# plugins/ai/enabled=TRUE. the first model becomes the active deblur
# model if none is set yet, or always with --active. run it while
# darktable is not running on that configdir: darktable rewrites
# darktablerc on exit. switch models afterwards in the neural restore
# deblur tab or in preferences > AI.
# --models-dir writes the model folders straight into DIR (for example
# ~/.local/share/darktable/models, darktable's default when
# plugins/ai/models_path is empty) and touches no darktablerc.
# --copy copies the ONNX file instead of symlinking it.
# --coreml also writes model_coreml.onnx, a copy fixed at 1024x1024 px
# that ONNX Runtime's CoreML provider can run (default on macOS, not for
# the int8 models); --no-coreml does not. it needs the Python modules
# onnx and onnxslim, in COREML_PYTHON (default python3). without the
# copy, darktable keeps the model off CoreML
#
# MODEL (model id deblur-lakdnet-MODEL):
#   lfdpdd-s        train_on_lfdpdd_s fp32 (runner-up: faster, smaller)
#   lfdpdd-s-fp16   train_on_lfdpdd_s fp16 weights, fp32 I/O
#   lfdpdd-s-int8   train_on_lfdpdd_s dynamic int8 Conv weights
#   dpdd-l          train_on_dpdd_l fp32 (recommended, large)
#   dpdd-s          train_on_dpdd_s fp32
#   lfdof-s         train_on_lfdof_s fp32
#   realj-s         train_on_realj_s fp32 (motion blur, RealBlur-J)
#   realj-s-fp16    train_on_realj_s fp16 weights (LayerNorm fp32), fp32 I/O
#   realj-l         train_on_realj_l fp32 (motion blur, large)
#   realj-l-fp16    train_on_realj_l fp16 weights (LayerNorm fp32), fp32 I/O
# the RealBlur-R checkpoints (train_on_realr_*) expect linear input,
# which the deblur task does not provide; they are refused
#
# where the files come from: <dir>/<checkpoint>/ of the ONNX
# export (model_meta.json and lakdnet_<checkpoint>_<precision>.onnx).
# model.onnx in the model folder points at the ONNX file; config.json is
# written here from model_meta.json (tile, overlap, padding multiple,
# licence, source), so install with this script rather than by hand.
#
# environment:
#   LAKDNET_MODELS  export directories, separated by ':', searched in
#                   order for each checkpoint (default models/lakdnet,
#                   relative to the top of the darktable source tree, two
#                   levels above this script)
#   COREML_PYTHON   Python with onnx and onnxslim for --coreml

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
LAKDNET_MODELS=${LAKDNET_MODELS:-$ROOT/models/lakdnet}
COPY=0
ACTIVE=0
MODELS_ONLY=
COREML=0
[ "$(uname)" = Darwin ] && COREML=1
COREML_PYTHON=${COREML_PYTHON:-python3}
COREML_TILE=1024

die() { echo "install_model.sh: $*" >&2; exit 1; }
# absolute path with symlinks resolved, the target need not exist
# (realpath -m is GNU only, macOS has no -m)
abspath() { python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$1"; }

args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --models-dir) MODELS_ONLY=$2; shift 2 ;;
    --copy) COPY=1; shift ;;
    --active) ACTIVE=1; shift ;;
    --coreml) COREML=1; shift ;;
    --no-coreml) COREML=0; shift ;;
    -h|--help) sed -n '2,/^$/p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) args+=("$1"); shift ;;
  esac
done

if [ -n "$MODELS_ONLY" ]; then
  MODELS_DIR=$(abspath "$MODELS_ONLY")
  # bash 3.2 (macOS) treats an empty "${args[@]}" as unbound under set -u
  models=(${args[@]+"${args[@]}"})
else
  [ ${#args[@]} -ge 2 ] || die "usage: install_model.sh CONFIGDIR MODEL [MODEL...] (see --help)"
  CONFIGDIR=$(abspath "${args[0]}")
  case "$CONFIGDIR" in
    "$HOME/.config/darktable"|"$HOME/.config/darktable/"*) die "refusing to touch the real darktable configdir" ;;
  esac
  MODELS_DIR=$CONFIGDIR/models
  models=("${args[@]:1}")
fi
[ ${#models[@]} -gt 0 ] || die "no model given (see --help)"
mkdir -p "$MODELS_DIR"

installed=()
for m in "${models[@]}"; do
  prec=fp32
  case "$m" in
    lfdpdd-s|lfdpdd-s-fp16|lfdpdd-s-int8)
      ckpt=train_on_lfdpdd_s
      [[ "$m" == *-fp16 ]] && prec=fp16
      [[ "$m" == *-int8 ]] && prec=int8 ;;
    dpdd-l) ckpt=train_on_dpdd_l ;;
    dpdd-s) ckpt=train_on_dpdd_s ;;
    lfdof-s) ckpt=train_on_lfdof_s ;;
    realj-s|realj-s-fp16|realj-l|realj-l-fp16)
      ckpt=train_on_${m%-fp16}; ckpt=${ckpt/-/_}
      [[ "$m" == *-fp16 ]] && prec=fp16 ;;
    realr-*) die "$m: the RealBlur-R models expect linear input, which the deblur task does not provide" ;;
    *) die "unknown model $m (see --help)" ;;
  esac
  meta=
  IFS=: read -ra dirs <<< "$LAKDNET_MODELS"
  for dir in "${dirs[@]}"; do
    [ -f "$dir/$ckpt/model_meta.json" ] && { meta="$dir/$ckpt/model_meta.json"; break; }
  done
  [ -n "$meta" ] || die "no $ckpt/model_meta.json in $LAKDNET_MODELS (set LAKDNET_MODELS)"
  id=deblur-lakdnet-$m
  d="$MODELS_DIR/$id"
  mkdir -p "$d"
  rm -f "$d/model_coreml.onnx"
  python3 - "$meta" "$prec" "$id" "$d" "$COPY" <<'PY'
import json, os, shutil, sys
meta_path, prec, model_id, d, copy = sys.argv[1:6]
meta = json.load(open(meta_path))
if prec not in meta["files"]:
    sys.exit(f"install_model.sh: {meta['checkpoint']} has no {prec} export")
src = os.path.join(os.path.dirname(meta_path), meta["files"][prec]["file"])
if not os.path.isfile(src):
    sys.exit(f"install_model.sh: missing {src}")
dst = os.path.join(d, "model.onnx")
if os.path.lexists(dst):
    os.remove(dst)
if copy == "1":
    shutil.copyfile(src, dst)
else:
    os.symlink(os.path.realpath(src), dst)
shutil.copyfile(meta_path, os.path.join(d, "model_meta.json"))
if meta["padding"]["mode"] != "reflect" or meta["padding"]["where"] != "bottom and right only":
    sys.exit("install_model.sh: darktable implements bottom/right reflect padding only")
if meta["input"].get("transfer", "srgb") != "srgb":
    sys.exit("install_model.sh: darktable feeds deblur models sRGB-encoded input, "
             f"{meta['checkpoint']} expects {meta['input']['transfer']}")
if not meta["tiling"]["blending"].startswith("linear ramp"):
    sys.exit("install_model.sh: darktable implements linear ramp tile blending only")
size = meta["size"]
# readable name for the model combobox: training photos, size, precision
photos = {"dpdd": "real photos", "lfdof": "synthetic",
          "lfdpdd": "synthetic + real photos",
          "realj": "motion blur, real photos"}[
    meta["checkpoint"].replace("train_on_", "").rsplit("_", 1)[0]]
bits = {"fp32": "32bit", "fp16": "16bit", "int8": "8bit"}[prec]
cfg = {
    "id": model_id,
    "name": f"{photos}, {size[0]}-{bits}",
    "description": f"{meta['model']} ({size}), "
                   f"training data: {meta['training_data']}, {prec}",
    "task": "deblur",
    "arch": "lakdnet",
    "backend": "onnx",
    "version": "1.0",
    "license": meta["license"],
    "source": meta["repo"] + " (commit " + meta["repo_commit"] + ")",
    "checkpoint": meta["checkpoint"],
    "weights_url": meta["weights_url"],
    "precision": prec,
    "attributes": {
        "input_sizes": [meta["tiling"]["tile"]],
        "overlap": meta["tiling"]["overlap"],
        "pad_multiple": meta["padding"]["multiple"],
        "tile_blend": "linear",
    },
}
# peak memory of the deblur task in MB: [base, per megapixel of tile] per
# ONNX Runtime CPU arena ("exact", none "off"), measured with the CPU
# provider: peak RSS of test_deblur_task on one tile of 512, 768 and 1024
# px, less the 40 MB of the process before the model loads, fitted and
# rounded up to cover every point. darktable picks the tile and arena
# from it, see dt_restore_deblur_plan_memory()
small = {"exact": [150, 4600], "off": [150, 2550]}
memory = {
    "dpdd-l": {"exact": [250, 6100], "off": [250, 3800]},
    "lfdpdd-s": small, "dpdd-s": small, "lfdof-s": small, "realj-s": small,
    "lfdpdd-s-fp16": {"exact": [200, 4750], "off": [200, 3100]},
    "lfdpdd-s-int8": {"exact": [150, 4450], "off": [100, 2550]},
    "realj-s-fp16": {"exact": [200, 4700], "off": [200, 3100]},
    "realj-l": {"exact": [250, 6050], "off": [250, 3800]},
    "realj-l-fp16": {"exact": [250, 6700], "off": [250, 4650]},
}.get(model_id.replace("deblur-lakdnet-", ""))
if memory:
    cfg["attributes"]["memory_mb"] = memory
with open(os.path.join(d, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
  coreml_made=0
  if [ $COREML = 1 ] && [ "$prec" != int8 ]; then
    if "$COREML_PYTHON" - "$d/model.onnx" "$d/model_coreml.onnx" $COREML_TILE <<'PY'
# fix the dynamic height and width of the input, then let onnxslim fold
# the shape arithmetic that depended on them: CoreML builds the result
# in 4 partitions instead of 487, and runs it in MLProgram format
import sys
try:
    import onnx, onnxslim
except ImportError as e:
    sys.exit(f"install_model.sh: no CoreML copy, {e} (set COREML_PYTHON)")
src, dst, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(src)
names = {d.dim_param for d in m.graph.input[0].type.tensor_type.shape.dim[2:]}
for vi in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
    for d in vi.type.tensor_type.shape.dim:
        if d.dim_param and d.dim_param in names:
            d.dim_value = size
onnx.save(onnxslim.slim(m), dst)
PY
    then
      coreml_made=1
    else
      rm -f "$d/model_coreml.onnx"
    fi
  fi
  python3 - "$d/config.json" $coreml_made $COREML_TILE <<'PY'
import json, sys
path, made, size = sys.argv[1], sys.argv[2] == "1", int(sys.argv[3])
cfg = json.load(open(path))
if made:
    # ONNX Runtime runs only this copy on CoreML, model.onnx on the CPU
    # provider. 8.5 GB measured for dpdd-l at 1024 px (Activity Monitor;
    # CoreML memory is not the process's own), assumed for the others
    cfg["attributes"]["coreml_model"] = "model_coreml.onnx"
    cfg["attributes"]["coreml_input_size"] = size
    cfg["attributes"].setdefault("memory_mb", {})["coreml"] = [500, 7700]
    cfg["coreml_format"] = {"model_coreml": "MLProgram"}
else:
    # with dynamic shapes, CoreML took over 100 GB on a 32 GB Mac and got
    # darktable killed, even with 768 px tiles: ONNX Runtime's CPU
    # provider runs the model there
    cfg["attributes"]["skip_providers"] = ["CoreML"]
with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
  echo "installed $id in $d$([ $coreml_made = 1 ] && echo ", with a CoreML copy")"
  installed+=("$id")
done

if [ -n "$MODELS_ONLY" ]; then
  echo "choose the deblur model in the neural restore deblur tab or in preferences > AI"
  exit 0
fi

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
setkey plugins/ai/enabled TRUE
if [ $ACTIVE = 1 ] || ! grep -q "^plugins/ai/models/active/deblur=." "$rc"; then
  setkey plugins/ai/models/active/deblur "${installed[0]}"
fi
echo "darktablerc: $rc (active deblur model: $(sed -n 's|^plugins/ai/models/active/deblur=||p' "$rc"))"
