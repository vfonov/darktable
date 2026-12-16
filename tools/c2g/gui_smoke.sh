#!/bin/bash
# GUI smoke test for the c2g module: darktable under Xvfb, a raw opened in
# the darkroom with c2g enabled through its XMP sidecar, then a Lua script
# (darktable.gui.action) switches methods, presses "estimate from image" and
# takes screenshots with ImageMagick `import`.
#
# Uses throwaway directories only (never the user's library):
#   configdir  /tmp/dt-c2g-gui
#   images     /tmp/dt-c2g-gui-img (a copy of the raw plus its sidecar)
# Screenshots: tools/c2g/screenshots/
#
# C2G_GUI_OPENCL=1 runs with the NVIDIA OpenCL device and -d perf and lists
# where each pipe processed c2g (the preview pipe stays on the CPU with the
# default device priority); otherwise OpenCL is disabled.
#
# usage: tools/c2g/gui_smoke.sh [raw]   (default /test-images/DSCF5282.RAF)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PREFIX="${C2G_DT_PREFIX:-/opt/darktable-c2g}"
RAW="${1:-/test-images/DSCF5282.RAF}"
CONFIGDIR=/tmp/dt-c2g-gui
IMGDIR=/tmp/dt-c2g-gui-img
SHOTS="$HERE/screenshots"
DISPLAY_NUM="${C2G_XVFB_DISPLAY:-:87}"
LOG="$HERE/out/gui_smoke.log"

mkdir -p "$SHOTS" "$HERE/out"
rm -rf "$CONFIGDIR" "$IMGDIR"
mkdir -p "$CONFIGDIR" "$IMGDIR"
cp "$RAW" "$IMGDIR/"
IMG="$IMGDIR/$(basename "$RAW")"
python3 "$HERE/xmp.py" "$IMG.xmp" --method rtcpd

# the estimate result is read back from the history in Lua and logged
LUA=$(cat <<EOF
local dt = require "darktable"
local function shot(name)
  dt.control.sleep(4000)
  os.execute("import -window root '$SHOTS/" .. name .. ".png'")
  dt.print_log("c2g-smoke: screenshot " .. name)
end
local function act(path, element, effect, size)
  local r = dt.gui.action(path, element or "", effect or "", size or 1.0)
  dt.print_log("c2g-smoke: action " .. path .. " " .. (element or "") .. " " .. (effect or "") .. " -> " .. tostring(r))
  return r
end
dt.control.sleep(15000)
act("iop/c2g", "focus", "on")
shot("01_global_rtcpd_default_weights")
act("iop/c2g/estimate from image", "", "activate")
shot("02_global_rtcpd_estimated")
act("iop/c2g/method", "selection", "item:global (GcsDecolor)")
act("iop/c2g/estimate from image", "", "activate")
shot("03_global_gcs_estimated")
act("iop/c2g/method", "selection", "item:STRESS (local)")
shot("04_stress")
act("iop/c2g/method", "selection", "item:gradient (Farup)")
dt.control.sleep(6000)
shot("05_gradient")
act("iop/c2g/method", "selection", "item:STRESS-AD (anisotropic diffusion)")
dt.control.sleep(8000)
shot("05b_stread")
act("iop/c2g/strength", "value", "set", 0.0)
shot("06_strength_0")
dt.print_log("c2g-smoke: done")
dt.control.sleep(2000)
dt.gui.action("global/quit", "", "", 1.0)
EOF
)

Xvfb "$DISPLAY_NUM" -screen 0 1920x1200x24 -nolisten tcp >/dev/null 2>&1 &
XVFB_PID=$!
trap 'kill $XVFB_PID 2>/dev/null || true' EXIT
sleep 2

OPENCL_ARGS=(--disable-opencl)
if [ "${C2G_GUI_OPENCL:-0}" = 1 ]; then
  OPENCL_ARGS=(--conf clplatform_portablecomputinglanguage=FALSE --conf clplatform_nvidiacuda=TRUE -d perf)
fi

DISPLAY="$DISPLAY_NUM" timeout 300 "$PREFIX/bin/darktable" \
  --configdir "$CONFIGDIR" --library :memory: "${OPENCL_ARGS[@]}" \
  --conf ui/show_welcome_screen=FALSE \
  --conf ui_last/window_x=0 --conf ui_last/window_y=0 \
  --conf ui_last/window_w=1920 --conf ui_last/window_h=1200 \
  --conf ui_last/view=darkroom --conf plugins/darkroom/c2g/expanded=TRUE \
  -d lua -d params --luacmd "$LUA" "$IMG" > "$LOG" 2>&1 || true

grep -E "c2g-smoke|\[c2g\] estimated|\[c2g\] gradient|\[c2g\] STRESS-AD|processed .c2g' on" "$LOG" || true
echo "screenshots in $SHOTS"
ls -1 "$SHOTS"
