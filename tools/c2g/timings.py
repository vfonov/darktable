#!/usr/bin/env python3
"""c2g processing time from darktable-cli -d perf on full-size raws, CPU vs GPU.

Each method is exported at full size (default pipeline, c2g appended) once on
the CPU (--disable-opencl) and once with the NVIDIA device. The "took X secs"
of the "processed `c2g'" line is the module's own time; all methods,
including the gradient and STRESS-AD, run on the GPU in the gpu case. A first warm-up export
per device compiles the OpenCL kernels and is not counted.
Writes out/validation/timings.txt.
"""
import argparse
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "itests"))
sys.path.insert(0, HERE)
import dtcli  # noqa: E402
import xmp  # noqa: E402

METHODS = {
    "rtcpd": dict(method="rtcpd", weights=(0.2, 0.5, 0.3)),
    "gcs": dict(method="gcs", weights=(0.2, 0.5, 0.3)),
    "stress": dict(method="stress"),
    "stress_enh": dict(method="stress", enhance_shadows=1),
    "gradient": dict(method="gradient"),
    "stread": dict(method="stread"),
}
DEVICES = {
    "cpu": dict(opencl=False, conf=()),
    "gpu": dict(opencl=True, conf=("clplatform_portablecomputinglanguage=FALSE", "clplatform_nvidiacuda=TRUE")),
}
ITER_RE = re.compile(r"\[c2g\] [^\n]*: (\d+) PCG iterations")
PERF_RE = re.compile(r"took\s+([\d.]+) secs \(([\d.]+) CPU\) \[export\] processed `c2g' on (\w+)")
PIPE_RE = re.compile(r"\[dev_process_export\] pixel pipeline processing took ([\d.]+) secs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raws", nargs="*", default=[os.path.join(dtcli.RAWS, "DSC00057.ARW")])
    ap.add_argument("--out", default=os.path.join(HERE, "out", "validation", "timings.txt"))
    args = ap.parse_args()
    dtcli.reset_configdir()
    tmp = tempfile.mkdtemp(prefix="c2g-timing-")
    lines = ["c2g module time (darktable-cli -d perf, full-size export)\n",
             "image          method       device  ran on  c2g s   pipe s  PCG its\n"]
    for raw in args.raws:
        name = os.path.basename(raw)
        for dev, cfg in DEVICES.items():
            warm = xmp.c2g_xmp(os.path.join(tmp, "warm.xmp"), method="stress", radius=10)
            dtcli.export(raw, warm, os.path.join(tmp, "warm.tif"), width=400,
                         opencl=cfg["opencl"], extra_conf=cfg["conf"])
            for mtag, kw in METHODS.items():
                x = xmp.c2g_xmp(os.path.join(tmp, f"{mtag}.xmp"), **kw)
                _, log = dtcli.export(raw, x, os.path.join(tmp, "out.tif"), opencl=cfg["opencl"],
                                      extra_conf=cfg["conf"], debug=("perf",))
                m = PERF_RE.search(log)
                p = PIPE_RE.search(log)
                its = ITER_RE.search(log)
                line = (f"{name:14s} {mtag:12s} {dev:6s}  {m.group(3) if m else '?':6s}  "
                        f"{float(m.group(1)) if m else float('nan'):6.2f}  "
                        f"{float(p.group(1)) if p else float('nan'):6.2f}  "
                        f"{its.group(1) if its else '-':>7s}\n")
                print(line, end="", flush=True)
                lines.append(line)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("".join(lines))


if __name__ == "__main__":
    main()
