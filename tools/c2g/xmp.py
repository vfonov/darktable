#!/usr/bin/env python3
"""Write darktable XMP sidecars with a c2g history entry.

dt_iop_c2g_params_t (src/iop/c2g.c, modversion 3) is packed: every field is
4 bytes (int, float, enum, gboolean), no padding. The order below must follow
the struct; tests/test_xmp.py checks the size against the C struct. Version 1
is the first V1_FIELDS fields (no STRESS-AD), version 2 the first V2_FIELDS
(no preserve brightness); params(modversion=1 or 2) writes them.
"""
import argparse
import struct

MODVERSION = 3

# (name, struct code, default)
FIELDS = [
    ("method", "i", 1),            # 0 stress, 1 rtcpd, 2 gcs, 3 gradient, 4 STRESS-AD
    ("strength", "f", 1.0),
    ("encoding", "i", 1),          # 0 linear, 1 perceptual
    ("radius", "f", 300.0),
    ("samples", "i", 4),
    ("iterations", "i", 10),
    ("enhance_shadows", "i", 0),
    ("weights0", "f", 1.0 / 3.0),
    ("weights1", "f", 1.0 / 3.0),
    ("weights2", "f", 1.0 / 3.0),
    ("grad_strength", "f", 1.0),
    ("grad_sigma", "f", 2.0),
    ("grad_iterations", "i", 4),   # implicit time steps
    ("grad_radius", "f", 100.0),
    ("grad_metric", "i", 1),       # 0 CIELAB, 1 DIN99
    ("grad_magnitude", "i", 0),    # 0 Eq. 2, 1 Eq. 3
    ("grad_diffusion", "i", 0),    # 0 anisotropic, 1 isotropic
    # version 2: STRESS-AD (radius, enhance_shadows, encoding shared with STRESS)
    ("stread_attachment", "f", 2.0),  # lambda T
    ("stread_steps", "i", 4),         # implicit time steps
    ("stread_sigma", "f", 0.0),       # tensor smoothing, full-res px
    # version 3: STRESS and STRESS-AD
    ("preserve_brightness", "i", 0),
    ("brightness_radius", "f", 150.0),  # low-pass sigma, full-res px
]
V1_FIELDS = 17
V2_FIELDS = 20
FMT = "<" + "".join(code for _, code, _ in FIELDS)
SIZE = struct.calcsize(FMT)
METHODS = {"stress": 0, "rtcpd": 1, "global": 1, "gcs": 2, "gradient": 3, "stread": 4}

# default blend parameters ("no blending"), as used by src/common/exif.cc
NO_BLEND = "gz11eJxjYGBgkGAAgRNODGiAEV0AJ2iwh+CRyscOAAdeGQQ="
NO_BLEND_VERSION = 13


def params(modversion=MODVERSION, **kw):
    """Packed params; accepts field names, weights=(r,g,b) and method names."""
    kw = dict(kw)
    if "weights" in kw:
        w = kw.pop("weights")
        kw.update(weights0=w[0], weights1=w[1], weights2=w[2])
    if isinstance(kw.get("method"), str):
        kw["method"] = METHODS[kw["method"]]
    names = {n for n, _, _ in FIELDS}
    unknown = set(kw) - names
    if unknown:
        raise KeyError(f"unknown c2g params: {sorted(unknown)}")
    fields = FIELDS[:{1: V1_FIELDS, 2: V2_FIELDS}.get(modversion, len(FIELDS))]
    unknown = set(kw) - {n for n, _, _ in fields}
    if unknown:
        raise KeyError(f"c2g params not in version {modversion}: {sorted(unknown)}")
    vals = [kw.get(n, d) for n, _, d in fields]
    vals = [int(v) if c == "i" else float(v) for v, (_, c, _) in zip(vals, fields)]
    return struct.pack("<" + "".join(c for _, c, _ in fields), *vals)


def history_entry(num, operation, modversion, params_hex, enabled=True):
    return (f'     <rdf:li\n'
            f'      darktable:num="{num}"\n'
            f'      darktable:operation="{operation}"\n'
            f'      darktable:enabled="{1 if enabled else 0}"\n'
            f'      darktable:modversion="{modversion}"\n'
            f'      darktable:params="{params_hex}"\n'
            f'      darktable:multi_name=""\n'
            f'      darktable:multi_priority="0"\n'
            f'      darktable:blendop_version="{NO_BLEND_VERSION}"\n'
            f'      darktable:blendop_params="{NO_BLEND}"/>\n')


def xmp(entries=(), auto_presets_applied=False, iop_order_version=4):
    """entries: list of (operation, modversion, params bytes, enabled)."""
    body = "".join(history_entry(i, op, mv, pb.hex(), en) for i, (op, mv, pb, en) in enumerate(entries))
    seq = f"    <rdf:Seq>\n{body}    </rdf:Seq>\n" if body else "    <rdf:Seq/>\n"
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">\n'
            ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
            '  <rdf:Description rdf:about=""\n'
            '    xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
            '    xmlns:darktable="http://darktable.sf.net/"\n'
            '   xmp:Rating="0"\n'
            '   darktable:xmp_version="5"\n'
            '   darktable:raw_params="0"\n'
            f'   darktable:auto_presets_applied="{1 if auto_presets_applied else 0}"\n'
            f'   darktable:history_end="{len(entries)}"\n'
            f'   darktable:iop_order_version="{iop_order_version}">\n'
            '   <darktable:masks_history>\n    <rdf:Seq/>\n   </darktable:masks_history>\n'
            f'   <darktable:history>\n{seq}   </darktable:history>\n'
            '  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n')


def c2g_xmp(path, enabled=True, auto_presets_applied=False, iop_order_version=4, modversion=MODVERSION,
            **kw):
    entries = [("c2g", modversion, params(modversion, **kw), enabled)]
    with open(path, "w") as f:
        f.write(xmp(entries, auto_presets_applied, iop_order_version))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--method", default="rtcpd", choices=sorted(METHODS))
    ap.add_argument("--disabled", action="store_true")
    ap.add_argument("--no-auto-presets", action="store_true",
                    help="mark auto presets as applied (history = c2g only)")
    ap.add_argument("--weights", type=lambda s: [float(v) for v in s.split(",")])
    for name, code, default in FIELDS:
        if name in ("method",) or name.startswith("weights"):
            continue
        ap.add_argument("--" + name.replace("_", "-"), type=int if code == "i" else float, default=default)
    a = ap.parse_args()
    kw = {n: getattr(a, n) for n, _, _ in FIELDS if n != "method" and not n.startswith("weights")}
    if a.weights:
        kw["weights"] = a.weights
    c2g_xmp(a.out, enabled=not a.disabled, auto_presets_applied=a.no_auto_presets, method=a.method, **kw)


if __name__ == "__main__":
    main()
