#!/usr/bin/env python3
"""Write a darktable XMP sidecar whose history enables the deblur module.

  make_xmp.py OUT.xmp [--strength 0..1] [--off]

The default workflow modules are applied by darktable on top
(auto_presets_applied=0). --off writes the deblur entry disabled (the
reference without deblur).

Parameter layouts: dt_iop_deblur_params_t (src/iop/deblur.c) and
dt_develop_blend_params_t version 14 (src/develop/blend.h).
"""
import argparse
import struct

CS_RGB_SCENE = 4
BLEND_NORMAL2 = 0x18
GUIDE_IN_AFTER_BLUR = 5


def blend():
    """dt_develop_blend_params_t v14 as bytes, blending off."""
    b = struct.pack('<IiIffIiIfIfffffII', 0, CS_RGB_SCENE, BLEND_NORMAL2, 0.0, 100.0, 0, 0, 0, 0.0,
                    GUIDE_IN_AFTER_BLUR, 0.0, 0.0, 0.0, 0.0, 1, 0, 0)
    b += struct.pack('<64f', *([0.0, 0.0, 1.0, 1.0] * 16))
    b += struct.pack('<16f', *([0.0] * 16))
    b += struct.pack('<20siii', b'', 0, -1, 0)
    return b


def entry(num, op, version, params, blendop, enabled=True):
    return f'''     <rdf:li
      darktable:num="{num}"
      darktable:operation="{op}"
      darktable:enabled="{1 if enabled else 0}"
      darktable:modversion="{version}"
      darktable:params="{params.hex()}"
      darktable:multi_name=""
      darktable:multi_priority="0"
      darktable:blendop_version="14"
      darktable:blendop_params="{blendop.hex()}"/>
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--off', action='store_true')
    a = ap.parse_args()

    items = []
    db = blend()
    items.append(('deblur', 1, struct.pack('<f', a.strength), db))

    lis = ''.join(entry(i, op, v, p, b, not (op == 'deblur' and a.off)) for i, (op, v, p, b) in enumerate(items))
    with open(a.out, 'w') as f:
        f.write(f'''<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:darktable="http://darktable.sf.net/"
   darktable:xmp_version="5"
   darktable:raw_params="0"
   darktable:auto_presets_applied="0"
   darktable:history_end="{len(items)}">
   <darktable:history>
    <rdf:Seq>
{lis}    </rdf:Seq>
   </darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
''')


if __name__ == '__main__':
    main()
