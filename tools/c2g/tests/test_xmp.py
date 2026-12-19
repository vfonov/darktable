"""xmp.py packs dt_iop_c2g_params_t with the C layout."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
SRC = os.path.join(TOOLS, "..", "..", "src", "iop", "c2g.c")
sys.path.insert(0, TOOLS)

import xmp  # noqa: E402


def c_struct_body():
    with open(SRC) as f:
        text = f.read()
    m = re.search(r"typedef struct dt_iop_c2g_params_t\s*\{(.*?)\}\s*dt_iop_c2g_params_t;", text, re.S)
    return text, m.group(1)


class TestXmp(unittest.TestCase):
    def test_field_order_matches_c(self):
        _, body = c_struct_body()
        names = []
        for line in body.splitlines():
            line = line.split("//")[0].strip()
            if not line:
                continue
            m = re.match(r".*?\b(\w+)(\[(\d+)\])?;", line)
            if m.group(3):
                names += [f"{m.group(1)}{i}" for i in range(int(m.group(3)))]
            else:
                names.append(m.group(1))
        self.assertEqual(names, [n for n, _, _ in xmp.FIELDS])

    def test_size_matches_c(self):
        text, _ = c_struct_body()
        enums = re.findall(r"typedef enum (\w+)", text)
        prog = ("#include <stdio.h>\n#include <stddef.h>\ntypedef int gboolean;\n"
                + "".join(f"typedef int {e};\n" for e in enums)
                + "typedef struct dt_iop_c2g_params_t {" + c_struct_body()[1] + "} dt_iop_c2g_params_t;\n"
                + 'int main(void){printf("%zu\\n", sizeof(dt_iop_c2g_params_t));return 0;}\n')
        d = tempfile.mkdtemp(prefix="c2g-xmp-")
        src, exe = os.path.join(d, "s.c"), os.path.join(d, "s")
        with open(src, "w") as f:
            f.write(prog)
        subprocess.run(["cc", "-std=c99", "-o", exe, src], check=True)
        size = int(subprocess.run([exe], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(size, xmp.SIZE)
        self.assertEqual(len(xmp.params()), size)

    def test_xmp_contains_hex_params(self):
        p = xmp.params(method="gcs", weights=(0.2, 0.3, 0.5), strength=0.5)
        doc = xmp.xmp([("c2g", 1, p, True)])
        self.assertIn(f'darktable:params="{p.hex()}"', doc)
        self.assertIn('darktable:operation="c2g"', doc)
        self.assertIn('darktable:history_end="1"', doc)

    def test_version_1_layout(self):
        self.assertEqual(xmp.MODVERSION, 3)
        self.assertEqual(len(xmp.params(modversion=1)), 4 * xmp.V1_FIELDS)
        self.assertEqual(xmp.FIELDS[xmp.V1_FIELDS - 1][0], "grad_diffusion")
        self.assertEqual(xmp.params(modversion=1, method="gradient"), xmp.params(method="gradient")[:68])
        with self.assertRaises(KeyError):
            xmp.params(modversion=1, stread_steps=2)

    def test_version_2_layout(self):
        self.assertEqual(len(xmp.params(modversion=2)), 4 * xmp.V2_FIELDS)
        self.assertEqual(xmp.FIELDS[xmp.V2_FIELDS - 1][0], "stread_sigma")
        self.assertEqual(xmp.params(modversion=2, method="stread"), xmp.params(method="stread")[:4 * xmp.V2_FIELDS])
        with self.assertRaises(KeyError):
            xmp.params(modversion=2, preserve_brightness=1)

    def test_c_legacy_params_handles_version_1(self):
        with open(SRC) as f:
            text = f.read()
        self.assertIn("DT_MODULE_INTROSPECTION(3, dt_iop_c2g_params_t)", text)
        self.assertRegex(text, r"int legacy_params\(")
        self.assertRegex(text, r"old_version == 1")

    def test_unknown_field_rejected(self):
        with self.assertRaises(KeyError):
            xmp.params(nope=1)


if __name__ == "__main__":
    unittest.main()
