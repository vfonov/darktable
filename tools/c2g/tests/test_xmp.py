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

    def test_unknown_field_rejected(self):
        with self.assertRaises(KeyError):
            xmp.params(nope=1)


if __name__ == "__main__":
    unittest.main()
