#!/usr/bin/env python3
# write a copy of a LaKDNet ONNX export with the input fixed at SIZE x
# SIZE px, for ONNX Runtime's CoreML provider
#
#   make_coreml_copy.py MODEL.onnx OUT.onnx [SIZE]   (SIZE default 1024)
#
# fixing the dynamic height and width lets onnxslim fold the shape
# arithmetic that depended on them: CoreML then builds the model in 4
# partitions instead of 487, and runs it in MLProgram format. needs the
# Python modules onnx and onnxslim. install_model.sh uses a copy found
# next to the export as lakdnet_<checkpoint>_<precision>_coreml<SIZE>.onnx
# and runs this script only when there is none

import sys

try:
    import onnx
    import onnxslim
except ImportError as e:
    sys.exit(f"make_coreml_copy.py: {e}")

src, dst = sys.argv[1], sys.argv[2]
size = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
m = onnx.load(src)
names = {d.dim_param for d in m.graph.input[0].type.tensor_type.shape.dim[2:]}
for vi in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
    for d in vi.type.tensor_type.shape.dim:
        if d.dim_param and d.dim_param in names:
            d.dim_value = size
onnx.save(onnxslim.slim(m), dst)
