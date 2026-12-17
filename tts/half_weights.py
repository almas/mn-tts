"""Store an ONNX model's float32 weights as float16 (half the download) and add a Cast back to float32 for
each: the model still computes in float32, and ONNX Runtime folds the Casts when it loads the model.
Used for the browser's WebGPU path (int8 weights are slow on GPUs).  python tts/half_weights.py in.onnx out.onnx"""
import sys
import numpy as np, onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1])
g = m.graph
keep, casts = [], []
for init in g.initializer:
    a = numpy_helper.to_array(init)
    if a.dtype == np.float32 and a.size >= 1024:
        h = a.astype(np.float16)
        if not np.isfinite(h).all():  # out of float16 range: leave it
            keep.append(init); continue
        name16 = init.name + "__f16"
        keep.append(numpy_helper.from_array(h, name16))
        casts.append(helper.make_node("Cast", [name16], [init.name], to=onnx.TensorProto.FLOAT, name=init.name + "__cast"))
    else:
        keep.append(init)
del g.initializer[:]
g.initializer.extend(keep)
nodes = list(g.node); del g.node[:]; g.node.extend(casts + nodes)
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print(f"{len(casts)} weights halved")
