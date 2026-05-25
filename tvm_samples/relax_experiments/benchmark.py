import numpy as np
import tvm
from tvm import relax

ex = tvm.runtime.load_module("googlenet_Opset16.onnx.so")

dev = tvm.device("llvm", 0)

vm = relax.VirtualMachine(ex, dev)

data = tvm.runtime.tensor(
    np.random.rand(1, 3, 224, 224).astype("float32"),
    dev
)


res = vm.time_evaluator("main", dev, repeat=50)(data)

print(f"Mean inference time: {res.mean * 1000:.3f} ms")
