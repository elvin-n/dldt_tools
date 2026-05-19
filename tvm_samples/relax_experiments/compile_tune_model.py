import argparse
import numpy as np
import onnx
import tvm
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx

parser = argparse.ArgumentParser(description="Compile (and optionally tune) an ONNX model with TVM Relax")
parser.add_argument("--model", default="inception-v2-9.onnx", help="Path to the ONNX model file")
parser.add_argument("--tune", action="store_true", help="Run autotuning before compilation")
parser.add_argument("--total-trials", type=int, default=20000, help="Number of tuning trials (used only when --tune is set, default: 20000)")
parser.add_argument("--work-dir", default="tuning_logs", help="Directory to store/read tuning statistics (default: tuning_logs_inception_v2)")
args = parser.parse_args()

name = args.model
onnx_model = onnx.load(name)
mod = relax.frontend.onnx.from_onnx(onnx_model)

# mod, params = relax.frontend.detach_params(mod)

TOTAL_TRIALS = args.total_trials if args.tune else 0
target = tvm.target.Target({"kind": "llvm", "mcpu": "skylake-avx512", "num-cores": 4})  # Change to your target device
work_dir = args.work_dir

mod = relax.get_pipeline("static_shape_tuning", target=target, total_trials=TOTAL_TRIALS, cpu_weight_prepack=True, work_dir=work_dir,)(mod)

ex = relax.build(mod, target=target)
ex.export_library(str(name+".so"), options=["-shared", "-fPIC", "-lm"])
# print(ex.as_text())
dev = tvm.device("llvm", 0)
vm = relax.VirtualMachine(ex, dev)
# # Need to allocate data and params on GPU device
data = tvm.runtime.tensor(np.random.rand(1, 3, 224, 224).astype("float32"), dev)
# # gpu_params = [tvm.nd.array(p, dev) for p in params["main"]]
# # gpu_out = vm["main"](gpu_data, *gpu_params).numpy()
# gpu_out = vm["main"](data).numpy()

timing_res = vm.time_evaluator("main", dev, repeat = 1000)(data)
print(type(timing_res), timing_res)
