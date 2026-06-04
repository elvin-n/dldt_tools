import threading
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


for _ in range(50):
    vm["main"](data)

freq_samples = []
stop_freq = threading.Event()

def read_freq():
    while not stop_freq.is_set():
        try:
            with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
                freq_samples.append(int(f.read()) // 1000)
        except OSError:
            pass
        stop_freq.wait(0.1)

freq_thread = threading.Thread(target=read_freq, daemon=True)
freq_thread.start()

res = vm.time_evaluator("main", dev, repeat=200)(data)

stop_freq.set()
freq_thread.join()

print(f"Min  inference time: {min(res.results) * 1000:.3f} ms")
print(f"Mean inference time: {res.mean * 1000:.3f} ms")

if freq_samples:
    print(f"CPU freq during benchmark: min={min(freq_samples)} MHz, max={max(freq_samples)} MHz")
