import argparse
import time
import numpy as np
import tvm
from tvm import relax

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="mobilenetv2_100_Opset16.onnx.so")
args = parser.parse_args()
MODEL_SO = args.model
NUM_RUNS  = 30  
WARMUP    = 20

print(f"Loading {MODEL_SO}...")
ex = tvm.runtime.load_module(MODEL_SO)
dev = tvm.device("llvm", 0)

vm_base = relax.VirtualMachine(ex, dev)
data = tvm.runtime.tensor(
    np.random.rand(1, 3, 224, 224).astype("float32"), dev
)
print("Warmup (baseline)...")
for _ in range(WARMUP):
    vm_base["main"](data)

res_base = vm_base.time_evaluator("main", dev, number=1, repeat=100)(data)
times_base_us = np.array(res_base.results) * 1e6
baseline_mean = np.mean(times_base_us)
baseline_min  = np.min(times_base_us)
print(f"\nBaseline (no instrument): mean={baseline_mean:.1f} us, min={baseline_min:.1f} us")

op_times_ns    = {}   
op_counts      = {}  
start_times_ns = {}  

def fast_instrument(func, name, before_run, ret_val, *args):
    ns = time.perf_counter_ns()
    name = str(name)
    if before_run:
        start_times_ns[name] = ns
    else:
        elapsed = ns - start_times_ns[name]
        if name not in op_times_ns:
            op_times_ns[name]  = []
            op_counts[name]    = 0
        op_times_ns[name].append(elapsed)
        op_counts[name] += 1

vm_prof = relax.VirtualMachine(ex, dev)
vm_prof.set_instrument(fast_instrument)

print(f"\nWarmup (with instrument, {WARMUP} runs)...")
for _ in range(WARMUP):
    vm_prof["main"](data)


op_times_ns.clear()
op_counts.clear()

print(f"Profiling {NUM_RUNS} runs...")
t_wall_start = time.perf_counter_ns()
for _ in range(NUM_RUNS):
    vm_prof["main"](data)
t_wall_end = time.perf_counter_ns()

wall_per_run_us = (t_wall_end - t_wall_start) / NUM_RUNS / 1000.0
print(f"Wall time per run (with instrument active): {wall_per_run_us:.1f} us")


def avg_us(name):
    times = op_times_ns[name]
    return np.mean(times) / 1000.0

def total_avg_us(names):
    return sum(avg_us(n) for n in names)

kernel_names  = [n for n in op_times_ns if "vm.builtin" not in n]
builtin_names = [n for n in op_times_ns if "vm.builtin" in n]

kernel_sum_us  = total_avg_us(kernel_names)
builtin_sum_us = total_avg_us(builtin_names)
total_sum_us   = kernel_sum_us + builtin_sum_us

print()
print("=" * 70)
print("PER-OP TIMING (avg per run, sorted by time)")
print("=" * 70)

all_ops = [(n, avg_us(n), op_counts[n] // NUM_RUNS) for n in op_times_ns]
all_ops.sort(key=lambda x: -x[1])

print(f"\n{'Op name':60s}  {'avg_us':>8}  {'calls':>6}")
print("-" * 78)

for name, avg, cnt in all_ops:
    tag = "[builtin]" if "vm.builtin" in name else "[kernel] "
    short_name = name[-55:] if len(name) > 55 else name
    print(f"{tag} {short_name:55s}  {avg:>8.3f}  {cnt:>6}")

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  Kernel ops sum:              {kernel_sum_us:>8.1f} us  ({len(kernel_names)} unique kernels)")
print(f"  Builtin ops sum:             {builtin_sum_us:>8.1f} us  ({len(builtin_names)} unique builtins)")
print(f"  Total instrumented sum:      {total_sum_us:>8.1f} us")
print()
print(f"  Baseline (no instrument):    {baseline_mean:>8.1f} us")
print(f"  Wall time (with instrument): {wall_per_run_us:>8.1f} us")
print()
print(f"  Gap: instrumented_sum vs baseline:     {total_sum_us - baseline_mean:>+8.1f} us")
print(f"       (≈ VM dispatch + arg loading + Python callback overhead NOT in timing windows)")
print()
print(f"  Gap: kernel_sum vs MetaSchedule:       {kernel_sum_us - 4724.5:>+8.1f} us")
print(f"       (MetaSchedule 'Total latency': 4724.5 us — kernels in isolation, warm cache)")
print()
print(f"  Gap: baseline vs MetaSchedule:         {baseline_mean - 4724.5:>+8.1f} us")
print(f"       = VM overhead + cache effects")
print()


print("Builtin breakdown:")
for name, avg, cnt in sorted(all_ops, key=lambda x: -x[1]):
    if "vm.builtin" in name:
        short = name.replace("vm.builtin.", "")
        print(f"  {short:30s}  {avg:>8.3f} us  ({cnt} calls/run)")
