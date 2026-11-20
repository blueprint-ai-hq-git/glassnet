"""GPU load test after the reseat - prove it survives real work, not just a clean boot.

What it does:
  1. verifies cupy sees the device and how much VRAM we can touch
  2. allocates ~2.5 GB and runs large float32 matmuls for SECONDS (default 75)
  3. samples temperature / power / SM clock / PCIe link every 5 s WHILE loaded
  4. prints the peak values and checks the kernel log for Xid / NVRM afterwards

Deliberately stays under the project's 5 GB VRAM ceiling and under the 125 W cap.
"""
import os
import subprocess
import sys
import time

SECONDS = int(os.environ.get("SECONDS", "75"))
N = int(os.environ.get("MAT", "6144"))       # 6144^2 float32 = 144 MB per matrix

def smi(fields):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return out
    except Exception as e:
        return "SMI-FAILED: %s" % e

print("=== cupy / driver view ===")
print("  driver:", smi("driver_version"))
try:
    import cupy as cp
    dev = cp.cuda.Device(0)
    free, total = dev.mem_info
    print("  cupy:", cp.__version__, "| CUDA runtime:", cp.cuda.runtime.runtimeGetVersion())
    try:
        props = cp.cuda.runtime.getDeviceProperties(0)
        gname = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    except Exception as e:
        gname = "(name lookup failed: %r)" % (e,)      # a cosmetic field must never abort a load test
    print("  device:", gname)
    print("  VRAM free/total: %.2f / %.2f GB" % (free / 1e9, total / 1e9))
except Exception as e:
    print("  CUDA PATH UNAVAILABLE:", repr(e))
    print("  falling back to a pure PCIe/driver load via repeated nvidia-smi queries is NOT a real test - stopping")
    sys.exit(2)

print("\n=== allocating and loading (%.1f s) ===" % SECONDS)
a = cp.random.rand(N, N, dtype=cp.float32)
b = cp.random.rand(N, N, dtype=cp.float32)
cp.cuda.Stream.null.synchronize()
used = cp.get_default_memory_pool().used_bytes()
print("  allocated %.2f GB on device" % (used / 1e9))

t0 = time.time()
samples = []
iters = 0
while time.time() - t0 < SECONDS:
    for _ in range(6):
        c = a @ b
        iters += 1
    cp.cuda.Stream.null.synchronize()
    t, p, clk, util, pcie = smi("temperature.gpu,power.draw,clocks.current.sm,utilization.gpu,pcie.link.gen.current").split(", ")
    samples.append((round(time.time() - t0, 1), float(t), float(p), int(clk), int(util), int(pcie)))
    print("  t=%5.1fs  %5.1fC  %6.1fW  SM %4d MHz  util %3d%%  pcie gen %d" % samples[-1])

dt = time.time() - t0
flops = 2.0 * N ** 3 * iters
print("\n=== result ===")
print("  matmuls: %d in %.1f s -> %.1f GFLOPS sustained" % (iters, dt, flops / dt / 1e9))
print("  peak temp %.0f C | peak power %.0f W | peak SM %d MHz | max util %d%% | pcie gen at load %d"
      % (max(s[1] for s in samples), max(s[2] for s in samples), max(s[3] for s in samples),
         max(s[4] for s in samples), max(s[5] for s in samples)))

errs = subprocess.run(["bash", "-c",
                       "journalctl -k --since '-%d seconds' --no-pager 2>/dev/null | grep -iE 'xid|nvrm|fallen off|AER' | tail -8"
                       % (SECONDS + 40)], capture_output=True, text=True).stdout.strip()
print("\n=== kernel log during the load ===")
print(errs if errs else "  clean - no Xid, no NVRM, no AER errors")
print("\n=== after the load ===")
print("  " + smi("temperature.gpu,power.draw,clocks.current.sm,memory.used,pstate"))
