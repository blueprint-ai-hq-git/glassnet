#!/usr/bin/env python3
"""CPU tests for LENS-PG v2 (glassnet/rl.py). No GPU, no training, no data - pure arithmetic.

The point of these tests is the failure that broke nine of nine verifier-only RL arms: when every sample in a group scores
the same, the advantage is exactly zero. A method that cannot SEE that is a method that trains on zero gradient and calls
it a loss. These tests assert that we see it and count it.
"""
import os, sys
import numpy as np

# lens/tests/test_rl_v2.py -> project root is THREE levels up, not two (first run failed with ModuleNotFoundError: glassnet)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import glassnet.rl as rl

fails = []
def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (("   " + detail) if detail else ""))
    if not cond:
        fails.append(name)

# ---- 1. THE CORE CASE: every sample identical -> zero advantage, and it must be COUNTED --------------
adv, st = rl.group_advantage([1.0]*8, group_size=4)
check("identical rewards give exactly zero advantage", np.all(adv == 0.0), "max|adv|=%g" % float(np.abs(adv).max()))
check("identical groups are counted as dead", st["dead_groups"] == 2 and st["dead_fraction"] == 1.0, str(st["dead_groups"]) + "/" + str(st["groups"]))
check("mean_abs_advantage reports no signal", st["mean_abs_advantage"] == 0.0)

# ---- 2. a group with variance must produce a ZERO-MEAN, unit-scale advantage ------------------------
adv, st = rl.group_advantage([0.0, 0.0, 1.0, 1.0], group_size=4)
check("mixed group: advantage is zero-mean", abs(float(adv.mean())) < 1e-9, "mean=%g" % float(adv.mean()))
check("mixed group: right samples positive, wrong negative", adv[2] > 0 > adv[0], "adv=%s" % np.round(adv, 3).tolist())
check("mixed group: counted alive", st["alive_groups"] == 1 and st["dead_groups"] == 0)

# ---- 3. clipping ------------------------------------------------------------------------------------
adv, st = rl.group_advantage([0.0, 0.0, 0.0, 1.0], group_size=4, clip=1.0)
check("advantage is clipped", float(np.abs(adv).max()) <= 1.0 + 1e-12, "max=%g" % float(np.abs(adv).max()))

# ---- 4. mixed batch: dead and alive groups counted separately, and the dead ones stay silent ---------
adv, st = rl.group_advantage([0.5]*4 + [0.0, 1.0, 1.0, 0.0] + [2.0]*4, group_size=4)
check("mixed batch: 2 of 3 groups dead", st["dead_groups"] == 2 and st["groups"] == 3, str(st))
check("mixed batch: dead groups contribute nothing", np.all(adv[0:4] == 0) and np.all(adv[8:12] == 0))

# ---- 5. bad input is refused, not silently resized ---------------------------------------------------
try:
    rl.group_advantage([1.0]*7, group_size=4); check("non-multiple length refused", False)
except ValueError:
    check("non-multiple length refused", True)

# ---- 6. repetition penalty ---------------------------------------------------------------------------
check("no repetition scores 0", rl.repetition_penalty([1, 2, 3, 4, 5]) == 0.0)
check("a repeated trigram is priced", rl.repetition_penalty([1, 2, 3, 1, 2, 3]) > 0.0,
      "%.3f" % rl.repetition_penalty([1, 2, 3, 1, 2, 3]))
check("degenerate spam scores high", rl.repetition_penalty([7] * 10) > 0.5, "%.3f" % rl.repetition_penalty([7] * 10))
check("short sequence is not judged", rl.repetition_penalty([1, 2]) == 0.0)

# ---- 7. curriculum gate ------------------------------------------------------------------------------
check("always-right task is excluded", rl.in_curriculum(1.0) is False)
check("never-right task is excluded", rl.in_curriculum(0.0) is False)
check("mid-band task is admitted", rl.in_curriculum(0.5) is True)
check("band edges are inclusive", rl.in_curriculum(0.10) and rl.in_curriculum(0.90))

# ---- 8. per-task success rates -----------------------------------------------------------------------
rates = rl.task_success_rates([1, 1, 1, 1, 0, 0, 1, 0], [0, 0, 0, 0, 1, 1, 1, 1])
check("task 0 is always solved", rates[0] == 1.0, str(rates))
# my first expectation here was wrong, not the function: task 1 gets correctness [0,0,1,0] so its rate is 0.25
check("task 1 is solved one time in four", rates[1] == 0.25, str(rates))
check("the curriculum would keep task 1 only", (not rl.in_curriculum(rates[0])) and rl.in_curriculum(rates[1]))

print("\n%d checks, %d failed" % (8 + 6 + 4 + 4 + 3 + 1 + 2, len(fails)))
if fails:
    print("FAILED:", fails)
sys.exit(1 if fails else 0)
