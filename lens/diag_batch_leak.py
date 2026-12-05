#!/usr/bin/env python3
"""diag: does one sequence in a batch change another sequence's output?

glass_lm.forward reshapes to (B*T, d) and calls forward_record, which reads its input as ONE sequence of length T = B*T. If that is
what actually happens, attention runs across the flattened batch and sequence 2's tokens can be read by sequence 5. That would mean the
batch is not independent, the effective context is B*T instead of T, and batch size silently changes the model.

THE TEST: build one model, forward a batch. Change ONLY the last sequence's tokens. If the FIRST sequence's logits move at all, the
leakage is real.
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lens.glass_lm import GlassLM

V, B, T = 11, 4, 6
lm = GlassLM(V, d=16, layers=1, n_heads=2, d_mlp=32, T=T, seed=0, emb_rank=0)

a = np.random.default_rng(0).integers(0, V, size=(B, T))
b = a.copy()
b[0] = (b[0] + 3) % V            # ONLY the FIRST sequence changes (a causal mask cannot hide this from LATER sequences)

la, ca = lm.forward(a)
lb, cb = lm.forward(b)
d_first = float(np.abs(la[0] - lb[0]).max())
d_last = float(np.abs(la[-1] - lb[-1]).max())
print("max |logit change| in the sequence that changed (0):            %.6e" % d_first)
print("max |logit change| in the LAST sequence when only sequence 0 changed: %.6e" % d_last)
print()
if d_last > 1e-12:
    print("VERDICT: LEAKAGE CONFIRMED - the last sequence reads the first one's tokens.")
    print("  Cause: forward_record reads its input as one sequence of length T=B*T, so the causal mask spans the whole flattened batch.")
    print("  Consequence: the batch is NOT independent, effective context is B*T, and batch size silently changes the model.")
    print("  Every probe run through glass_lm today is affected and must be re-run after the fix.")
else:
    print("VERDICT: no leakage - the last sequence is unaffected by the first sequence's tokens.")
