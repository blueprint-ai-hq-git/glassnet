#!/usr/bin/env python3
"""Measure the S1 guard on its own checkpoint: reach and per-word in-degree on answer.W.
WHY: the CON200 arm is VOID unless its own checkpoint shows in-degree 1.34 +- 0.05 and reach 100 %.
in-degree is per WORD = nnz / vocab (NOT nnz / concepts). Written 2026-12-09 by the autopilot.
Usage: .venv-gpu/bin/python3 lens/scripts/check_density_guard.py <npz> [out.json]
"""
import sys, json, os
import numpy as np

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
z = np.load(path, allow_pickle=True)
W = z["answer.W"]
nz = W != 0
col = nz.sum(0)
vocab = int(W.shape[1]); nnz = int(nz.sum()); reach = int((col > 0).sum())
indeg = nnz / vocab
res = dict(ckpt=path, shape=list(W.shape), nnz=nnz, vocab=vocab, reach=reach,
           reach_pct=100.0 * reach / vocab, indegree=indeg,
           indegree_min=int(col[col > 0].min()) if reach else 0,
           indegree_max=int(col.max()), concepts=int(W.shape[0]),
           guard_indegree_ok=bool(abs(indeg - 1.3427) <= 0.05),
           guard_reach_ok=bool(reach == vocab),
           verdict="PASS" if (abs(indeg - 1.3427) <= 0.05 and reach == vocab) else "VOID")
print(json.dumps(res, indent=2))
if out:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
