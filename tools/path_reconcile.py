import os
"""Reconcile G2's 8.835 against my 0.148 and my 6.954: are these different FORWARD PATHS rather than different data?

tools/eval_run9.py's logits() adds a direct token-to-logits term when the checkpoint has Wd:
    lg = readout(state) @ Wa + ba  +  relu(emb[last_input] @ Wd) @ emb.T
My probe and held-out measurements omitted that term entirely.

Measure the same quantity both ways, with sum(probs) printed as required by the standing rule.
"""
import sys, json, re, importlib.util, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("ev9", P + "/tools/eval_run9.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
V = p["Wa"].shape[1]; lnV = float(np.log(V))
print("checkpoint has Wd:", "Wd" in p, "| has ba:", "ba" in p)

def lg_path(q, direct):
    h = ev.readout_in(p, ev.state(p, q))
    l = h @ p["Wa"] + p["ba"]
    if direct and "Wd" in p:
        l = l + np.maximum(p["emb"][ev.enc(q)[-1]] @ p["Wd"], 0.0) @ p["emb"].T
    return l

def ent(l, mask_unk=True):
    x = l.copy()
    if mask_unk: x[ev.UNK] = -1e9
    m = x.max(); e = np.exp(x - m); pr = e / e.sum()
    return float(-(pr * np.log(pr + 1e-300)).sum()), float(pr.sum()), float(pr.max())

print()
print("%-28s %10s %10s %9s" % ("case", "entropy", "sum(pr)", "top1"))
for direct in (False, True):
    for q in ("hello", "france"):
        e, s, t = ent(lg_path(q, direct))
        print("%-28s %10.3f %10.6f %9.4f" % ("probe %-9s direct=%s" % (q, direct), e, s, t))
# the six-probe mean, exactly as eval_run9 computes it
for direct in (False, True):
    es = [ent(lg_path(q, direct))[0] for q in ev.QS]
    print("%-28s %10.3f" % ("six-probe mean direct=%s" % direct, float(np.mean(es))))
print()
print("eval_run9 reported G2 = 8.835 nats. My probe measurement (no direct path) = 0.148.")
