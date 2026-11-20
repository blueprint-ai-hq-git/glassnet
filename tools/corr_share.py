"""Correction-vs-structural energy share per answer row, for structural checkpoints."""
import sys, os, argparse
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); os.chdir(ROOT)
import lens
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); a = ap.parse_args()
net = lens.load(a.ckpt, device="cpu")
if not getattr(net, "structural_answer", False):
    print("NOT a structural checkpoint: no correction to measure"); sys.exit(0)
E = np.asarray(net.emb.data, dtype=np.float64); M = np.asarray(net._Mmat.data, dtype=np.float64)
A = np.asarray(net.ans_A.data, dtype=np.float64); B = np.asarray(net.ans_B.data, dtype=np.float64)
struct = (M @ E) @ E.T; corr = A @ B
ns = np.linalg.norm(struct, axis=1); nc = np.linalg.norm(corr, axis=1)
share = nc ** 2 / (ns ** 2 + nc ** 2)
print("  median correction energy share : %.4f  (53 of 53 above 0.5 in the unconstrained arm)" % float(np.median(share)))
print("  median ||structural||          : %.4f" % float(np.median(ns)))
print("  median ||A_c B||               : %.4f" % float(np.median(nc)))
print("  rows with correction >50%% energy: %d of %d" % (int((share > 0.5).sum()), len(share)))
