"""If the readout is merely over-committed, dividing the logits by a temperature should restore usable entropy with ZERO loss of accuracy.

Temperature scaling cannot change the argmax, so accuracy must be identical at every T. If entropy climbs past the pre-registered 0.5-nat gate while accuracy holds at
17.97%, then the defect is calibration at inference and needs no retraining to fix. If entropy refuses to rise, the logits are not the problem.

Pre-registered gate (docs/history/SATURATION-FROM-START.md): entropy on held-out text above ~0.5 nats while accuracy holds near 18%.
Falsifier: entropy stays under 0.05 nats at every temperature => the lever does not touch the mechanism.
"""
import numpy as np
P = "/run/media/yahya/HARD DISK 4/GlassNet"
W = P + "/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
H = p["Wh"].shape[0]; V = p["Wa"].shape[1]; lnV = float(np.log(V))
CH, N, start = 128, 12, int(len(ids) * 0.97)

def lg_of(seq):
    h = np.zeros(H); hs = []
    for i in seq:
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs.append(h.copy())
    hs = np.array(hs)
    s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
    return ((hs / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]

LOG, Y = [], []
for c in range(N):
    s = start + c * CH
    LOG.append(lg_of(np.asarray(ids[s:s + CH], dtype=np.int64)))
    Y.append(np.asarray(ids[s + 1:s + CH + 1], dtype=np.int64))
LG = np.concatenate(LOG); YY = np.concatenate(Y)

def stats(T):
    lg = LG / T
    m = lg.max(axis=-1, keepdims=True); z2 = lg - m
    lse = m + np.log(np.exp(z2).sum(axis=-1, keepdims=True)); lp = z2 - lse
    ent = float(-(np.exp(lp) * lp).sum(axis=-1).mean())
    acc = float((lg.argmax(1) == YY).mean())
    top1 = float(np.exp(lp.max(axis=1)).mean())
    return ent, acc, top1

print("%6s %10s %9s %9s %10s" % ("T", "entropy", "%unif", "acc%", "mean_conf"))
for T in (1, 2, 4, 8, 16, 24, 32, 64):
    e, a, c = stats(T)
    print("%6.1f %10.4f %8.2f%% %9.2f %9.2f%%" % (T, e, 100 * e / lnV, 100 * a, 100 * c))
print()
e1, a1, _ = stats(1.0)
ok = [T for T in (1, 2, 4, 8, 16, 24, 32, 64) if stats(T)[0] >= 0.5]
print("first T reaching the pre-registered 0.5-nat gate: %s" % (("T = %.0f" % ok[0]) if ok else "NONE - falsifier fires"))
if ok:
    e, a, c = stats(ok[0])
    print("  at T=%.0f: entropy %.4f nats, accuracy %.2f%% (T=1 accuracy %.2f%%) -> accuracy change %+.4f points" % (ok[0], e, 100*a, 100*a1, 100*(a-a1)))
    print("  mean top-1 probability %.2f%% (was %.2f%%)" % (100*c, 100*stats(1.0)[2]))
print("VERDICT: %s" % ("calibration-only defect: temperature fixes entropy with accuracy untouched"
                       if ok and abs(a - a1) < 1e-9 else
                       ("accuracy moved under temperature - impossible unless the code is wrong" if ok else
                        "the logits cannot be softened into the gate - saturation is not a scale problem")))
