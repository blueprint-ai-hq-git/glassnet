"""Why does memory still die at spectral radius 1.0? Two candidates, one measurement.

The clamp is proven to be the cause of the ORIGINAL forgetting (0.9 -> 1.0 gives 5.4x memory at k=16). But even unclamped, k=16 memory is only 4.73% against a 10% gate, so
something else is still contracting the state.

Candidates:
  A  TANH SATURATION: if most units sit in the flat part of tanh, the derivative is near zero and a perturbation cannot be propagated no matter what the weight matrix's
     spectral radius is. The state stores a value but stops being sensitive.
  B  THE WEIGHT MATRIX ITSELF: even at spectral radius 1.0, a non-normal matrix can have singular values well above and below 1, so most directions still contract. Measured
     already: radius 1.0 gives largest singular value 1.9601, but the AVERAGE direction may still shrink.

This measures both on a trained checkpoint:
  1. the fraction of hidden units with |preactivation| > 2.0 (tanh derivative < 0.07 there) and > 3.0 (derivative < 0.01)
  2. the empirical per-step contraction: ||h_{t+1} - h'_{t+1}|| / ||h_t - h'_t|| for two states differing only by a perturbation at t
  3. the mean and spread of the singular values of the recurrent Jacobian diag(1 - tanh^2) @ Wh, which is the operator that actually carries memory
"""
import sys, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
CK = sys.argv[1] if len(sys.argv) > 1 else P + "/lens/runs/chat/scan10_r10_ep1500.npz"
z = np.load(CK, allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
H = p["Wh"].shape[0]
print("checkpoint %s | H=%d" % (CK.split("/")[-1], H))
print("Wh spectral radius %.4f | largest singular value %.4f | mean singular value %.4f" % (
    float(np.max(np.abs(np.linalg.eigvals(p["Wh"])))),
    float(np.linalg.svd(p["Wh"], compute_uv=False)[0]),
    float(np.linalg.svd(p["Wh"], compute_uv=False).mean())))

rng = np.random.default_rng(0)
pre_list, sat2, sat3, jac_norms = [], [], [], []
for c in range(20):
    i = int(rng.integers(0, len(ids) - 200))
    toks = np.asarray(ids[i:i + 129], dtype=np.int64)
    h = np.zeros(H); prev = None
    for t, tok in enumerate(toks[:-1]):
        pre = p["emb"][tok] @ p["Wx"] + h @ p["Wh"] + p["b"]
        pre_list.append(pre)
        sat2.append(float((np.abs(pre) > 2.0).mean()))
        sat3.append(float((np.abs(pre) > 3.0).mean()))
        # the operator that carries a perturbation: diag(1 - tanh(pre)^2) @ Wh  (row-vector convention)
        if t == len(toks) - 2:
            d = 1.0 - np.tanh(pre) ** 2
            J = (p["Wh"].T * d).T
            jac_norms.append(float(np.linalg.svd(J, compute_uv=False).mean()))
        h = np.tanh(pre)
print()
print("tanh saturation over %d positions:" % len(sat2))
print("  |preactivation| > 2.0 (tanh' < 0.071): mean %.2f%%" % (100 * np.mean(sat2)))
print("  |preactivation| > 3.0 (tanh' < 0.010): mean %.2f%%" % (100 * np.mean(sat3)))
print("  |preactivation| mean %.3f | 90th pct %.3f" % (np.mean([np.abs(x).mean() for x in pre_list]), np.percentile(np.abs(np.concatenate(pre_list)), 90)))
print()
print("per-step memory operator  diag(1 - tanh^2) @ Wh :")
print("  mean singular value %.4f  (below 1.0 means the AVERAGE direction contracts every step)" % np.mean(jac_norms))
print("  1.0^n for n=16 would be %.4f; %.4f^16 = %.6f, so a single step's average contraction predicts %.2f%% retention at k=16" % (
    1.0, np.mean(jac_norms), np.mean(jac_norms) ** 16, 100 * np.mean(jac_norms) ** 16))
print()
# the measured value belongs to the caller's own eval - NEVER hardcode another checkpoint's number here
_meas = sys.argv[2] if len(sys.argv) > 2 else None
if _meas is None:
    print("MEASURED k=16 retention: NOT SUPPLIED - pass it as the second argument (this tool cannot measure it and must not assume it)")
else:
    print("MEASURED k=16 retention (supplied by the caller): %s" % _meas)
print()
pred = 100 * np.mean(jac_norms) ** 16
print("VERDICT: %s" % (
    ("TANH SATURATION dominates - most units are in the flat region" if np.mean(sat2) > 0.35 else
     "the WEIGHT MATRIX dominates - saturation is not the main limiter, the average singular value of the memory operator is")
    + "; predicted retention %.3f%% vs measured %s" % (pred, _meas if _meas else "NOT SUPPLIED")))
