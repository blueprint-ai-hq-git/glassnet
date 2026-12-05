"""Is F4's verdict real, or is F4 measuring the wrong thing?

F4 concluded "the trained readout is indistinguishable from a noise readout" from KL across six short words: trained 1.1702 vs noise 1.1660.
But KL across six one-word prompts measures how differently a projection RESPONDS to six inputs, not whether the projection predicts anything. A random projection
responds differently to different inputs too - by construction.

The direct test of "does the readout work" is next-token accuracy on held-out data over the full 12,002-word vocabulary, where a random readout should land near
1/12002 = 0.008% and the trained one already reports 16.93%.

If the noise readout also scores ~16.93%, F4 is right and the answer layer is inert. If it scores ~0%, F4's METRIC is blind and the last published conclusion about the
readout being inert is wrong and must be corrected.
"""
import sys, re, json, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = P + "/data/chat/prepared_mix_ctrl_honest"
sys.path.insert(0, P)
z = np.load(P + "/lens/runs/chat/scan9_ep1500.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
print("checkpoint keys:", sorted(p.keys()))
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
V = p["Wa"].shape[1]; H = p["Wh"].shape[0]; D = p["emb"].shape[1]
CH, N = 128, 40
rng = np.random.default_rng(0)

def run_state(x_ids):
    h = np.zeros(H)
    hs = []
    for i in x_ids:
        h = np.tanh(p["emb"][i] @ p["Wx"] + h @ p["Wh"] + p["b"])
        hs.append(h.copy())
    return np.array(hs)

def readout(hs, use_gain=True, noise=None):
    if noise is not None:
        return hs @ noise
    if use_gain and "gain_ro" in p:
        s = np.sqrt(np.mean(hs ** 2, axis=-1, keepdims=True) + 1e-8)
        return ((hs / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
    return hs @ p["Wa"] + p["ba"]

# noise readout matched in scale to the trained one
Wn = (rng.standard_normal(p["Wa"].shape) * float(np.std(p["Wa"]))).astype(np.float64)

start = int(len(ids) * 0.97)   # held-out tail
ok_t = ok_n = tot = 0
for c in range(N):
    s = start + c * CH
    x = np.asarray(ids[s:s + CH], dtype=np.int64); y = np.asarray(ids[s + 1:s + CH + 1], dtype=np.int64)
    hs = run_state(x)
    lg_t = readout(hs); lg_n = readout(hs, noise=Wn)
    ok_t += int((lg_t.argmax(1) == y).sum()); ok_n += int((lg_n.argmax(1) == y).sum()); tot += len(y)
print("next-token accuracy over %d tokens, full %d-word vocabulary:" % (tot, V))
print("  TRAINED readout : %.4f%%" % (100 * ok_t / tot))
print("  NOISE   readout : %.4f%%" % (100 * ok_n / tot))
print("  chance          : %.4f%%" % (100 / V))
print()
ratio = (ok_t / max(ok_n, 1))
print("trained/noise accuracy ratio: %.1fx" % ratio)
print("VERDICT: %s" % ("the trained readout IS doing work - F4's KL metric is blind to it, and that conclusion needs correcting"
                       if ok_t > 0.02 * tot and ok_n < 0.005 * tot else
                       "the trained readout is not doing measurably better than noise"))
