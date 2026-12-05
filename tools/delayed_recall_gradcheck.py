"""Certify the delayed-recall probe's own BPTT before trusting any number it produces.

The probe reported chance at every delay including delay 1. A one-step memory failing is not believable, so by this project's instrument-first rule the instrument is the suspect, not the
bank. This checks the hand-rolled backward pass (which carries d_out and d_M through the bank across timesteps) against central finite differences on the FULL probe loss, for every
parameter group it updates: Wo (the bank's output projection), Wq/Wk/decay (the bank's own parameters) and the embedding table.

If any group disagrees, the probe's training signal is wrong and its "chance at every delay" result says nothing about the bank.
"""
import sys, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P); sys.path.insert(0, P + "/lens")
from lens import memchan

V, H, K, B, D = 32, 16, 4, 8, 4
rng = np.random.default_rng(3)
emb = rng.standard_normal((V, H)) * 0.3
Wo_out = rng.standard_normal((H, V)) / np.sqrt(H)
bo = np.zeros(V)
Pp = memchan.init_params_batched(H, K, B, seed=1)
Pp["Wo"] = rng.standard_normal((H, H)) / np.sqrt(H)     # non-zero, so every path has a gradient (zero Wo would hide bank gradients)
x = rng.integers(0, V, size=(B, D + 1)); y = x[:, 0]

def loss_of(emb, Pp, Wo_out, bo):
    M = np.zeros((B, K, H)); caches = []
    for t in range(D + 1):
        out, M, cache = memchan.forward_batched(Pp, emb[x[:, t]], M)
        caches.append(cache)
    logits = out @ Wo_out + bo
    m = logits.max(axis=1, keepdims=True); ex = np.exp(logits - m); pr = ex / ex.sum(axis=1, keepdims=True)
    return -np.log(pr[np.arange(B), y] + 1e-12).mean(), caches, pr, out

loss, caches, pr, out = loss_of(emb, Pp, Wo_out, bo)
# analytic
dlogits = pr.copy(); dlogits[np.arange(B), y] -= 1.0; dlogits /= B
dout = dlogits @ Wo_out.T
G = {k: np.zeros_like(Pp[k]) for k in Pp}
demb = np.zeros_like(emb)
dM = np.zeros((B, K, H))
for t in range(D, -1, -1):
    g, dh, dM_prev = memchan.backward_batched(Pp, caches[t], dout if t == D else np.zeros((B, H)), dM)
    for k in G:
        G[k] += g[k]
    np.add.at(demb, x[:, t], dh)
    dM = dM_prev
dWo_out = out.T @ dlogits

def check(name, arr, grad, n=6):
    idx = [tuple(rng.integers(0, arr.shape[i]) for i in range(arr.ndim)) for _ in range(n)]
    worst = 0.0
    for i in idx:
        old = arr[i]; eps = 1e-6
        arr[i] = old + eps; lp, _, _, _ = loss_of(emb, Pp, Wo_out, bo)
        arr[i] = old - eps; lm, _, _, _ = loss_of(emb, Pp, Wo_out, bo)
        arr[i] = old
        num = (lp - lm) / (2 * eps)
        ana = grad[i]
        den = max(1e-12, abs(num) + abs(ana))
        worst = max(worst, abs(num - ana) / den if (abs(num) + abs(ana)) > 1e-9 else 0.0)
        print("  %-10s %-14s numeric %+.6e  analytic %+.6e  rel %.3e" % (name, str(i), num, ana, abs(num - ana) / den if (abs(num) + abs(ana)) > 1e-9 else 0.0))
    return worst

print("full-probe gradient check: B=%d D=%d H=%d K=%d V=%d | loss %.6f" % (B, D, H, K, V, loss))
w1 = check("Wo(bank)", Pp["Wo"], G["Wo"])
w2 = check("Wq", Pp["Wq"], G["Wq"])
w3 = check("Wk", Pp["Wk"], G["Wk"])
w4 = check("decay", Pp["decay"], G["decay"])
w5 = check("emb", emb, demb)
w6 = check("Wo_out", Wo_out, dWo_out)
worst = max(w1, w2, w3, w4, w5, w6)
print()
print("worst relative error across all groups: %.3e" % worst)
print("VERDICT: %s" % ("CERTIFIED - the probe's backward pass is correct, so its numbers mean something" if worst < 1e-5
                       else "NOT CERTIFIED - the probe's BPTT is WRONG and its 'chance at every delay' result is void"))
