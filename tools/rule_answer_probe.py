"""Does the ANSWER LAYER's linearity cost the 1.5 points? Freeze the concept layer and give the answer three heads.

The matched comparison now has three points: -1.53 (13 concepts), -1.47 (21 concepts), -1.46 (21 concepts, d=49, unit-cost parity). The falsifier fired on the last one, so
width and per-unit cost are both ruled out and the remaining suspicion is the CONSTRAINT. But "the constraint" has two halves, and this separates them:

  the CONCEPT layer is constrained to be 21 named formulas   <- already measured: it carries 100% of the accuracy
  the ANSWER layer is constrained to be LINEAR in those concepts

A plain model gets a hidden layer AND a linear head, so if the loss is in the head, a readable model can fix it WITHOUT giving up a single named neuron: allow the answer layer
to use RULES - products of two concepts. "bright AND symmetric" is still a sentence a person can read, so this keeps the transparency that the whole architecture exists for.

Frozen concept layer, three answer heads trained on the SAME h:
  linear      logits = h @ V + b                      (what ships today)
  rule-pair   logits = h @ V + (h_i * h_j for chosen pairs) @ U + b
  rule-full   logits = h @ V + (all pairs) @ U + b

Predictions, written before running:
  P1 the linear head reproduces the shipped accuracy (>= 83%) - otherwise the freeze itself is the problem
  P2 pairwise rules beat the linear head by >= 0.5 points
  P3 if rules reach the plain control's 86.42% (seed 0), the answer layer's linearity explains the whole gap and the fix costs no transparency
Falsifier: rules gain < 0.2 points. Then the head is not the cost either, the 1.5 points sit inside the concept layer's own training, and the next attack is there.
"""
import sys, itertools, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")
from lens.vision import load_vision
from train_image import load_fashion

CK = ROOT + "/lens/runs/image/lens/runs/image/match3_s0_ep24.npz"
_l = load_vision(CK); net = _l[0] if isinstance(_l, tuple) else _l
Xtr, ytr, Xte, yte = load_fashion()
Htr = net.forward_arrays(Xtr)["concepts"].astype(np.float64)
Hte = net.forward_arrays(Xte)["concepts"].astype(np.float64)
K = Htr.shape[1]; C = 10
print("frozen concept layer: K=%d | train %s test %s" % (K, Htr.shape, Hte.shape))

def pairs_feats(H, pairs):
    return np.stack([H[:, i] * H[:, j] for (i, j) in pairs], axis=1) if pairs else np.zeros((len(H), 0))

def softmax_ce_train(Ftr, ytr, Fte, yte, lr=0.5, iters=400):
    n, f = Ftr.shape
    V = np.zeros((f, C)); b = np.zeros(C)
    Y = np.eye(C)[ytr]
    best = 0.0
    for it in range(iters):
        lg = Ftr @ V + b
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg); p /= p.sum(1, keepdims=True)
        g = (p - Y) / n
        V -= lr * (Ftr.T @ g); b -= lr * g.sum(0)
        if (it + 1) % 50 == 0:
            acc = 100.0 * float(((Fte @ V + b).argmax(1) == yte).mean())
            best = max(best, acc)
    return 100.0 * float(((Fte @ V + b).argmax(1) == yte).mean()), V, b, f

lin_acc, V0, b0, f0 = softmax_ce_train(Htr, ytr, Hte, yte)
print()
print("%-34s %9s %10s" % ("answer head (frozen concepts)", "test acc", "params"))
print("%-34s %8.2f%% %10d" % ("linear (what ships)", lin_acc, f0 * C + C))

chosen = [(i, j) for i, j in itertools.combinations(range(K), 2)][:40]
Ftr2 = np.concatenate([Htr, pairs_feats(Htr, chosen)], 1)
Fte2 = np.concatenate([Hte, pairs_feats(Hte, chosen)], 1)
pair_acc, _, _, f2 = softmax_ce_train(Ftr2, ytr, Fte2, yte)
print("%-34s %8.2f%% %10d   (%d rules)" % ("rule-pair (40 chosen pairs)", pair_acc, f2 * C + C, len(chosen)))

allp = list(itertools.combinations(range(K), 2))
Ftr3 = np.concatenate([Htr, pairs_feats(Htr, allp)], 1)
Fte3 = np.concatenate([Hte, pairs_feats(Hte, allp)], 1)
full_acc, _, _, f3 = softmax_ce_train(Ftr3, ytr, Fte3, yte)
print("%-34s %8.2f%% %10d   (%d rules)" % ("rule-full (all pairs)", full_acc, f3 * C + C, len(allp)))

print()
print("PLAIN CONTROL, seed 0, same data: 86.42%")
print("P1 linear >= 83%%          -> %s (%.2f%%)" % ("HOLDS" if lin_acc >= 83 else "FAILED", lin_acc))
gain = pair_acc - lin_acc
print("P2 rules gain >= 0.5 pts   -> %s (%+.2f pts)" % ("HOLDS" if gain >= 0.5 else "FAILED", gain))
print("P3 rules reach 86.42%%     -> %s (%.2f%% full-pair)" % ("HOLDS" if full_acc >= 86.42 else "FAILED", full_acc))
print()
print("VERDICT: %s" % ("the ANSWER LAYER's linearity is the cost - rules recover it and keep every concept readable"
                       if full_acc >= 86.42 or gain >= 0.5 else
                       "FALSIFIER FIRED - the head is not the cost; the 1.5 points sit inside the concept layer's own training"))
