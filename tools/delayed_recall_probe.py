"""Can the memory bank hold a fact for 16 steps WHEN THE TASK DEMANDS IT?

The memory gate (k=16 recall above 10%) has failed after every fix: 1.312% -> 1.605% (symmetric bank) -> 2.214% (symmetry broken). Each fix was real and each paid, and the gate is still
4.5x away. This line's pre-registered falsifier says the limiter is the TRAINING SIGNAL - a 32-token window of ordinary text never asks the model to retain anything for 16 steps, so the
slots have nothing to learn for and a better bank mostly stores better noise.

That is a claim about DEMAND, and it is testable in isolation using lens/memchan.py, whose gradients are already certified against central finite differences (worst relative error
1.689e-08) and whose forward pass is a proven exact no-op at init.

TASK (synthetic, exact demand):
  position 0      one random token from a vocab of 32 - the fact to remember
  positions 1..D  random filler - the delay
  position D      the model must output the token from position 0. This is the ONLY supervised position.

CONTROL: the identical readout with the memory channel removed, so it sees only the token at the final position. It cannot solve the task, which is what makes any success above chance
attributable to the bank rather than to a leak in the wiring.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 bank arm recall at the 16-step delay ABOVE 50%
  P2 control arm stays at chance (1/32 = 3.1%, allow up to 8% for sampling noise)
  P3 recall degrades monotonically with delay (1, 2, 4, 8, 16) in the bank arm
FALSIFIER: bank arm recall at 16 steps <= 10% after training -> the bank CANNOT hold 16 steps even when the task demands it, so capacity/mechanism is the limiter after all and the
falsifier's branch is wrong. That is the more important outcome if it happens, and it is why this probe is worth running.

WIRING ERROR IN THE FIRST VERSION OF THIS PROBE, RECORDED SO IT IS NOT REPEATED
  The first run used memchan.forward/backward, whose bank M is (K,H) - SHARED ACROSS THE WHOLE BATCH. With batch 64 that superposes 64 different facts into the same slots, so the read
  cannot isolate any one sequence's fact. The measurement was at chance at EVERY delay including delay 1 (4.20% vs 3.12% chance), and a one-step memory failing is not believable - which is
  what caught it. The batched API (M is (B,K,H), one bank per sample) is the one the trainer actually uses, and it is the one used below.
"""
import sys, numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P); sys.path.insert(0, P + "/lens")
from lens import memchan

V, H, K = 32, 64, 16
STEPS, BATCH, LR = 3000, 64, 0.05
CHANCE = 100.0 / V

def train_eval(delay, use_bank, seed=0):
    rng = np.random.default_rng(seed)
    emb = (rng.standard_normal((V, H)) * 0.1)
    Wo = (rng.standard_normal((H, V)) * (1.0 / np.sqrt(H)))
    bo = np.zeros(V)
    P_ = memchan.init_params_batched(H, K, BATCH, seed=seed)

    def forward_batch(x):
        B = x.shape[0]
        M = np.zeros((B, K, H))          # ONE BANK PER SAMPLE - the whole point of the batched form
        if use_bank:
            caches = []
            for t in range(x.shape[1]):
                out, M, cache = memchan.forward_batched(P_, emb[x[:, t]], M)
                caches.append(cache)
            return out, caches
        return emb[x[:, -1]], None

    for st in range(STEPS):
        x = rng.integers(0, V, size=(BATCH, delay + 1))
        y = x[:, 0]
        out, caches = forward_batch(x)
        logits = out @ Wo + bo
        m = logits.max(axis=1, keepdims=True); ex = np.exp(logits - m); pr = ex / ex.sum(axis=1, keepdims=True)
        dlogits = pr.copy(); dlogits[np.arange(BATCH), y] -= 1.0; dlogits /= BATCH
        dout = dlogits @ Wo.T
        Wo -= LR * (out.T @ dlogits); bo -= LR * dlogits.sum(axis=0)
        if use_bank:
            dM = np.zeros((BATCH, K, H))
            demb = np.zeros_like(emb)
            G = {k: np.zeros_like(P_[k]) for k in P_}
            for t in range(len(caches) - 1, -1, -1):
                g, dh, dM_prev = memchan.backward_batched(P_, caches[t], dout if t == len(caches) - 1 else np.zeros((BATCH, H)), dM)
                for k in G:
                    G[k] += g[k]
                np.add.at(demb, x[:, t], dh)
                dM = dM_prev
            for k in P_:
                if k == "M0":
                    continue
                P_[k] -= LR * G[k]
            emb -= LR * demb
        else:
            demb = np.zeros_like(emb)
            np.add.at(demb, x[:, -1], dout)
            emb -= LR * demb

    # evaluate on fresh data
    x = rng.integers(0, V, size=(1024, delay + 1)); y = x[:, 0]
    out, _ = forward_batch(x)
    pred = (out @ Wo + bo).argmax(axis=1)
    return 100.0 * float((pred == y).mean())

print("task: recall the token from position 0 after D filler steps. chance %.2f%%  (vocab %d)" % (CHANCE, V))
print("checking the probe can see its own wiring first: the control arm MUST sit at chance or the test is broken")
print()
print("%-6s %-12s %-12s" % ("delay", "bank arm", "control"))
rows = []
for d in (1, 2, 4, 8, 16):
    a = train_eval(d, True)
    c = train_eval(d, False)
    rows.append((d, a, c))
    print("%-6d %-12s %-12s" % (d, "%.2f%%" % a, "%.2f%%" % c))
print()
b16 = [r[1] for r in rows if r[0] == 16][0]
c16 = [r[2] for r in rows if r[0] == 16][0]
print("P1 bank >= 50%% at delay 16 : %s (%.2f%%)" % ("MET" if b16 >= 50 else "NOT met", b16))
print("P2 control near chance     : %s (%.2f%% vs chance %.2f%%)" % ("MET" if c16 <= 8.0 else "NOT met", c16, CHANCE))
mono = all(rows[i][1] >= rows[i+1][1] for i in range(len(rows)-1))
print("P3 monotone in delay       : %s" % ("MET" if mono else "NOT met"))
print("FALSIFIER (bank <= 10%% at 16 steps): %s" % ("FIRED - the bank cannot hold even when asked" if b16 <= 10 else "did not fire"))
