"""Is VOCABULARY SIZE what breaks 16-step recall on real text?

The synthetic probe holds a fact perfectly for 16 steps (81.25%) with V=32 and uniform tokens. The real model, trained with the same demand, cannot recall a rare token at all (0 of 892,
true rate below 0.34%). Two differences could explain that: vocabulary size (32 vs 12,002) or the complexity/skew of real text.

This isolates the first one. Same task, same architecture, same uniform tokens, same certified gradient - only V changes. Nothing else about the data becomes more complicated, so any
collapse in recall is attributable to the readout having to choose among far more tokens.

Run with: V=32 (the known-good reference), V=1024, V=12002 (real corpus size).
  STEPS default 12000, H=64, K=16, delay 16, one bank per sample, plain SGD with a manual lr.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 recall falls MONOTONICALLY as V grows
  P2 at V=12002, recall is far below the V=32 result - if it lands under 20% at 16 steps, vocabulary size alone accounts for most of the real-text failure
  P3 the control arm stays at chance at every V (= 1/V), confirming nothing leaks
FALSIFIER: V=12002 recall comparable to V=32 (say within 10 points) -> vocabulary size is NOT the limiter, and the real-text failure must come from text complexity or the frequency skew,
  not from the readout.
"""
import sys, os, numpy as np
P = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, P); sys.path.insert(0, P + "/lens")
from lens import memchan

H, K = 64, 16
STEPS = int(os.environ.get("STEPS", "12000"))
LR = float(os.environ.get("LR", "0.2"))
DELAY = int(os.environ.get("DELAY", "16"))
BATCH = 64


def run(V, use_bank, seed=1):
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((V, H)) * 0.1
    Wo = rng.standard_normal((H, V)) / np.sqrt(H)
    bo = np.zeros(V)
    Pp = memchan.init_params_batched(H, K, BATCH, seed=seed)

    def forward(x):
        B = x.shape[0]
        M = np.zeros((B, K, H))
        caches = []
        if use_bank:
            for t in range(x.shape[1]):
                out, M, cache = memchan.forward_batched(Pp, emb[x[:, t]], M)
                caches.append(cache)
            return out, caches
        return emb[x[:, -1]], None

    for st in range(STEPS):
        x = rng.integers(0, V, size=(BATCH, DELAY + 1))
        y = x[:, 0]
        out, caches = forward(x)
        logits = out @ Wo + bo
        m = logits.max(axis=1, keepdims=True); ex = np.exp(logits - m); pr = ex / ex.sum(axis=1, keepdims=True)
        dlogits = pr.copy(); dlogits[np.arange(BATCH), y] -= 1.0; dlogits /= BATCH
        dout = dlogits @ Wo.T
        Wo -= LR * (out.T @ dlogits); bo -= LR * dlogits.sum(axis=0)
        if use_bank:
            dM = np.zeros((BATCH, K, H)); demb = np.zeros_like(emb)
            G = {k: np.zeros_like(Pp[k]) for k in Pp}
            for t in range(len(caches) - 1, -1, -1):
                g, dh, dM_prev = memchan.backward_batched(Pp, caches[t], dout if t == len(caches) - 1 else np.zeros((BATCH, H)), dM)
                for k in G:
                    G[k] += g[k]
                np.add.at(demb, x[:, t], dh)
                dM = dM_prev
            for k in G:
                if k != "M0":
                    Pp[k] -= LR * G[k]
            emb -= LR * demb
        else:
            demb = np.zeros_like(emb)
            np.add.at(demb, x[:, -1], dout)
            emb -= LR * demb

    x = rng.integers(0, V, size=(2048, DELAY + 1)); y = x[:, 0]
    out, _ = forward(x)
    pred = (out @ Wo + bo).argmax(axis=1)
    return 100.0 * float((pred == y).mean())


if __name__ == "__main__":
    print("delay %d | H=%d K=%d | uniform tokens | %d steps | bank vs no bank at each vocab size" % (DELAY, H, K, STEPS))
    print("%-10s %10s %12s %10s" % ("vocab V", "bank", "control", "chance"))
    for V in (32, 1024, 12002):
        a = run(V, True)
        c = run(V, False)
        print("%-10d %9.2f%% %11.2f%% %9.3f%%" % (V, a, c, 100.0 / V), flush=True)
    print("VOCAB-SCALING COMPLETE")
