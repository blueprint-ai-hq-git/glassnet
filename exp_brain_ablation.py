"""WHICH BRAIN MECHANISM COSTS THE 1.46 NATS? Ablate them one at a time.

Measured at 8,000 vocabulary, 3 seeds each (lens/runs/BRAIN-METHOD.json): plain 5.4407 +/- 0.0149 nats at 14.22% accuracy, the
full brain method 6.9035 +/- 0.0243 at 11.53%. Three mechanisms were on at once, so the blame is unknown. This turns each on
ALONE, same architecture, same fresh-example budget, same seeds:

  plain        nothing on (the control, already measured: 5.4407)
  concept      + the 12-concept auxiliary loss (lam 0.3) only
  replay       + replay of half of every batch only
  coverage     + stratified draws only

PREDICTION, WRITTEN BEFORE RUNNING: the concept loss is the expensive one, because it is the only mechanism that changes what the
model is optimising - replay and stratification change which examples arrive, not what the loss asks for. Expect concept to lose
most of the 1.46 nats and replay to be close to neutral.
FALSIFIER: if every single mechanism is within 0.05 nats of plain, then no individual mechanism is to blame and the cost comes
from their interaction - which would mean the combination must be tested as a whole, not blamed on parts.
"""
import json
import os
import time

import numpy as np

import exp_brain_method as bm

V = int(os.environ.get("BRAIN_V", "8000"))
STEPS = int(os.environ.get("BRAIN_STEPS", "12000"))
SEEDS = [int(x) for x in os.environ.get("BRAIN_SEEDS", "3,4,5").split(",")]
bm.V = V


def run(flags, seed):
    wins, ys, hw, hy = run.data
    rng = np.random.default_rng(seed)
    net = bm.BrainNet(seed=seed)
    n = len(wins)
    reservoir = []
    p1, idx_s1, idx_s0 = 0.5, np.array([0]), np.array([0])
    if flags["coverage"]:
        stratum = np.array([1 if 1 in w else 0 for w in wins[:20000]])
        p1 = float(stratum.mean())
        idx_s1 = np.where(stratum == 1)[0]
        idx_s0 = np.where(stratum == 0)[0]
    order = rng.permutation(n)
    pos = 0
    steps = int(round(STEPS / (1.0 - bm.REPLAY_FRAC))) if flags["replay"] else STEPS
    t0 = time.time()
    for _ in range(steps):
        if flags["coverage"]:
            nb = int(bm.BATCH * (1 - bm.REPLAY_FRAC)) if flags["replay"] else bm.BATCH
            take1 = rng.random(nb) < p1
            sel = np.concatenate([rng.choice(idx_s1, size=int(take1.sum()), replace=True),
                                  rng.choice(idx_s0, size=int((~take1).sum()), replace=True)])
        else:
            if pos + bm.BATCH > n:
                order = rng.permutation(n); pos = 0
            sel = order[pos:pos + bm.BATCH]; pos += bm.BATCH
        if flags["replay"]:
            nb = bm.BATCH - int(bm.BATCH * bm.REPLAY_FRAC)
            sel = sel[:nb]
            if reservoir:
                rid = rng.choice(len(reservoir), size=bm.BATCH - nb, replace=False)
                sel = np.concatenate([sel, np.array([reservoir[i] for i in rid])])
            else:
                sel = np.concatenate([sel, sel[:1].repeat(bm.BATCH - nb)])
            reservoir.extend(sel[:nb].tolist())
            if len(reservoir) > bm.REPLAY_SIZE:
                reservoir = reservoir[-bm.REPLAY_SIZE:]
            sel = sel[:bm.BATCH]
        xb, yb = wins[sel], ys[sel]
        ct = bm.xp.asarray(np.stack([bm.concept_targets(w) for w in xb])) if flags["concept"] else None
        net.step(bm.xp.asarray(xb.astype(np.int64)), bm.xp.asarray(yb.astype(np.int64)), ct,
                 bm.LAM_CONCEPT if flags["concept"] else 0.0)
    if bm.BACKEND == "cupy":
        bm.xp.cuda.Stream.null.synchronize()
    hl, hacc, hdist = net.evaluate(hw, hy)
    return {"nats": hl, "acc": hacc, "distinct": hdist, "seconds": time.time() - t0, "steps": steps}


ALL_ARMS = {"plain": {"concept": 0, "replay": 0, "coverage": 0},
            "concept": {"concept": 1, "replay": 0, "coverage": 0},
            "replay": {"concept": 0, "replay": 1, "coverage": 0},
            "coverage": {"concept": 0, "replay": 0, "coverage": 1},
            "replay+concept": {"concept": 1, "replay": 1, "coverage": 0},
            "replay+coverage": {"concept": 0, "replay": 1, "coverage": 1},
            "concept+coverage": {"concept": 1, "replay": 0, "coverage": 1},
            "all_three": {"concept": 1, "replay": 1, "coverage": 1}}
_pick = os.environ.get("BRAIN_ARMS", "plain,concept,replay,coverage").split(",")
ARMS = [(nm, ALL_ARMS[nm]) for nm in _pick if nm in ALL_ARMS]


def main():
    print("=== BRAIN-MECHANISM ABLATION, one at a time %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    run.data = bm.load_data()
    wins = run.data[0]
    print("V=%d, %d fresh-equivalent steps, seeds %s, %d train windows" % (V, STEPS, SEEDS, len(wins)))
    print()
    out = {}
    for name, flags in ARMS:
        rows = []
        for sd in SEEDS:
            r = run(flags, sd)
            rows.append(r)
            print("  %-9s seed %d : %.4f nats | acc %.2f%% | distinct %d | %ds"
                  % (name, sd, r["nats"], 100 * r["acc"], r["distinct"], r["seconds"]), flush=True)
        out[name] = {"nats": float(np.mean([x["nats"] for x in rows])), "sd": float(np.std([x["nats"] for x in rows])),
                     "acc": float(np.mean([x["acc"] for x in rows])), "acc_sd": float(np.std([x["acc"] for x in rows])),
                     "distinct": int(np.mean([x["distinct"] for x in rows]))}
        print("  %-9s MEAN : %.4f +/- %.4f nats | acc %.2f +/- %.2f%% | distinct %d"
              % (name, out[name]["nats"], out[name]["sd"], 100 * out[name]["acc"], 100 * out[name]["acc_sd"],
                 out[name]["distinct"]), flush=True)
        print()
    base = out.get("plain", {}).get("nats", None)
    if base is None:
        print('  NOTE: no plain arm in this run, so comparisons below are absolute, not deltas.')
        base = float('nan')
    print("=== VERDICT: cost of each mechanism alone, against plain %.4f nats ===" % base)
    for name, _ in ARMS:
        if name == "plain":
            continue
        delta = out[name]["nats"] - base
        verdict = "costs" if delta > 0.05 else ("helps" if delta < -0.05 else "neutral")
        print("  %-9s %+.4f nats vs plain  -> %s" % (name, delta, verdict))
    worst = max([a for a in ARMS if a[0] != "plain"], key=lambda a: out[a[0]]["nats"])
    print()
    if all(out[n]["nats"] - base <= 0.05 for n, _ in ARMS if n != "plain"):
        print("  FALSIFIER FIRED: no single mechanism costs more than 0.05 nats, so the 1.46-nat loss comes from their "
              "INTERACTION, not from any one part. The combination must be tested as a whole.")
    else:
        print("  THE COST IS LOCALISED: %s on its own costs %+.4f nats. That is the mechanism to change before anything else is "
              "retried." % (worst[0], out[worst[0]]["nats"] - base))
    os.makedirs(bm.P + "/lens/runs", exist_ok=True)
    outpath = bm.P + "/lens/runs/BRAIN-ABLATION.json" if "plain" in out else bm.P + "/lens/runs/BRAIN-INTERACTION.json"
    with open(outpath, "w") as f:
        json.dump({"arms": out, "V": V, "steps": STEPS, "seeds": SEEDS}, f, indent=1)
    print("\nsaved lens/runs/BRAIN-ABLATION.json")


if __name__ == "__main__":
    main()
