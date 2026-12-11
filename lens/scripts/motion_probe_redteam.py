#!/usr/bin/env python3
"""motion_probe_redteam.py — delta's THIRD check: is the temporal arm's has_motion neuron really reading the
DIFF CHANNEL, or is the win coming from somewhere else entirely?

WHY. The seeds run (MOTION-SEEDS-20261211-1632.json) says: C (temporal, 4 channels) beats A (baseline, 3
channels) by +0.2256 has_motion conditional AUROC (paired, 3 seeds), and beats E (redundant 4th channel =
a copy of frame 1) by +0.3747. E is the red-team control: same width, same parameter count as C, but its
4th plane carries no new information. C > E is therefore the cleanest statement in the file: the CONTENT
of the 4th plane is what does it.

But "the content of the 4th plane" is still a claim about the MODEL. There is a sharper test, and it does
not need training at all:

  A concept neuron reads a WEIGHTED SUM of the front-end features. If the front-end is linear, the
  neuron's score is a linear functional of the 4 planes. The concept has_motion's TRUE formula is
  mean|f2 - f0| over the last frame - a NON-linear function of the planes (the absolute value, and the
  pixel-wise nonlinearity of the mean). So:
    (a) If I ZERO the diff plane of the trained temporal model, has_motion's AUROC should COLLAPSE
        towards 0.5 if the neuron is genuinely reading the diff channel, and stay put if it is not.
    (b) If I SHUFFLE the diff plane across windows, the same collapse should happen - shuffling breaks
        the per-window correspondence and keeps the distribution.
    (c) The control plane E (copy of f1) zeroed should NOT collapse has_motion: f1 carries no diff.

  This is an INTERVENTION test on a trained model, not a training run, so it is cheap and it cannot be
  explained by "the arm trained better".

PREDICTIONS, WRITTEN BEFORE THE RUN:
  R1  has_motion conditional AUROC collapses by >= 0.30 when the diff plane is ZEROED (the neuron loses
      the feature it is named after).
  R2  has_motion conditional AUROC collapses by >= 0.30 when the diff plane is SHUFFLED across windows.
  R3  the OTHER concepts' conditional AUROC barely move when the diff plane is zeroed (|delta| <= 0.10):
      the diff channel should be read mostly by the motion name, not by every name.
  R4  In the control model E (4th plane = copy of f1), zeroing the 4th plane does NOT collapse
      has_motion (|delta| <= 0.10), because that plane was never the motion feature.

RUN: python3 lens/scripts/motion_probe_redteam.py
"""
import datetime
import json
import os
import sys

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not os.path.isdir(os.path.join(PROJ, "lens")):
    raise SystemExit("cannot locate the checkout: set GLASSNET_PROJ to the folder that contains lens/")
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "lens", "scripts"))

from lens import backend            # noqa: E402
import bench_real_video_motion_probe as MP    # noqa: E402
import bench_real_video_motion_seeds as MS    # noqa: E402

OUT = os.path.join(PROJ, "lens", "runs", "video")
SEEDS = [0, 1, 2]
R = {"R1_zero_diff_collapses_motion": "has_motion conditional AUROC drops by >= 0.30 when the diff plane is zeroed",
     "R2_shuffle_diff_collapses_motion": "has_motion conditional AUROC drops by >= 0.30 when the diff plane is shuffled",
     "R3_other_names_unaffected": "every other concept's conditional AUROC moves by <= 0.10 when the diff plane is zeroed",
     "R4_control_plane_not_the_motion_feature": "zeroing the 4th plane of the CONTROL model E does not move has_motion by > 0.10"}


def cond_aurocs(net, X, ref_best_other):
    acts = net.forward_arrays(X)["concepts"]
    cols = {c.name: np.asarray(c.labels(X)) for c in net.concepts}
    out = {}
    for k, c in enumerate(net.concepts):
        bo = ref_best_other.get(c.name)
        if bo is None:
            continue
        m = ~cols[bo].astype(bool)
        if m.sum() > 20 and len(np.unique(cols[c.name][m])) > 1:
            out[c.name] = float(MP.B.auroc(acts[m, k], cols[c.name][m]))
    return out


def main():
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    print("MOTION REDTEAM (delta) %s" % stamp)
    print("PREDICTIONS (written before the run):")
    for k, v in R.items():
        print("  %-38s %s" % (k, v))

    data = MP.gather_data(use_cache=True)
    Xtr, Ctr, Xa, Ca = data["Xtr"], data["Ctr"], data["Xa"], data["Ca"]
    thr = float(np.median(Ctr))
    Ytr = (Ctr > thr).astype(np.int64)
    ref = json.load(open(MP.REF_JSON))
    ref_best_other = {r["concept"]: r["best_other"] for r in ref["concepts"]}

    cons3 = MP.build_concepts(Xtr, nchan=3)
    cons4 = MP.build_concepts(Xtr, nchan=4)
    Xtr_diff = MS.add_plane(Xtr, "diff")
    Xtr_dup = MS.add_plane(Xtr, "dup1")

    rng = np.random.default_rng(12345)
    res = {"stamp": stamp, "predictions": R, "seeds": SEEDS, "runs": []}
    worst = {"R1": 9.9, "R2": 9.9, "R3": 0.0, "R4": 0.0}

    for seed in SEEDS:
        # ---- temporal model (C)
        setattr(MP, "SEED", seed)
        netC = MP.make_net(cons4, nchan=4, seed=seed)
        MP.train_arm(netC, Xtr_diff, Ytr, "C-s%d" % seed)
        base = cond_aurocs(netC, MS.add_plane(Xa, "diff"), ref_best_other)
        # the two interventions, built explicitly on the 4-plane array
        Xa4 = MS.add_plane(Xa, "diff")
        Xa4_zero = Xa4.copy()
        Xa4_zero[:, 3 * 784:] = 0.0
        Xa4_shuf = Xa4.copy()
        perm = rng.permutation(len(Xa4))
        Xa4_shuf[:, 3 * 784:] = Xa4[perm][:, 3 * 784:]
        c_zero = cond_aurocs(netC, Xa4_zero, ref_best_other)
        c_shuf = cond_aurocs(netC, Xa4_shuf, ref_best_other)

        # ---- control model (E), same width, redundant 4th plane
        netE = MP.make_net(cons4, nchan=4, seed=seed)
        MP.train_arm(netE, Xtr_dup, Ytr, "E-s%d" % seed)
        Xa4d = MS.add_plane(Xa, "dup1")
        Xa4d_zero = Xa4d.copy()
        Xa4d_zero[:, 3 * 784:] = 0.0
        e_base = cond_aurocs(netE, Xa4d, ref_best_other)
        e_zero = cond_aurocs(netE, Xa4d_zero, ref_best_other)

        row = {"seed": seed,
               "C_base": base, "C_diff_zeroed": c_zero, "C_diff_shuffled": c_shuf,
               "E_base": e_base, "E_plane4_zeroed": e_zero}
        res["runs"].append(row)

        dm = base.get("has_motion", float("nan"))
        dz = c_zero.get("has_motion", float("nan"))
        ds = c_shuf.get("has_motion", float("nan"))
        em = e_base.get("has_motion", float("nan"))
        ez = e_zero.get("has_motion", float("nan"))
        others = [abs(c_zero.get(k, 0.0) - base.get(k, 0.0)) for k in base if k != "has_motion"]
        worst["R1"] = min(worst["R1"], dm - dz)
        worst["R2"] = min(worst["R2"], dm - ds)
        worst["R3"] = max(worst["R3"], max(others) if others else 0.0)
        worst["R4"] = max(worst["R4"], abs(em - ez))
        print("\nseed %d" % seed)
        print("   C has_motion cond: base %.4f | diff zeroed %.4f (d %+.4f) | diff shuffled %.4f (d %+.4f)"
              % (dm, dz, dm - dz, ds, dm - ds))
        print("   E has_motion cond: base %.4f | plane4 zeroed %.4f (d %+.4f)" % (em, ez, em - ez))
        print("   max |delta| on the OTHER concepts when the diff plane is zeroed: %.4f" % (max(others) if others else 0.0))

    verdict = {
        "R1_zero_diff_collapses_motion": bool(worst["R1"] >= 0.30),
        "R2_shuffle_diff_collapses_motion": bool(worst["R2"] >= 0.30),
        "R3_other_names_unaffected": bool(worst["R3"] <= 0.10),
        "R4_control_plane_not_the_motion_feature": bool(worst["R4"] <= 0.10),
        "worst_case_deltas": {"R1_min_drop": round(worst["R1"], 4), "R2_min_drop": round(worst["R2"], 4),
                              "R3_max_other_move": round(worst["R3"], 4), "R4_max_control_move": round(worst["R4"], 4)},
    }
    verdict["VERDICT"] = ("The has_motion neuron genuinely reads the DIFF CHANNEL"
                           if all(verdict[k] for k in ("R1_zero_diff_collapses_motion",
                                                       "R2_shuffle_diff_collapses_motion",
                                                       "R3_other_names_unaffected",
                                                       "R4_control_plane_not_the_motion_feature"))
                           else "INCONCLUSIVE - read the per-seed table")
    res["verdict"] = verdict
    path = os.path.join(OUT, "MOTION-REDTEAM-%s.json" % stamp)
    json.dump(res, open(path, "w"), indent=1)
    print("\n== VERDICT ==")
    print(json.dumps(verdict, indent=1))
    print("\nsaved", path)
    return 0


def _zero_plane(X):
    """helper kept for symmetry: the intervention builds the 4-plane array explicitly below"""
    return np.zeros_like(X)


if __name__ == "__main__":
    sys.exit(main())
