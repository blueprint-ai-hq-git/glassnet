#!/usr/bin/env python3
"""bench_real_video_motion_seeds.py — delta's second arm: is the temporal-differencing win REAL, or is it
an artefact of a lucky seed and of the extra channel width?

WHY THIS FILE EXISTS. The first motion-probe run (bench_real_video_motion_probe.py, 2026-12-11 16:30)
measured, at seed 0 only:
    has_motion CONDITIONAL AUROC   A baseline 0.6275 | B two-scale 0.7551 | C temporal 0.9810
    TEST_A balanced                A 76.15%    | B 75.77%       | C 80.38%
The board's ASK is "is has_motion fixed by a second patch projection, or does it need temporal
differencing?", and that first run cannot answer it, for two reasons measured here:

  (1) ONE SEED IS NOT A RESULT. The default agent's 5-seed sweep of the SAME baseline arm
      (lens/runs/video/REAL-VIDEO-TWOSCALE-SEEDS.json) gives has_motion conditional
      0.7006 sd 0.0573 over 5 seeds and TEST_A balanced 75.23 sd 2.32. My seed-0 baseline (0.6275)
      sits 1.3 sd BELOW that mean, and my seed-0 two-scale (0.7551) sits 1.7 sd ABOVE the two-scale
      mean of 0.7060 sd 0.0800. So the +0.128 gap between my A and B is INSIDE the seed noise of
      either arm, and cannot be called an effect.
  (2) THE TEMPORAL ARM ADDS A FOURTH CHANNEL, which adds PARAMETERS (patch_dim 3*7*7=147 -> 4*7*7=196,
      i.e. 196*16 + 16 = 3152 vs 147*16 + 16 = 2368 projection weights). So the temporal arm's win could
      be extra capacity, not the |frame difference| FEATURE.

So this file runs THREE arms over the SAME THREE SEEDS, paired:
    A  baseline    : 3 channels (f0,f1,f2)                     4442 params
    C  temporal    : 4 channels (f0,f1,f2,|f2-f0|)             5226 params
    E  CONTROL     : 4 channels (f0,f1,f2,f1)   <- REDUNDANT 5226 params, SAME width as C
  E is the red-team control: identical channel count and identical parameter count to C, but the 4th
  plane carries NO new information (it is a copy of frame 1), so it cannot express motion. If C beats A
  and E does not, the win belongs to the TEMPORAL FEATURE and not to the extra width. If E also beats A,
  the win is capacity and the temporal story is wrong.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  Q1  A over seeds 0,1,2: has_motion conditional mean lands within 0.10 of the default agent's
      5-seed fine16 mean of 0.7006 (my harness must land on the same population).
  Q2  C (temporal) minus A (baseline), PAIRED per seed, is positive in the mean AND in at least 2 of
      the 3 seeds: the temporal feature genuinely helps.
  Q3  E (redundant 4th channel) minus A is NOT positive in the mean: the win is the FEATURE, not the
      width. If E also wins, Q3 is wrong and the honest conclusion is "extra channel width".
  Q4  C minus E (temporal minus redundant, same width, same params) is positive in the mean: this is
      the cleanest comparison in the file, because width and parameter count are held FIXED and only
      the CONTENT of the 4th plane differs.

Every threshold is fitted on TRAIN, TEST_A is used for evaluation only, old runs are never deleted, and
the output file is stamped with the run time. Nothing in another agent's files is modified.

RUN: python3 lens/scripts/bench_real_video_motion_seeds.py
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
import bench_real_video_motion_probe as MP    # noqa: E402  (my own first arm: imported, not edited)
import bench_real_video as B                 # noqa: E402  (the other agent's script: imported, not edited)

OUT = os.path.join(PROJ, "lens", "runs", "video")
SEEDS = [0, 1, 2]
EPOCHS = 14
Q = {"Q1_baseline_matches_5seed_population": "A has_motion conditional mean within 0.10 of 0.7006",
     "Q2_temporal_beats_baseline": "C - A paired mean > 0 AND positive in >= 2 of 3 seeds",
     "Q3_redundant_channel_does_not_win": "E - A paired mean <= 0",
     "Q4_temporal_beats_redundant": "C - E paired mean > 0 (width and params held fixed)"}
REF_5SEED = {"fine16_motion_cond_mean": 0.7006, "fine16_motion_cond_sd": 0.0573,
             "twoscale_motion_cond_mean": 0.7060, "twoscale_motion_cond_sd": 0.0800,
             "fine16_test_a_balanced_mean": 75.23, "fine16_test_a_balanced_sd": 2.32,
             "source": "lens/runs/video/REAL-VIDEO-TWOSCALE-SEEDS.json (default agent, 5 seeds)"}


def add_plane(X, plane):
    """Append one extra 28x28 plane to a 3-plane (N,3,28,28) array."""
    F = np.asarray(X, np.float32).reshape(-1, 3, 28, 28)
    if plane == "diff":
        p = np.abs(F[:, -1] - F[:, 0])
    elif plane == "dup1":
        p = F[:, 1]
    else:
        raise ValueError(plane)
    return np.concatenate([F, p[:, None, :, :]], axis=1).reshape(len(F), 4 * 784)


def run_arm(Xtr4, Ytr, cons, seed, tag, nchan=4):
    """One trained model of one arm at one seed, on the SAME code path as the first probe run."""
    setattr(MP, "SEED", seed)          # train_arm reads the module-level SEED for its batch order
    net = MP.make_net(cons, nchan=nchan, seed=seed)
    hist = MP.train_arm(net, Xtr4, Ytr, tag)
    return net, hist


def evaluate(net, Xa4, Ca, Xe4, Ce, ref_best_other):
    r_a = MP.eval_set(net, Xa4, Ca, "TEST_A_same_dataset")
    r_b = MP.eval_set(net, Xe4, Ce, "TEST_B_other_dataset")
    rows, est, est_c = MP.audit(net, Xa4, ref_best_other)
    mot = next(r for r in rows if r["concept"] == "has_motion")
    ved = next(r for r in rows if r["concept"] == "has_vertical_edges")
    return {"test_a_balanced": r_a["balanced_accuracy"], "test_a_acc": r_a["accuracy"],
            "test_b_balanced": r_b["balanced_accuracy"], "names_plain": "%d/%d" % (est, len(rows)),
            "names_conditional": "%d/%d" % (est_c, len(rows)),
            "has_motion_conditional": mot["own_auroc_conditional"],
            "has_motion_own": mot["own_auroc"],
            "has_vertical_edges_conditional": ved["own_auroc_conditional"],
            "concepts": rows}


def main():
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    print("MOTION SEEDS (delta) %s" % stamp)
    print("PREDICTIONS (written before the run):")
    for k, v in Q.items():
        print("  %-38s %s" % (k, v))

    data = MP.gather_data(use_cache=True)
    Xtr, Ctr, Xa, Ca, Xe, Ce = data["Xtr"], data["Ctr"], data["Xa"], data["Ca"], data["Xe"], data["Ce"]
    thr = float(np.median(Ctr))
    Ytr = (Ctr > thr).astype(np.int64)
    print("train windows %d | threshold %.5f | balance %s" % (len(Xtr), thr, np.bincount(Ytr, minlength=2).tolist()))

    ref = json.load(open(MP.REF_JSON))
    ref_best_other = {r["concept"]: r["best_other"] for r in ref["concepts"]}

    cons3 = MP.build_concepts(Xtr, nchan=3)
    cons4 = MP.build_concepts(Xtr, nchan=4)     # same labels, formulas sliced back to the 3 real frames
    Xtr_diff, Xa_diff, Xe_diff = add_plane(Xtr, "diff"), add_plane(Xa, "diff"), add_plane(Xe, "diff")
    Xtr_dup, Xa_dup, Xe_dup = add_plane(Xtr, "dup1"), add_plane(Xa, "dup1"), add_plane(Xe, "dup1")

    res = {"stamp": stamp, "predictions": Q, "reference_5seed": REF_5SEED,
           "seeds": SEEDS, "epochs": EPOCHS, "arms": {}}

    for arm, (Xtr_a, Xa_a, Xe_a, cons, nchan) in {
            "A_baseline_3ch": (Xtr, Xa, Xe, cons3, 3),
            "C_temporal_diff": (Xtr_diff, Xa_diff, Xe_diff, cons4, 4),
            "E_control_dup1": (Xtr_dup, Xa_dup, Xe_dup, cons4, 4)}.items():
        print("\n== ARM %s ==" % arm, flush=True)
        per_seed = []
        for seed in SEEDS:
            net, hist = run_arm(Xtr_a, Ytr, cons, seed, "%s-s%d" % (arm, seed), nchan=nchan)
            ev = evaluate(net, Xa_a, Ca, Xe_a, Ce, ref_best_other)
            ev["seed"] = seed
            ev["params"] = int(sum(np.prod(p.data.shape) for p in net.parameters()))
            ev["history"] = hist
            per_seed.append(ev)
            print("   seed %d: has_motion cond %s | TEST_A bal %.2f%% | names %s plain %s cond | params %d"
                  % (seed, ev["has_motion_conditional"], ev["test_a_balanced"], ev["names_plain"],
                     ev["names_conditional"], ev["params"]), flush=True)
        mot = [e["has_motion_conditional"] for e in per_seed]
        bal = [e["test_a_balanced"] for e in per_seed]
        res["arms"][arm] = {"per_seed": per_seed,
                            "has_motion_conditional_mean": round(float(np.mean(mot)), 4),
                            "has_motion_conditional_sd": round(float(np.std(mot, ddof=1)), 4),
                            "test_a_balanced_mean": round(float(np.mean(bal)), 4),
                            "test_a_balanced_sd": round(float(np.std(bal, ddof=1)), 4),
                            "params": per_seed[0]["params"]}

    # ---------------- the paired comparisons
    A = res["arms"]["A_baseline_3ch"]["per_seed"]
    C = res["arms"]["C_temporal_diff"]["per_seed"]
    E = res["arms"]["E_control_dup1"]["per_seed"]
    dCA = [c["has_motion_conditional"] - a["has_motion_conditional"] for a, c in zip(A, C)]
    dEA = [e["has_motion_conditional"] - a["has_motion_conditional"] for a, e in zip(A, E)]
    dCE = [c["has_motion_conditional"] - e["has_motion_conditional"] for e, c in zip(E, C)]
    bCA = [round(c["test_a_balanced"] - a["test_a_balanced"], 2) for a, c in zip(A, C)]
    bCE = [round(c["test_a_balanced"] - e["test_a_balanced"], 2) for e, c in zip(E, C)]

    a_mot_mean = res["arms"]["A_baseline_3ch"]["has_motion_conditional_mean"]
    verdict = {
        "paired_has_motion_conditional": {"C_minus_A": [round(d, 4) for d in dCA],
                                          "E_minus_A": [round(d, 4) for d in dEA],
                                          "C_minus_E": [round(d, 4) for d in dCE]},
        "paired_test_a_balanced": {"C_minus_A": bCA, "C_minus_E": bCE},
        "Q1_baseline_matches_5seed_population": bool(abs(a_mot_mean - REF_5SEED["fine16_motion_cond_mean"]) <= 0.10),
        "Q2_temporal_beats_baseline": bool(np.mean(dCA) > 0 and sum(1 for d in dCA if d > 0) >= 2),
        "Q3_redundant_channel_does_not_win": bool(np.mean(dEA) <= 0),
        "Q4_temporal_beats_redundant": bool(np.mean(dCE) > 0),
    }
    verdict["VERDICT"] = (
        "TEMPORAL DIFFERENCING is the cause (feature, not width): C > A and C > E"
        if verdict["Q2_temporal_beats_baseline"] and verdict["Q3_redundant_channel_does_not_win"]
        and verdict["Q4_temporal_beats_redundant"] else
        "INCONCLUSIVE - read the paired table")
    res["verdict"] = verdict
    path = os.path.join(OUT, "MOTION-SEEDS-%s.json" % stamp)
    json.dump(res, open(path, "w"), indent=1)

    print("\n== PAIRED COMPARISONS (has_motion CONDITIONAL AUROC, per seed) ==")
    print("   seed:            %s" % SEEDS)
    print("   A baseline:      %s" % [a["has_motion_conditional"] for a in A])
    print("   C temporal:      %s" % [c["has_motion_conditional"] for c in C])
    print("   E control dup1:  %s" % [e["has_motion_conditional"] for e in E])
    print("   C - A:           %s   mean %+.4f" % ([round(d, 4) for d in dCA], np.mean(dCA)))
    print("   E - A:           %s   mean %+.4f" % ([round(d, 4) for d in dEA], np.mean(dEA)))
    print("   C - E:           %s   mean %+.4f" % ([round(d, 4) for d in dCE], np.mean(dCE)))
    print("\n== TEST_A balanced, paired ==")
    print("   C - A: %s   mean %+.2f" % (bCA, float(np.mean(bCA))))
    print("   C - E: %s   mean %+.2f" % (bCE, float(np.mean(bCE))))
    print("\n== VERDICT ==")
    print(json.dumps(verdict, indent=1))
    print("\nsaved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
