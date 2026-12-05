#!/usr/bin/env python3
"""Does the model USE the plausible rules more than the arbitrary ones?

The cross-facet model has no contradictory rules and its heaviest rules read as sentences. That still does not show the
plausible rules are the ones carrying the accuracy. This tool splits the 96 rules by whether their two concepts actually
co-occur in TRAINING data, deletes one group at a time from the answer layer, and measures what accuracy is lost.

If deleting the plausible rules loses more accuracy per rule than deleting the arbitrary ones, then plausibility and
usefulness agree and the readable story is the real story. If the arbitrary rules cost as much, the readable content is
decoration and the honest thing to report is that.

Train split supplies the co-occurrence statistics; held-out supplies the accuracy. Nothing is trained here.
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
import chat_data as cd
import train_rules as TR

WIN, TRAIN_N, HELD_N = 32, 20000, 4000

def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "lens", "runs", "rules_facetx.npz")
    d = np.load(ck, allow_pickle=True)
    names = [str(x) for x in d["names"]]
    emb = np.asarray(d["emb"]); Wc = np.asarray(d["Wc"]); bc = np.asarray(d["bc"])
    Wr = np.asarray(d["Wr"]); br = np.asarray(d["br"]); Ar = np.asarray(d["Ar"])
    with open(os.path.join(os.environ["CHAT_DATA_DIR"], "vocab_v12000.json"), "r", encoding="utf-8") as f:
        v = json.load(f)
    itos = list(v) if isinstance(v, list) else [None] * (max(v.values()) + 1)
    if isinstance(v, dict):
        for tok, i in v.items():
            itos[int(i)] = tok
    stoi = {t: i for i, t in enumerate(itos) if t is not None}
    fnames, ffns = TR.facet_concepts(stoi, itos)
    # map BY NAME, not by position: FACET_SEL drops concepts the data cannot support, so a valid checkpoint's concept list is
    # a SUBSET of the full facet set and a positional prefix check wrongly refuses it
    by_name = {n: f for n, f in zip(fnames, ffns)}
    missing = [n for n in names if n not in by_name]
    if missing:
        print("REFUSING: checkpoint concepts not in the facet set: %s" % missing[:3]); sys.exit(2)
    ffns = [by_name[n] for n in names]
    print("checkpoint %s  accuracy %.2f%%  concepts %d  rules %d" % (ck, float(d["acc"]), len(names), Wr.shape[1]))

    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    dd = cd.build()
    Xtr, _ = cd.make_windows(dd["ids"], dd["bounds"], split, WIN, which=0, max_windows=TRAIN_N, seed=31)
    Xtr = np.asarray(Xtr, dtype=np.int64)
    L = np.zeros((len(Xtr), len(names)), dtype=np.float32)
    for k, fn in enumerate(ffns[:len(names)]):
        L[:, k] = fn(Xtr)
    pc = np.clip(L.mean(axis=0), 1e-6, 1 - 1e-6)
    joint = (L.T @ L) / len(L)
    lift = joint / np.outer(pc, pc)
    Xva, yva = cd.make_windows(dd["ids"], dd["bounds"], split, WIN, which=1, max_windows=HELD_N, seed=12)
    Xva = np.asarray(Xva, dtype=np.int64); yva = np.asarray(yva, dtype=np.int64)

    pooled = np.concatenate([emb[Xva].mean(axis=1), emb[Xva[:, -1]]], axis=1)
    z = pooled @ Wc + bc
    C = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    R = np.maximum(C @ Wr + br, 0.0)

    def acc_of(rule_mask=None):
        A = Ar if rule_mask is None else Ar * rule_mask[:, None]
        return 100.0 * float(((R @ A).argmax(axis=1) == yva).mean())

    base = acc_of()
    print("held-out accuracy with all rules: %.2f%%" % base)

    # pair lift per rule, using the two wired concepts
    rule_lift = np.zeros(Wr.shape[1]); whats = []
    for r in range(Wr.shape[1]):
        w = np.where(np.abs(Wr[:, r]) > 1e-12)[0]
        if len(w) >= 2:
            rule_lift[r] = lift[w[0], w[1]]
            whats.append((r, names[w[0]], names[w[1]]))
    plaus = [r for r in range(Wr.shape[1]) if rule_lift[r] >= 1.0]
    impl = [r for r in range(Wr.shape[1]) if rule_lift[r] < 1.0]
    print("rules whose concepts co-occur (lift >= 1): %d   rules whose concepts do not: %d" % (len(plaus), len(impl)))

    def drop(group):
        m = np.ones(Wr.shape[1], dtype=np.float32); m[list(group)] = 0.0
        return base - acc_of(m)

    # accuracy LOSS (positive = accuracy fell when the rules were removed)
    d_plaus, d_impl = drop(plaus), drop(impl)
    print("\nDELETING A WHOLE GROUP FROM THE ANSWER LAYER  (loss = accuracy points LOST)")
    print("  plausible   rules removed (%3d): accuracy %6.2f%%   loss %5.2f points   %.3f per rule"
          % (len(plaus), base - d_plaus, d_plaus, d_plaus / max(len(plaus), 1)))
    print("  implausible rules removed (%3d): accuracy %6.2f%%   loss %5.2f points   %.3f per rule"
          % (len(impl), base - d_impl, d_impl, d_impl / max(len(impl), 1)))
    rng = np.random.default_rng(0)
    for n, lab in ((len(plaus), "plausible-size"), (len(impl), "implausible-size")):
        drops = []
        for _ in range(5):
            g = rng.choice(Wr.shape[1], size=n, replace=False)
            drops.append(drop(g))
        print("  random control, %-17s n=%3d: mean loss %5.2f points  (5 draws, spread %.2f)"
              % (lab, n, float(np.mean(drops)), float(np.ptp(drops))))

    # single-rule sensitivity for the heaviest few
    print("\nSINGLE-RULE SENSITIVITY (top 8 by influence), and whether that rule is plausible")
    infl = np.array([R[:, r].mean() * np.linalg.norm(Ar[r]) for r in range(Wr.shape[1])])
    for r in np.argsort(-infl)[:8]:
        single = drop([r])
        nm = [w for w in whats if w[0] == r]
        pair = " AND ".join(nm[0][1:]) if nm else "?"
        print("  rule #%-3d lift %5.2f  influence %7.2f  removing it costs %+.3f points   %s"
              % (r, rule_lift[r], infl[r], -single, pair[:62]))

    per_rule_loss = np.array([drop([r]) for r in range(Wr.shape[1])])
    def pearson(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        return float(((a - a.mean()) * (b - b.mean())).sum() / (np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum()) + 1e-12))
    def rank(v):
        return np.argsort(np.argsort(np.asarray(v, float))).astype(float)
    print("\nALL %d RULES REMOVED ONE AT A TIME" % Wr.shape[1])
    print("  per-rule accuracy loss: min %+.3f  median %+.3f  max %+.3f points" %
          (per_rule_loss.min(), float(np.median(per_rule_loss)), per_rule_loss.max()))
    print("  correlation (rule pair lift) vs (accuracy lost when removed): pearson %+.3f  spearman %+.3f"
          % (pearson(rule_lift, per_rule_loss), pearson(rank(rule_lift), rank(per_rule_loss))))
    top10 = np.argsort(-per_rule_loss)[:10]
    print("  the %d most load-bearing rules: %d of them have pair lift < 1.0 (concepts do not co-occur)"
          % (len(top10), int((rule_lift[top10] < 1.0).sum())))
    print("  their lifts: %s" % ", ".join("%.2f" % rule_lift[r] for r in top10))
    np.savez(os.path.join(ROOT, "lens", "runs", "rule_ablation.npz"), base=base, rule_lift=rule_lift,
             per_rule_loss=per_rule_loss,
             plaus_drop=d_plaus, impl_drop=d_impl, n_plaus=len(plaus), n_impl=len(impl))
    print("\nsaved lens/runs/rule_ablation.npz")

if __name__ == "__main__":
    main()
