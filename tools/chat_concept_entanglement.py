"""Name WHICH concepts are entangled when the concept activations collapse.

Motivation (docs/history/ACTIVATION-COLLAPSE.md): the readable chat model's 53 concept numbers move through ~10.4 effective
directions, so breadth is capped by the spread of the activations rather than by the concept count or the answer layer's rank.
This tool answers the follow-up a person actually needs: WHICH names are carrying the collapse, and which few concepts load on the
dominant directions. Naming them is the difference between "the activations collapse" and a defect someone can fix.

Usage: python tools/chat_concept_entanglement.py --ckpt PATH [--windows 4000] [--top 8] [--out FILE]
"""
import sys, os, json, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--windows", type=int, default=4000)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(ROOT)
    import chat_data
    d = chat_data.build()
    ids, bounds, split = d["ids"], d["bounds"], d["split"]
    starts = []
    for j in range(len(bounds) - 1):
        if split[j] == 1 and (bounds[j + 1] - bounds[j]) > 32:
            starts.extend(range(bounds[j], bounds[j + 1] - 32))
            if len(starts) >= a.windows * 2:
                break
    rng = np.random.default_rng(0)
    rng.shuffle(starts)
    Xw = np.stack([ids[p:p + 32] for p in np.array(starts[:a.windows])])
    c = np.load(a.ckpt, allow_pickle=True)
    names = None
    if "__meta__" in c:
        try:
            meta = json.loads(str(c["__meta__"]))
            names = meta.get("concept_names")
        except Exception:
            names = None
    if not names:
        # the trainer writes the kept concepts, in order, to its spec cache - that IS the column order of concept.W
        for spec in ("lens/runs/chat/concept_spec_wide60.json", "lens/runs/chat/concept_spec_wide.json"):
            if os.path.exists(spec):
                try:
                    sp = json.load(open(spec))
                    cand = [x["name"] for x in sp.get("kept", [])]
                    if len(cand) == c["concept.W"].shape[1]:
                        names = cand
                        print("names from %s (%d kept, matches the checkpoint)" % (os.path.basename(spec), len(cand)))
                        break
                except Exception:
                    pass
    emb = c["emb"].astype(np.float64)
    A = emb[Xw].reshape(len(Xw), -1) @ c["concept.W"].astype(np.float64) + c["concept.b"].astype(np.float64)
    K = A.shape[1]
    if not names or len(names) != K:
        names = ["concept_%d" % i for i in range(K)]
    print("checkpoint: %s" % os.path.basename(a.ckpt))
    print("concept dims: %d   windows: %d" % (K, len(Xw)))
    C = np.corrcoef(A, rowvar=False)
    np.fill_diagonal(C, 0.0)
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            pairs.append((abs(C[i, j]), C[i, j], names[i], names[j]))
    pairs.sort(reverse=True)
    print("\nMOST CORRELATED CONCEPT PAIRS (|r| high means two names carry the same signal):")
    print("  %-24s %-24s %7s" % ("concept", "concept", "r"))
    for _, r, n1, n2 in pairs[:a.top]:
        print("  %-24s %-24s %+7.3f" % (n1, n2, r))
    n_above = sum(1 for p in pairs if p[0] > 0.5)
    print("  pairs with |r| > 0.50: %d of %d" % (n_above, len(pairs)))
    # which concepts load on the dominant directions of the activation cloud
    ev, evec = np.linalg.eigh(np.cov(A, rowvar=False))
    order = np.argsort(ev)[::-1]
    ev, evec = ev[order], evec[:, order]
    tot = ev.sum()
    print("\nDOMINANT DIRECTIONS OF THE ACTIVATION CLOUD (a direction is a mixture of concept names):")
    for k in range(min(3, K)):
        load = np.abs(evec[:, k])
        top = np.argsort(load)[::-1][:5]
        desc = ", ".join("%s %.2f" % (names[t], load[t]) for t in top)
        print("  direction %d: %.1f%% of variance | %s" % (k + 1, 100 * ev[k] / tot, desc))
    pr = float((ev.sum() ** 2) / (ev ** 2).sum())
    print("\neffective dimensionality: %.2f of %d (%.0f%%)" % (pr, K, 100 * pr / K))
    if a.out:
        json.dump({"ckpt": a.ckpt, "K": K, "eff_dims": pr,
                   "top_pairs": [{"a": n1, "b": n2, "r": r} for _, r, n1, n2 in pairs[:a.top]],
                   "pairs_above_0.5": n_above}, open(a.out, "w"), indent=1)
        print("written: %s" % a.out)


if __name__ == "__main__":
    main()
