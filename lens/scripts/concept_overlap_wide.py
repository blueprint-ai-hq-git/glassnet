#!/usr/bin/env python3
"""DO THE CONCEPT LABELS CO-OCCUR? The open question from PLAN item 1, answered from data.

WHY. The chat model's labels are not redundant by vocabulary (worst Jaccard 0.08), which is why the image-side
fix does not transfer. But vocabulary separation is not the same as co-occurrence in real text: two concepts with
disjoint word lists can still fire together if the sentences that mention one usually mention the other. If they
do, a concept layer cannot separate them however clean the word lists are, and the fix is data or targets, not
the architecture.

WHAT THIS MEASURES. For every pair of the 26 concepts, the phi coefficient between their label vectors over
held-out windows. phi is used rather than Jaccard because it removes the base-rate effect: two rare concepts
that happen to appear in the same 3 windows have phi near zero, not Jaccard near 1.
"""
import argparse, itertools, json, os, sys
import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="chat_concepts_wide")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--windows", type=int, default=4000)
    ap.add_argument("--json", default=os.path.join(ROOT, "lens", "runs", "chat", "CONCEPT-OVERLAP.json"))
    a = ap.parse_args()
    import chat_data as cd, importlib
    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, _ = cd.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows)
    vpath = os.path.join(a.data, "vocab_v12000.json")
    vocab = json.load(open(vpath))
    if isinstance(vocab, dict):
        vocab = [w for w, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    m = importlib.import_module(a.module)
    mask = np.zeros(len(vocab), bool); mask[:] = True
    cs, spec = m.build(vocab, ids, mask, windows=X)
    names = [c["name"] for c in cs]
    L = np.stack([np.isin(X, np.asarray(c["ids"])).any(axis=1) for c in cs], axis=1).astype(np.float64)
    rate = L.mean(axis=0)
    print("windows %d, %d concepts, per-concept firing rate %.3f to %.3f (mean %.3f)"
          % (len(X), len(names), rate.min(), rate.max(), rate.mean()))
    pairs = []
    for i, j in itertools.combinations(range(len(names)), 2):
        both = (L[:, i] * L[:, j]).mean()
        exp = rate[i] * rate[j]
        den = np.sqrt(max(exp, 1e-12) * max((1 - rate[i]) * (1 - rate[j]), 1e-12))
        phi = (both - exp) / den if den > 0 else 0.0
        jac = both / max((L[:, i] + L[:, j] - L[:, i] * L[:, j]).mean(), 1e-12)
        pairs.append((names[i], names[j], float(phi), float(jac), float(both)))
    phis = np.array([p[2] for p in pairs])
    print("pairwise phi: mean %+.3f, min %+.3f, max %+.3f" % (phis.mean(), phis.min(), phis.max()))
    for thr in (0.10, 0.20, 0.30):
        n = int((np.abs(phis) >= thr).sum())
        print("  pairs with |phi| >= %.2f: %d of %d (%.1f%%)" % (thr, n, len(pairs), 100.0 * n / len(pairs)))
    pairs.sort(key=lambda p: -abs(p[2]))
    print("strongest pairs:")
    for nm1, nm2, phi, jac, both in pairs[:6]:
        print("   %-22s %-22s phi %+.3f  jaccard %.3f  both fire in %.3f of windows" % (nm1, nm2, phi, jac, both))
    json.dump({"windows": int(len(X)), "rate_mean": float(rate.mean()), "phi_mean": float(phis.mean()),
               "phi_abs_ge_0_10": int((np.abs(phis) >= 0.10).sum()), "n_pairs": len(pairs),
               "top": [{"a": p[0], "b": p[1], "phi": p[2], "jaccard": p[3]} for p in pairs[:20]]}, open(a.json, "w"), indent=1)
    print("wrote %s" % a.json)


if __name__ == "__main__":
    main()
