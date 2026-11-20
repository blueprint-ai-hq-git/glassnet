"""Measure how exact explain() is on a checkpoint, using the library's own explain() and the real forward.

Why: the explanation split (sum of concept contributions + bias vs the model's own logit) is the entire readability claim, and after this
week's hand-built-forward defect NOTHING is measured by reconstruction. This calls lens.concepts.explain, which runs the model's own
forward_arrays, and reports the residual it returns plus the concept share.

Usage: python tools/explain_exactness.py --ckpt PATH [--windows 100] [--top 6]
"""
import sys, os, argparse, json
import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--windows", type=int, default=100)
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args()
    os.chdir(ROOT)
    import chat_data, lens
    from lens.concepts import explain
    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    net = lens.load(a.ckpt, device="cpu")
    W = int(net.W)
    starts = []
    for j in range(len(bounds) - 1):
        if split[j] == 1 and (bounds[j + 1] - bounds[j]) > W + 2:
            starts.extend(range(bounds[j], bounds[j + 1] - W - 2))
            if len(starts) > 8000:
                break
    rng = np.random.default_rng(0)
    rng.shuffle(starts)
    starts = np.array(starts[:a.windows])
    residuals, shares, ok = [], [], 0
    for s in starts:
        win = ids[s:s + W]
        try:
            e = explain(net, win, top_k=a.top)
            ok += 1
            residuals.append(float(abs(e.get("residual", np.nan))))
            if "concept_share" in e and e["concept_share"] is not None:
                shares.append(float(e["concept_share"]))
        except Exception as ex:
            print("  explain failed on one window: %s" % type(ex).__name__)
    res = {k: e.get(k) for k in ()}
    print("checkpoint: %s | window %d | windows asked %d | explained %d" % (
        os.path.basename(a.ckpt), W, len(starts), ok))
    if residuals:
        print("  max |residual|  : %.3e" % max(residuals))
        print("  mean |residual| : %.3e" % float(np.mean(residuals)))
    if shares:
        print("  concept share   : median %.6f  min %.6f  (1.0 = concepts carry the whole decision)" % (
            float(np.median(shares)), float(np.min(shares))))
    else:
        print("  concept share   : NOT REPORTED by explain() for this checkpoint")
    # one human-readable example from the model's own outputs
    try:
        e = explain(net, ids[starts[0]:starts[0] + W], cross_entropy__=None) if False else explain(net, ids[starts[0]:starts[0] + W], top_k=3)
        keys = [k for k in ("prediction", "predicted", "top_concepts", "concepts", "concept_share", "direct_share", "residual") if k in e]
        print("  example explain() keys: %s" % keys)
        for k in ("residual", "concept_share", "direct_share"):
            if k in e:
                print("    %s = %s" % (k, e[k]))
    except Exception as ex:
        print("  example failed: %s" % ex)
    json.dump({"max_residual": max(residuals) if residuals else None,
               "median_share": float(np.median(shares)) if shares else None,
               "explained": ok}, open("lens/runs/EXPLAIN-EXACTNESS.json", "w"), indent=1)


if __name__ == "__main__":
    main()
