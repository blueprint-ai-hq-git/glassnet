#!/usr/bin/env python3
"""Is chat explain() causal? Ablate the concepts it names, and compare against random concepts.

Predictions: lens/runs/CHAT-EXPLAIN-CAUSAL-PREDICTIONS.txt. Inference only on an existing checkpoint.
"""
import sys, os, argparse, numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts")); os.chdir(ROOT)
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/chat/exposure_d512_e9_s0_best.npz")
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--random-draws", type=int, default=20)
    ap.add_argument("--out", default="lens/runs/CHAT-EXPLAIN-CAUSAL.txt")
    a = ap.parse_args()

    import lens
    from lens import backend
    import chat_data

    d = chat_data.build()
    vocab, ids, bounds, split = d["vocab"], d["ids"], d["bounds"], d["split"]
    Xva = chat_data.make_windows(ids, bounds, split, 32, which=1, max_windows=a.windows, seed=0)[0]

    net = lens.load(os.path.join(ROOT, a.ckpt), device="cpu")
    W = backend.to_cpu(net.answer.W.data).astype(np.float64)
    # INSTRUMENT FIX 2026-11-14, first run of this tool was invalid. logits are NOT h @ W + b on a checkpoint with the
    # direct/tied path: lens/model.py:427 adds a term, logits += relu(x @ dmix) @ E.T. The first run ignored it, which
    # produced a NEGATIVE median margin removed (-56.55%) and explain() residuals up to 1.88e+01 - numbers that cannot be
    # right. The direct term does not depend on the concept activations h (it reads the pooled hidden state x), so it is
    # recovered EXACTLY as the residual vector below and held constant while concepts are ablated. That isolates the
    # concept path's causal role, and the size of that vector answers a second question: how much of the decision the
    # named stage carries at all.
    b = backend.to_cpu(net.answer.b.data).astype(np.float64)
    rng = np.random.default_rng(0)
    n_c = len(net.concepts)

    rows = []
    for i in range(Xva.shape[0]):
        win = Xva[i]
        ex = lens.explain(net, win, vocab=vocab, top_k=a.topk)
        h = np.zeros(n_c, dtype=np.float64)
        # recover h from the returned contributions is lossy; recompute activations directly
        from lens.model import forward_arrays
        act = forward_arrays(net, np.asarray(win)[None, :])
        h = backend.to_cpu(act["concepts"][0]).astype(np.float64)
        logits = backend.to_cpu(act["logits"][0]).astype(np.float64)
        pred = int(np.argmax(logits))
        srt = np.sort(logits)[::-1]
        margin = float(srt[0] - srt[1])
        if margin <= 1e-9:
            continue
        named = [c["index"] for c in ex["concepts"][:a.topk]]

        direct_vec = logits - (h @ W + b)   # exactly the direct-pathway contribution, constant under concept ablation
        concept_part = float((h * W[:, pred]).sum())
        direct_part = float(direct_vec[pred])

        def margin_after(zero_idx):
            h2 = h.copy(); h2[list(zero_idx)] = 0.0
            lg = h2 @ W + b + direct_vec
            o = np.argsort(lg)[::-1]
            return float(lg[o[0]] - lg[o[1]]), int(o[0])

        m_named, pred_named = margin_after(named)
        drop_named = (margin - m_named) / margin
        flip_named = pred_named != pred

        drops_rand, flips_rand = [], []
        for _ in range(a.random_draws):
            z = rng.choice(n_c, size=len(named), replace=False)
            m_r, p_r = margin_after(z)
            drops_rand.append((margin - m_r) / margin)
            flips_rand.append(p_r != pred)

        # how many concepts (top by |contribution|) to remove 90% of the margin
        contrib = h * W[:, pred]
        order = np.argsort(-np.abs(contrib))
        removed, k90 = 0.0, None
        total = float(np.abs(contrib).sum())
        for k in range(1, n_c + 1):
            removed += abs(float(contrib[order[k - 1]]))
            if total > 0 and removed / total >= 0.90:
                k90 = k; break
        rows.append(dict(concept_share=concept_part / (abs(concept_part) + abs(direct_part) + 1e-12),
                         residual_check=float(np.max(np.abs(direct_vec))),
                         drop_named=drop_named, drop_rand=float(np.mean(drops_rand)),
                         flip_named=flip_named, flip_rand=float(np.mean(flips_rand)),
                         residual=ex.get("residual", None), k90=k90, n_fired=len(ex["fired"])))

    def med(v):
        return float(np.median([x for x in v if x is not None]))

    lines = []
    def log(s):
        print(s); lines.append(s)

    dn = [r["drop_named"] for r in rows]
    dr = [r["drop_rand"] for r in rows]
    ratios = [r["drop_named"] / r["drop_rand"] for r in rows if r["drop_rand"] > 1e-9]
    log("checkpoint %s   windows used %d   top_k %d   random draws %d" % (a.ckpt, len(rows), a.topk, a.random_draws))
    log("")
    log("median margin removed by ABLATING THE NAMED top-%d concepts : %8.2f%%" % (a.topk, 100 * med(dn)))
    log("median margin removed by ABLATING RANDOM %d concepts       : %8.2f%%" % (a.topk, 100 * med(dr)))
    log("median ratio (named / random)                             : %8.2fx" % (med(ratios) if ratios else float("nan")))
    log("mean ratio                                                : %8.2fx" % (float(np.mean(ratios)) if ratios else float("nan")))
    log("")
    log("prediction FLIPPED by named ablation : %6.2f%% of windows" % (100 * float(np.mean([r["flip_named"] for r in rows]))))
    log("prediction FLIPPED by random ablation: %6.2f%% of windows" % (100 * float(np.mean([r["flip_rand"] for r in rows]))))
    res = [r["residual"] for r in rows if r["residual"] is not None]
    log("")
    log("explain() residual: max %.3e  (must be < 1e-4)  n=%d" % (max(res) if res else -1, len(res)))
    k90 = [r["k90"] for r in rows if r["k90"] is not None]
    log("concepts needed to remove 90%% of the margin: median %.0f of %d   mean %.1f" % (med(k90), n_c, float(np.mean(k90)) if k90 else -1))
    cs = [r["concept_share"] for r in rows]
    log("")
    log("HOW MUCH OF THE PREDICTED LOGIT COMES FROM THE NAMED CONCEPT PATH:  median %6.2f%%" % (100 * med(cs)))
    log("the rest is the direct pathway (relu(x @ dmix) @ E^T), which no concept explains and explain() does not decompose.")
    log("magnitude of the direct term, max over windows: %.4f" % max(r["residual_check"] for r in rows))
    log("")
    p1 = med(ratios) >= 3.0
    p2 = (100 * float(np.mean([r["flip_named"] for r in rows])) >= 20.0 and
          100 * float(np.mean([r["flip_rand"] for r in rows])) <= 5.0)
    p3 = bool(res) and max(res) < 1e-4
    log("P1 (named >= 3x random)                 %s" % ("HOLDS" if p1 else "FAILS"))
    log("P2 (named flips >=20%%, random <=5%%)     %s" % ("HOLDS" if p2 else "FAILS"))
    log("P3 (residual < 1e-4 everywhere)          %s" % ("HOLDS" if p3 else "FAILS"))
    log("FALSIFIER (ratio < 1.5)                  %s" % ("TRIGGERED - explanation is a story" if med(ratios) < 1.5 else "not triggered"))
    open(os.path.join(ROOT, a.out), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
