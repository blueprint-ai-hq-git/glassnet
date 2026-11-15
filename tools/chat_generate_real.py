"""Generation quality measured through the REAL model forward (lens.load + net.forward).

Replaces the withdrawn tools/chat_generate_compare.py, whose hand-built logit path differs from the model by up to 131 logits
(docs/history/INSTRUMENT-WAS-BROKEN.md). Same metrics, right forward: repetition, self-repeat, realistic-token coverage, KL to the real
target distribution, all on the real model.

Usage: python tools/chat_generate_real.py --ckpt PATH [--prompts 24] [--gen 24] [--mode greedy|sample] [--top-k K] [--rep-pen P]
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
    ap.add_argument("--prompts", type=int, default=24)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--mode", default="greedy", choices=["greedy", "sample"])
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--rep-pen", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.8)
    a = ap.parse_args()
    os.chdir(ROOT)
    import chat_data, lens
    from lens import backend
    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    net = lens.load(a.ckpt, device="cpu")
    W = int(net.W)
    print("checkpoint: %s | window %d | prompts %d | gen %d | mode %s | top_k %d | rep_pen %.2f | temp %.2f" % (
        os.path.basename(a.ckpt), W, a.prompts, a.gen, a.mode, a.top_k, a.rep_pen, a.temp))
    starts = []
    for j in range(len(bounds) - 1):
        if split[j] == 1 and (bounds[j + 1] - bounds[j]) > W + a.gen + 4:
            starts.extend(range(bounds[j], bounds[j + 1] - W - a.gen - 4))
            if len(starts) > 8000:
                break
    rng = np.random.default_rng(0)
    rng.shuffle(starts)
    starts = np.array(starts[:a.prompts])
    tgt = ids[starts + W]
    tp = np.bincount(tgt, minlength=len(vocab)).astype(np.float64); tp /= tp.sum()
    top = set(np.argsort(tp)[::-1][:571].tolist())
    reps, loops, covs, kls, texts = [], [], [], [], []
    for s in starts:
        w = list(ids[s:s + W]); gen = []
        for _ in range(a.gen):
            _o = net.forward(np.array([w[-W:]]))["logits"]
            lg = np.asarray(backend.to_cpu(_o), dtype=np.float64).ravel()   # forward returns a Tensor; to_cpu handles both
            if a.top_k and a.top_k < len(lg):
                keep = np.argpartition(lg, -a.top_k)[-a.top_k:]
                m = np.full(len(lg), -1e9); m[keep] = 0.0; lg = lg + m
            if a.rep_pen > 1.0 and gen:
                for tk in set(gen):
                    lg[tk] = lg[tk] / a.rep_pen if lg[tk] > 0 else lg[tk] * a.rep_pen
            if a.mode == "greedy":
                t = int(lg.argmax())
            else:
                z = (lg - lg.max()) / a.temp; q = np.exp(z); q /= q.sum()
                t = int(rng.choice(len(q), p=q))
            gen.append(t); w.append(t)
        tri = [tuple(gen[i:i+3]) for i in range(len(gen) - 2)]
        reps.append(1.0 - len(set(tri)) / max(1, len(tri))) if tri else reps.append(0.0)
        loops.append(float(np.mean([gen[i] == gen[i-8] for i in range(8, len(gen))])) if len(gen) > 8 else 0.0)
        covs.append(float(np.mean([t in top for t in gen])))
        h = np.bincount(gen, minlength=len(vocab)).astype(np.float64); h /= max(1, h.sum())
        kls.append(float((h[h > 0] * np.log(h[h > 0] / (tp[h > 0] + 1e-12))).sum()))
        texts.append("".join(vocab[t] if vocab[t] else " " for t in gen))
    print("  repetition (repeated 3-grams) : %.3f" % np.mean(reps))
    print("  self_repeat (token 8 back)    : %.3f" % np.mean(loops))
    print("  coverage (top-571 real tokens): %.3f" % np.mean(covs))
    print("  KL(generated || targets)      : %.3f" % np.mean(kls))
    print("\n  three samples:")
    for tx in texts[:3]:
        print("   G: %s" % tx[:72].replace("\n", " "))
    json.dump({"rep": float(np.mean(reps)), "loop": float(np.mean(loops)), "cov": float(np.mean(covs)),
               "kl": float(np.mean(kls))}, open("lens/runs/GENERATION-REAL.json", "w"), indent=1)


if __name__ == "__main__":
    main()
