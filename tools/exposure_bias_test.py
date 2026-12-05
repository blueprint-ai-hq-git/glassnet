"""Exposure-bias test: does the model's prediction quality collapse when it is conditioned on its own output?

Motivation (docs/history/EXPOSURE-BIAS.md): repetition is invariant to supervision strength, data volume, context length, epoch
count, concept count and activation decorrelation - six changes that all preserve teacher forcing. The model trains on true text and
generates from its own output, so this test measures the gap directly, with NO training.

For 24 held-out prompts and 24 steps, two branches are advanced side by side:
  teacher : context = true prefix + TRUE continuation tokens before step t
  self    : context = true prefix + the model's OWN argmax tokens before step t
At every step both branches are scored against the SAME true target: argmax accuracy and the probability assigned to the true token.
"""
import sys, os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def window_of(p):
    return int(p["concept.W"].shape[0] // p["emb"].shape[1])


def logits_of(p, win):
    emb = p["emb"].astype(np.float64)
    x = emb[win].reshape(1, -1)
    a = x @ p["concept.W"].astype(np.float64) + p["concept.b"].astype(np.float64)
    lg = a @ p["answer.W"].astype(np.float64) + p["answer.b"].astype(np.float64)
    if "dmix" in p:
        lg = lg + np.maximum(x @ p["dmix"].astype(np.float64), 0) @ emb.T
    return lg.ravel()


def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else "lens/runs/chat/nodirect1024_wide60_lam1.0_data2m_e12_s0_best.npz"
    n_prompts = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    os.chdir(ROOT)
    import chat_data
    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    c = np.load(ck, allow_pickle=True)
    p = {k: c[k] for k in c.keys() if k != "__meta__"}
    W = window_of(p)
    starts = []
    for j in range(len(bounds) - 1):
        if split[j] == 1 and (bounds[j + 1] - bounds[j]) > W + steps + 4:
            starts.extend(range(bounds[j], bounds[j + 1] - W - steps - 4))
            if len(starts) > 8000:
                break
    rng = np.random.default_rng(0)
    rng.shuffle(starts)
    starts = np.array(starts[:n_prompts])
    buckets = [(1, 2), (3, 4), (5, 8), (9, 16), (17, 24)]
    res = {"teacher": {b: [] for b in buckets}, "self": {b: [] for b in buckets}}
    ppl = {"teacher": {b: [] for b in buckets}, "self": {b: [] for b in buckets}}
    for s in starts:
        prompt = list(ids[s:s + W])
        truth = ids[s + W:s + W + steps]
        for branch in ("teacher", "self"):
            ctx = list(prompt)
            gen = []
            for t in range(steps):
                lg = logits_of(p, np.array(ctx[-W:]))
                pred = int(lg.argmax())
                z = lg - lg.max()
                q = np.exp(z); q /= q.sum()
                tgt = int(truth[t])
                b = next(bb for bb in buckets if bb[0] <= t + 1 <= bb[1])
                res[branch][b].append(1.0 if pred == tgt else 0.0)
                ppl[branch][b].append(-np.log(max(q[tgt], 1e-12)))
                nxt = tgt if branch == "teacher" else pred
                ctx.append(nxt); gen.append(pred)
    print("checkpoint: %s | window %d | prompts %d | steps %d" % (os.path.basename(ck), W, n_prompts, steps))
    print("NOTE: the last two columns are mean NEGATIVE LOG-LIKELIHOOD in NATS, not perplexity. An earlier version of this tool labelled")
    print("      them 'ppl' and that label was wrong; perplexity would be exp() of these values.")
    print("%-10s %10s %10s %10s %10s" % ("steps", "teacher acc", "self acc", "teacher NLL", "self NLL"))
    for b in buckets:
        ta = 100 * np.mean(res["teacher"][b]) if res["teacher"][b] else float("nan")
        sa = 100 * np.mean(res["self"][b]) if res["self"][b] else float("nan")
        tp = np.mean(ppl["teacher"][b]) if ppl["teacher"][b] else float("nan")   # NLL in nats, see the NOTE above
        sp = np.mean(ppl["self"][b]) if ppl["self"][b] else float("nan")
        print("%-10s %9.2f%% %9.2f%% %10.2f %10.2f" % ("%d-%d" % b, ta, sa, tp, sp))
    json.dump({k: {str(b): float(np.mean(v[b])) for b in buckets} for k, v in res.items()},
              open("lens/runs/EXPOSURE-BIAS.json", "w"), indent=1)


if __name__ == "__main__":
    main()
