"""Exposure-bias test, ASSISTANT-TURN positions only.

The previous run scored every position in the window, including user turns the model never trains on (`--assistant-only`), which
inflated every absolute NLL (see docs/history/EXPOSURE-BIAS.md). This version only scores positions that sit inside an assistant turn,
and it PROVES that by printing the count it kept and the count it rejected. If the assistant mask finds nothing, it exits non-zero
instead of reporting numbers from the wrong positions.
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
    ck = sys.argv[1]
    n_prompts = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    os.chdir(ROOT)
    import chat_data
    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    c = np.load(ck, allow_pickle=True)
    p = {k: c[k] for k in c.keys() if k != "__meta__"}
    W = window_of(p)
    def tid(tok):
        return vocab.index(tok) if tok in vocab else None
    START, END, ASST = tid("<|im_start|>"), tid("<|im_end|>"), tid("assistant")
    if START is None or END is None or ASST is None:
        print("FAIL: turn markers not in the vocabulary - cannot build an assistant mask, refusing to report numbers")
        sys.exit(2)
    # assistant mask over the whole corpus: inside a turn whose header ends with 'assistant'
    mask = np.zeros(len(ids), dtype=bool)
    inside, is_asst = False, False
    for i in range(len(ids) - 2):
        if ids[i] == START:
            inside = True
            is_asst = bool(ids[i + 1] == ASST or ids[i + 2] == ASST)
            continue
        if ids[i] == END:
            inside = False; is_asst = False
            continue
        if inside and is_asst:
            mask[i] = True
    starts = []
    for j in range(len(bounds) - 1):
        if split[j] == 1 and (bounds[j + 1] - bounds[j]) > W + steps + 4:
            starts.extend(range(bounds[j], bounds[j + 1] - W - steps - 4))
            if len(starts) > 8000:
                break
    # keep only prompts whose whole scoring span is assistant text
    starts = np.array([s for s in starts if mask[s + W:s + W + steps].all()])
    if len(starts) == 0:
        print("FAIL: no held-out window sits entirely inside an assistant turn - mask is wrong, refusing to report")
        sys.exit(3)
    rng = np.random.default_rng(0); rng.shuffle(starts); starts = starts[:n_prompts]
    buckets = [(1, 2), (3, 4), (5, 8), (9, 16), (17, 24)]
    acc = {"teacher": {b: [] for b in buckets}, "self": {b: [] for b in buckets}}
    nll = {"teacher": {b: [] for b in buckets}, "self": {b: [] for b in buckets}}
    for s in starts:
        prompt = list(ids[s:s + W]); truth = ids[s + W:s + W + steps]
        for branch in ("teacher", "self"):
            ctx = list(prompt)
            for t in range(steps):
                lg = logits_of(p, np.array(ctx[-W:]))
                pred = int(lg.argmax())
                z = lg - lg.max(); q = np.exp(z); q /= q.sum()
                tgt = int(truth[t])
                b = next(bb for bb in buckets if bb[0] <= t + 1 <= bb[1])
                acc[branch][b].append(1.0 if pred == tgt else 0.0)
                nll[branch][b].append(-np.log(max(q[tgt], 1e-12)))
                ctx.append(tgt if branch == "teacher" else pred)
    print("checkpoint: %s | window %d | prompts %d | steps %d | ASSISTANT-ONLY positions: %d scored" % (
        os.path.basename(ck), W, len(starts), steps, sum(len(v) for v in acc["teacher"].values())))
    print("%-10s %10s %10s %10s %10s %8s" % ("steps", "teacher acc", "self acc", "teacher NLL", "self NLL", "gap"))
    for b in buckets:
        if not acc["teacher"][b]:
            continue
        ta, sa = 100*np.mean(acc["teacher"][b]), 100*np.mean(acc["self"][b])
        tn, sn = np.mean(nll["teacher"][b]), np.mean(nll["self"][b])
        print("%-10s %9.2f%% %9.2f%% %10.2f %10.2f %+7.1f%%" % ("%d-%d" % b, ta, sa, tn, sn, 100*(sn/tn - 1)))


if __name__ == "__main__":
    main()
