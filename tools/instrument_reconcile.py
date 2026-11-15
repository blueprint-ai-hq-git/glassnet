"""Reconcile my numpy reconstruction against the REAL model forward, on identical windows.

docs/history/NLL-WITHDRAWN.md: my exposure-bias tools report 21 nats / 6.25% accuracy where the trainer reports 5.35 nats / 23.47% on the
same checkpoint. The tools rebuild logits by hand as emb[W] -> concept.W -> answer.W, silently assuming that is the whole model. This
script scores the same windows twice - once with the hand-built path, once with the model's own forward - and prints both. Any
difference localises the defect to the reconstruction rather than to the trainer.
"""
import sys, os
import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def main():
    ck = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    os.chdir(ROOT)
    import chat_data
    from lens import Net
    from lens.concepts import Concept
    from lens import backend, tensor as T
    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    c = np.load(ck, allow_pickle=True)
    spec_path = "lens/runs/chat/concept_spec_wide60.json"
    spec = __import__("json").load(open(spec_path)) if os.path.exists(spec_path) else None
    p = {k: c[k] for k in c.keys() if k != "__meta__"}
    W = int(p["concept.W"].shape[0] // p["emb"].shape[1])
    starts = []
    for j in range(len(bounds) - 1):
        if split[j] == 1 and (bounds[j + 1] - bounds[j]) > W + 8:
            starts.extend(range(bounds[j], bounds[j + 1] - W - 8))
            if len(starts) > 8000:
                break
    rng = np.random.default_rng(0); rng.shuffle(starts); starts = np.array(starts[:n])
    X = np.stack([ids[s:s + W] for s in starts])
    y = np.array([ids[s + W] for s in starts])
    # (a) hand-built path
    emb = p["emb"].astype(np.float64)
    a = emb[X].reshape(len(X), -1) @ p["concept.W"].astype(np.float64) + p["concept.b"].astype(np.float64)
    lg_hand = a @ p["answer.W"].astype(np.float64) + p["answer.b"].astype(np.float64)
    if "dmix" in p:
        lg_hand += np.maximum(emb[X].reshape(len(X), -1) @ p["dmix"].astype(np.float64), 0) @ emb.T
    acc_hand = float((lg_hand.argmax(1) == y).mean())
    nll_hand = float(-np.mean(np.log(np.exp(lg_hand - lg_hand.max(1, keepdims=True))[
        np.arange(len(y)), y] / np.exp(lg_hand - lg_hand.max(1, keepdims=True)).sum(1))))
    # (b) the real model
    if spec is None:
        print("FAIL: concept spec missing, cannot rebuild the model - refusing to compare")
        sys.exit(2)
    # LOAD THROUGH THE LIBRARY'S OWN LOADER. apiload-direct FIX (documented in lens/api.py) exists because this loader once dropped
    # the tied direct path and produced max |logit difference| 24.96 against the model the trainer had in memory - exactly the defect
    # class being hunted here, so the comparison must use the same loader every other consumer uses rather than a hand-built Net().
    import lens
    net = lens.load(ck, device="cpu")
    out = net.forward(X)
    lg_model = np.asarray(backend.to_cpu(out["logits"]), dtype=np.float64)
    acc_model = float((lg_model.argmax(1) == y).mean())
    z = lg_model - lg_model.max(1, keepdims=True)
    q = np.exp(z); q /= q.sum(1, keepdims=True)
    nll_model = float(-np.mean(np.log(np.maximum(q[np.arange(len(y)), y], 1e-12))))
    print("checkpoint: %s | window %d | prompts %d" % (os.path.basename(ck), W, n))
    print("%-24s %10s %10s" % ("", "accuracy", "mean NLL"))
    print("%-24s %9.2f%% %10.3f" % ("hand-built path", 100 * acc_hand, nll_hand))
    print("%-24s %9.2f%% %10.3f" % ("REAL model forward", 100 * acc_model, nll_model))
    print("\nmax |logit difference| between the two paths: %.4f" % float(np.abs(lg_hand - lg_model).max()))


if __name__ == "__main__":
    main()
