"""Is the 12,002-word vocabulary actually capping the model? Yahya's hypothesis, measured.

His claim (2026-11-11): part of the repetition happens because the model wants a word that is not in the
dictionary, cannot produce it, and falls back on repeating what it already has.

That is a falsifiable claim, so the prediction is written before the measurement:

  PREDICTION P1: if the vocabulary is really the cap, `<unk>` will be the model's TOP-1 choice on a
      meaningful share of generation steps (>= 10%), and its rank will improve (number gets smaller) as
      the sequence goes on, because by then the window is full of echoed tokens and there is nothing new
      to say.
  PREDICTION P2: on real held-out text, `<unk>` will sit in the top-5 predictions more often than the
      fraction of positions whose true token is `<unk>`, which is the direct signature of "it wants a
      word it does not have".
  If `<unk>` is almost never top-1 and rarely in the top-5, then the vocabulary is NOT the cap, the
  repetition comes from somewhere else, and expanding the dictionary would buy nothing.

Every generation test so far in this project has BANNED `<unk>` from being emitted (`lg[UNK] = -1e9`), so
whatever appetite it has has been invisible. This measures the appetite itself.

Run:  python3 tools/unk_appetite.py [CHECKPOINT ...]
"""
import json
import os
import re
import sys

import numpy as np

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
os.environ["CHAT_DATA_DIR"] = W
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts")
from lens import api as L  # noqa: E402
import chat_data  # noqa: E402

words = json.load(open(W + "/vocab_v12000.json"))
stoi = {w: i for i, w in enumerate(words)}
UNK = words.index("<unk>")

PROMPTS = ["hello , how are you ?", "what is your name ?", "the capital of france is", "two plus two equals",
           "i feel sad because", "the sea is", "how do i boil an egg ?", "what is 7 times 8 ?",
           "why is the sky blue ?", "write a sentence about a dog", "my favourite food is", "good morning , i want to"]
BUCKETS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20), (21, 24)]

CHECKPOINTS = sys.argv[1:] or ["/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/chat/matched_d512_s0_best.npz"]

print("VOCABULARY CAP TEST - is <unk> trying to win?")
print("PREDICTION P1 (before measuring): <unk> top-1 on >= 10%% of steps, rank improving with step.")
print()

for ck in CHECKPOINTS:
    m = L.load(ck, device="cpu")
    assert m.V == len(words), "vocab mismatch"
    print("=" * 96)
    print(ck.split("/")[-1])
    print("=" * 96)
    print("  generation, <unk> NOT banned (this is the part no test has looked at before):")
    tot = {b: [0, 0, 0.0, 0.0] for b in BUCKETS}   # top1, n, mean prob, mean rank
    top1_all = n_all = 0
    for q in PROMPTS:
        toks = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", q.lower())]
        for step in range(1, 25):
            win = np.asarray(toks[-m.W:], dtype=np.int64)
            win = np.concatenate([np.zeros(m.W - len(win), dtype=np.int64), win])
            lg = np.asarray(m.forward(win[None, :])["logits"].data, dtype=np.float64).reshape(-1)[:m.V]
            z = np.exp(lg - lg.max())
            p = z / z.sum()
            order = np.argsort(-p)
            rank = int(np.where(order == UNK)[0][0]) + 1
            nxt = int(order[0])
            for b in BUCKETS:
                if b[0] <= step <= b[1]:
                    tot[b][0] += (nxt == UNK)
                    tot[b][1] += 1
                    tot[b][2] += p[UNK]
                    tot[b][3] += rank
            top1_all += (nxt == UNK)
            n_all += 1
            toks.append(nxt)
    print("    step bucket    <unk> top-1   mean p(<unk>)   mean rank")
    for b in BUCKETS:
        t, n, pp, rk = tot[b]
        print("    st %2d-%2d        %5.1f%%          %.4f          %.1f" % (b[0], b[1], 100 * t / n, pp / n, rk / n))
    print("    OVERALL <unk> top-1: %d/%d = %.1f%%" % (top1_all, n_all, 100 * top1_all / n_all))

    # P2: on real held-out text, is <unk> predicted more often than it occurs?
    d = chat_data.build()
    ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
    split = np.load(W + "/split_matched_v1.npy")
    X, Y, _ = chat_data.make_windows(ids, bounds, split, m.W, which=1, return_index=True,
                                     max_windows=1500, seed=7)
    X = np.asarray(X, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.int64)
    in_top5 = 0
    top1 = 0
    pos_unk = 0
    unk_mass = 0.0
    for i in range(0, len(X), 250):
        lg = np.asarray(m.forward(X[i:i + 250])["logits"].data, dtype=np.float64)[:, :m.V]
        yb = Y[i:i + 250]
        z = np.exp(lg - lg.max(axis=1, keepdims=True))
        p = z / z.sum(axis=1, keepdims=True)
        top = np.argsort(-p, axis=1)
        in_top5 += int((top[:, :5] == UNK).any(axis=1).sum())
        top1 += int((top[:, 0] == UNK).sum())
        pos_unk += int((yb == UNK).sum())
        unk_mass += float(p[:, UNK].sum())
    n = len(X)
    print()
    print("  on %d real held-out windows:" % n)
    print("    true next token IS <unk>            : %5.2f%%  (%d positions)" % (100 * pos_unk / n, pos_unk))
    print("    model's TOP-1 is <unk>             : %5.2f%%" % (100 * top1 / n))
    print("    <unk> inside the model's top-5     : %5.2f%%" % (100 * in_top5 / n))
    print("    mean probability mass on <unk>     : %7.5f" % (unk_mass / n))
    verdict = "VOCABULARY IS A CAP (P1/P2 hold)" if (100 * top1 / n) >= 10.0 or (100 * in_top5 / n) >= 25.0 \
        else "vocabulary is NOT the cap (P1/P2 falsified)"
    print("    VERDICT: %s" % verdict)
    print()
