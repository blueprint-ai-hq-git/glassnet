#!/usr/bin/env python3
"""CONCEPT NAME HONESTY v3 - does the neuron named X detect what X means, where "what X means" comes from
an INDEPENDENT definition rather than from the checkpoint itself?

WHY v3, after two failed instruments on 2026-12-06:
  v1 (audit_checkpoint.py) scored each column against the label stored beside it in the checkpoint. It passed
     26 of 26 for a model whose names had been detached from its ids, because a column always matches the ids
     filed next to it. It never reads the NAME.
  v2 asked which of the stored labels a column matches best. Same flaw: the stored ids travel with the column.
  Both failed to separate a real checkpoint from one whose names are deliberately wrong, so both were discarded.

WHAT v3 DOES. The label for the name "is_a_question" is built from the concept module's own definition of that
name - the words a human means by it - NOT from the checkpoint. Then each column is scored against the concept
its declared NAME refers to. A checkpoint whose slot is named "is_a_question" but was trained to detect apology
words scores low here, which is exactly the failure the earlier tools could not see.

THE BAR, WRITTEN BEFORE RUNNING: v3 is only trusted if it separates the two checkpoints - the real one must
pass materially more names than the shuffled one on identical data and identical label definitions. If it
cannot separate them it is discarded like the others.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import lens


def auroc(score, target):
    target = np.asarray(target, bool)
    npos, nneg = int(target.sum()), int((~target).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    s, i = score[order], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return (ranks[target].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--module", default="chat_concepts_wide", help="the INDEPENDENT definition of the names")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--windows", type=int, default=1500)
    ap.add_argument("--bar", type=float, default=0.55)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import chat_data as cd, importlib
    ids = np.asarray(np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    X, _ = cd.make_windows(ids, bounds, split, a.window, which=1, max_windows=a.windows)
    net = lens.load(a.ckpt, device="cpu")
    H = np.asarray(net.forward_arrays(X)["concepts"], dtype=np.float64)
    names = [c.name for c in net.concepts]

    m = importlib.import_module(a.module)
    vpath = None
    for c in (os.path.join(a.data, "vocab_v12000.json"), os.path.join(a.data, "vocab.json")):
        if os.path.exists(c):
            vpath = c; break
    if vpath is None:
        raise SystemExit("REFUSING: no vocab file beside the data at %s" % a.data)
    vocab_list = json.load(open(vpath))
    if isinstance(vocab_list, dict):
        vocab_list = [w for w, _ in sorted(vocab_list.items(), key=lambda kv: kv[1])]
    mask = np.zeros(len(vocab_list), bool); mask[:] = True
    cs, _ = m.build(vocab_list, ids, mask, windows=X)
    by_name = {c["name"]: np.asarray(c["ids"]) for c in cs}

    print("%s" % os.path.basename(a.ckpt))
    print("  label definitions from module: %s (independent of the checkpoint)" % a.module)
    print("  windows %d, %d columns" % (len(X), len(H[0])))
    rows, missing = [], 0
    for j, nm in enumerate(names):
        if nm not in by_name:
            missing += 1
            continue
        tgt = np.isin(X, by_name[nm]).any(axis=1)
        if tgt.sum() == 0 or (~tgt).sum() == 0:
            missing += 1
            continue
        rows.append((nm, auroc(H[:, j], tgt), int(tgt.sum())))
    passed = [r for r in rows if r[1] >= a.bar]
    print("  names scored %d, skipped %d (no occurrences in this sample)" % (len(rows), missing))
    print("  names whose neuron detects what the name means (AUROC >= %.2f): %d of %d" % (a.bar, len(passed), len(rows)))
    rows.sort(key=lambda r: r[1])
    for nm, au, sup in rows[:6]:
        print("     weak: %-24s AUROC %.3f  (word in %d of %d windows)" % (nm, au, sup, len(X)))
    if a.json:
        json.dump({"ckpt": a.ckpt, "module": a.module, "passed": len(passed), "scored": len(rows),
                   "auroc": {nm: au for nm, au, _ in rows}}, open(a.json, "w"), indent=1)
        print("  wrote %s" % a.json)


if __name__ == "__main__":
    main()
