#!/usr/bin/env python3
"""Independently recompute the BY-POSITION held-out accuracy of a saved checkpoint.

WHY: every accuracy this project publishes for the chat line is the trainer's own `val_asst_acc`. Until now that
number was trusted, never re-derived - the earlier checkpoint probe could only reproduce the BY-ID column. This
script rebuilds the assistant mask from the corpus exactly as train_chat.py does (lines 637-686: ChatML and the
older "human :"/"assistant :" pairs, with <|im_end|> / the human marker as the turn end) and scores the checkpoint
itself, so a published number can be checked against the weights instead of against the log that produced it.

Usage:
  python3 tools/eval_position.py --ckpt lens/runs/chat/d1024_e9_s1_best.npz --windows 4000
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
# ONLY lens/scripts, exactly like train_chat.py. Do NOT put ROOT/lens on the path: the folder lens/cuda SHADOWS the
# real `cuda` package, and CuPy then fails with "No module named 'cuda.pathfinder'". Found 2026-11-14.
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))

import chat_data
import lens
import lens.tensor as T
from lens import backend as B


def build_is_asst(ids, bounds, vocab):
    """Exact copy of the mask construction in lens/runs/_tmp/train_chat_prefix3_density.py:440-532.

    The Tox walk matches whole tokens "assistant" / "human" / ":". A byte-level BPE splits those words
    into pieces, so on a BPE corpus that walk finds ZERO assistant targets - the same failure that once
    made a BPE arm train on nothing. The trainer therefore falls back to finding the markers in the
    DECODED text and mapping them back to token spans; that fallback is reproduced here verbatim, and
    this function now derives the mask the trainer actually trained against instead of a mask that is
    empty for every BPE arm.
    """
    is_asst = np.zeros(len(ids), dtype=bool)
    in_asst = False
    for j in range(len(bounds) - 1):
        a0, b0 = bounds[j], bounds[j + 1]
        toks = [vocab[i] for i in ids[a0:b0]]
        k = 0
        while k < len(toks):
            low = toks[k].lower()
            if low == "<|im_start|>" and k + 1 < len(toks):
                in_asst = toks[k + 1].lower() == "assistant"
                k += 2
                continue
            if low == "<|im_end|>":
                k += 1
                continue
            if low == "assistant" and k + 1 < len(toks) and toks[k + 1] == ":":
                in_asst = True
                k += 2
                continue
            if low == "human" and k + 1 < len(toks) and toks[k + 1] == ":":
                in_asst = False
                k += 2
                continue
            if in_asst:
                is_asst[a0 + k] = True
            k += 1
    if is_asst.sum() == 0:
        import re as _re2
        for j in range(len(bounds) - 1):
            a0, b0 = bounds[j], bounds[j + 1]
            toks = [vocab[i] for i in ids[a0:b0]]
            cum = [0]
            for t in toks:
                cum.append(cum[-1] + len(t))
            text = "".join(toks).lower()
            marks = [(m.start(), m.group(1)) for m in _re2.finditer(r"(human|assistant)\s*:", text)]
            if not marks:
                continue

            def _tok_at(off):
                lo, hi = 0, len(cum) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cum[mid + 1] <= off:
                        lo = mid + 1
                    else:
                        hi = mid
                return lo

            for mi, (off, name) in enumerate(marks):
                end_off = marks[mi + 1][0] if mi + 1 < len(marks) else len(text)
                start_tok = _tok_at(off)
                end_tok = _tok_at(end_off) if mi + 1 < len(marks) else len(toks)
                if name.startswith("assistant"):
                    is_asst[a0 + start_tok:a0 + end_tok] = True
        print("MASK FALLBACK (text-span mapping) recovered %d assistant targets" % int(is_asst.sum()))
    return is_asst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--windows", type=int, default=4000, help="how many held-out windows to score")
    ap.add_argument("--window", type=int, default=0, help="0 = take the checkpoint's own W (recommended)")
    ap.add_argument("--device", default="gpu")
    a = ap.parse_args()

    net = lens.load(a.ckpt, device=a.device)
    # A window smaller than the model's W is refused by lens.model.forward, so default to the model's own width.
    a.window = a.window or int(getattr(net, "W", 32))
    d = chat_data.build()
    ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
    # THE CORPUS MUST BE THE ONE THIS CHECKPOINT WAS TRAINED ON. CHAT_DATA_DIR defaults (above) to
    # prepared_mix_ctrl_honest, V=12,002, while every BPE density arm trains on prepared_bpe, V=6,256. Without this
    # guard the evaluator happily loaded the wrong corpus and would have scored the arm against token ids that mean
    # different words - a silent wrong number, worse than the crash it used to give. The checkpoint records its own
    # vocab size in __meta__["V"], so compare and refuse (found 2026-12-09).
    try:
        meta = json.loads(str(np.load(a.ckpt, allow_pickle=True)["__meta__"]))
    except Exception:
        meta = {}
    ck_v = int(meta.get("V", 0) or 0)
    if ck_v and len(vocab) != ck_v:
        base = os.path.join(ROOT, "data", "chat")
        cand = []
        for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            for vf in ("vocab.json", "vocab_v12000.json"):
                p = os.path.join(base, name, vf)
                if os.path.exists(p):
                    try:
                        if len(json.load(open(p))) == ck_v:
                            cand.append(name)
                    except Exception:
                        pass
                    break
        sys.exit("REFUSING: checkpoint %s was trained with vocab %d but CHAT_DATA_DIR=%s has vocab %d.\n"
                 "  corpus that matches this checkpoint: %s\n"
                 "  re-run with CHAT_DATA_DIR=<that dir> exported (BPE arms: data/chat/prepared_bpe)."
                 % (a.ckpt, ck_v, os.environ["CHAT_DATA_DIR"], len(vocab),
                    ", ".join(sorted(set(cand))) or "none found (check vocab file name)"))
    # The split must be the one chat_data.build() actually used for THIS data dir: the trainer never hard-codes a
    # filename, it takes d["split"] (train_chat_prefix3_density.py:419). Loading "split_matched_v1.npy" by hand made
    # this evaluator refuse every BPE arm (prepared_bpe ships split_v12000.npy and no matched split at all).
    split = d.get("split")
    if split is None:
        split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
    split = np.asarray(split)
    # the trainer's own split file is conversation-level; confirm the shape before using it
    if len(split) != len(bounds) - 1:
        sys.exit("split has %d conversations, corpus has %d - refusing to score on the wrong corpus"
                 % (len(split), len(bounds) - 1))

    is_asst = build_is_asst(ids, bounds, vocab)
    Xva, Yva, Sva = chat_data.make_windows(ids, bounds, split, a.window, which=1,
                                           max_windows=a.windows, return_index=True)
    mask = is_asst[np.asarray(Sva) + a.window]
    print("held-out windows %d | assistant-masked targets %d (%.1f%% of targets)"
          % (len(Xva), int(mask.sum()), 100.0 * mask.sum() / max(len(mask), 1)))

    correct = total = 0
    all_correct = 0
    for s in range(0, len(Xva), 500):
        idx = np.arange(s, min(s + 500, len(Xva)))
        lg = net.forward_arrays(Xva[idx])["logits"]
        pred = lg.argmax(axis=1)
        hit = (pred == Yva[idx])
        w = mask[idx]
        correct += int(hit[w].sum()); total += int(w.sum())
        all_correct += int(hit.sum())
    print("BY POSITION (independent): %.2f%%  (%d/%d masked targets)" % (100.0 * correct / max(total, 1), correct, total))
    print("BY ID (all targets):       %.2f%%  (%d/%d)" % (100.0 * all_correct / len(Xva), all_correct, len(Xva)))
    print("compare BY POSITION against the trainer's history for this checkpoint - they should agree to sampling.")


if __name__ == "__main__":
    main()
