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
import argparse, os, sys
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
    """Exact copy of the mask construction in lens/scripts/train_chat.py:639-686."""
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
    return is_asst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--windows", type=int, default=4000, help="how many held-out windows to score")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--device", default="gpu")
    a = ap.parse_args()

    net = lens.load(a.ckpt, device=a.device)
    d = chat_data.build()
    ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
    split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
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
