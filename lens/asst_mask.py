#!/usr/bin/env python3
"""The assistant-turn mask, extracted from the trainer so that more than one program can use it.

WHY THIS FILE EXISTS (2026-12-04). The mask that decides which target tokens count as "the assistant's
own words" lived inside `main()` of the chat trainer. That made the assistant-accuracy figure
impossible to recompute outside a training run, which is how a published number drifted 6.6 points
from anything on disk. A quantity nobody else can recompute is a quote, not a measurement.

The logic here is a line-for-line extraction of the trainer's block, including both message formats
(`<|im_start|>role ... <|im_end|>` and the older two-token `human :` / `assistant :` pairs), the
turn-end targets that teach the model to hand the turn back, and the text-span fallback that rescues
tokenisers whose word pieces do not equal the literal strings "assistant" and "human".

EQUIVALENCE TEST. The trainer logged, for the 1,000,000-window sample it trained on, that 710,532 of
1,000,000 targets are assistant text (71.1%). `python3 lens/asst_mask.py --selftest` rebuilds the mask
and checks that exact fraction. If the extraction were subtly wrong, that number would move.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_assistant_mask(ids, bounds, vocab, train_turn_end=True):
    """Return (is_asst, is_turnend), both boolean arrays of len(ids).

    is_asst[i]    : corpus position i is inside an assistant turn (or is an assistant stop token when
                    train_turn_end is set, because emitting it is how the model says "I am done").
    is_turnend[i] : position i is a turn boundary the model must learn to emit.
    """
    ids = np.asarray(ids)
    is_asst = np.zeros(len(ids), dtype=bool)
    is_turnend = np.zeros(len(ids), dtype=bool)
    in_asst = False
    for j in range(len(bounds) - 1):
        a0, b0 = int(bounds[j]), int(bounds[j + 1])
        toks = [vocab[i] for i in ids[a0:b0]]
        k = 0
        while k < len(toks):
            # STANDARD CONTROL TOKENS (ChatML): <|im_start|> role ... <|im_end|>
            if toks[k].lower() == "<|im_start|>" and k + 1 < len(toks):
                in_asst = toks[k + 1].lower() == "assistant"
                k += 2
                continue
            if toks[k].lower() == "<|im_end|>":
                if in_asst and k > 0:
                    is_turnend[a0 + k] = True
                k += 1
                continue
            # the older two-token format
            if toks[k].lower() == "assistant" and k + 1 < len(toks) and toks[k + 1] == ":":
                in_asst = True
                k += 2
                continue
            if toks[k].lower() == "human" and k + 1 < len(toks) and toks[k + 1] == ":":
                if in_asst and k > 0:
                    is_turnend[a0 + k] = True
                in_asst = False
                k += 2
                continue
            if in_asst:
                is_asst[a0 + k] = True
            k += 1

    # MASK FALLBACK: a byte-level tokeniser splits "assistant" into pieces, so the whole-token walk above
    # finds nothing and the run trains on zero targets. Locate the markers in the DECODED text and map
    # them back through cumulative token lengths, which works for any tokeniser that round-trips.
    if is_asst.sum() == 0:
        for j in range(len(bounds) - 1):
            a0, b0 = int(bounds[j]), int(bounds[j + 1])
            toks = [vocab[i] for i in ids[a0:b0]]
            cum = [0]
            for t in toks:
                cum.append(cum[-1] + len(t))
            text = "".join(toks).lower()
            marks = [(m.start(), m.group(1)) for m in re.finditer(r"(human|assistant)\s*:", text)]
            if not marks:
                continue

            def _tok_at(off, cum=cum):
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
        print("  MASK FALLBACK (text-span mapping) recovered %d assistant targets" % int(is_asst.sum()))

    if train_turn_end:
        # a turn boundary the model must learn to emit counts as assistant text
        is_asst = is_asst | is_turnend
    return is_asst, is_turnend


def window_weights(is_asst, starts, window):
    """Per-window target weight: 1 where that TARGET's own corpus position is assistant text.

    POSITION, NOT TOKEN ID. The target array holds token ids, so indexing the mask with a token id
    reads corpus positions 0..V as if they were vocabulary indices and the mask becomes a property of
    the target word rather than of whose turn it is. The trainer documents that bug and its fix.
    """
    return is_asst[np.asarray(starts) + window].astype(np.float32)


def _load(data_dir):
    ids = np.asarray(np.load(os.path.join(data_dir, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(data_dir, "bounds_v12000.npy"))
    vocab = json.load(open(os.path.join(data_dir, "vocab_v12000.json")))
    split = np.load(os.path.join(data_dir, "split_v12000.npy"))
    return ids, bounds, vocab, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-windows", type=int, default=1000000)
    ap.add_argument("--expect-frac", type=float, default=0.710532,
                    help="the fraction the trainer logged for the same 1,000,000-window sample")
    ap.add_argument("--tol", type=float, default=0.0005)
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
    import chat_data as cd

    ids, bounds, vocab, split = _load(a.data)
    print("corpus: %d tokens, %d conversations, vocab %d" % (len(ids), len(bounds) - 1, len(vocab)))
    is_asst, is_turnend = build_assistant_mask(ids, bounds, vocab)
    print("assistant positions: %d (%.2f%% of corpus); turn-end targets: %d"
          % (int(is_asst.sum()), 100.0 * is_asst.mean(), int(is_turnend.sum())))

    Xtr, Ytr, Str = cd.make_windows(ids, bounds, split, 64, which=0,
                                    return_index=True, max_windows=a.max_windows)
    W = window_weights(is_asst, Str, 64)
    frac = float(W.mean())
    print("targets that are assistant text: %d of %d (%.6f)" % (int(W.sum()), len(W), frac))
    print("trainer logged for this sample: %.6f" % a.expect_frac)
    diff = abs(frac - a.expect_frac)
    print("difference: %.6f  (tolerance %.6f)" % (diff, a.tol))
    if diff > a.tol:
        print("VERDICT: REFUSED - the extracted mask does not reproduce the trainer's own count. "
              "Do not use it to recompute any assistant accuracy.")
        return 2
    print("VERDICT: REPRODUCES - the extracted mask matches the trainer's logged count, so it may be "
          "used to recompute assistant accuracy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
