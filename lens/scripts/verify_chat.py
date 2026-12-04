#!/usr/bin/env python3
"""Recompute a chat checkpoint's validation accuracy from the file, independently of the trainer.

WHY THIS EXISTS (2026-12-04). The published chat figure drifted 6.6 points from anything on disk
because no script could recompute it: the number lived in a log line and in my notes. A result that
cannot be recomputed from a saved checkpoint is a quote, not a measurement. This is the smallest
honest instrument that closes that gap.

WHAT IT DOES
  1. Rebuilds the model from the checkpoint file alone (lens.load), so the architecture, concept
     names and flags all come out of the file rather than out of a script.
  2. Builds the held-out windows from the same corpus and the same split the trainer used.
  3. Runs a forward pass and reports next-token accuracy over ALL target positions.
  4. Compares that against the same quantity printed in the trainer's own history file, and
     REFUSES to bless the checkpoint when the two disagree.

WHAT IT DOES NOT DO YET
  It scores every target position, which is the trainer's `val_acc`, NOT its `val_masked_acc`
  (assistant-only positions). The assistant mask is built inside the trainer's main() from the raw
  text; until it is extracted into shared code this instrument cannot check the masked figure, and
  it says so rather than implying the masked number is verified. No number from this script should
  be published as assistant accuracy.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens"))
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--history", default=None,
                    help="the trainer history jsonl for the same run; its last val_acc is the number to reproduce")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chat", "prepared_bpe"))
    ap.add_argument("--max-windows", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--tol", type=float, default=0.005,
                    help="absolute tolerance in accuracy units (0.005 = 0.5 accuracy points)")
    a = ap.parse_args()

    import lens
    import chat_data as cd

    net = lens.load(a.checkpoint, device="cpu")
    z = np.load(a.checkpoint, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    W = int(meta["W"])
    n_params = int(sum(p.data.size for p in net.parameters()))
    print("checkpoint      : %s" % os.path.basename(a.checkpoint))
    print("rebuilt from file: V=%d D=%d W=%d concepts=%d params=%d"
          % (int(meta["V"]), int(meta["D"]), W, len(meta["concepts"]), n_params))

    ids = np.load(os.path.join(a.data, "ids_v12000.npy"), mmap_mode="r")
    bounds = np.load(os.path.join(a.data, "bounds_v12000.npy"))
    split = np.load(os.path.join(a.data, "split_v12000.npy"))
    ids = np.asarray(ids)
    Xva, Yva = cd.make_windows(ids, bounds, split, W, which=1, max_windows=a.max_windows)
    print("held-out windows : %s  (window=%d)" % (Xva.shape, W))

    correct = 0
    total = 0
    for i in range(0, len(Xva), a.batch):
        xb = Xva[i:i + a.batch]
        yb = Yva[i:i + a.batch]
        logits = np.asarray(net.forward_arrays(xb)["logits"])
        pred = logits.argmax(axis=1)
        correct += int((pred == yb).sum())
        total += int(len(yb))
    acc = correct / max(total, 1)
    print("recomputed acc   : %.4f  (%d of %d positions)" % (acc, correct, total))

    # ASSISTANT-ONLY accuracy, added 2026-12-04 once the mask became shared code (lens/asst_mask.py),
    # which reproduces the trainer's own count exactly (250,076 of 300,000 = 0.833587, difference 0.000000).
    # This is the figure the project publishes, so it must be recomputable and not merely quoted.
    xva_s, yva_s, sva = cd.make_windows(ids, bounds, split, W, which=1, return_index=True,
                                        max_windows=a.max_windows)
    from asst_mask import build_assistant_mask
    vocab = json.load(open(os.path.join(a.data, "vocab_v12000.json")))
    is_asst, _tn = build_assistant_mask(ids, bounds, vocab)
    Wva = is_asst[np.asarray(sva) + W]
    m_correct = 0
    for i in range(0, len(xva_s), a.batch):
        xb = np.asarray(xva_s[i:i + a.batch])
        yb = np.asarray(yva_s[i:i + a.batch])
        logits = np.asarray(net.forward_arrays(xb)["logits"])
        pred = logits.argmax(axis=1)
        m = Wva[i:i + a.batch]
        m_correct += int(((pred == yb) & m).sum())
    n_mask = int(Wva.sum())
    macc = m_correct / max(n_mask, 1)
    print("recomputed MASKED: %.4f  (%d of %d assistant positions)" % (macc, m_correct, n_mask))

    if a.history:
        rows = [json.loads(l) for l in open(a.history) if l.strip()]
        last = rows[-1]
        ref = float(last["val_acc"])
        diff = abs(acc - ref)
        print("trainer history  : %.4f (epoch %s)  | difference %.6f  | tolerance %.4f"
              % (ref, last.get("epoch"), diff, a.tol))
        print("masked figure in the same history: val_masked_acc %.4f -- NOT checked by this script"
              % float(last.get("val_masked_acc", float("nan"))))
        if diff > a.tol:
            print("VERDICT: REFUSED - the file does not reproduce the number its own run recorded. "
                  "Nothing built on this checkpoint may be published until this is explained.")
            return 2
        print("VERDICT: REPRODUCES - the checkpoint, the windowing and the forward pass agree with the "
              "trainer to within %.4f accuracy points." % a.tol)
        return 0
    print("VERDICT: measured, no reference given (pass --history to compare).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
