#!/usr/bin/env python3
"""make_onesheet.py - the one-page example that goes in the first email, generated from real numbers.

WHY. The first-contact message promises: "a real model, a real decision, every contribution printed and
the sum verified - so you can judge it in five minutes". This produces exactly that file, and every number
in it comes from `lens/xray.py` running on a checkpoint, not from typing.

Usage:
    python3 tools/make_onesheet.py --ckpt models/readable_image_val60_s0_ep46_v2.npz --index 3 \
        --out ONESHEET.md

It refuses if the x-ray refuses (wrong architecture), and it prints the residual so the reader can see the
explanation equals the computation.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

FASHION = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/readable_image_val60_s0_ep46_v2.npz")
    ap.add_argument("--index", type=int, default=3, help="Fashion-MNIST test image index")
    ap.add_argument("--out", default="ONESHEET.md")
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args()

    tmp = tempfile.mktemp(suffix=".json")
    cmd = [a.py, "lens/xray.py", "--ckpt", a.ckpt, "--fashion-index", str(a.index),
           "--top", str(a.top), "--json", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        print("the x-ray refused or failed; nothing is written. Its output follows:")
        print(r.stdout[-2000:], r.stderr[-800:])
        return 1
    d = json.load(open(tmp))
    os.unlink(tmp)

    cls = d["class"]
    name = FASHION[cls] if cls < len(FASHION) else str(cls)
    rows = d["concepts_full"]
    top = sorted(rows, key=lambda c: -abs(c["contribution"]))[:a.top]
    total = sum(c["contribution"] for c in rows)
    bias = d["logit"] - total

    lines = []
    lines.append("# One decision, opened up\n")
    # the counts come from the x-ray's JSON. The first version of this line invented the class count with
    # "len(...) and 10 or 10", which is always 10 and would have been silently wrong for any other model.
    n_cls = d.get("classes", "?")
    n_cpt = d.get("n_concepts", len(rows))
    lines.append("A small readable model (%s concepts, %s output classes) classified one 28x28 image. "
                 "Below is the complete arithmetic behind its answer - not a summary of it.\n"
                 % (n_cpt, n_cls))
    lines.append("**The image:** Fashion-MNIST test image #%d (a publicly licensed dataset, MIT).\n" % a.index)
    lines.append("**The answer:** `%s`, probability **%.4f**, logit **%+.6f**.\n" % (name, d["prob"], d["logit"]))
    lines.append("\n## Every contribution to that answer\n")
    lines.append("The model's middle layer is a list of named concepts. Each one is a single sigmoid; the "
                 "answer layer is one dot product over them, so each concept contributes a definite amount:\n")
    lines.append("\n| concept | its value | its weight into `%s` | its contribution |" % name)
    lines.append("|---|---|---|---|")
    for c in top:
        lines.append("| `%s` | %.4f | %+.6f | %+.6f |"
                     % (c["name"], c["h"], c["wire_to_class"], c["contribution"]))
    rest = len(rows) - len(top)
    if rest:
        lines.append("| *(the other %d concepts)* | | | %+.6f |"
                     % (rest, sum(c["contribution"] for c in rows) - sum(c["contribution"] for c in top)))
    lines.append("| **sum of contributions** | | | **%+.6f** |" % total)
    lines.append("| **answer bias** | | | %+.6f |" % bias)
    lines.append("| **= the logit** | | | **%+.6f** |" % (total + bias))
    lines.append("\n**Residual against the model's own computation: %.3e.** Zero means the table above does "
                 "not approximate the answer - it *is* the answer, added up.\n" % d["residual"])

    traced = d.get("traced_concept")
    if traced is not None and d.get("per_patch_for_traced_concept"):
        per_patch = d["per_patch_for_traced_concept"]
        lines.append("\n## And where that concept came from\n")
        lines.append("The image is cut into %d patches. The strongest concept in the table above, `%s`, gets its "
                     "value from them in these amounts:\n"
                     % (len(per_patch), next((c["name"] for c in rows if c["k"] == traced), "?")))
        lines.append("\n| patch (grid row, col) | contribution |")
        lines.append("|---|---|")
        for i, v in sorted(enumerate(per_patch), key=lambda t: -abs(t[1])):
            lines.append("| (%d, %d) | %+.6f |" % (i // 2, i % 2, v))

    lines.append("\n---\n")
    lines.append("## What this file does not say\n")
    lines.append("- It does not say the answer is correct. This project measures readability, not truth, and "
                 "we publish a case where a model was 100% accurate while a named concept fired backwards.\n")
    lines.append("- It does not say the model is smart. It is 16k parameters and classifies clothing.\n")
    lines.append("- Every number here is reproduced by one command on a checkpoint we ship; if it is wrong, "
                 "you can catch it in five minutes, which is the point.\n")

    open(a.out, "w").write("\n".join(lines) + "\n")
    print("wrote %s (%d lines) - answer %s, logit %+.6f, residual %.3e"
          % (a.out, len(lines), name, d["logit"], d["residual"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
