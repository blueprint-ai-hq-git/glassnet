#!/usr/bin/env python3
"""Finalise the density-matched concept-sparsity arm (seed 0) at epoch 30.

Reads only what the trainer wrote. Emits lens/runs/DENSITY-MATCHED-VERDICT.json and prints
the pre-registered verdict in plain language. Refuses to answer before epoch 30 exists.

Pre-registration (lens/scripts/run_density_concepts_matched_s0.sh, written before launch):
  held-out ASST(by-position) >= 55.0% at epoch 30  -> "concept-side sparsity is free"
  below 55.0%                                      -> it costs accuracy
  near 16% at epoch 13 with a flat curve           -> the flag's implementation is wrong
Reference arms, same trainer and eval split:
  word-axis top-20 of 42 concepts (ours30topk20_s0_history.jsonl): ep30 58.67%
  word-axis top-20 of words per concept (denscon20_s0_history.jsonl): ep30 17.14%
"""
import json
import os
import sys

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
CHAT = os.path.join(ROOT, "lens/runs/chat")
ARM = "densconmatch_s0"
BAR = 55.0


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def asst(rows, epoch):
    for r in rows:
        if r["epoch"] == epoch:
            return 100.0 * r["val_asst_acc"]
    return None


def main():
    arm_path = os.path.join(CHAT, ARM + "_history.jsonl")
    rows = load(arm_path)
    last = rows[-1]["epoch"]
    if last < 30:
        print("REFUSING: %s stops at epoch %d, verdict is defined at epoch 30" % (arm_path, last))
        return 3
    ours = load(os.path.join(CHAT, "ours30topk20_s0_history.jsonl"))
    d20 = load(os.path.join(CHAT, "denscon20_s0_history.jsonl"))

    ep30 = asst(rows, 30)
    ep13 = asst(rows, 13)
    ours30, ours13 = asst(ours, 30), asst(ours, 13)
    d20_30 = asst(d20, 30)
    best = max(100.0 * r["val_asst_acc"] for r in rows)

    passed = ep30 >= BAR
    flag_broken = ep13 is not None and ep13 < 20.0 and passed is False

    out = {
        "arm": ARM,
        "source_history": os.path.relpath(arm_path, ROOT),
        "epochs_done": last,
        "held_out_asst_ep13_pct": round(ep13, 2) if ep13 is not None else None,
        "held_out_asst_ep30_pct": round(ep30, 2),
        "held_out_asst_best_pct": round(best, 2),
        "pre_registered_bar_pct": BAR,
        "bar_met": bool(passed),
        "falsifier_fired_flag_implementation_wrong": bool(flag_broken),
        "comparison": {
            "word_axis_top20_concepts_ep13_pct": round(ours13, 2) if ours13 is not None else None,
            "word_axis_top20_concepts_ep30_pct": round(ours30, 2),
            "word_axis_top20_words_ep30_pct": round(d20_30, 2) if d20_30 is not None else None,
            "ep30_delta_vs_word_axis_top20_concepts": round(ep30 - ours30, 2),
        },
        "concept_side_density_pct": 47.634,
        "concept_side_density_source": "lens/runs/DENSITY-MATCHED-AUDIT.json (ep24, 125160/262752 live wires)",
        "verdict": ("concept-side sparsity is free: bar met" if passed
                    else "concept-side sparsity costs accuracy: bar MISSED"),
    }
    dst = os.path.join(ROOT, "lens/runs/DENSITY-MATCHED-VERDICT.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))
    print("written:", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
