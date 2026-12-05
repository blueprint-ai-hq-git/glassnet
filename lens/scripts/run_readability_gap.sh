#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# CLOSING THE READABILITY GAP - which knob actually costs the 4.96 points? (his top open item, 2026-11-14)
#
# THE GAP, from docs/history/PHASE2-IMAGE-GATE.md: readable model after rule pruning 81.73 +/- 0.54 (3 seeds:
# 82.35 / 81.33 / 81.51) against a parameter-matched plain MLP at 86.69 +/- 0.59. Gap 4.96 points.
#
# WHAT THE READABLE MODEL IS (lens/scripts/train_image.py): image -> 7x7 patches -> 15-18 NAMED concept neurons -> answer,
# where the plain baseline is "a normal MLP with the SAME parameter count". So every point of the gap is the price of the
# readable shape itself: the concept bottleneck and the patch resolution in front of it. Nothing else differs.
#
# THIS IS A KNOB SWEEP, NOT A GUESS. train_image.py exposes --d (concept width per patch), --patch (patch size, which sets
# how many patches tile the image) and --lam-concept. Each run prints READABLE vs PLAIN at MATCHED parameters, so the gap
# is measured inside the same run on the same seed - it cannot be an artefact of comparing across runs.
#
# ARMS (2 seeds each, 24 epochs as shipped):
#   A  d 64,  patch 7   the shipped configuration (reference for the gap)
#   B  d 96,  patch 7   more width per patch
#   C  d 64,  patch 5   finer tiling: more, smaller patches
#   D  d 64,  patch 7, lam-concept 0.15   less honesty pressure (the known honesty-vs-accuracy trade)
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  C (finer patches) closes MORE of the gap than B (more width). The bottleneck is spatial resolution in front of the
#       concept layer, because a 7x7 patch at FMNIST's 28x28 gives only 16 patches - a concept can only name what it can
#       see, and 16 windows is a coarse view of a 28x28 image;
#   P2  D buys accuracy and is the honest-but-worse trade: it should beat A on accuracy while scoring LOWER on concept
#       honesty, which is the price this project refuses to hide;
#   P3  the best arm closes at least half the gap (>= 2.5 points recovered, gap <= 2.46) while concept honesty stays >= 85%.
# FALSIFIER: if NO arm recovers 2 points, the gap is not a resolution or width problem and belongs to the concept
# supervision itself (the L1/checked-label constraint), which would make the next step a concept-design question rather
# than an architecture one.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
OUT=lens/runs/READABILITY-GAP.txt
: > "$OUT"
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
while pgrep -f "train_chat.py|train_copy_task.py" > /dev/null; do sleep 30; done

run_cfg() {   # name, d, patch, lam, seed
  local name="$1" d="$2" patch="$3" lam="$4" seed="$5"
  echo "=== $name : d $d patch $patch lam-concept $lam seed $seed ===" | tee -a "$OUT"
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" nice -n 19 ionice -c3     .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
    --d "$d" --patch "$patch" --epochs 24 --batch 256 --lr 0.3 --lr-decay 0.5 \
    --lam-concept "$lam" --device gpu --seed "$seed" --out "gap_${name}_s${seed}" \
    2>&1 | grep -E "READABLE|PLAIN|TEST|honest" | tail -6 | tee -a "$OUT"
}
for S in 0 1; do
  run_cfg A_shipped  64 7 0.3  "$S"
  run_cfg B_wide     96 7 0.3  "$S"
  run_cfg C_fine     64 5 0.3  "$S"
  run_cfg D_softlam  64 7 0.15 "$S"
done
echo "=== parse every arm's gap ===" | tee -a "$OUT"
.venv-gpu/bin/python3 - <<'PY' 2>&1 | tee -a "$OUT"
# The json keys were VERIFIED before use: lens/scripts/train_image.py writes
#   results.readable.history[-1].test_acc, results.plain.history[-1].test_acc, and audit.n_pass / audit.n_concepts.
# (My first version of this parser GUESSED keys called "readable_test"/"plain_test", which do not exist - it would have
# printed an empty table and looked like "no results".)
import glob, json, re, statistics as st, collections
per = collections.defaultdict(list)
for p in glob.glob("lens/runs/image/gap_*_s*.json"):
    try:
        d = json.load(open(p))
    except Exception as e:
        print("unreadable", p, e); continue
    name = re.sub(r"_s\d+$", "", p.split("/")[-1][:-5])
    try:
        r = 100.0 * d["results"]["readable"]["history"][-1]["test_acc"]
        pl = 100.0 * d["results"]["plain"]["history"][-1]["test_acc"]
        au = d.get("audit", {})
        hon = 100.0 * au.get("n_pass", 0) / max(au.get("n_concepts", 1), 1)
    except Exception as e:
        print("missing fields in", p, e); continue
    per[name].append((r, pl, hon))
for name in sorted(per):
    rows = per[name]
    r = [x[0] for x in rows]; pl = [x[1] for x in rows]; hn = [x[2] for x in rows]
    gaps = [x[0] - x[1] for x in rows]
    print("%-12s n=%d readable %.2f plain %.2f gap %+.2f honesty %.1f%%"
          % (name, len(rows), st.mean(r), st.mean(pl), st.mean(gaps), st.mean(hn)))
PY
echo "READABILITY-GAP COMPLETE" | tee -a "$OUT"
