#!/bin/bash
# LENS-PG v2 vs v1, THIRD ATTEMPT - equal UPDATES this time, which is what the second attempt got wrong (2026-11-14)
#
# WHAT ATTEMPT 2 FOUND: with a 400-step warm start, both arms came off the floor (acc_in after warm start 30.37%), and the
# 3-seed result was v1 47.72 +/- 3.39 vs v2 41.26 +/- 2.01 - v2 six and a half points WORSE.
# WHY THAT WAS NOT A FAIR TEST, and the blame is mine: I defined equal compute as equal SAMPLES (6,400 each), which gave
# v2 group 16 x 400 steps = HALF the gradient updates of v1 group 8 x 800 steps. Updates, not drawn samples, are what an
# SGD-style policy step spends. So attempt 2 measured "half the updates is worse", which nobody doubted.
# (Attempt 2 also had a reporting bug of mine: acc_in is already a percentage in the RESULT line and my summary multiplied
# it by 100, printing 4772%. Caught by reading the raw JSON, not the summary.)
#
# THIS ATTEMPT: equal UPDATES - 800 RL steps for both arms - so v2 draws 12,800 samples against v1's 6,400. That extra
# sampling IS the honest price of a 16-sample group, and it is what the method actually costs.
#
# PREDICTIONS, WRITTEN BEFORE THIS RUN:
#   P1  v2 keeps dead_fraction under 0.50 at group 16 (measured 24.7% at 400 steps, 28.9% without warm start);
#   P2  acc_gen stays at 0.00 - and this is now a PREDICTION OF FAILURE, not a hope: three attempts, three zeros. If it
#       moves, that is the surprise, and it would be the first time in this project;
#   P3  v2 is NOT worse than v1 by more than 1 point on acc_in, now that updates are equal.
# FALSIFIER: if v2 is still more than 2 points worse with equal updates, the curriculum band is HURTING - dropping prompts
# costs diversity - and the fix is the band settings, not more machinery.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p lens/runs/rl_v2c
OUT=lens/runs/RL-V2-VERDICT-EQUPD.txt
: > "$OUT"
for S in 0 1 2; do
  echo "=== seed $S : v1 (400 warm + 800 RL @ group 8) ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --task sum \
    --sft_steps 400 --steps 800 --batch 16 --group 8 --device cpu --lr 0.05 --seed $S --out lens/runs/rl_v2c \
    2>&1 | grep -E 'RESULT|signal|after warm' | tee -a "$OUT"
  echo "=== seed $S : v2 (400 warm + 800 RL @ group 16 + v2 flags) ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --task sum \
    --sft_steps 400 --steps 800 --batch 16 --group 16 --device cpu --lr 0.05 --seed $S --out lens/runs/rl_v2c \
    --lens-adv-clip 3.0 --lens-rep 0.2 --lens-band 0.10,0.90 \
    2>&1 | grep -E 'RESULT|signal|after warm|curriculum' | tee -a "$OUT"
done
echo "=== summary (acc_in and acc_gen are ALREADY percentages - do not rescale) ===" | tee -a "$OUT"
.venv-gpu/bin/python3 - <<'PY' 2>&1 | tee -a "$OUT"
import json, statistics as st
rows=[json.loads(l[7:]) for l in open("lens/runs/RL-V2-VERDICT-EQUPD.txt") if l.startswith("RESULT ")]
v1=[r for r in rows if r["group"]==8]; v2=[r for r in rows if r["group"]==16]
def s(nm, rs):
    if not rs: print(nm, "none"); return None
    ai=[r["acc_in"] for r in rs]; ag=[r["acc_gen"] for r in rs]
    df=[100*r["dead_fraction"] for r in rs if r.get("dead_fraction") is not None]
    sd=lambda v: st.stdev(v) if len(v)>1 else 0.0
    print("%-20s n=%d acc_in %.2f+/-%.2f | acc_gen %.2f+/-%.2f | dead %.1f%%"
          % (nm, len(rs), st.mean(ai), sd(ai), st.mean(ag), sd(ag), st.mean(df) if df else 0.0))
    return st.mean(ai), st.mean(ag), (st.mean(df) if df else None)
a=s("v1 (g8)", v1); b=s("v2 (g16)", v2)
if a and b and len(v1)==3 and len(v2)==3:
    print("P1 dead<50%% -> %s | P2 acc_gen>0 -> %s | P3 not >1pt worse -> %s (%+.2f)"
          % ("HOLDS" if b[2]<50 else "FAILED", "HOLDS" if b[1]>0 else "FAILED",
             "HOLDS" if b[0]>=a[0]-1 else "FAILED", b[0]-a[0]))
    print("FALSIFIER (v2 more than 2pt worse) -> %s" % ("TRIGGERED" if b[0] < a[0]-2 else "not triggered"))
PY
echo "RL-V2-EQUPD COMPLETE" | tee -a "$OUT"
