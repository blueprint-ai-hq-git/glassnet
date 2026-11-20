#!/bin/bash
# Does the memory bank hold a fact for 8 and 16 steps WHEN THE TASK DEMANDS IT?
#
# ESTABLISHED THIS WAKE (tools/delayed_recall_probe.py, backward pass CERTIFIED at worst relative error 6.789e-08 against central finite differences across Wo/Wq/Wk/decay/emb/Wo_out):
#   delay 1  bank 100.00%  control 3.12%
#   delay 4  bank 100.00%  control 3.32%   (chance 3.12%)
# at 12000 steps / lr 0.2. At 3000 steps / lr 0.05 the same probe sat at chance at EVERY delay - it was under-trained, not measuring a wall. Recorded because that first reading would
# have been published as "the bank cannot hold even one step", which is false.
#
# The control arm sits exactly at chance, so nothing in the wiring leaks the answer; the bank is what solves the task.
#
# PREDICTIONS, WRITTEN BEFORE THIS RUN:
#   P1 delay 8 bank >= 90%
#   P2 delay 16 bank >= 50%  -> the bank CAN hold 16 steps when asked, which confirms the memory line's falsifier: the gate failure is a DEMAND problem, not bank capacity
#   P3 both controls within 8% of chance (3.12%)
# FALSIFIER: delay 16 bank <= 10% -> the bank cannot hold 16 steps even under direct demand, so capacity is the limiter after all and the falsifier's branch is WRONG.
#   That outcome would be the more important one.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DELAYED-RECALL-16.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME nice -n 19 ionice -c3 taskset -c 8,9 \
  .venv-gpu/bin/python3 -u -c "
import sys, numpy as np
P='/run/media/yahya/HARD DISK 4/GlassNet'
sys.path.insert(0,P); sys.path.insert(0,P+'/lens')
src=open(P+'/tools/delayed_recall_probe.py').read().split('print(\"task:')[0]
ns={}; exec(src, ns)
train_eval=ns['train_eval']; ns['STEPS']=12000; ns['LR']=0.2
res = {}
for d in (8,16):
    a=train_eval(d, True, seed=1)
    c=train_eval(d, False, seed=1)
    res[d] = (a, c)
    print('delay %-3d bank %.2f%%   control %.2f%%   (chance 3.12%%)' % (d,a,c), flush=True)
print()
# verdicts computed from the MEASURED values. The first version of this script printed a hardcoded 'MET' here, which is the
# fake-completion defect this project has fixed before: a runner must never print a verdict it did not measure.
print('P1 delay 8  bank >= 90%%   : %s (%.2f%%)' % ('MET' if res[8][0] >= 90 else 'NOT met', res[8][0]))
print('P2 delay 16 bank >= 50%%   : %s (%.2f%%)' % ('MET' if res[16][0] >= 50 else 'NOT met', res[16][0]))
print('P3 controls within 8%% of chance: %s (%.2f%%, %.2f%%)' % ('MET' if max(abs(res[8][1]-3.125), abs(res[16][1]-3.125)) <= 8 else 'NOT met', res[8][1], res[16][1]))
print('FALSIFIER (delay 16 bank <= 10%%): %s' % ('FIRED - the bank cannot hold 16 steps even when asked; capacity is the limiter' if res[16][0] <= 10 else 'did not fire'))
print('DELAYED-RECALL-16 COMPLETE')
" 2>&1 | tee -a "$OUT"
