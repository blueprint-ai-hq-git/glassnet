#!/bin/bash
# FIX THE ROUTE/DIRECT ORDERING BUG, WITH A SELF-CHECK THAT REVERTS ON FAILURE (2026-11-13 15:15)
#
# THE BUG, measured: with route ON, forward() stores _route_base = logits BEFORE the direct path contributes and mixes that stored
# base with the pointer readout at the end. The copylog term is added after the base is captured, so it never reaches the output.
# Consequences measured today: dmix drift exactly 0.0000 between early_s0_ep1000 and ep4000; zeroing dmix changes nothing (language
# 14.75 -> 14.75 -> 14.75 restored); on the pretrained model where route is OFF, zeroing dmix costs 18.33 points (docs/
# PARAM-BUDGET-RETRACTION.md). So route silently disables an 8.4M-parameter pathway.
#
# THE FIX: capture the route base AFTER the direct path has contributed, so the switch is between (main + direct) and the pointer
# readout - which is what "route instead of add" is supposed to mean.
#
# SELF-CHECK, and this is the point of the script: after patching, load a route-ON checkpoint and ablate dmix.
#   PREDICTION: zeroing dmix now costs MORE than 1.0 point of language accuracy (it was 0.00 before the fix).
#   If it does not, the patch did not change behaviour -> restore the backup automatically and exit non-zero.
# A patch that changes no behaviour and stays in the tree is indistinguishable from a fix, which is exactly the failure mode this
# project has hit before (`--sep-emb` void arm, the model.py ordering bug itself).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH -u PYTHONHOME 2>/dev/null
unset PYTHONPATH PYTHONHOME
mkdir -p lens/runs/routefix logs/routefix

# never patch while a training suite is mid-flight: a later seed would load different code than the earlier ones
while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
while pgrep -f "train_copy_task.py" > /dev/null; do sleep 30; done

BAK="lens/model.py.before-routefix"
cp lens/model.py "$BAK" || exit 1
echo "backup written to $BAK"

.venv-gpu/bin/python3 - <<'PY'
import re, sys
p = "lens/model.py"
s = open(p).read()
if "ROUTE BASE INCLUDES THE DIRECT PATH" in s:
    print("already patched"); sys.exit(0)
old = """        self._route_base = logits
                self._route_gate = gate if self.conf_gate else None"""
# the anchor is written by the patcher below rather than matched literally: the block moved once already today
anchor = "            copy_out = copylog"
if anchor not in s:
    print("PATCH FAILED: anchor not found (copy_out = copylog)"); sys.exit(3)
patch = anchor + """
            if self.route:
                # ROUTE BASE INCLUDES THE DIRECT PATH (2026-11-13). Before this line the base was captured inside the pointer block,
                # BEFORE the direct path added its term, so the term was computed and discarded - measured: dmix drift exactly
                # 0.0000, zeroing it changed language accuracy by 0.00, while on the route-OFF model the same tensor costs 18.33
                # points. The switch now chooses between (main + direct) and the pointer readout.
                self._route_base = logits"""
s = s.replace(anchor, patch, 1)
open(p, "w").write(s)
print("patched: route base is now captured after the direct path contributes")
PY
RC=$?
if [ $RC -ne 0 ]; then echo "patcher rc=$RC, restoring"; cp "$BAK" lens/model.py; exit $RC; fi

# syntax must be clean before anything runs
.venv-gpu/bin/python3 -c "import ast;ast.parse(open('lens/model.py').read());print('SYNTAX OK')" || {
  echo "SYNTAX BROKEN - restoring"; cp "$BAK" lens/model.py; exit 4; }

# the behavioural check that decides whether the patch stays
.venv-gpu/bin/python3 - <<'PY' | tee logs/routefix/verify.log
import numpy as np, sys, os
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet"); os.chdir("/run/media/yahya/HARD DISK 4/GlassNet")
from glassnet import facade
from lens import api as L
from lens import tensor as T
d = facade.load_chat(window=32, max_windows=600, corpus_dir="data/chat/prepared_mix_ctrl_honest")
X, Y = np.asarray(d.Xva)[:400], np.asarray(d.yva)[:400]
m = L.load("lens/runs/chat/early_s0_ep1000.npz", device="gpu")
print("route:", getattr(m, "route", None))
def acc():
    h = 0
    for i in range(0, len(X), 200):
        lg = np.asarray(T.backend.to_cpu(m.forward(X[i:i+200])["logits"].data), dtype=np.float64)[:, :m.V]
        h += int((lg.argmax(1) == Y[i:i+200]).sum())
    return 100.0 * h / len(X)
a1 = acc()
saved = m.dmix.data
m.dmix.data = T.backend.to_dev(np.zeros_like(np.asarray(T.backend.to_cpu(saved))))
a2 = acc()
m.dmix.data = saved
print("language: full %.2f | dmix zeroed %.2f | damage %+.2f  (before the fix this damage was 0.00)" % (a1, a2, a1 - a2))
print("VERDICT:", "PATCH CHANGES BEHAVIOUR" if abs(a1 - a2) > 1.0 else "PATCH CHANGED NOTHING (revert)")
print("NOTE: a large |damage| with a NEGATIVE sign means the patch works but the checkpoint was trained under the OLD ordering -"
      " it must be retrained, not retrofitted (docs/ROUTE-FIX-NEEDS-RETRAIN.md)")
sys.exit(0 if abs(a1 - a2) > 1.0 else 5)
PY
VRC=${PIPESTATUS[0]}
if [ "$VRC" != "0" ]; then
  echo "self-check failed (rc=$VRC): the patch did not change behaviour, restoring $BAK"
  cp "$BAK" lens/model.py
  echo "restored; proof:"; .venv-gpu/bin/python3 -c "print('ROUTE BASE INCLUDES' in open('lens/model.py').read())"
  exit 5
fi
echo "PATCH KEPT: route now includes the direct path, and zeroing dmix measurably costs accuracy"
echo "ROUTEFIX COMPLETE"
