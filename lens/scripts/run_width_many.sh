#!/bin/bash
# HOW WIDE MUST THE READABLE LAYER BE? - with enough windows to actually answer it (2026-11-22 16:03)
#
# The first attempt used 600 fitting windows against probes of up to 512 dimensions and produced 11.7%, which is BELOW the 24.0% that a
# 36-dimensional probe of the SAME state achieves. Since the 36 concepts are a linear function of that state, that ordering is impossible
# unless the wide fits are starved - so the instrument refused to give a verdict, correctly.
#
# This runs the same measurement with 5,000 windows (2,500 fit / 2,500 test), which is what a linear probe of this width needs.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the state probe now BEATS the 36-concept probe (more than 24.0%) - i.e. narrowing to 36 dimensions genuinely loses information.
#   P2 agreement rises with k and the 90% crossing point, if reached, is reported as the width a readable layer would need.
# FALSIFIER: if even with 2,500 fitting windows the state probe stays at or below the 36-concept probe, then linear readout is the wrong
#   instrument for this state and the width question needs a non-linear probe before any layer is redesigned.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/WIDTH-MANY-$(date +%Y%m%d-%H%M).txt
sed -i 's/load_windows(ck, 1200)/load_windows(ck, 5000)/' tools/hidden_holds_answer.py
env -u PYTHONPATH -u PYTHONHOME PYTHONPATH=. nice -n 19 ionice -c3 taskset -c 6,7 \
  .venv-gpu/bin/python3 -u tools/hidden_holds_answer.py 2>&1 | tee "$OUT"
cp "$OUT" lens/runs/WIDTH-MANY-DONE
