# Predictions written BEFORE the readable-concept arm runs (2026-11-10 21:07)

Arm: `lens/scripts/run_readable_conc_d512.sh` -> `readable_conc_d512_s0`, log `lens/runs/READABLE-CONC-D512.txt`.

ONE change against the readable-only arm that scored 15.41/18.70/20.30%: `--lam-concept 0.3 -> 1.0`.

Why: in that arm only **28 of 36** concepts passed the label-honesty gate, against **35 of 36** in the copy-path model.
The concepts that decide the answer are less honest than the ones that only watched, which is the reverse of the
project's promise.

P1: concept label honesty rises from 28/36 to at least 33/36.
P2: assistant accuracy lands within 1.5 pp of 20.30%, i.e. 18.8-21.8%.
Falsifiers: coverage stuck at 28-30/36 means a stronger auxiliary loss is not the lever and the concept formulas
themselves are at fault against this corpus; accuracy below 17% means the readable path is being squeezed and the
loss weight costs more than it buys.
