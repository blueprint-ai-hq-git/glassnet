#!/usr/bin/env bash
# CON200 census hook: waits for the arm's own ep5 checkpoint, then prints the three numbers
# 416.G415 makes the arm VOID without: its own pos_weight vector, its own in-degree, its own reach.
# Runs detached beside the trainer; exits after printing (or after 90 min if no ep5 appears).
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S0-LOG.txt"
CK="$ROOT/lens/runs/chat/denscon200_s0_ep5.npz"
for i in $(seq 1 180); do
  [ -f "$CK" ] && break
  sleep 30
done
if [ ! -f "$CK" ]; then
  echo "--- census hook: no ep5 checkpoint after 90 min, NOTHING CLAIMED $(date '+%F %T')" >> "$LOG"
  exit 1
fi
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || { echo "--- census hook: no venv python, NOTHING CLAIMED $(date '+%F %T')" >> "$LOG"; exit 1; }
"$PY" - "$CK" >> "$LOG" 2>&1 <<'PY'
import sys, numpy as np
ck = sys.argv[1]
z = np.load(ck, allow_pickle=True)
print("--- census from %s (%d bytes) at %s" % (ck.split("/")[-1], __import__("os").path.getsize(ck), __import__("time").strftime("%F %T")))
pw = [k for k in z.files if "pos_weight" in k]
if pw:
    v = np.asarray(z[pw[0]], dtype=float).ravel()
    print("pos_weight key=%s n=%d min=%.4f median=%.4f max=%.4f" % (pw[0], v.size, v.min(), float(np.median(v)), v.max()))
else:
    print("pos_weight NOT in checkpoint keys: %s" % sorted(z.files))
W = np.asarray(z["answer.W"])
nnz = int((W != 0).sum())
V = W.shape[1]
col = (W != 0).sum(axis=0)
print("answer.W shape=%s nonzeros=%d vocab=%d in-degree(nnz/vocab)=%.4f" % (str(W.shape), nnz, V, nnz / float(V)))
print("word reach: %d of %d words have >=1 incoming wire = %.2f %%" % (int((col > 0).sum()), V, 100.0 * (col > 0).sum() / V))
print("per-concept live words: min=%d median=%d max=%d" % (int((W != 0).sum(axis=1).min()), int(np.median((W != 0).sum(axis=1))), int((W != 0).sum(axis=1).max())))
PY
echo "--- census hook done $(date '+%F %T')" >> "$LOG"
