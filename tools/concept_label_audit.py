"""Which concepts fail their own label, and does the same set fail in both architectures?

The readable-only arm scored 20.30% but only 28/36 concepts passed the label-honesty gate, while the copy-path model
passed 35/36 (docs/READABLE-ARM-VERDICT.md). This names the failures instead of counting them, which decides the next
lever: if the same concepts fail in both models the concept FORMULAS are wrong for this corpus; if different ones fail,
the failure is architectural (the concept is being squeezed into a different job).

CPU only, seconds to run. Uses the same matched validation windows and the project's own audit gates through
lens.api.audit (AUROC bar 0.55, firing floor 2%), so the numbers are comparable to the trainer's printout.
"""
import json
import os
import sys

import numpy as np

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
os.environ["CHAT_DATA_DIR"] = W
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts")
from lens import api as L  # noqa: E402
import chat_data  # noqa: E402

N = int(os.environ.get("GN_AUDIT_N", "800"))


def audit_one(ck):
    m = L.load(ck, device="cpu")
    d = chat_data.build()
    ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
    split = np.load(W + "/split_matched_v1.npy")
    assert np.asarray(split).shape[0] == len(bounds) - 1, "split/corpus mismatch, refusing to score"
    assert m.V == len(vocab), "checkpoint vocab %d != corpus %d" % (m.V, len(vocab))
    X, _, _ = chat_data.make_windows(ids, bounds, split, m.W, which=1, return_index=True,
                                     max_windows=N, seed=7)
    return L.audit(m, np.asarray(X, dtype=np.int64))


ck_a = sys.argv[1] if len(sys.argv) > 1 else "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/chat/readable_d512_s0_best.npz"
ck_b = sys.argv[2] if len(sys.argv) > 2 else "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/chat/matched_d512_s0_best.npz"
print("matched validation windows per audit: %d" % N)
a = audit_one(ck_a)
b = audit_one(ck_b)
print("%-24s %8s %7s  %-4s | %8s %7s  %-4s" % ("concept", ck_a.split("/")[-1][:16], "", "", ck_b.split("/")[-1][:16], "", ""))
print("%-24s %8s %7s  %-4s | %8s %7s  %-4s" % ("", "AUROC", "fires", "pass", "AUROC", "fires", "pass"))
fa, fb = [], []
for ra, rb in zip(a["concepts"], b["concepts"]):
    ua = "   -   " if ra["auroc"] is None else "%8.4f" % ra["auroc"]
    ub = "   -   " if rb["auroc"] is None else "%8.4f" % rb["auroc"]
    xa = "  -   " if ra["fires"] is None else "%6.1f%%" % (100 * ra["fires"])
    xb = "  -   " if rb["fires"] is None else "%6.1f%%" % (100 * rb["fires"])
    print("%-24s %s %s  %-4s | %s %s  %-4s" % (ra["name"], ua, xa, "yes" if ra["pass"] else "NO",
                                              ub, xb, "yes" if rb["pass"] else "NO"))
    if not ra["pass"]:
        fa.append((ra["name"], ra["why"]))
    if not rb["pass"]:
        fb.append((rb["name"], rb["why"]))
print()
print("readable-only  : %d/%d pass  (coverage %.4f)" % (a["n_pass"], a["n_concepts"], a["coverage"]))
print("copy-path model: %d/%d pass  (coverage %.4f)" % (b["n_pass"], b["n_concepts"], b["coverage"]))
au_a = [r["auroc"] for r in a["concepts"] if r["auroc"] is not None]
au_b = [r["auroc"] for r in b["concepts"] if r["auroc"] is not None]
fi_a = [r["fires"] for r in a["concepts"] if r["fires"] is not None]
fi_b = [r["fires"] for r in b["concepts"] if r["fires"] is not None]
print("mean AUROC      : readable %.4f   copy-path %.4f   (drop %.4f)"
      % (np.mean(au_a), np.mean(au_b), np.mean(au_b) - np.mean(au_a)))
print("mean fire rate  : readable %5.1f%%  copy-path %5.1f%%" % (100 * np.mean(fi_a), 100 * np.mean(fi_b)))
na = {n for n, _ in fa}
nb = {n for n, _ in fb}
print("failing in readable only : %s" % (sorted(na - nb) or "none"))
print("failing in both          : %s" % (sorted(na & nb) or "none"))
print("failing in copy-path only: %s" % (sorted(nb - na) or "none"))
for n, why in fa:
    print("  readable %-24s %s" % (n, why))

# ---------------------------------------------------------------------------------------------
# CALIBRATION: NOT IMPLEMENTED, deliberately, with the reason recorded (2026-11-18).
#
# The first two attempts at a calibration check were both WRONG, and both in the same way - a mismatched
# denominator. Do not re-add either:
#   1. Comparing "fires" (fraction of WINDOWS where the neuron output > 0.5) against the token-level
#      support in the checkpoint metadata. That produced a fake "43.7x over-firing" for mentions_sport.
#   2. Comparing "fires" against 1-(1-p)^32, the chance the concept appears ANYWHERE in a 32-token
#      window. That produced a fake "29 of 36 under-firing, 0 over-firing".
#
# The correct denominator is the audit's OWN per-window target at the scored position - the same vector
# AUROC is computed against - and that vector is not exposed by this script. Anything derived from the
# token support instead is an approximation, and both approximations pointed in opposite directions.
#
# So: no calibration claim is made, and no calibrated count is printed. The next attempt must compute
# precision = P(target | fires) and recall = P(fires | target) from the audit's target vector itself,
# which means passing it out of lens.api.audit rather than reconstructing it here.
# ---------------------------------------------------------------------------------------------

print()
print("CALIBRATION: not measured - see the note in this file. The two obvious denominators are both wrong;")
print("             precision/recall must come from lens.api.audit's own per-window target vector.")
