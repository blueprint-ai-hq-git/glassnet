"""MEASURE the weight instead of guessing it.

Two launches of the correction-norm penalty diverged to NaN because I estimated its gradient in my head and got it wrong twice: the
gradient is dL/dA = (2*lam/K) * (A@B) @ B^T, which carries a factor of B (rank x vocab) that a per-row estimate omits. This computes the
ACTUAL gradient norms on a real structural model and derives the weight that makes the penalty gradient a chosen fraction of the
cross-entropy gradient at initialisation.

    lam_needed = target_fraction * ||dCE/dA|| / ||dPenalty/dA at lam = 1||
"""
import sys, os
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens/scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data/chat/prepared_mix_ctrl_honest"))
os.chdir(ROOT)
import lens, lens.tensor as T

CK = sys.argv[1] if len(sys.argv) > 1 else "lens/runs/chat/nodirect1024_structural_ac_data4m_e12_s0_best.npz"
net = lens.load(CK, device="cpu")
print("model: %s | structural=%s | rank=%d" % (os.path.basename(CK), net.structural_answer, net.structural_rank))
A = np.asarray(net.ans_A.data, dtype=np.float64); B = np.asarray(net.ans_B.data, dtype=np.float64)
K, V = A.shape[0], B.shape[1]
corr = A @ B
print("observed ||A_c B|| per row, median: %.4f | ||B||_F: %.4f | ||corr||_F: %.4f" % (
    float(np.median(np.linalg.norm(corr, axis=1))), float(np.linalg.norm(B)), float(np.linalg.norm(corr))))

# penalty gradient at lam = 1, computed exactly
dA_pen = (2.0 / K) * (corr @ B.T)
print("||dPenalty/dA||_F at lam=1: %.6f  (max entry %.3f)" % (float(np.linalg.norm(dA_pen)), float(np.abs(dA_pen).max())))

# cross-entropy gradient on ans_A, from the model's own backward pass on real windows
import chat_data
d = chat_data.build()
ids, bounds, split = d["ids"], d["bounds"], d["split"]
Wn = int(net.W)
st = []
for j in range(len(bounds) - 1):
    if split[j] != 0 or (bounds[j + 1] - bounds[j]) <= Wn + 2:
        continue
    st.append(bounds[j])
    if len(st) >= 8:
        break
X = np.stack([ids[s:s + Wn] for s in st]); Y = np.array([ids[s + Wn] for s in st])
total, parts = net.loss(X, Y)
total.backward()
gCE = np.asarray(net.ans_A.grad, dtype=np.float64)
print("loss %.4f | ||dCE/dA||_F: %.6f" % (float(total.data), float(np.linalg.norm(gCE))))
print()
for frac in (0.01, 0.05, 0.20):
    lam = frac * np.linalg.norm(gCE) / np.linalg.norm(dA_pen)
    print("  penalty at %4.0f%% of the CE gradient  ->  lam = %.3e   (step with lr 0.4 moves A by %.4f)" % (
        100 * frac, lam, 0.4 * lam * np.linalg.norm(dA_pen)))
