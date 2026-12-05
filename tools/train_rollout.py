ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
"""Train on the model's own rollouts, with the detectors from lens/runs/ROLLOUT-TRAINING-PREDICTIONS.md built in.

INPUTS come from a partially self-generated sequence; TARGETS always come from the untouched corpus, via tgt_chunks.
The detectors exist because the naive version of this trains the model to copy itself and looks like a breakthrough:
  D1  fraction of constructed input tokens that differ from the corpus  -> 0.000 means the construction silently did nothing
  D2  max |constructed - corpus| over scored positions                  -> must be non-zero
  D3  fake-fix gate: teacher-forced accuracy above 90% within 25 steps  -> targets contaminated, STOP
"""
import sys, os, json, time, argparse, numpy as np
sys.path.insert(0, ROOT)
from lens import scan_direct as SD
import lens.scan_direct_batched as B

P = ROOT
W = P + "/data/chat/prepared_mix_ctrl_honest"
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--frac", type=float, default=0.5, help="fraction of the window that is rolled out rather than real")
ap.add_argument("--ckpt", default=P + "/lens/runs/chat/scan9_ep1500.npz")
ap.add_argument("--tag", default="rollout")
a = ap.parse_args()

z = np.load(a.ckpt, allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
V = p["Wa"].shape[1]; H = p["Wh"].shape[0]; D = p["emb"].shape[1]
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
CH = 128; L = CH
rng = np.random.default_rng(0)

def full_logits(h, last_tok):
    s = np.sqrt(np.mean(h ** 2) + 1e-8)
    lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
    if "Wd" in p:
        lg = lg + np.maximum(p["emb"][last_tok] @ p["Wd"], 0.0) @ p["emb"].T
    lg = lg.copy(); lg[UNK] = -1e9
    return lg

def build_rollout(chunk):
    """Real prefix, then the model's own argmax tokens for the remainder."""
    keep = int(round((1.0 - a.frac) * L))
    out = chunk.copy()
    h = np.zeros(H)
    for t in range(keep):
        h = np.tanh(p["emb"][chunk[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
    last = int(chunk[keep - 1])
    for t in range(keep, L):
        pred = int(full_logits(h, last).argmax())
        out[t] = pred                          # INPUT becomes the model's own token
        h = np.tanh(p["emb"][pred] @ p["Wx"] + h @ p["Wh"] + p["b"])
        last = pred
    return out

t0 = time.time(); ema = None
pos = np.arange(L, dtype=np.int64)
diff_frac_log = []
for st in range(1, a.steps + 1):
    base = int(rng.integers(0, 200000))
    ch = np.stack([np.asarray(ids[base + b * 200: base + b * 200 + L + 1], dtype=np.int64) for b in range(a.batch)])
    built = np.stack([build_rollout(ch[b]) for b in range(a.batch)])
    # D1/D2: did the construction actually change the inputs?
    keep = int(round((1.0 - a.frac) * L))
    rolled = built[:, keep:L]
    diffs = (rolled != ch[:, keep:L])
    diff_frac_log.append(float(diffs.mean()))
    if st == 1:
        print("D1 constructed-vs-corpus difference over rolled positions: %.4f  %s" % (
            diffs.mean(), "OK (non-zero)" if diffs.mean() > 0.05 else "*** ZERO - CONSTRUCTION DID NOTHING ***"))
        print("D2 max |constructed - corpus| over scored positions: %d  %s" % (
            int(np.abs(rolled - ch[:, keep:L]).max()), "OK (non-zero)" if np.abs(rolled - ch[:, keep:L]).max() > 0 else "*** ZERO ***"))
    lr = a.lr * (1.0 - 0.9 * (st - 1) / max(1, a.steps - 1))
    loss, acc, gnorm, _ = B.train_step(p, built, pos, UNK, lr, 1.0, readout_norm=True, tgt_chunks=ch)
    ema = loss if ema is None else 0.9 * ema + 0.1 * loss
    if st % 10 == 0 or st == a.steps:
        print("step %3d/%d loss %.4f ema %.4f TFacc %.2f%% gnorm %.2f lr %.5f  (%.0fs)" % (
            st, a.steps, loss, ema, 100 * acc, gnorm, lr, time.time() - t0), flush=True)
    if st == 25 and acc > 0.90:
        print("*** D3 FAKE-FIX DETECTOR FIRED: teacher-forced accuracy %.1f%% at step 25 => targets contaminated. ARM VOID, stopping." % (100 * acc))
        raise SystemExit(2)
np.savez(P + "/lens/runs/chat/%s_final.npz" % a.tag, **{k: v for k, v in p.items()})
print("D1 mean over run: %.4f | D3 did not fire (final TFacc %.2f%%)" % (float(np.mean(diff_frac_log)), 100 * acc))
print("saved lens/runs/chat/%s_final.npz" % a.tag)
