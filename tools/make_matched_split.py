ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""Build a validation split whose COMPOSITION matches training, at conversation level.

Why: the shipped split marks the last conversations as validation, and those are Python code while the training
data is mostly conversation. Measured symbol share: 13.29% at the start of the corpus, 44.04% at the tail, so
every generalisation number is a cross-domain number - and the tail turned out to be the model's EASIEST region
(`docs/CORRECTION-TAIL-IS-EASIEST.md`).

`chat_data.make_windows` builds windows inside conversations and selects them by `split[conversation]`, so the
honest fix is a conversation-level holdout chosen by hash: reproducible, independent of position in the file, and
composition-matched by construction. This writes split_matched_v1.npy (one byte per conversation, same shape as
split_v12000.npy) and prints the composition proof. It never touches ids_v12000.npy, so a running trainer is
unaffected.
"""
import hashlib, json
import numpy as np

W = "ROOT/data/chat/prepared_mix_ctrl_honest"
CHUNK_SAMPLE = 200
PCT = 1                     # percent of CONVERSATIONS held out
SEED = 20261110

words = json.load(open(W + "/vocab_v12000.json"))
SYM = np.array([bool(w) and not any(c.isalnum() for c in w) for w in words])
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
bounds = np.load(W + "/bounds_v12000.npy")
old = np.load(W + "/split_v12000.npy")
n_conv = len(bounds) - 1
print("conversations: %d | tokens: %d | old split dtype %s" % (n_conv, ids.shape[0], old.dtype))
print("old split: %d validation conversations (%.3f%%), %d tokens in them (%.3f%% of corpus)"
      % (int((old == 1).sum()), 100.0 * (old == 1).sum() / n_conv,
         int((bounds[1:] - bounds[:-1])[old == 1].sum()),
         100.0 * (bounds[1:] - bounds[:-1])[old == 1].sum() / ids.shape[0]))


def is_val(c):
    h = hashlib.sha256(("%d:conv:%d" % (SEED, c)).encode()).digest()
    return (int.from_bytes(h[:4], "big") % 100) < PCT


new = np.zeros(n_conv, dtype=old.dtype)
val_ids = [c for c in range(n_conv) if is_val(c)]
new[val_ids] = 1
val_tokens = int((bounds[1:] - bounds[:-1])[new == 1].sum())
print("\nnew split: %d validation conversations (%.3f%%), %d tokens (%.3f%% of corpus)"
      % (len(val_ids), 100.0 * len(val_ids) / n_conv, val_tokens, 100.0 * val_tokens / ids.shape[0]))


def conv_sym(c, cap=1024):
    a, b = int(bounds[c]), int(bounds[c + 1])
    b = min(b, a + cap)
    seg = np.asarray(ids[a:b], dtype=np.int64)
    return float(SYM[seg].mean()) if len(seg) else np.nan


rng = np.random.default_rng(0)
v = np.array([conv_sym(c) for c in rng.choice(val_ids, size=min(CHUNK_SAMPLE, len(val_ids)), replace=False)])
tr_ids = np.where(new == 0)[0]
t = np.array([conv_sym(c) for c in rng.choice(tr_ids, size=CHUNK_SAMPLE, replace=False)])
v, t = v[~np.isnan(v)], t[~np.isnan(t)]
diff = 100 * (v.mean() - t.mean())
print("\ncomposition check, %d conversations each side (first 1024 tokens of each):" % len(v))
print("  validation symbol share: %.2f%%  (sd %.2f)" % (100 * v.mean(), 100 * v.std()))
print("  training   symbol share: %.2f%%  (sd %.2f)" % (100 * t.mean(), 100 * t.std()))
print("  difference: %+.2f pp" % diff)
print("  VERDICT:", "MATCHED" if abs(diff) < 2.0 else "NOT MATCHED")
q = np.array(val_ids) / max(1, n_conv)
print("  held-out conversations by quarter of the file: %s"
      % ", ".join("%d%%" % (100 * float(((q >= a) & (q < b)).mean())) for a, b in
                  [(0, .25), (.25, .5), (.5, .75), (.75, 1.0)]))
print("  old-tail comparison: the last-quartet-only split gave a +16 pp symbol gap")

np.save(W + "/split_matched_v1.npy", new)
json.dump({"seed": SEED, "pct": PCT, "n_conv": n_conv, "val_conversations": len(val_ids),
           "val_tokens": val_tokens, "val_symbol_share_pct": 100 * float(v.mean()),
           "train_symbol_share_pct": 100 * float(t.mean()), "difference_pp": float(diff)},
          open(W + "/split_matched_v1.json", "w"), indent=1)
print("\nwrote split_matched_v1.npy (%d bytes) and split_matched_v1.json - ids_v12000.npy untouched"
      % (new.nbytes))
