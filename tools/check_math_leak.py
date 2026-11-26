"""Does the validation split contain near-copies of training questions? MetaMathQA holds several augmented variants of the
SAME original question, so a random conversation split can put a paraphrase in train and its sibling in val."""
import json
import numpy as np
P = "/run/media/yahya/HARD DISK 4/GlassNet"
rows = json.load(open(P + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"))[:150000]
conv = []
for r in rows:
    q = str(r.get("query", "")).strip(); a = str(r.get("response", "")).strip()
    if len(q) < 10 or len(a) < 20:
        continue
    conv.append((q, str(r.get("original_question", q)).strip().lower(), r.get("type", "?")))
rng = np.random.default_rng(0)
order = rng.permutation(len(conv))
n_val = max(1, int(len(conv) * 0.02))
val = set(order[:n_val].tolist())
train_orig = {}
for i, (q, oq, t) in enumerate(conv):
    if i in val:
        continue
    train_orig.setdefault(oq, 0)
    train_orig[oq] += 1
hits = sum(1 for i in val if conv[i][1] in train_orig)
print("conversations:", len(conv), " val:", len(val))
print("val entries whose ORIGINAL QUESTION also appears in train: %d of %d (%.1f%%)"
      % (hits, len(val), 100.0 * hits / len(val)))
uniq = len({c[1] for c in conv})
print("distinct original questions in the whole corpus: %d of %d rows" % (uniq, len(conv)))
from collections import Counter
print("augmentation types (first 20000):", Counter(c[2] for c in conv[:20000]).most_common(6))
