"""MATH CORPUS FOR THE TALKING MODEL: worked solutions, same tokenizer, same file contract.

Training data is MetaMathQA-395K ONLY (MIT, meta-math/MetaMathQA, licence line in DATA_LICENSES.md). It already contains a full
worked solution per problem, which is exactly what "explain the problem, show the steps" needs:
98.4% of its first 20,000 answers carry at least three working markers, mean 12.7, and end in a stated final answer.

MATH-500 is NOT read by this file and must never be: it is the benchmark. Training data and benchmark data are separate files in
separate folders on purpose, so a training run cannot see the test set by accident.

Output files use the SAME contract as the talking corpus, because the maths model must be trained by the same trainer on the same
machine: ids_v{V}.npy, vocab_v{V}.json, bounds_v{V}.npy, split_v{V}.npy, meta_v{V}.json. Vocabulary is built from TRAIN text only,
the same rule the talking corpus uses, so a validation token cannot influence the vocabulary.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, PROJ + "/lens/scripts")
import chat_data as cd  # reuse THE tokenizer and caps the talking model uses, do not invent one

OUT = PROJ + "/data/math/prepared_v2"
os.makedirs(OUT, exist_ok=True)
V = cd.VOCAB_CAP
SRC = PROJ + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"
N_EXAMPLES = int(os.environ.get("MATH_N", "150000"))

rows = json.load(open(SRC))[:N_EXAMPLES]
print("source: MetaMathQA-395K, using %d of %d records (MIT)" % (len(rows), 395000))

convs = []
for r in rows:
    q = str(r.get("query", "")).strip()
    a = str(r.get("response", "")).strip()
    if len(q) < 10 or len(a) < 20:
        continue
    convs.append("Human: %s\n\nAssistant: %s" % (q, a))
print("conversations: %d" % len(convs))
wl = [len(c.split()) for c in convs[:20000]]
print("mean words per conversation: %.0f" % (sum(wl) / len(wl)))

groups = [str(r.get("original_question", r.get("query", ""))).strip().lower() for r in rows if len(str(r.get("query", "")).strip()) >= 10 and len(str(r.get("response", "")).strip()) >= 20][:len(convs)]
uniq = sorted(set(groups))
rng = np.random.default_rng(cd.SEED)
gperm = rng.permutation(len(uniq))
n_val_g = max(1, int(len(uniq) * cd.VAL_FRAC))
val_groups = {uniq[i] for i in gperm[:n_val_g]}
val_idx = {i for i, g in enumerate(groups) if g in val_groups}
print("GROUP SPLIT by original question: %d distinct questions, %d held out, %d val rows"
      % (len(uniq), len(val_groups), len(val_idx)))

freq = Counter()
for i, c in enumerate(convs):
    if i in val_idx:
        continue
    freq.update(cd.tokenize(c.lower()))
vocab = ["<unk>"] + [w for w, _ in freq.most_common(V - 1)]
vmap = {w: i for i, w in enumerate(vocab)}
print("vocab from TRAIN text only: %d words (most common %r)" % (len(vocab), freq.most_common(1)[0][0]))
for probe in ("1", "+", "=", "sqrt", "x"):
    print("  maths token present in vocab: %-5r %s" % (probe, probe in vmap))

all_ids, bounds, split = [], [], []
kept = 0
for i, c in enumerate(convs):
    enc = [vmap.get(t, 0) for t in cd.tokenize(c.lower())]
    if len(enc) < 8:
        continue
    bounds.append(len(all_ids))
    all_ids.extend(enc)
    split.append(1 if i in val_idx else 0)
    kept += 1

ids = np.asarray(all_ids, dtype=np.int64)
bounds = np.asarray(bounds, dtype=np.int64)
split = np.asarray(split, dtype=np.int8)
unk = float((ids == 0).mean())
print("tokens: %d over %d conversations (kept %d)" % (len(ids), len(bounds), kept))
print("UNK rate: %.3f%% of tokens" % (100 * unk))
print("val conversations: %d (%.1f%%)" % (int(split.sum()), 100 * split.mean()))

suffix = "_v%d" % V
np.save(OUT + "/ids" + suffix + ".npy", ids)
np.save(OUT + "/bounds" + suffix + ".npy", bounds)
np.save(OUT + "/split" + suffix + ".npy", split)
json.dump(vocab, open(OUT + "/vocab" + suffix + ".json", "w"))
json.dump({"n_conv": int(len(bounds)), "val_frac": cd.VAL_FRAC, "seed": cd.SEED,
           "source": "meta-math/MetaMathQA (MIT)", "examples_used": len(rows),
           "benchmark_never_read": "HuggingFaceH4/MATH-500 is test-only and is not in this file"},
          open(OUT + "/meta" + suffix + ".json", "w"))
print("saved to data/math/prepared/")
