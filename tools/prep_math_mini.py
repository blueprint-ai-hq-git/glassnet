"""MEMORISATION GATE: can this architecture learn 200 worked solutions at all?

The solver is at 2.0% in-domain and 2.4% MATH-500, with 4.6% of its own sums right, and repairing the arithmetic changed nothing.
Two very different walls fit that evidence:

  (a) CAPACITY / ARCHITECTURE: the model cannot represent a correct solution even when it has seen it, so no data trick helps;
  (b) DATA SHAPE AND SCALE: it can represent one, but 149,936 solutions over 13,244 questions taught it the format instead of the
      reasoning.

This gate separates them the standard way: give it ONLY 200 worked solutions and train it until it memorises them. A trainable
architecture reaches near-perfect next-token accuracy on 200 examples quickly. If this one cannot, capacity or architecture is the
wall and every data-shape plan is dead on arrival.

Vocabulary is the SAME 12,000-word vocabulary the full run used, so a pass here cannot be an artefact of an easier tokenisation.

PREDICTION, WRITTEN BEFORE RUNNING: it reaches train accuracy above 95% within the epoch budget and greedy generation reproduces the
right final answer on at least 80% of the 200 problems. FALSIFIER: if train accuracy stays under 95% after the full budget, this
architecture cannot fit 200 solutions and capacity is the constraint.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, PROJ + "/lens/scripts")
import chat_data as cd

SRC = PROJ + "/data/external/meta-math__MetaMathQA/MetaMathQA-395K.json"
VOCAB_SRC = PROJ + "/data/math/prepared_v2/vocab_v12000.json"
OUT = PROJ + "/data/math/mini"
os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("MINI_N", "200"))

vocab = json.load(open(VOCAB_SRC))
vmap = {w: i for i, w in enumerate(vocab)}
print("vocabulary reused from the full run: %d words" % len(vocab))

rows = json.load(open(SRC))
seen, convs = set(), []
for r in rows:
    q = str(r.get("query", "")).strip()
    a = str(r.get("response", "")).strip()
    oq = str(r.get("original_question", q)).strip().lower()
    if len(q) < 10 or len(a) < 20 or oq in seen:
        continue
    seen.add(oq)
    convs.append("Human: %s\n\nAssistant: %s" % (q, a))
    if len(convs) >= N:
        break
print("distinct-question conversations taken: %d" % len(convs))

all_ids, bounds, split = [], [], []
unk = 0
for c in convs:
    enc = [vmap.get(t, 0) for t in cd.tokenize(c.lower())]
    unk += sum(1 for t in enc if t == 0)
    bounds.append(len(all_ids))
    all_ids.extend(enc)
    split.append(0)
ids = np.asarray(all_ids, dtype=np.int64)
np.save(OUT + "/ids_v12000.npy", ids)
np.save(OUT + "/bounds_v12000.npy", np.asarray(bounds, dtype=np.int64))
# split 0 = train.  There is deliberately NO held-out conversation here: this run measures whether the model can FIT these 200,
# which is a different question from whether it generalises. The generalisation number already exists (2.0%).
np.save(OUT + "/split_v12000.npy", np.asarray(split, dtype=np.int8))
json.dump(vocab, open(OUT + "/vocab_v12000.json", "w"))
json.dump({"purpose": "memorisation gate, generalisation deliberately not measured here",
           "n_conv": len(convs), "tokens": int(len(ids))}, open(OUT + "/meta_v12000.json", "w"))
print("tokens: %d, UNK rate %.2f%%, conversations: %d" % (len(ids), 100.0 * unk / max(1, len(ids)), len(convs)))
print("saved data/math/mini")
