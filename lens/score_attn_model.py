"""Score an ATTENTION checkpoint with the model's own forward - the scorer cannot.

THE DEFECT THIS REPLACES
    tools/eval_math500.py contains no reference to attn (grep -c 'attn' returns 0). It computes logits as
        emb -> concept -> answer
    which is correct only for checkpoints that have no attention. For a checkpoint with attn.Wq/Wk/Wv/Wo it silently deletes the
    attention path, so any attention run scored by it is scored as a DIFFERENT model. My own probe had the same hole, which is why it
    reported 0/40 emitted steps for math_chains_attn_ep10.npz - an artefact of the instrument, not a property of the model.

WHAT THIS DOES
    It builds the model through the trainer's own wrapper class (train_chat_prefix3.ChatNet), which constructs lens.Net with the same
    arguments the run used, including attention=True, and it calls the trainer's own forward path -
    net.forward_arrays(ids)["logits"] - rather than re-deriving a forward by hand. That is deliberate: a hand-written forward has
    produced wrong numbers in this project before.

    Then it reports the metrics that do not depend on generation format: per-token accuracy split by word vs digit targets.

GATES
    the checkpoint's attention tensors must load (names and shapes checked one by one), and the parameter count must match what the
    trainer logged (7,743,891) - otherwise this refuses to report anything.
"""

import importlib
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "lens", "scripts"), os.path.join(ROOT, "lens", "runs", "_tmp")):
    sys.path.insert(0, p)

DATA = os.path.join(ROOT, "data", "math", "prepared_chains")
CK = os.environ.get("PROBE_CK") or os.path.join(ROOT, "lens", "runs", "chat", "math_chains_attn_ep10.npz")
EXPECTED_PARAMS = int(os.environ.get("EXPECT_PARAMS", "7743891"))

os.environ.setdefault("CHAT_DATA_DIR", DATA)
os.environ.setdefault("TC_CONCEPTS", "chat_concepts_maths")

import train_chat_prefix3 as TR          # guarded by __main__, safe to import
import chat_data as cd

z = np.load(CK, allow_pickle=True)
print("checkpoint: %s" % os.path.basename(CK))
print("  tensors: %s" % ", ".join(z.files))

cmod_name = os.environ.get("TC_CONCEPTS", "chat_concepts_maths")
cmod = importlib.import_module(cmod_name)
from lens.concepts import Concept
spec = getattr(cmod, "SPEC", None)
if spec is None:
    raise SystemExit("no SPEC in %s" % cmod_name)
kept = spec["kept"] if isinstance(spec, dict) else spec
concepts = [Concept(c["name"], c["ids"], support=c.get("support", 0.0)) for c in kept]
print("  concept module %s exposes %d kept concepts" % (cmod_name, len(concepts)))

# the run dropped concepts with no training targets, so the checkpoint knows K and the module may know more
K_ck = z["concept.W"].shape[1]
if len(concepts) > K_ck:
    concepts = list(concepts)[:K_ck]
print("  concepts used: %d   checkpoint K=%d" % (len(concepts), K_ck))

net = TR.ChatNet(vocab=z["emb"].shape[0], concepts=concepts, d=z["emb"].shape[1], window=int(np.sqrt(z["concept.W"].shape[0] / z["emb"].shape[1])),
                 seed=0, attention=("attn.Wq" in z.files), device=os.environ.get("DEV", "gpu"))

loaded, missing = 0, []
for pt in net._net.parameters():
    if pt.name not in z.files:
        missing.append(pt.name)
        continue
    if tuple(z[pt.name].shape) != tuple(pt.data.shape):
        missing.append("%s shape %s vs %s" % (pt.name, z[pt.name].shape, pt.data.shape))
        continue
    pt.data = np.ascontiguousarray(z[pt.name]).astype(pt.data.dtype)
    loaded += 1
print("  tensors loaded: %d   missing/mismatched: %s" % (loaded, missing if missing else "none"))
if missing:
    raise SystemExit("REFUSING to report: the model does not match this checkpoint")

nparams = sum(int(np.prod(pt.data.shape)) for pt in net._net.parameters())
print("  parameter count: %d (trainer logged %d) %s" % (nparams, EXPECTED_PARAMS,
                                                        "MATCH" if nparams == EXPECTED_PARAMS else "MISMATCH"))
if nparams != EXPECTED_PARAMS:
    raise SystemExit("REFUSING to report: parameter count does not match the trained model")

# per-token accuracy using the trainer's own forward, split by target kind
vocab = json.load(open(os.path.join(DATA, "vocab_v12000.json")))
digits = np.array([w.isdigit() for w in vocab])
ids = np.load(os.path.join(DATA, "ids_v12000.npy"))
bounds = np.load(os.path.join(DATA, "bounds_v12000.npy"))
split = np.load(os.path.join(DATA, "split_v12000.npy"))
X, Y = cd.make_windows(ids, bounds, split, net.W, 1, max_windows=1200, seed=0)
print("  held-out windows: %d   window size %d" % (len(X), net.W))
if len(X) == 0:
    raise SystemExit("REFUSING to report: zero validation windows")

preds = []
for s in range(0, len(X), 256):
    lg = np.asarray(net.forward_arrays(X[s:s + 256])["logits"])
    preds.append(lg.argmax(axis=1))
pred = np.concatenate(preds)
ok = (pred == Y)
istok = digits[Y]
print()
print("PER-TOKEN (trainer's own forward, attention included):")
print("  overall : %.2f%%" % (100 * ok.mean()))
print("  WORDS   : %.2f%%  (n=%d)" % (100 * ok[~istok].mean(), int((~istok).sum())))
print("  DIGITS  : %.2f%%  (n=%d)" % (100 * ok[istok].mean(), int(istok.sum())))
