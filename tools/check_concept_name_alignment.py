#!/usr/bin/env python3
"""Does the concept NAME in the UI match the concept COLUMN in the model?

The trainer dropped one concept (`mentions_a_name`, support 0.00049 < floor 0.0005) out of 43 defined. Everything
after it therefore shifts by one column. lens/live_view.py names columns with "the first K DEFS names", which
includes the dropped one - so if that is true, every concept from column 15 onward is displayed under the wrong
name. That is a bigger honesty problem than the one we were chasing, so this tests it with sentences built to
separate the candidates instead of trusting the code.

A concept that fires for a sentence containing a NAME ("john", "mary") should be named mentions_a_name; a concept
that fires for "happy" should be mentions_feeling. If column 15 fires on the feeling sentence and not on the name
sentence, the correct mapping is the one with the dropped concept removed and the UI's mapping is wrong.
"""
import importlib.util, json, os, sys
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path[:0] = [P, P + "/lens", P + "/lens/scripts"]
import lens  # noqa: E402

net = lens.load(P + "/models/readable_text_13wire_mass90.npz", device="cpu")
W = int(net.W)
DATA = P + "/data/chat/prepared_bpe"
vocab_list = json.load(open(os.path.join(DATA, "vocab_v12000.json")))
# vocab_v12000.json is a LIST in id order; build the word->id map from it (first version assumed a dict)
vocab = {w: i for i, w in enumerate(vocab_list)} if isinstance(vocab_list, list) else dict(vocab_list)
spec = importlib.util.spec_from_file_location("cc", P + "/lens/scripts/chat_concepts_wide.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
allnames = list(m.DEFS.keys())
DROPPED = ["mentions_a_name"]                      # from the trainer log: "DROPPED mentions_a_name support 0.00049 < floor 0.0005"
kept = [n for n in allnames if n not in DROPPED]
print("defined %d, model columns %d, dropped %s" % (len(allnames), net.K, DROPPED))


def ids_of(s):
    toks = [vocab[t] for t in s.lower().split() if t in vocab]
    pad = vocab.get("<pad>", 0)
    return (toks[:W] + [pad] * max(0, W - len(toks)))[:W]


probes = [
    ("FEELING  'i am so happy today'", "i am so happy today"),
    ("NAME     'john and mary came over'", "john and mary came over"),
    ("QUESTION 'what time is it ?'", "what time is it ?"),
    ("FOOD     'i want to cook dinner'", "i want to cook dinner"),
]
cols = [14, 15, 16, 17]
print("\nactivations by column (the numbers decide it, not the code):")
print("  %-38s %s" % ("sentence", "   ".join("col%d" % c for c in cols)))
for label, s in probes:
    x = np.asarray([ids_of(s)])
    out = net.forward_arrays(x)
    C = np.asarray(out["concepts"])
    if C.ndim == 3:
        C = C[:, -1, :]
    v = C[0]
    print("  %-38s %s" % (label, "   ".join("%.3f" % v[c] for c in cols)))

print("\n  mapping A - DROP the dropped concept (what the model actually trained):")
for c in cols:
    print("    col%-2d -> %s" % (c, kept[c]))
print("\n  mapping B - first %d DEFS names (what live_view.py does today):" % net.K)
for c in cols:
    print("    col%-2d -> %s" % (c, allnames[c]))

print("\nVERDICT: whichever mapping names col15 'mentions_feeling' and col16 'mentions_food-ish' is the real one;")
print("the candidates differ from column 15 onward, so the two mappings give different names for %d of %d columns."
      % (len(allnames) - 1 - allnames.index(DROPPED[0]), net.K))
