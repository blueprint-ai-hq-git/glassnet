"""A 7-line use of the library: load a readable rule model and ask it why, on real held-out windows."""
import numpy as np
import glassnet as gn
from glassnet.rule_explain import load_rules, explain_rules
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lens", "scripts"))
import chat_data as cd

m = load_rules("lens/runs/rules_facetsel.npz")
dd = cd.build()
split = np.asarray(np.load(os.path.join(os.environ["CHAT_DATA_DIR"], "split_matched_v1.npy")))
X, y = cd.make_windows(dd["ids"], dd["bounds"], split, 32, which=1, max_windows=3, seed=5)

for i in range(3):
    print("\nheld-out window:", repr(" ".join(str(m.itos[t]).strip() for t in X[i][-12:])))
    print(explain_rules(m, X[i]))
