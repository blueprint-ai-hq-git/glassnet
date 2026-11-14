import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens")); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
import glassnet.rl as rl
adv, st = rl.group_advantage([1.0]*8, group_size=4)
print("this must NOT be non-zero:", float(np.abs(adv).max()))
sys.exit(0 if float(np.abs(adv).max()) == 0.0 else 1)
