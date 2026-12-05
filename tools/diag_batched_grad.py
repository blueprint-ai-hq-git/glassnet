ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os

import sys
import numpy as np
sys.path.insert(0,ROOT)
from lens import scan_direct as SD
from lens import scan_direct_batched as SB
V,D,H,T,B,seed=6,3,4,5,2,5
def fd(pos, eps=1e-6):
    p={k:v.astype(np.float64) for k,v in SD.init(V,D,H,seed=seed).items()}
    rng=np.random.default_rng(seed); ch=rng.integers(0,V,size=(B,T+1))
    def lg(pp):
        return SB.train_step({k:v.copy() for k,v in pp.items()}, ch, pos, 0, 0.0)
    _,_,_,g=lg(p)
    worst={}
    for k in p:
        w=0.0
        it=np.nditer(p[k], flags=["multi_index"])
        for _ in it:
            i=it.multi_index; o=p[k][i]
            p[k][i]=o+eps; lp,_,_,_=lg(p)
            p[k][i]=o-eps; lm,_,_,_=lg(p)
            p[k][i]=o
            w=max(w, abs((lp-lm)/(2*eps)-g[k][i]))
        worst[k]=w
    return worst
for name,pos in [("all positions", np.arange(T)), ("partial (T-2,T-1)", np.arange(T-2,T)), ("single (0)", np.array([0]))]:
    w=fd(pos)
    print(name, "->", {k: f"{v:.2e}" for k,v in sorted(w.items(), key=lambda x:-x[1])[:4]})
