ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
import sys, numpy as np
sys.path.insert(0,ROOT)
from glassnet.tensor import Tensor
from glassnet.rl import entropy_floor
rng=np.random.default_rng(3)
for tag, scale in (("entropy BELOW floor (term active)", 0.05), ("ABOVE floor (term zero)", 6.0)):
    L=rng.normal(0,scale,size=(4,13))
    T=Tensor(L.copy(), requires_grad=True); F=entropy_floor(T, 1.20); F.backward()
    ana=np.asarray(T.grad,dtype=np.float64); eps=1e-5; num=np.zeros_like(L)
    for idx in np.ndindex(L.shape):
        A=L.copy(); A[idx]+=eps; B=L.copy(); B[idx]-=eps
        num[idx]=(float(entropy_floor(Tensor(A),1.20).data)-float(entropy_floor(Tensor(B),1.20).data))/(2*eps)
    rel=np.abs(ana-num)/(np.abs(num)+1e-8)
    print("%-34s value %.4f  max abs %.2e  max rel %.2e  %s" % (tag, float(F.data), np.abs(ana-num).max(), rel.max(),
          "PASS" if rel.max()<1e-5 else "FAIL"))
