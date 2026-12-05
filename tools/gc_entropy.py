ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
import sys, numpy as np
sys.path.insert(0,ROOT)
from glassnet.tensor import Tensor
from glassnet.rl import entropy_term
rng=np.random.default_rng(0)
L=rng.normal(0,1.5,size=(4,13))
T=Tensor(L.copy(), requires_grad=True); H=entropy_term(T); H.backward()
ana=np.asarray(T.grad,dtype=np.float64); eps=1e-5; num=np.zeros_like(L)
for idx in np.ndindex(L.shape):
    A=L.copy(); A[idx]+=eps; B=L.copy(); B[idx]-=eps
    num[idx]=(float(entropy_term(Tensor(A)).data)-float(entropy_term(Tensor(B)).data))/(2*eps)
rel=np.abs(ana-num)/(np.abs(num)+1e-8)
print("entropy term: max abs %.3e  max rel %.3e  value %.4f  -> %s" % (np.abs(ana-num).max(), rel.max(), float(H.data), "PASS" if rel.max()<1e-5 else "FAIL"))
