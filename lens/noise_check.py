import sys, json, base64, numpy as np
sys.path.insert(0,'.')
import lens.math_app as MA
from lens.glass_lm import GlassLM
d=json.load(open('app/model/math1_weights.json')); m=d['__meta__']
w={k:np.frombuffer(base64.b64decode(v['b64']),dtype=np.float32).reshape(v['shape']) for k,v in d['tensors'].items()}
lm=GlassLM(m['vocab'], d=m['d_model'], layers=m['layers'], n_heads=m['heads'], d_mlp=2*m['d_model'], T=m['context'], seed=0, emb_rank=m['emb_rank'])
for k in lm.p: lm.p[k]=w[k].astype(np.float64)

def predict_noise(a,b,noise):
    toks = MA.encode(a,b,None)
    toks[4:8] = noise
    ctx = toks + [MA.DELIM]
    got=[]
    for _ in range(MA.WRITE):
        logits,_ = lm.forward(np.array(ctx[-MA.T:],dtype=np.int64)[None,:])
        nxt=int(np.argmax(logits[0,len(ctx[-MA.T:])-1,:])); got.append(nxt); ctx.append(nxt)
    return got

rng=np.random.default_rng(20261123)
# A: the exact condition the 100.0% was measured in - constant filler NOISE0 in the unused slots
okA=0
for _ in range(300):
    a,b=int(rng.integers(0,100)),int(rng.integers(0,100))
    okA += int(MA.rebuild(predict_noise(a,b,[MA.NOISE0]*4))==a+b)
# B: different filler in those slots - what the app was doing
okB=0
for _ in range(300):
    a,b=int(rng.integers(0,100)),int(rng.integers(0,100))
    noise=[int(x) for x in rng.integers(MA.NOISE0,MA.NOISE0+MA.N_NOISE,size=4)]
    okB += int(MA.rebuild(predict_noise(a,b,noise))==a+b)
print("constant filler (the measured condition): %.1f%% (%d/300)" % (okA/3.0, okA))
print("random filler   (the app's condition):    %.1f%% (%d/300)" % (okB/3.0, okB))
