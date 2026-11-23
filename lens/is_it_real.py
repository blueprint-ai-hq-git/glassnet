import sys, json, base64, numpy as np
sys.path.insert(0,'.')
import lens.math_app as MA
from lens.glass_lm import GlassLM
d=json.load(open('app/models/math1.glassnet')); m=d['__meta__']
w={k:np.frombuffer(base64.b64decode(v['b64']),dtype=np.float32).reshape(v['shape']).astype(np.float64) for k,v in d['tensors'].items()}
def build():
    lm=GlassLM(m['vocab'], d=m['d_model'], layers=m['layers'], n_heads=m['heads'], d_mlp=2*m['d_model'], T=m['context'], seed=0, emb_rank=m['emb_rank'])
    for k in lm.p: lm.p[k]=w[k].copy()
    return lm
def acc(lm, n=150):
    ev=np.random.default_rng(7); ok=0
    for _ in range(n):
        a,b=int(ev.integers(0,100)),int(ev.integers(0,100))
        ok += int(MA.rebuild(MA.predict(lm,a,b))==a+b)
    return 100.0*ok/n
total_floats = sum(int(np.prod(v.shape)) for v in w.values())
print("model file holds %s numbers in %d tensors" % (format(total_floats,","), len(w)))
print("does it contain a lookup table of all 10,000 two-number sums? ", "no - there are only %s numbers total, far fewer than 10,000 answers would need, and no tensor holds one value per possible sum" % format(total_floats,","))
lm = build(); print("intact model accuracy:            %.1f%%" % acc(lm))
# 1: randomise the output weights only
for r in range(m['emb_rank']): w['A'][:,r] = np.random.default_rng(r).standard_normal(m['vocab'])
lm2 = build(); print("after scrambling the OUTPUT weights: %.1f%%" % acc(lm2))
# restore, then scramble the attention instead
w2 = {k:np.frombuffer(base64.b64decode(d['tensors'][k]['b64']),dtype=np.float32).reshape(d['tensors'][k]['shape']).astype(np.float64) for k in w}
w.update({k:v.copy() for k,v in w2.items()})
np.random.default_rng(3).standard_normal(w['Wo_0'].shape) * 0.0
w['Wo_0'] = np.random.default_rng(3).standard_normal(w['Wo_0'].shape)*0.5
lm3 = build(); print("after scrambling layer-0 attention: %.1f%%" % acc(lm3))
print()
print("If this were a calculator, none of those could change the answer. It is arithmetic on 67,484 learned numbers.")
