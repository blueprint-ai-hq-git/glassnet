
"""audit_vision.py - label-honesty audit with bootstrap CIs for an IMAGE checkpoint.

Permanent version of the script that produced the 2026-12-05 image audit (21 concepts, 20 robust,
has_horizontal_edges not established). Written so the published number can be re-derived by anyone.

    python3 lens/scripts/audit_vision.py --ckpt models/<model>.npz --images 2000 --resamples 400
"""
import argparse, sys, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens"))
import lens.vision as V
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "readable_image_val60_s0_ep46_v2.npz"))
ap.add_argument("--images", type=int, default=2000)
ap.add_argument("--resamples", type=int, default=400)
ap.add_argument("--data", default=os.path.join(ROOT, "data", "fashion_mnist_cache.npz"))
A = ap.parse_args()
BAR=0.55
def auroc(score,tgt):
    score=np.asarray(score,float); tgt=np.asarray(tgt,bool)
    n1=int(tgt.sum()); n0=int((~tgt).sum())
    if n1==0 or n0==0: return None
    order=np.argsort(score); ranks=np.empty(len(score)); ranks[order]=np.arange(1,len(score)+1)
    return float((ranks[tgt].sum()-n1*(n1+1)/2)/(n1*n0))
d=np.load(A.data)
X=np.asarray(d["X_test"][:A.images], dtype=np.float32); y=np.asarray(d["y_test"][:A.images])
loaded=V.load_vision(os.path.join(ROOT, "models", "readable_image_val60_s0_ep46_v2.npz"), device="cpu")
net = loaded if hasattr(loaded,"forward_arrays") else next((o for o in loaded if hasattr(o,"forward_arrays")), None)
if net is None: raise SystemExit("REFUSING: loader returned %s with no model in it" % type(loaded).__name__)
out=net.forward_arrays(X)
h=np.asarray(out["concepts"]); pred=np.asarray(out["logits"]).argmax(1)
print("image model: %d test images, accuracy %.4f, %d concepts" % (len(X), float((pred==y).mean()), h.shape[1]))
rng=np.random.default_rng(0); rows=[]
for i,c in enumerate(net.concepts):
    tg=np.asarray(c.labels(X),bool); pt=auroc(h[:,i],tg)
    if pt is None:
        rows.append((c.name,None,None,None)); continue
    vals=[]
    for _ in range(A.resamples):
        idx=rng.integers(0,len(h),len(h)); v=auroc(h[idx,i],tg[idx])
        if v is not None: vals.append(v)
    lo,hi=np.percentile(vals,[2.5,97.5]); rows.append((c.name,pt,float(lo),float(hi)))
good=[r for r in rows if r[1] is not None]
over=[r for r in good if r[1]>BAR]; robust=[r for r in good if r[2]>BAR]
print("concepts measured %d | over the %.2f bar %d | survive resampling %d" % (len(good), BAR, len(over), len(robust)))
print("\nweakest five:")
for nm,pt,lo,hi in sorted(good,key=lambda r:r[1])[:5]:
    print("  %-28s AUROC %.3f  CI [%.3f, %.3f]%s" % (nm,pt,lo,hi,"" if lo>BAR else "   <- pass NOT robust"))
print("\nstrongest three:")
for nm,pt,lo,hi in sorted(good,key=lambda r:-r[1])[:3]:
    print("  %-28s AUROC %.3f  CI [%.3f, %.3f]" % (nm,pt,lo,hi))
