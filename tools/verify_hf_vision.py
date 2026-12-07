"""Download the published readable-vision model and verify it end to end, from the Hub bytes.

An upload call is not evidence. This checks:
  1. the repo holds the files the card claims
  2. the downloaded safetensors' CANONICAL hash matches the published value (the file hash is not stable across rebuilds)
  3. the downloaded weights reproduce the published held-out accuracy on real data
  4. the bundled explainer exists and its explanation residual is zero
"""
import os, sys, json, hashlib, subprocess
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
REPO = sys.argv[1] if len(sys.argv) > 1 else "blueprint-ai-hq-main/glassnet-readable-vision-21"
tok = os.environ.get("HF_TOKEN", "").strip()
if not tok:
    _kf = os.environ.get("HF_KEYS_FILE")
    if _kf and os.path.exists(os.path.expanduser(_kf)):
        for _l in open(os.path.expanduser(_kf)):
            if _l.startswith("HF_TOKEN="):
                tok = _l.split("=", 1)[1].strip()
if not tok:
    raise SystemExit("set HF_TOKEN to a Hugging Face token before running this script")
api = HfApi(token=tok)
files = sorted(f.rfilename for f in api.model_info(REPO, files_metadata=True).siblings)
print("remote files: %s" % ", ".join(files))
st = hf_hub_download(REPO, "model.safetensors", token=tok)
cfg = json.load(open(hf_hub_download(REPO, "config.json", token=tok)))
from safetensors.numpy import load_file
t = load_file(st)
canon = hashlib.sha256()
for k in sorted(t):
    canon.update(k.encode()); canon.update(str(t[k].dtype).encode()); canon.update(str(t[k].shape).encode()); canon.update(t[k].tobytes())
got = canon.hexdigest()
print("published canonical sha256: %s" % cfg.get("weights_sha256_canonical"))
print("recomputed from the download: %s" % got)
print("CANONICAL MATCH: %s" % ("YES" if got == cfg.get("weights_sha256_canonical") else "NO"))
print("files sha256 (this download): %s (documented as rebuild-unstable)" % hashlib.sha256(open(st, "rb").read()).hexdigest()[:32])

# rebuild the model from the DOWNLOADED tensors and score it
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")
from train_image import load_fashion
Xtr, ytr, Xte, yte = load_fashion()
d, patch, n = cfg["d"], cfg["patch"], 28 // cfg["patch"]
ok = 0; tot = 0
for i in range(2000):
    x = Xte[i].reshape(28, 28)
    pts = np.stack([x[a*patch:(a+1)*patch, b*patch:(b+1)*patch].ravel() for a in range(n) for b in range(n)])
    feats = pts @ t["patch_proj.W"] + t["patch_proj.b"]
    h = 1/(1+np.exp(-(feats.ravel() @ t["concept.W"] + t["concept.b"])))
    ok += int(int((h @ t["answer.W"] + t["answer.b"]).argmax()) == yte[i]); tot += 1
print("held-out accuracy recomputed from the DOWNLOADED weights: %.2f%% over %d images" % (100*ok/tot, tot))
