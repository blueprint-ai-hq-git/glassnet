"""Verify the published chat model from the Hub bytes alone: canonical hash, then recompute its published accuracy."""
import os, sys, json, hashlib
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from safetensors.numpy import load_file

REPO = sys.argv[1] if len(sys.argv) > 1 else "blueprint-ai-hq-main/glassnet-scan-r9-recurrent"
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
print("remote files: %s" % ", ".join(sorted(f.rfilename for f in api.model_info(REPO, files_metadata=True).siblings)))
st = hf_hub_download(REPO, "model.safetensors", token=tok)
cfg = json.load(open(hf_hub_download(REPO, "config.json", token=tok)))
t = load_file(st)
c = hashlib.sha256()
for k in sorted(t):
    c.update(k.encode()); c.update(str(t[k].dtype).encode()); c.update(str(t[k].shape).encode()); c.update(t[k].tobytes())
print("published canonical: %s" % cfg.get("weights_sha256_canonical"))
print("recomputed:          %s" % c.hexdigest())
print("CANONICAL MATCH: %s" % ("YES" if c.hexdigest() == cfg.get("weights_sha256_canonical") else "NO"))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = ROOT + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(W + "/vocab_v12000.json")); UNK = words.index("<unk>")
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
p = {k: t[k].astype(np.float64) for k in t}
H = p["Wh"].shape[0]; CHUNK, SCORE_N = 128, 64
train_hi = len(ids) - 500_000
rr = np.random.default_rng(999); ok = 0; tot = 0
for _ in range(12):
    i = int(rr.integers(train_hi, len(ids) - CHUNK - 2))
    toks = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
    h = np.zeros(H)
    for j in range(CHUNK - 1):
        h = np.tanh(p["emb"][toks[j]] @ p["Wx"] + h @ p["Wh"] + p["b"])
        if j >= CHUNK - SCORE_N:
            s = np.sqrt(np.mean(h ** 2) + 1e-8)
            lg = ((h / s) * p["gain_ro"]) @ p["Wa"] + p["ba"]
            if "Wd" in p:
                lg = lg + np.maximum(p["emb"][toks[j]] @ p["Wd"], 0.0) @ p["emb"].T
            lg = lg.copy(); lg[UNK] = -1e9
            ok += int(int(lg.argmax()) == int(toks[j + 1])); tot += 1
print("held-out accuracy recomputed from the DOWNLOADED weights: %.2f%% over %d scored positions (published 16.27%%)" % (100 * ok / tot, tot))
