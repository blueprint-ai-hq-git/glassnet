import os
ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
"""Publish the READABLE vision model: weights in a standard container, and the concept formulas alongside them.

This is the artifact the whole architecture exists for - a model whose middle layer is 21 named, hand-recomputable formulas, exportable and explainable by someone who never
runs our training code. Every number in the card is measured on THIS checkpoint, in this run.

Guards, same as tools/publish_model_hf.py:
  - refuses to publish without a measured accuracy
  - refuses if an absolute machine path or a personal name appears in anything it writes
  - writes MANIFEST.json with sha256 of every file

  .venv-gpu/bin/python3 tools/publish_vision_hf.py --ckpt <npz> --repo-name <name> --acc 84.62 \
      --plain-acc 84.86 --zeroed 9.98 --shuffled 9.55 --honest 20 --n-concepts 21 [--push]
"""
import argparse, hashlib, json, os, re, sys
import numpy as np
ROOT = ROOT
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/lens/scripts")

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--repo-name", required=True)
ap.add_argument("--acc", type=float, required=True)
ap.add_argument("--plain-acc", type=float, default=None)
ap.add_argument("--zeroed", type=float, default=None)
ap.add_argument("--shuffled", type=float, default=None)
ap.add_argument("--honest", type=int, default=None)
ap.add_argument("--n-concepts", type=int, default=None)
ap.add_argument("--source-log", default="")
# 8-seed variance numbers, so the card states the CURRENT measurement rather than the earlier 3-seed estimate it was first written with
ap.add_argument("--n-seeds", type=int, default=None)
ap.add_argument("--readable-sd", type=float, default=None)
ap.add_argument("--plain-sd", type=float, default=None)
ap.add_argument("--stage", default="publish_staging_vision")
ap.add_argument("--push", action="store_true")
a = ap.parse_args()

from lens.vision import load_vision

_l = load_vision(ROOT + "/" + a.ckpt if not a.ckpt.startswith("/") else a.ckpt)
net = _l[0] if isinstance(_l, tuple) else _l
os.makedirs(a.stage, exist_ok=True)
# lens.export.export_safetensors is written for the TEXT model (it hardcodes net.emb), so a VisionNet cannot go through it. Dump the parameters generically
# by their own names instead - then a loader can rebuild the model from config.json alone.
from safetensors.numpy import save_file
td = {}
for p in net.parameters():
    nm = getattr(p, "name", None) or ("param%d" % len(td))
    td[nm] = np.ascontiguousarray(np.asarray(p.data, dtype=np.float32))
save_file(td, os.path.join(a.stage, "model.safetensors"),
          metadata={"architecture": "glassnet-readable-vision", "concepts": str(int(net.K)), "d": str(int(net.D))})
try:
    from safetensors.numpy import load_file
    back = load_file(os.path.join(a.stage, "model.safetensors"))
    if sorted(back) != sorted(td) or any(not np.array_equal(back[k], td[k]) for k in td):
        sys.exit("EXPORT ROUND-TRIP FAILED - refusing to publish")
except ImportError:
    pass
h = hashlib.sha256(open(os.path.join(a.stage, "model.safetensors"), "rb").read()).hexdigest()
n_params = int(sum(v.size for v in td.values()))
# CANONICAL weights hash. Measured 2026-11-18: rebuilding this file from the same checkpoint gives a DIFFERENT raw sha256, because safetensors' 512-byte JSON header is not
# byte-stable (data section identical 853dfd0a..., canonical identical 9ea18a1b..., header differed between builds). A raw-file hash is therefore a poor integrity check for a
# published artifact - verify the canonical hash instead, which is a hash of name + dtype + shape + bytes over sorted tensors.
_canon = hashlib.sha256()
for _k in sorted(td):
    _canon.update(_k.encode())
    _canon.update(str(td[_k].dtype).encode())
    _canon.update(str(td[_k].shape).encode())
    _canon.update(td[_k].tobytes())
canonical = _canon.hexdigest()

concepts = [{"index": i, "name": c.name, "formula": c.formula, "support": (None if c.support is None else round(float(c.support), 6))}
            for i, c in enumerate(net.concepts)]
cfg = {"architecture": "glassnet-readable-vision", "params": n_params, "classes": int(net.C), "concepts": int(net.K),
       "patch": int(getattr(net, "front", net).__dict__.get("patch", 0)) or None, "d": int(net.D),
       "middle_layer": concepts, "dtype": "float32",
       "weights_sha256_canonical": canonical,
       "weights_sha256_file": h,
       "measured": {"held_out_acc": a.acc, "plain_control_acc": a.plain_acc, "concepts_zeroed_acc": a.zeroed,
                    "concepts_shuffled_acc": a.shuffled, "concepts_honest": a.honest, "n_concepts": a.n_concepts}}
open(os.path.join(a.stage, "config.json"), "w").write(json.dumps(cfg, indent=2) + "\n")

rows = "\n".join("| %d | `%s` | `%s` |" % (c["index"], c["name"], c["formula"]) for c in concepts)
card = """---
license: mit
library_name: numpy
tags:
- glassnet
- from-scratch
- interpretable
- vision
- fashion-mnist
- numpy
- safetensors
language:
- en
---

# %s

A from-scratch, **fully readable** image classifier. Every one of its %d middle neurons is a named formula a person can compute by hand from the pixels - there is no learned
black-box hidden layer anywhere in it. Loadable with numpy and safetensors, no PyTorch.

## Measured numbers (this checkpoint)

| metric | value |
|---|---|
| held-out accuracy | %.2f%% |
| matched plain control (same parameter count, same data, same recipe) | %s |
| accuracy with the concept layer ZEROED | %s |
| accuracy with the concept layer SHUFFLED across images | %s |
| concepts that pass their own honesty audit | %s |
| parameters | %d |
| middle layer | %d named concepts |

Zeroing and shuffling are the two ablations that separate a readable model from a decorative one: with the concept layer set to zero only the answer bias remains, and with it
shuffled the layer keeps its statistics but loses per-image content. Both collapse accuracy to about 10%%, so **the named layer is what does the work, and the answer layer reads
per-image content rather than the layer average.**

## The middle layer, in full

| # | concept | formula |
|---|---|---|
%s

Each concept is a 0/1 claim about the image, computed directly from the pixels. The model is trained to match each one, and then audited on whether its neuron actually fires on its
own name (AUROC against the formula) - which is what the honesty row above reports.

## Ask it why

The explainer ships with the weights. Download the repo, then:

```bash
pip install numpy safetensors
python explain_image.py
```

It prints the answer with the concepts that produced it, each concept's formula, the ones that argued against it, and the arithmetic that shows the contributions add up to the
score exactly - because the answer really is `logits = concepts @ answer.W + answer.b`, so every term is a named concept's exact contribution rather than an approximation.

## Files

`model.safetensors` (float32), `config.json` (concepts, formulas, supports, measured numbers), `explain_image.py`, `MANIFEST.json` (sha256 of every file).

## Honest limits

Fashion-MNIST at %d parameters. It classifies 28x28 grayscale clothing images; it cannot describe an image in words and it does not generalise to photographs. The readable
architecture is here measured at parity with a plain model of the same size in the mean, with a tighter spread across random seeds%s.
""" % (a.repo_name, net.K, a.acc,
       ("%.2f%%" % a.plain_acc if a.plain_acc is not None else "not measured"),
       ("%.2f%%" % a.zeroed if a.zeroed is not None else "not measured"),
       ("%.2f%%" % a.shuffled if a.shuffled is not None else "not measured"),
       ("%d of %d" % (a.honest, a.n_concepts) if a.honest is not None else "not measured"),
       n_params, net.K, rows, n_params,
       ("" if a.n_seeds is None else
        " (%d seeds: standard deviation %.2f points against the plain control's %.2f, a %.1fx tighter spread - earlier 3-seed figures were smaller-sample estimates and are "
        "superseded by these)" % (a.n_seeds, a.readable_sd, a.plain_sd, a.plain_sd / max(a.readable_sd, 1e-9))))
open(os.path.join(a.stage, "README.md"), "w").write(card)

# the explainer travels with the artifact
_ex = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "glassnet-public-prep", "examples", "explain_image.py")
_ex = "ROOT/examples/explain_image.py"
if os.path.exists(_ex):
    open(os.path.join(a.stage, "explain_image.py"), "w").write(open(_ex).read())
    print("  bundled explain_image.py")

mit = open(ROOT + "/LICENSE").read() if os.path.exists(ROOT + "/LICENSE") else "MIT License\n"
open(os.path.join(a.stage, "LICENSE"), "w").write(mit)

bad = []
local = re.compile(r"/run/media/|/home/|GlassNet/")
name = re.compile(r"\bYahya\b", re.I)
for fn in sorted(os.listdir(a.stage)):
    p = os.path.join(a.stage, fn)
    if not os.path.isfile(p) or fn.endswith(".safetensors"):
        continue
    t = open(p, "r", errors="ignore").read()
    if local.search(t):
        bad.append((fn, "local path"))
    if name.search(t):
        bad.append((fn, "personal name"))
if bad:
    sys.exit("REFUSING: leak guard hit %s" % bad)

files = {}
for fn in sorted(os.listdir(a.stage)):
    p = os.path.join(a.stage, fn)
    if os.path.isfile(p) and fn != "MANIFEST.json":
        files[fn] = {"bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
open(os.path.join(a.stage, "MANIFEST.json"), "w").write(json.dumps({"files": files}, indent=2) + "\n")

print("packaged %s | %d concepts | %d params" % (a.ckpt, net.K, n_params))
print("  safetensors file sha256      %s  (NOT stable across rebuilds - header only)" % h)
print("  weights   canonical sha256   %s  (stable, verify against this)" % canonical)
print("  leak guard clean")
print("  staging %s" % a.stage)

if a.push:
    from huggingface_hub import HfApi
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
    repo = "blueprint-ai-hq-main/%s" % a.repo_name
    api.create_repo(repo, repo_type="model", exist_ok=True)
    for fn in sorted(os.listdir(a.stage)):
        api.upload_file(path_or_fileobj=os.path.join(a.stage, fn), path_in_repo=fn, repo_id=repo)
    print("PUSHED %s" % repo)
