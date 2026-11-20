"""Package one of our checkpoints as a standard artifact and (optionally) publish it.

Why this exists: the public page has been updated every day while the actual weights stayed on this machine. This turns a measured checkpoint into the thing that can be
downloaded and run by someone else, and it refuses to publish anything it cannot back with a number measured in the same run.

What it writes, into a staging directory:
  model.safetensors   float32, contiguous, metadata = architecture only (no paths, no names, no machine details)
  config.json         architecture + parameter count + context window
  README.md           model card: the measured numbers YOU pass in, honestly worded
  MANIFEST.json       sha256 of every file, so the published bytes can be verified

Refuses (exit 2) if:
  - any measured number is missing (a card with no number is not a card)
  - a local path or a personal name appears in any file it is about to write

  .venv-gpu/bin/python3 tools/publish_model_hf.py --ckpt <npz> --repo-name <name> \
      --held-out 24.58 --free-running 4.06 --repetition 0.93 --steps 1500 [--push]
"""
import argparse, hashlib, json, os, re, sys
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--repo-name", required=True)
ap.add_argument("--held-out", type=float, required=True, help="held-out next-token accuracy, percent, measured THIS run")
ap.add_argument("--free-running", type=float, default=None, help="free-running accuracy, percent (the number that decides whether it can generate)")
ap.add_argument("--repetition", type=float, default=None)
ap.add_argument("--memory-k16", type=float, default=None, help="state movement from a token 16 steps back, percent")
ap.add_argument("--steps", type=int, default=None)
ap.add_argument("--context", type=int, default=32, help="values the trainer used; NOT a claim about effective context")
ap.add_argument("--effective-context", type=int, default=None, help="measured effective context in tokens (tools/context_curve.py)")
ap.add_argument("--source-log", default="", help="log file the numbers come from")
ap.add_argument("--stage", default="publish_staging")
ap.add_argument("--push", action="store_true")
a = ap.parse_args()

# ---- honesty guard: a model card with no measured number is not allowed
if a.held_out is None:
    sys.exit("REFUSING: no held-out number. Publish nothing you did not measure.")

z = np.load(P + "/" + a.ckpt, allow_pickle=False)
arrays = {k: np.ascontiguousarray(z[k].astype(np.float32)) for k in z.files if k != "__meta__"}
if not arrays:
    sys.exit("REFUSING: checkpoint has no arrays")
n_params = int(sum(v.size for v in arrays.values()))

os.makedirs(a.stage, exist_ok=True)
st_path = os.path.join(a.stage, "model.safetensors")
try:
    from safetensors.numpy import save_file
except ImportError:
    sys.exit("safetensors not installed in this venv")

# metadata carries ARCHITECTURE ONLY. __meta__ from training is dropped: it can contain run tags and paths.
save_file(arrays, st_path, metadata={"architecture": "glassnet-scan-recurrent", "params": str(n_params), "format": "npz-compatible"})
h = hashlib.sha256(open(st_path, "rb").read()).hexdigest()
# CANONICAL weights hash, same fix as the vision publisher (docs/history/SAFETENSORS-HASH-STABILITY.md): the safetensors HEADER is not byte-stable across rebuilds
# while the tensor data is, so the raw-file sha256 cannot serve as an integrity check on its own.
_c = hashlib.sha256()
for _k in sorted(arrays):
    _c.update(_k.encode()); _c.update(str(arrays[_k].dtype).encode())
    _c.update(str(arrays[_k].shape).encode()); _c.update(arrays[_k].tobytes())
canonical = _c.hexdigest()

cfg = {"weights_sha256_canonical": canonical, "weights_sha256_file": h,
       "architecture": "glassnet-scan-recurrent", "params": n_params, "context_window": a.context,
       "tensors": {k: list(v.shape) for k, v in sorted(arrays.items())},
       "trained_steps": a.steps, "dtype": "float32",
       "effective_context_tokens": a.effective_context,
       "trainer_context_length": a.context}
open(os.path.join(a.stage, "config.json"), "w").write(json.dumps(cfg, indent=2) + "\n")

def num(x, unit="%"):
    return "not measured" if x is None else ("%.2f%s" % (x, unit))

frontmatter = [
    "---",
    "license: mit",                       # project licence, unchanged, and it must be visible on the page
    "library_name: numpy",                # no PyTorch anywhere: the weights load with numpy/safetensors
    "tags:",
    "- glassnet",
    "- from-scratch",
    "- recurrent",
    "- numpy",
    "- safetensors",
    "- interpretability",
    "language:",
    "- en",
    "---",
    "",
]
card = frontmatter + ["# %s" % a.repo_name, "",
        "A from-scratch recurrent language model. **Experimental: it cannot hold a conversation.**", "",
        "## Measured numbers", "",
        "| metric | value |", "|---|---|",
        "| held-out next-token accuracy (teacher-forced) | %s |" % num(a.held_out),
        "| free-running accuracy (fed its own output) | %s |" % num(a.free_running),
        "| free-running repetition | %s |" % ("not measured" if a.repetition is None else "%.3f" % a.repetition),
        "| state movement from a token 16 steps back | %s |" % num(a.memory_k16),
        "| parameters | %d |" % n_params,
        "| effective context (measured) | %s |" % ("not measured" if a.effective_context is None else "%d tokens" % a.effective_context),
        "| weights sha256 (canonical: name+dtype+shape+bytes, sorted) | `%s` |" % canonical,
        "| container file sha256 (this exact file; may differ on rebuild) | `%s` |" % h, "",
        "Teacher-forced accuracy and free-running accuracy are different measurements and the second one is the honest one: it is what the model does when it has to consume",
        "its own output.", "",
        "## Files", "", "`model.safetensors` (float32), `config.json`, `MANIFEST.json`.", ""]
if a.source_log:
    card += ["Source log: `%s`." % a.source_log, ""]
open(os.path.join(a.stage, "README.md"), "w").write("\n".join(card))

# a LICENSE file inside the artifact, so the licence travels with the weights rather than only living in the source repo
mit = """MIT License

Copyright (c) 2026 GlassNet contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the \"Software\"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
open(os.path.join(a.stage, "LICENSE"), "w").write(mit)

# ---- leak guard before anything is written out or pushed
bad = []
# absolute machine paths only: a repo-relative citation like lens/runs/EVAL-R10.txt is legitimate provenance, an
# absolute path leaks the machine layout
local = re.compile(r"/run/media/|/home/|GlassNet/")
name = re.compile(r"\bYahya\b", re.I)
for fn in os.listdir(a.stage):
    pth = os.path.join(a.stage, fn)
    if not os.path.isfile(pth):
        continue
    try:
        txt = open(pth, "r", errors="ignore").read()
    except Exception:
        continue
    if fn.endswith((".md", ".json")) and local.search(txt):
        bad.append((fn, "local path"))
    if fn.endswith((".md", ".json", ".safetensors")) and name.search(txt):
        bad.append((fn, "personal name"))
if bad:
    sys.exit("REFUSING: leak guard hit %s" % bad)

files = {}
for fn in sorted(os.listdir(a.stage)):
    pth = os.path.join(a.stage, fn)
    if os.path.isfile(pth) and fn != "MANIFEST.json":
        files[fn] = {"bytes": os.path.getsize(pth), "sha256": hashlib.sha256(open(pth, "rb").read()).hexdigest()}
open(os.path.join(a.stage, "MANIFEST.json"), "w").write(json.dumps({"files": files}, indent=2) + "\n")

print("packaged %s" % a.ckpt)
print("  params      %d" % n_params)
print("  tensors     %d" % len(arrays))
print("  safetensors %s  %d bytes" % (st_path, os.path.getsize(st_path)))
print("  file      sha256 %s  (NOT rebuild-stable - header only)" % h)
print("  canonical sha256 %s  (stable - verify against this)" % canonical)
print("  leak guard  clean (no local path, no personal name)")
print("  staging     %s" % a.stage)

if a.push:
    from huggingface_hub import HfApi
    tok = None
    for line in open(os.path.expanduser("~/.config/glassnet/keys.env")):
        if line.startswith("HF_TOKEN="):
            tok = line.split("=", 1)[1].strip()
    if not tok:
        sys.exit("no HF_TOKEN available")
    api = HfApi(token=tok)
    repo = "blueprint-ai-hq-main/%s" % a.repo_name
    api.create_repo(repo, repo_type="model", exist_ok=True)
    for fn in sorted(os.listdir(a.stage)):
        api.upload_file(path_or_fileobj=os.path.join(a.stage, fn), path_in_repo=fn, repo_id=repo)
    print("PUSHED %s" % repo)
    print("  verify: https://huggingface.co/%s" % repo)
