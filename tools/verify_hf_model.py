"""Read the published model back from the Hub and verify it, rather than trusting an upload call."""
import os, sys, json
from huggingface_hub import HfApi, hf_hub_download
repo = sys.argv[1] if len(sys.argv) > 1 else "blueprint-ai-hq-main/glassnet-scan-r9-recurrent"
tok = None
for line in open(os.path.expanduser("~/.config/glassnet/keys.env")):
    if line.startswith("HF_TOKEN="):
        tok = line.split("=", 1)[1].strip()
api = HfApi(token=tok)
files = api.list_repo_files(repo, repo_type="model")
print("REMOTE FILES: %s" % ", ".join(files))
info = api.model_info(repo, files_metadata=True)
for f in info.siblings:
    print("   %-22s %s bytes" % (f.rfilename, f.size))
readme = hf_hub_download(repo, "README.md", repo_type="model", token=tok)
txt = open(readme).read()
print()
print("PUBLISHED CARD, first lines:")
for l in txt.strip().splitlines()[:14]:
    print("   " + l)
bad = [w for w in ("/run/media", "/home/", "GlassNet", "Yahya") if w.lower() in txt.lower()]
print()
print("LEAK CHECK on the published card: %s" % ("CLEAN" if not bad else "FOUND %s" % bad))
cfg = json.load(open(hf_hub_download(repo, "config.json", repo_type="model", token=tok)))
print("CONFIG: params %d, context %d, tensors %d" % (cfg["params"], cfg["context_window"], len(cfg["tensors"])))
