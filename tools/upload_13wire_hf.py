
import hashlib, json, os, sys
from huggingface_hub import HfApi
ROOT = os.environ["PROJ"]
REPO = "blueprint-ai-hq-main/glassnet-readable-13wire"
tok = ""
for line in open(os.path.expanduser("~/.config/glassnet/keys.env")):
    if line.strip().startswith("HF_TOKEN="):
        tok = line.split("=", 1)[1].strip()
if not tok:
    raise SystemExit("no HF token")
api = HfApi(token=tok)
stage = os.path.join(ROOT, "app", "hf_upload_13")
os.makedirs(stage, exist_ok=True)
src = os.path.join(ROOT, "models/readable_text_13wire_mass90.npz")
dst = os.path.join(stage, "readable_text_13wire_mass90.npz")
open(dst, "wb").write(open(src, "rb").read())
open(os.path.join(stage, "README.md"), "wb").write(open(os.path.join(ROOT, "app/hf_card_13wire.md"), "rb").read())
sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
print("local sha256", sha)
api.create_repo(repo_id=REPO, repo_type="model", exist_ok=True, private=False)
api.upload_folder(folder_path=stage, repo_id=REPO, repo_type="model",
                  commit_message="13-wire trimmed readable text model: masked 0.5584 on 1500 windows, median 13 wires per word, 2,558,714 params")
files = sorted(api.list_repo_files(repo_id=REPO, repo_type="model"))
print("repo files:", files)
info = api.model_info(REPO, files_metadata=True)
for sib in info.siblings:
    if sib.rfilename.endswith(".npz"):
        print("remote size", sib.rfilename, sib.size, "(local", os.path.getsize(dst), ")")
print("URL: https://huggingface.co/" + REPO)
