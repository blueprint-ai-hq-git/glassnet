
import os
from huggingface_hub import HfApi
ROOT = os.environ["PROJ"]
tok = ""
kf = os.environ.get("HF_KEYS_FILE")
if kf and os.path.exists(os.path.expanduser(kf)):
    for line in open(os.path.expanduser(kf)):
        if line.strip().startswith("HF_TOKEN="):
            tok = line.split("=", 1)[1].strip()
if not tok:
    raise SystemExit("set HF_KEYS_FILE to a file containing HF_TOKEN=")
api = HfApi(token=tok)
api.upload_file(path_or_fileobj=os.path.join(ROOT, "app/hf_card_13wire.md"),
                path_in_repo="README.md", repo_id="blueprint-ai-hq-main/glassnet-readable-13wire",
                repo_type="model", commit_message="card: add the measured misleading-activation caveat (18.1% of loud concepts say nothing in this trimmed file, 0.48% in the dense arm)")
info = api.model_info("blueprint-ai-hq-main/glassnet-readable-13wire", files_metadata=True)
for s in info.siblings:
    print(s.rfilename, s.size)
