#!/usr/bin/env python3
"""Upload the readable 2.5M model to Hugging Face with a card that states its flaws as well as its strengths.

WHY THIS EXISTS: the public posts link to the Hugging Face organisation, but the only model there was an older recurrent
experiment, so the link did not back the claim being made. This uploads the actual three seeds of the 42-concept model
measured at 63.42 +/-0.36.

The token is read from ~/.config/glassnet/keys.env and is never printed, logged or written into the repository.
"""
import hashlib, json, os, sys
from huggingface_hub import HfApi

ROOT = os.environ.get("GLASSNET_PRIVATE_ROOT") or "/run/media/yahya/HARD DISK 4/GlassNet"
REPO = "blueprint-ai-hq-main/glassnet-readable-2m"


def token():
    for line in open(os.path.expanduser("~/.config/glassnet/keys.env")):
        if line.strip().startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("HF_TOKEN not found")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    api = HfApi(token=token())
    api.create_repo(repo_id=REPO, repo_type="model", exist_ok=True, private=False)
    stage = os.path.join(ROOT, "app", "hf_upload")
    os.makedirs(stage, exist_ok=True)
    files = {}
    for s in (0, 1, 2):
        src = os.path.join(ROOT, "lens", "runs", "chat", "ours30wide_s%d_best.npz" % s)
        dst = os.path.join(stage, "model_s%d.npz" % s)
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            fo.write(fi.read())
        files["model_s%d.npz" % s] = sha(dst)
    with open(os.path.join(stage, "README.md"), "wb") as fo:
        fo.write(open(os.path.join(ROOT, "app", "hf_model_card.md"), "rb").read())
    files["README.md"] = sha(os.path.join(stage, "README.md"))
    print("uploading %d files to %s" % (len(files), REPO))
    api.upload_folder(folder_path=stage, repo_id=REPO, repo_type="model",
                      commit_message="42-concept readable model, three seeds, 63.42 +/-0.36 held-out, 2,558,714 params")
    info = api.list_repo_files(repo_id=REPO, repo_type="model")
    print("files now on the hub:", info)
    local = {f: sha(os.path.join(stage, f)) for f in files}
    json.dump({"repo": REPO, "files": local, "on_hub": info}, open(os.path.join(ROOT, "lens", "runs", "chat", "HF-UPLOAD.json"), "w"), indent=1)
    missing = [f for f in local if f not in info]
    print("missing on hub:", missing if missing else "none")
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())
