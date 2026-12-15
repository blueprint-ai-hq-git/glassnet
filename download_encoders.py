#!/usr/bin/env python3
"""download_encoders.py - the ONLY approved downloads (user YES, 2026-12-15):
  1. google/siglip-base-patch16-224   (vision encoder, Apache-2.0, ~0.4 GB)
  2. openai/whisper-tiny              (audio encoder,  Apache-2.0, ~0.15 GB)
Both land INSIDE the project folder (encoders/) per the local-only rule. Script verifies
the license file locally and refuses/stamps honestly if missing."""
import json
import os
import sys

from huggingface_hub import hf_hub_download, snapshot_download

PROJ = os.path.dirname(os.path.abspath(__file__))
TARGETS = [
    ("google/siglip-base-patch16-224", "siglip-b16", {"text_config.json", "preprocessor_config.json"}),
    ("openai/whisper-tiny", "whisper-tiny", set()),
]


def main():
    out = {}
    for repo, local, _ in TARGETS:
        dest = os.path.join(PROJ, "encoders", local)
        os.makedirs(dest, exist_ok=True)
        print("downloading", repo, "->", dest)
        path = snapshot_download(repo_id=repo, local_dir=dest,
                                 allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors",
                                                 "LICENSE*", "README*"])
        lic = None
        for root, _, files in os.walk(dest):
            for f in files:
                if f.lower().startswith("license"):
                    lic = open(os.path.join(root, f), errors="ignore").read()[:400]
        out[repo] = {"path": dest, "files": sorted(os.listdir(dest))[:12], "license_head": lic}
        print(repo, "->", sorted(os.listdir(dest))[:10])
        if lic is None:
            print("WARNING: no LICENSE file in repo - flagging for manual license check")
        else:
            print("license head:", " ".join(lic.split()[:8]))
    json.dump(out, open(os.path.join(PROJ, "encoders", "DOWNLOAD-RECEIPT.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
