#!/usr/bin/env python3
"""export_safetensors.py - convert a GlassNet .pt checkpoint to .safetensors + config.json.

WHY: a .pt file is a pickle. The Hugging Face hub flags pickles as unsafe, it cannot read the
tensor shapes, and the model page shows nothing useful. safetensors is a JSON header + raw
tensor bytes: the hub reads every shape/dtype, shows the model info, and loading it cannot run
code. Sizes/params are identical (100,357,640 params, fp32 -> 401,459,333 bytes of tensor data).

Usage:
  python lens/scripts/export_safetensors.py \
      [src.pt] [out.safetensors] [size]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from glassnet_ctx import CONFIGS  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "lens/hf-ship/glassnet-100m-chat.pt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "lens/hf-ship/glassnet-100m-chat.safetensors"
SIZE = sys.argv[3] if len(sys.argv) > 3 else "100M"
TOPK = os.environ.get("GLASSNET_TOPK", "2048")


def main():
    ck = torch.load(SRC, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    cfg = dict(CONFIGS[SIZE])
    tensors = {}
    n_params = 0
    for k, v in sd.items():
        # .clone(): the tied head.weight shares storage with emb.weight; safetensors refuses
        # shared tensors, so we store a private copy (17 MB duplicate) and keep them identical.
        t = v.detach().to("cpu").contiguous().clone()
        if t.dtype == torch.bfloat16:
            raise SystemExit("law violation: bfloat16 tensor %s" % k)
        tensors[k] = t
        n_params += t.numel()
    meta = {
        "format": "glassnet_ctx_v1",
        "size": SIZE,
        "vocab": "5656",
        "d": str(cfg["d"]),
        "n_layers": str(cfg["n_layers"]),
        "n_local": str(cfg["n_local"]),
        "f": str(cfg["f"]),
        "k": str(TOPK),
        "n_params": str(n_params),
        "step": str(ck.get("step", "")),
        "best_val": str(ck.get("best_val", "")),
        "context_bytes_per_token": "1024",
        "license": "agpl-3.0",
    }
    save_file(tensors, OUT, metadata=meta)
    out_params = sum(1 for _ in tensors)
    print("wrote %s | %d tensors | %d params | %.1f MB"
          % (OUT, out_params, n_params, os.path.getsize(OUT) / 1048576))

    cfg_out = {
        "architectures": ["GlassNetCtx"],
        "model_type": "glassnet_ctx",
        "vocab_size": 5656,
        "size": SIZE,
        "d": cfg["d"],
        "n_layers": cfg["n_layers"],
        "n_local": cfg["n_local"],
        "f": cfg["f"],
        "k": int(TOPK),
        "context_bytes_per_token": 1024,
        "n_params": n_params,
        "load_with": "glassnet_chat.py (this repo) - not transformers: custom from-scratch architecture",
        "quickstart": "GLASSNET_TOPK=2048 python glassnet_chat.py --ckpt glassnet-100m-chat.safetensors --size 100M --temp 0 --xray",
        "license": "agpl-3.0",
        "step": ck.get("step"),
        "best_val": ck.get("best_val"),
    }
    cpath = os.path.join(os.path.dirname(OUT), "config.json")
    with open(cpath, "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2)
    print("wrote %s" % cpath)


if __name__ == "__main__":
    main()
