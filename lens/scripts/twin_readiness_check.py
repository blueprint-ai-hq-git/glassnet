#!/usr/bin/env python3
"""twin_readiness_check.py - pre-flight check that the queued PLAIN CONTROL TWIN
(run_twin.sh) really builds PlainFFN instead of GlassLayer, without touching VRAM.

Builds GlassNetCtx(5656, "100M") twice on meta/CPU-style construction:
  GLASSNET_PLAIN_FFN unset -> GlassLayer (glass arm)
  GLASSNET_PLAIN_FFN=1     -> PlainFFN   (twin arm)
and prints the ffn class name + total parameter count for each, plus whether
the twin's fresh-init load path is identical to the glass reference
(lens/runs/GLASSNET-CTX-100M.pt must be absent, else the twin would load
GlassLayer weights into a PlainFFN model).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402


def build(plain: bool):
    if plain:
        os.environ["GLASSNET_PLAIN_FFN"] = "1"
    else:
        os.environ.pop("GLASSNET_PLAIN_FFN", None)
    import glassnet_ctx  # noqa
    torch.manual_seed(0)
    m = glassnet_ctx.GlassNetCtx(5656, "100M")
    ffn_cls = type(m.blocks[0].ffn).__name__ if hasattr(m, "blocks") else "?"
    params = sum(p.numel() for p in m.parameters())
    return m, ffn_cls, params


def ffn_names(m):
    names = set()
    for mod in m.modules():
        names.add(type(mod).__name__)
    return sorted(names)


def main():
    g, g_cls, g_p = build(plain=False)
    t, t_cls, t_p = build(plain=True)
    out = {
        "glass": {"ffn_class": g_cls, "params": g_p,
                  "has_PlainFFN": "PlainFFN" in ffn_names(g)},
        "twin": {"ffn_class": t_cls, "params": t_p,
                 "has_PlainFFN": "PlainFFN" in ffn_names(t)},
        "params_delta": t_p - g_p,
        "twin_base_ckpt_present": os.path.exists("lens/runs/GLASSNET-CTX-100M.pt"),
        "twin_base_ckpt_path": "lens/runs/GLASSNET-CTX-100M.pt",
    }
    # the twin must differ ONLY in the FFN class
    ok = (out["glass"]["ffn_class"] != "PlainFFN" and not out["glass"]["has_PlainFFN"]
          and out["twin"]["ffn_class"] == "PlainFFN" and out["twin"]["has_PlainFFN"]
          and out["twin_base_ckpt_present"] is False)
    out["READY"] = bool(ok)
    json.dump(out, open("lens/runs/TWIN-READINESS.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("TWIN READY" if ok else "TWIN NOT READY")


if __name__ == "__main__":
    main()
