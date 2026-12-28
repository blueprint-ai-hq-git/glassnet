#!/usr/bin/env python3
"""smoke_train_xray.py - run the exact X-ray block train_pool.py now does at VAL, standalone.

Read-only: proves the new VAL block (probe_all + path snapshot + FFN weight norms + jsonl
write) works on the 100M model and that its output is JSON-serialisable, BEFORE the next
trainer resume hits it.
"""
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx
import xray_live

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load("lens/runs/roll-BIG2-100M/best.pt", map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, "100M")
m.load_state_dict(ck["state_dict"])
m = m.to(dev).eval()

xr = xray_live.probe_all(m, tag="smoke@%d" % int(ck.get("step", 0)))
xr["step"] = int(ck.get("step", 0))
xr["val"] = 3.1878

_q = "<user> What is 2 + 2?<assistant>"
_qids = tok.encode(_q, add_bos=False)
with torch.no_grad():
    _lg, _xr = m.forward_train(torch.tensor(_qids, device=dev).unsqueeze(0), want_xray=True)
_snap = {"question": _q, "top1_id": int(_lg[0, -1].argmax()), "top8_ids_per_layer": {}}
for _li in range(m.n_layers):
    _xx = _xr[_li] or {}
    _snap["top8_ids_per_layer"]["L%d" % _li] = [int(z) for z in (_xx.get("ids") or [])[:8]]
xr["path_snapshot"] = _snap
xr["ffn_w_norm"] = {"L%d" % _li: [round(float(b.ffn.W1.weight.detach().norm()), 2),
                                  round(float(b.ffn.W2.weight.detach().norm()), 2)]
                    for _li, b in enumerate(m.blocks)}

s = json.dumps(xr)
print("json ok, %d bytes" % len(s))
print("keys:", sorted(xr.keys()))
print("active_frac", xr.get("active_frac"), "dead", xr.get("dead_feats"))
print("necessity_drop", xr.get("necessity_drop"), "suff", xr.get("sufficiency_survives"))
print("snapshot top1", xr["path_snapshot"]["top1_id"],
      "L0 ids[:8]", xr["path_snapshot"]["top8_ids_per_layer"]["L0"])
print("ffn_w_norm L0", xr["ffn_w_norm"]["L0"], "L7", xr["ffn_w_norm"]["L7"])
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "xray_live.jsonl")
    open(p, "a").write(json.dumps(xr) + "\n")
    back = json.loads(open(p).read().strip())
print("roundtrip ok:", back["step"] == xr["step"])
