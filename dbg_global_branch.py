import os
import sys

os.environ.setdefault("GLASSNET_TOPK", "2048")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glassnet_ctx as G
from glassnet_ctx import GlassNetCtx, GlassNetStream
from bpe import BPETokenizer
import rl4_dense as R

print("BASE", G.BASE, "WINDOW", G.WINDOW)
tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load("lens/runs/roll-ANSCOVK2048-100M/best.pt", map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, "100M")
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
ids = tok.encode("<user> What is 2 + 2?\n<assistant>", add_bos=False)
x = torch.tensor(ids, device="cuda")

with torch.no_grad():
    # h after local blocks via block calls (BatchCached style)
    h = m.emb(x.unsqueeze(0))
    for li in range(m.n_local):
        h, _ = m.blocks[li](h, 0)
    lat = m.w_lat(m.w_lat_norm(h)).to(torch.float16)          # (1,T,512)
    lat2 = lat[0]                                              # (T,512)

    # global block 2 two ways
    hA = h + m.blocks[2](h, 0, lat, base=G.BASE)[0]
    hB = h + m.blocks[2](h, 0, None, base=G.BASE, bank_get=lambda a, b: lat2[a:b])[0]
    print("block2 diff 3d-vs-bankget", float((hA - hB).abs().max()))
    # full stack both ways
    hA2 = h.clone()
    for li in range(m.n_local, m.n_layers):
        hA2 = hA2 + m.blocks[li](hA2, 0, lat, base=G.BASE)[0]
    hB2 = h.clone()
    for li in range(m.n_local, m.n_layers):
        hB2 = hB2 + m.blocks[li](hB2, 0, None, base=G.BASE, bank_get=lambda a, b: lat2[a:b])[0]
    print("fullstack diff", float((hA2 - hB2).abs().max()))
    print("head A", int(m.head(m.final_norm(hA2))[0][-1].argmax()),
          "head B", int(m.head(m.final_norm(hB2))[0][-1].argmax()))
