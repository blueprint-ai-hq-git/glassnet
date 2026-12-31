import os
import sys

os.environ.setdefault("GLASSNET_TOPK", "2048")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx, GlassNetStream
from bpe import BPETokenizer
import rl4_dense as R

tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load("lens/runs/roll-ANSCOVK2048-100M/best.pt", map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, "100M")
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
ids = tok.encode("<user> What is 2 + 2?\n<assistant>", add_bos=False)

with torch.no_grad():
    bc = R.BatchCached(m, 1)
    lg_bc = bc.prefill(ids)[0].float()

    s = GlassNetStream(m, capacity=100000, gpu_keep=256000)
    x = torch.tensor(ids, device="cuda")
    T = len(ids)
    h = m.emb(x.unsqueeze(0))
    for li in range(m.n_local):
        h = h + s._run_local(li, h, 0, T)
    lat_new = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
    s._write_lat(0, lat_new)
    for li in range(m.n_local, m.n_layers):
        h = h + m.blocks[li](h, 0, None, base=s.ntk_base, bank_get=s._bank)[0]
    lg_st = m.head(m.final_norm(h))[0][-1].float()

print("bc argmax", int(lg_bc.argmax()), tok.decode([int(lg_bc.argmax())]))
print("st argmax", int(lg_st.argmax()), tok.decode([int(lg_st.argmax())]))
print("max abs diff", float((lg_bc - lg_st).abs().max()))

# also compare after local blocks: h from stream vs from BatchCached's prefill internals
with torch.no_grad():
    h_bc = m.emb(torch.tensor(ids, device="cuda").unsqueeze(0))
    for li in range(m.n_local):
        h_bc, _ = m.blocks[li](h_bc, 0)
    h_st = m.emb(x.unsqueeze(0))
    for li in range(m.n_local):
        h_st = h_st + s._run_local(li, h_st, 0, T)
    print("h local max diff", float((h_bc - h_st).abs().max()))
    lat_bc = m.w_lat(m.w_lat_norm(h_bc))
    lat_st = m.w_lat(m.w_lat_norm(h_st))
    print("lat max diff", float((lat_bc.float() - lat_st.float()).abs().max()))
