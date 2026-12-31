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
q = "What is 2 + 2?"
for prompt in ("<user> " + q + "<assistant>", "<user> " + q + "\n<assistant>"):
    ids = tok.encode(prompt, add_bos=False)
    gens, ends = R.sample_rows(m, ids, 1, 16, 0.0, greedy=True)
    print("sample_rows %r -> %r" % (prompt, tok.decode(gens[0])))
s = GlassNetStream(m, capacity=100000, gpu_keep=256000)
ids = tok.encode("<user> " + q + "\n<assistant>", add_bos=False)
gen, xrs, rep = s.answer(ids, max_new=16, temperature=0.0)
print("stream -> %r" % tok.decode(gen))
