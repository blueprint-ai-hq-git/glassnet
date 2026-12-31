import os
import sys

os.environ.setdefault("GLASSNET_TOPK", "2048")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx, GlassNetStream
from bpe import BPETokenizer

tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load("lens/runs/roll-ANSCOVK2048-100M/best.pt", map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, "100M")
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
QS = ["What is 2 + 2?", "What is the capital of Japan?", "What do bees make?",
      "What colour is the sky?", "Who wrote Romeo and Juliet?", "How many days are in a week?"]

print("--- fresh stream per question ---")
for q in QS:
    s = GlassNetStream(m, capacity=100000, gpu_keep=256000)
    ids = tok.encode("<user> " + q + "\n<assistant>", add_bos=False)
    gen, _, _ = s.answer(ids, max_new=24, temperature=0.0)
    print("%-32s -> %r" % (q, tok.decode(gen).strip()))

print("--- one shared stream (multi-turn) ---")
s = GlassNetStream(m, capacity=100000, gpu_keep=256000)
for i, q in enumerate(QS):
    pre = "\n" if i else ""
    ids = tok.encode(pre + "<user> " + q + "\n<assistant>", add_bos=False)
    gen, _, _ = s.answer(ids, max_new=24, temperature=0.0)
    print("%-32s -> %r" % (q, tok.decode(gen).strip()))
