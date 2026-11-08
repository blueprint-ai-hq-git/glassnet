"""Can it talk? Greedy decoding from a checkpoint on every fixed prompt. No cherry-picking."""
import os, sys, re, json
os.environ.pop("PYTHONPATH", None); os.environ.pop("PYTHONHOME", None)
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import importlib.util
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ce", os.path.join(here, "chat_eval.py"))
ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
from lens import api as L

VOCAB = "data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
words = json.load(open(VOCAB)); stoi = {w:i for i,w in enumerate(words)}; unk = stoi.get("<unk>",0)
def enc(t): return [stoi.get(x, unk) for x in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", t.lower())]

def logits_of(m, ids):
    w = list(ids)[-m.W:]
    w = [0]*(m.W-len(w)) + w
    lg = m.forward(np.asarray([w], dtype=np.int64))
    if hasattr(lg, "data"): lg = lg.data
    lg = np.asarray(lg, dtype=np.float64)
    return lg.reshape(-1)[:m.V]

def greedy(m, prompt, n_new=20, rep=1.15):
    cur, used, out = enc(prompt), {}, []
    for _ in range(n_new):
        z = logits_of(m, cur).copy()
        for tok,c in used.items(): z[tok] -= np.log(rep)*c
        nxt = int(z.argmax()); out.append(words[nxt] if nxt < len(words) else "<unk>")
        used[nxt] = used.get(nxt,0)+1; cur.append(nxt)
    return " ".join(out)

ck = sys.argv[1]
m = L.load(ck, device="cpu")
print(f"checkpoint {ck}: V={m.V} D={m.D} K={m.K} window={m.W} direct={getattr(m,'direct',None)} dmode={getattr(m,'dmode',None)}")
lines = [f"===== {ck} ====="]
for p in ce.PROMPTS:
    q = p.split("\n")[0].replace("Human: ", "")
    lines.append(f"  H: {q}\n  A: {greedy(m, p)}")
txt = "\n".join(lines)
open("lens/runs/TALK-BASELINE.txt","w").write(txt+"\n")
print(txt)
