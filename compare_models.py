#!/usr/bin/env python3
"""compare_models.py - honest side-by-side: OUR 100M dense vs a REGULAR model
(Qwen2.5-0.5B-Instruct, 494M params, standard transformer, frozen teacher used
inference-only). Same questions, same greedy settings, same GSM8K test problems.
Reports both sides verbatim - no cherry-picking, no hand-picked favorites."""
import json
import os
import re
import sys
import time

import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx

TEACHER = "Qwen/Qwen2.5-0.5B-Instruct"
OURS = os.environ.get("CMP_OURS", os.path.join(RUNS, "roll-POOL-100M/best.pt"))
OUT = os.path.join(RUNS, "compare-report.json")

QS = [
    "<user> hi, how are you today?<assistant>",
    "<user> What is the capital of France?<assistant>",
    "<user> What is 12 + 7?<assistant>",
    "<user> Tell me something about dogs.<assistant>",
    "<user> Explain what gravity is in one sentence.<assistant>",
    "<user> If I have 3 apples and buy 5 more, how many do I have?<assistant>",
]


def ours_greedy(m, tok, prompt, n=64):
    x = torch.tensor(tok.encode(prompt, add_bos=False), device=DEV).unsqueeze(0)
    gen = []
    for _ in range(n):
        with torch.no_grad():
            lg = m.forward_train(x)[0]
        nt = int(lg[0, -1].float().argmax())
        if nt == 2:
            break
        gen.append(nt)
        x = torch.cat([x, torch.tensor([[nt]], device=DEV)], 1)
    return tok.decode(gen)


def qwen_greedy(qm, qtok, prompt, n=64):
    text = prompt.replace("<user> ", "").split("<assistant>")[0]
    msgs = [{"role": "user", "content": text}]
    r = qtok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                 return_dict=True)
    ids = r["input_ids"]                        # transformers v5: BatchEncoding dict
    if isinstance(ids, torch.Tensor):
        ids = (ids.unsqueeze(0) if ids.ndim == 1 else ids).to(qm.device)
    else:
        ids = torch.tensor([list(ids)], dtype=torch.long).to(qm.device)
    with torch.no_grad():
        out = qm.generate(ids, max_new_tokens=n, do_sample=False,
                          pad_token_id=qtok.eos_token_id)
    return qtok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def last_num(text):
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1].replace(",", "") if m else None


def gold_num(ans):
    mm = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return mm.group(1).replace(",", "") if mm else None


def main():
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(OURS, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, os.environ.get("CMP_SIZE", "100M"))
    m.load_state_dict(ck["state_dict"])
    m = m.to(DEV).eval()
    ck_step = ck.get("step")
    del ck
    from transformers import AutoModelForCausalLM, AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(TEACHER)
    qm = AutoModelForCausalLM.from_pretrained(TEACHER).to(DEV).eval()

    rep = {"ours": OURS, "ours_step": ck_step, "regular": TEACHER,
           "questions": [], "gsm8k_test": {}}
    for p in QS:
        q = p.replace("<user> ", "").split("<assistant>")[0]
        a_ours = ours_greedy(m, tok, p)
        a_qwen = qwen_greedy(qm, qtok, p)
        rep["questions"].append({"q": q, "ours": a_ours[:300], "regular": a_qwen[:300]})
        print("Q: %s\n  ours:    %r\n  regular: %r\n" % (q, a_ours[:160], a_qwen[:160]), flush=True)

    # GSM8K test: same 32 problems, greedy, both sides
    test = [{"q": r["question"], "gold": gold_num(r["answer"])}
            for r in pq.read_table("data/gsm8k/test-00000-of-00001.parquet").to_pylist()]
    test = [r for r in test if r["gold"]][:32]
    ok_o = ok_q = 0
    t0 = time.time()
    for r in test:
        p = "<user> " + r["q"] + "<assistant>"
        if last_num(ours_greedy(m, tok, p)) == r["gold"]:
            ok_o += 1
        if last_num(qwen_greedy(qm, qtok, p, 128)) == r["gold"]:
            ok_q += 1
    rep["gsm8k_test"] = {"n": len(test), "ours": ok_o, "regular": ok_q,
                         "ours_rate": ok_o / len(test), "regular_rate": ok_q / len(test),
                         "seconds": round(time.time() - t0, 1)}
    print("GSM8K test (32, greedy): ours %d/%d (%.3f) | regular %d/%d (%.3f)  [%.0fs]"
          % (ok_o, len(test), ok_o / len(test), ok_q, len(test), ok_q / len(test),
             time.time() - t0), flush=True)
    json.dump(rep, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
