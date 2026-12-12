#!/usr/bin/env python3
"""data_chat.py - multi-turn chat corpus for the 4-size GlassNet chat models.
Datasets (Apache 2.0, verified on the HF card 2026-12-13):
  - HuggingFaceTB/smoltalk : everyday-conversations (2,379 convs) + smol-magpie-ultra (slice)
  - Format: explicit <user>/<assistant> role tokens, multi-turn look-back quizzes injected so the
    models learn to QUERY their history instead of just finishing the user's words.
No scraping, no paid APIs. Corpus stays inside GlassNet/data/chat/.
"""
import json
import os
import random
import re
import sys

from huggingface_hub import hf_hub_download
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(os.path.abspath(__file__))
CHAT = os.path.join(PROJ, "data", "chat")
LOOKBACK = ["Wait, what did you call that earlier?", "What was the first thing you said?",
            "Explain what you just meant in another way.", "Hold on, what is it called for that one you mentioned earlier?",
            "What did you say before about {x}?", "What was your earlier point about {x}?"]


def dl(repo, fname):
    os.makedirs(CHAT, exist_ok=True)
    p = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset",
                        cache_dir=os.path.join(CHAT, "hf-cache"))
    return p


def convs_everyday():
    p = dl("HuggingFaceTB/smoltalk", "data/everyday-conversations/train-00000-of-00001.parquet")
    df = pd.read_parquet(p)
    out = []
    for _, r in df.iterrows():
        msgs = r["messages"]
        out.append([(m["role"], m["content"]) for m in msgs if m["role"] in ("user", "assistant")])
    return out


def convs_magpie(n_files=2):
    p = dl("HuggingFaceTB/smoltalk", "data/smol-magpie-ultra/train-00000-of-00006.parquet")
    df = pd.read_parquet(p)
    out = []
    for _, r in df.iterrows():
        msgs = r["messages"]
        c = [(m["role"], m["content"]) for m in msgs if m["role"] in ("user", "assistant")]
        if len(c) >= 4:
            out.append(c)
    return out


def looks_back(convs, frac=0.25, seed=5):
    """Inject multi-turn look-back quizzes grounded in the conversation's own earlier text:
    user asks about an earlier phrase; the TARGET is the real earlier assistant sentence."""
    rng = random.Random(seed)
    out = []
    for c in convs:
        new = list(c)
        aids = [(i, t) for i, (r, t) in enumerate(c) if r == "assistant" and 30 < len(t) < 400]
        if aids and rng.random() < frac and len(c) >= 3:
            i, t = aids[rng.randrange(len(aids))]
            x = re.findall(r"[A-Za-z]{4,}", t)
            x = x[0] if x else "that"
            q = rng.choice(LOOKBACK).format(x=x)
            new = list(c[:i]) + [("user", q), ("assistant", t.strip())]
        out.append(new)
    return out


def fmt(c):
    s = []
    for role, t in c:
        s.append("<%s> %s" % (role, " ".join(str(t).split())))
    return "\n".join(s)


def main():
    os.makedirs(CHAT, exist_ok=True)
    ev = looks_back(convs_everyday())
    mg = looks_back(convs_magpie())
    rng = random.Random(0)
    rng.shuffle(mg)
    train_txt = "\n<eos>\n".join(fmt(c) for c in ev + mg[:30000])
    test_txt = "\n<eos>\n".join(fmt(c) for c in mg[30000:30200])
    open(os.path.join(CHAT, "train.txt"), "w").write(train_txt)
    open(os.path.join(CHAT, "test.txt"), "w").write(test_txt)
    json.dump({"everyday_convs": len(ev), "magpie_convs": len(mg), "license": "Apache 2.0",
               "source": "HuggingFaceTB/smoltalk (everyday-conversations + smol-magpie-ultra slice)",
               "lookback_frac": 0.25},
              open(os.path.join(CHAT, "meta.json"), "w"), indent=1)
    print("corpus: %d train convs, %d test convs, %.1f MB text"
          % (len(ev) + min(30000, len(mg)), 200, len(train_txt) / 1e6))


if __name__ == "__main__":
    main()
