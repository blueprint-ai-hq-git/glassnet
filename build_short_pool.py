#!/usr/bin/env python3
"""build_short_pool.py - build the SHORT-answer chat pool (2026-12-26).

Why: the 100M chat SFT model loops and never stops. Cause: every chat row in the
200M pool has a LONG answer (median 1612 tokens), so <eos> is ~0% of the loss and
the model never learned to give a short answer + stop.

This pool is SHORT on purpose (answer <= 64 tokens, always ends with <eos>):
  - csqa    (CommonsenseQA, MIT)              short multiple-choice answers
  - gsm8k   (GSM8K, MIT)                      short final number
  - synth   (our own math_gen, MIT)           short arithmetic answers
  - facts   (our own hand-written, MIT)       short factual answers (capitals etc.)
  - smalltalk (our own, MIT)                  short greetings

Row format matches the trained chat pool exactly: '<user> Q\\n<assistant> A<eos>'
User 12-year-old warning: this file only builds data, it trains nothing.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from math_gen import gen_mixed

OUT = "data/pool_short/chat_short.jsonl"
MAX_ANS_TOK = 64

FACTS = {
    "What is the capital of France?": "Paris",
    "What is the capital of Italy?": "Rome",
    "What is the capital of Spain?": "Madrid",
    "What is the capital of Germany?": "Berlin",
    "What is the capital of Japan?": "Tokyo",
    "What is the capital of India?": "New Delhi",
    "What is the capital of Russia?": "Moscow",
    "What is the capital of China?": "Beijing",
    "What is the capital of the United Kingdom?": "London",
    "What is the capital of the United States?": "Washington, D.C.",
    "What is the capital of Canada?": "Ottawa",
    "What is the capital of Australia?": "Canberra",
    "What is the capital of Brazil?": "Brasilia",
    "What is the capital of Egypt?": "Cairo",
    "What is the capital of Turkey?": "Ankara",
    "What is the capital of Pakistan?": "Islamabad",
    "What is the capital of Bangladesh?": "Dhaka",
    "What is the capital of Nepal?": "Kathmandu",
    "What is the capital of Sri Lanka?": "Sri Jayawardenepura Kotte",
    "What is the capital of Greece?": "Athens",
    "How many days are in a week?": "Seven.",
    "How many days are in a year?": "365 days (366 in a leap year).",
    "How many hours are in a day?": "24 hours.",
    "How many minutes are in an hour?": "60 minutes.",
    "How many seconds are in a minute?": "60 seconds.",
    "How many months are in a year?": "12 months.",
    "How many continents are there on Earth?": "Seven.",
    "How many colours are in a rainbow?": "Seven.",
    "What is the largest planet in our solar system?": "Jupiter.",
    "What is the closest planet to the Sun?": "Mercury.",
    "What is the chemical symbol for water?": "H2O.",
    "What is the chemical symbol for gold?": "Au.",
    "What gas do humans need to breathe?": "Oxygen.",
    "How many legs does a spider have?": "Eight.",
    "What is the largest ocean on Earth?": "The Pacific Ocean.",
    "What is the tallest mountain on Earth?": "Mount Everest.",
    "What is the boiling point of water in Celsius?": "100 degrees Celsius.",
    "What is the freezing point of water in Celsius?": "0 degrees Celsius.",
    "What language is spoken in France?": "French.",
    "What language is spoken in Brazil?": "Portuguese.",
    "Who wrote Romeo and Juliet?": "William Shakespeare.",
    "What do bees make?": "Honey.",
    "What is the square root of 16?": "4.",
    "What is the square root of 64?": "8.",
    "What is 10 percent of 200?": "20.",
    "What is half of 50?": "25.",
    "What comes after Tuesday?": "Wednesday.",
    "What comes before Monday?": "Sunday.",
    "What is the opposite of hot?": "Cold.",
    "What is the opposite of big?": "Small.",
}

SMALLTALK = {
    "Hello": "Hello! How can I help you today?",
    "Hi": "Hi there! What can I do for you?",
    "Hello, how are you?": "I'm doing well, thanks for asking. How can I help you?",
    "Hello, how are you today?": "I'm doing well, thank you. How can I help you today?",
    "What is your name?": "I am GlassNet, a small language model.",
    "Who are you?": "I am GlassNet, a small language model.",
    "Thank you": "You're welcome!",
    "Thanks": "You're welcome!",
    "Good morning": "Good morning! How can I help you today?",
    "Good night": "Good night! Sleep well.",
    "Bye": "Goodbye! Have a nice day.",
    "Please help me": "Of course. What do you need help with?",
}


def main():
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    rows, dropped = [], 0

    def add(src, lic, q, a):
        nonlocal dropped
        q, a = q.strip(), a.strip()
        if not q or not a:
            dropped += 1
            return
        text = "<user> %s\n<assistant> %s<eos>" % (q, a)
        ids = tok.encode(text, add_bos=False)
        ans_ids = tok.encode(a, add_bos=False)
        if len(ans_ids) > MAX_ANS_TOK:
            dropped += 1
            return
        rows.append({"src": src, "lic": lic, "text": text,
                     "ntok": len(ids), "kind": "generalize",
                     "ans_ntok": len(ans_ids)})

    # 1) hand-written facts + smalltalk (our own, MIT)
    for q, a in FACTS.items():
        add("facts", "MIT (own hand-written)", q, a)
    for q, a in SMALLTALK.items():
        add("smalltalk", "MIT (own hand-written)", q, a)

    # 2) CommonsenseQA (MIT)
    p = "data/csqa/examples.json"
    if os.path.exists(p):
        for r in json.load(open(p, encoding="utf-8")):
            add("csqa", "MIT (CommonsenseQA)", r["q"], r["a"])

    # 3) GSM8K train (MIT): short final number only
    import pyarrow.parquet as pq
    p = "data/gsm8k/train-00000-of-00001.parquet"
    if os.path.exists(p):
        for r in pq.read_table(p).to_pylist():
            a = r["answer"].split("####")[-1].strip()
            add("gsm8k-short", "MIT (GSM8K)", r["question"], a)

    # 4) our own synthetic arithmetic (MIT)
    for e in gen_mixed(4000, seed=777):
        add("synth-math", "MIT (own math_gen)", e["q"], str(e["ans"]))
    rng = np.random.default_rng(4242)
    for _ in range(6000):
        a_, b_ = int(rng.integers(1, 100)), int(rng.integers(1, 100))
        k = int(rng.integers(0, 3))
        if k == 0:
            qq, aa = "%d + %d" % (a_, b_), a_ + b_
        elif k == 1:
            qq, aa = "%d - %d" % (a_ + b_, b_), a_
        else:
            m_ = int(rng.integers(1, 13))
            qq, aa = "%d x %d" % (a_, m_), a_ * m_
        add("synth-math", "MIT (own generator)", qq, str(aa))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    c = Counter(r["src"] for r in rows)
    ans = np.array([r["ans_ntok"] for r in rows])
    ntok = np.array([r["ntok"] for r in rows])
    print("rows=%d dropped=%d" % (len(rows), dropped))
    print("per src:", dict(c))
    print("answer tokens: median %.1f p90 %.1f max %d"
          % (np.median(ans), np.percentile(ans, 90), ans.max()))
    print("row tokens: median %.1f p90 %.1f max %d"
          % (np.median(ntok), np.percentile(ntok, 90), ntok.max()))
    json.dump({"rows": len(rows), "per_src": dict(c),
               "max_ans_tok": MAX_ANS_TOK,
               "ans_tok_median": float(np.median(ans))},
              open(os.path.join(os.path.dirname(OUT), "meta.json"), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
