"""Bench v0: the first task suite this project has ever had.

WHY IT EXISTS
Every number this project has published until now is next-token accuracy on our own held-out split. That cannot answer
"is it better than an average model at this size", because nobody else reports that number on our split. A benchmark is
a set of tasks with checkable answers, so a score means the same thing every time and can be compared.

WHAT MAKES THESE TASKS FAIR TO MEASURE
  * every answer is a SINGLE token that exists in the vocabulary, so scoring is exact and needs no string matching
  * every item is generated from a seed, so the suite is reproducible and nobody can tune to it by hand
  * two prompt formats are scored: RAW, and the CHAT template the model was actually trained with
    (`<|im_start|> user ... <|im_start|> assistant`). The model was trained on that template, so scoring it only on raw
    prompts would measure the format, not the ability.
  * a frequency baseline is included: what you would score by always answering the most common token. Any task where
    the model does not beat that baseline is a task it has not learned at all.

TASKS
  add      "what is 3 + 4 ?"            -> 7
  sub      "what is 9 - 3 ?"            -> 6
  seq      "2 , 4 , 6 , 8 ,"            -> 10      (continue an arithmetic sequence)
  copy     "the secret word is apple . the secret word is" -> apple   (repeat a word held in the window)
  yesno    "is 5 greater than 3 ?"      -> yes
  recall   "the capital of france is"   -> paris   (world knowledge, expected to be near zero)

PREDICTION, recorded before the run: add, sub, seq, copy and yesno will all be near zero because nothing in the training
data ever taught the model to answer a question with a bare token, and the model is a 32-token next-word predictor at
25% accuracy. The point of this first run is the BASELINE, not a good score. If any task scores above 25% it will be
because the chat template primes a memorised pattern from the corpus, and that is worth knowing too.

Run: python3 tools/bench_v0.py [--items N]
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
os.environ["CHAT_DATA_DIR"] = CORPUS
sys.path.insert(0, HERE)
from lens import api as L                                    # noqa: E402

ITEMS = 200
for i, a in enumerate(sys.argv):
    if a == "--items":
        ITEMS = int(sys.argv[i + 1])

CKPT = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".npz") else HERE + "/lens/runs/chat/matched_d512_s0_best.npz"
words = json.load(open(CORPUS + "/vocab_v12000.json"))
stoi = {w: i for i, w in enumerate(words)}
UNK = stoi["<unk>"]
TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
rng = np.random.default_rng(0)

NUM_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
             9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
             16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty"}
WORDS = ["apple", "river", "silver", "window", "garden", "orange", "pencil", "monkey", "thunder", "velvet"]


def toks(s):
    return [stoi.get(t.lower(), UNK) for t in TOKEN_RE.findall(s)]


def cases():
    out = {"add": [], "sub": [], "seq": [], "copy": [], "yesno": [], "recall": []}
    for _ in range(ITEMS):
        a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        out["add"].append((f"what is {a} + {b} ?", str(a + b)))
        hi, lo = int(rng.integers(3, 10)), int(rng.integers(0, 3))
        out["sub"].append((f"what is {hi} - {lo} ?", str(hi - lo)))
        start, step = int(rng.integers(1, 6)), int(rng.integers(2, 5))
        seq = [start + i * step for i in range(4)]
        out["seq"].append((" , ".join(str(x) for x in seq) + " ,", str(start + 4 * step)))
        w = WORDS[int(rng.integers(0, len(WORDS)))]
        out["copy"].append((f"the secret word is {w} . the secret word is", w))
        a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        out["yesno"].append((f"is {a} greater than {b} ?", "yes" if a > b else "no"))
        country_name, capital = [("france", "paris"), ("japan", "tokyo"), ("italy", "rome"), ("germany", "berlin"),
                                 ("spain", "madrid"), ("egypt", "cairo"), ("russia", "moscow"),
                                 ("india", "delhi")][int(rng.integers(0, 8))]
        # The first version formatted this as "the capital of moscowrussia is" from the wrong variable and then scored
        # it against "moscow", so its 22.5% was a measurement of nonsense. Prompt and expected answer are now built
        # from the right variables.
        out["recall"].append((f"the capital of {country_name} is", capital))
    return out


CK = cases()
m = L.load(CKPT, device="cpu")
print("=" * 96)
print("BENCH v0 - %d items per task, checkpoint %s" % (ITEMS, CKPT.split("/")[-1]))
print("=" * 96)
assert m.V == len(words), "vocab mismatch"


def predict(prompt, chat, ban_unk=False):
    text = f"<|im_start|> user {prompt} <|im_start|> assistant" if chat else prompt
    ids = toks(text)
    win = np.asarray(ids[-m.W:], dtype=np.int64)
    win = np.concatenate([np.zeros(m.W - len(win), dtype=np.int64), win])
    lg = np.asarray(L.backend.to_cpu(m.forward(win[None, :])["logits"].data), dtype=np.float64).reshape(-1)[:m.V]
    if ban_unk:
        lg[UNK] = -1e9
    return int(lg.argmax())


print("%-8s %-8s %-8s %-8s %-8s %s" % ("task", "chat", "chat-nounk", "raw", "freq", "example"))
totals = {"raw": 0, "chat": 0, "chat2": 0, "freq": 0, "n": 0}
rows = []
for task, items in CK.items():
    ok_raw = ok_chat = ok_chat2 = ok_freq = 0
    examples = []
    dropped = 0
    for prompt, expected in items:
        e = stoi.get(expected.lower(), UNK)
        if e == UNK:
            # An expected answer that is not in the vocabulary would be scored as "correct" every time the model
            # answers <unk>, which is exactly backwards. The first version of this harness did that and reported 22.5%
            # on world knowledge, all of it fake. Items with an unanswerable-by-vocabulary target are dropped and
            # counted.
            dropped += 1
            continue
        p_raw = predict(prompt, chat=False)
        p_chat = predict(prompt, chat=True)
        p_chat2 = predict(prompt, chat=True, ban_unk=True)
        ok_raw += int(p_raw == e)
        ok_chat += int(p_chat == e)
        ok_chat2 += int(p_chat2 == e)
        if len(examples) < 2:
            examples.append("%s -> got %r want %r" % (prompt[-22:], words[p_chat2], expected))
    # frequency baseline: the most common token in the corpus as the answer to everything
    ok_freq = sum(1 for _, expected in items if expected.lower() == ",")
    n = max(1, len(items) - dropped)
    totals["raw"] += ok_raw
    totals["chat"] += ok_chat
    totals["chat2"] += ok_chat2
    totals["freq"] += ok_freq
    totals["n"] += n
    print("%-8s %6.1f%%  %8.1f%%   %6.1f%%  %6.1f%%  %s%s"
          % (task, 100 * ok_chat / n, 100 * ok_chat2 / n, 100 * ok_raw / n, 100 * ok_freq / n,
             examples[:1][0] if examples else "no scorable items",
             ("  [%d items dropped: answer not in vocabulary]" % dropped) if dropped else ""))
    rows.append(dict(task=task, raw=100 * ok_raw / n, chat=100 * ok_chat / n, chat_nounk=100 * ok_chat2 / n,
                     freq=100 * ok_freq / n, n=n))

print()
print("OVERALL chat %.1f%% | chat with <unk> banned %.1f%% | raw %.1f%% | frequency baseline %.1f%% over %d items"
      % (100 * totals["chat"] / totals["n"], 100 * totals["chat2"] / totals["n"],
         100 * totals["raw"] / totals["n"], 100 * totals["freq"] / totals["n"], totals["n"]))
print()
print("Read it like this: a task where the chat score does not clearly beat the frequency baseline is a task the model")
print("has not learned at all, whatever the number says.")
json.dump(dict(checkpoint=CKPT.split("/")[-1], items=ITEMS, tasks=rows,
               overall=dict(raw=100 * totals["raw"] / totals["n"], chat=100 * totals["chat"] / totals["n"],
                            chat_nounk=100 * totals["chat2"] / totals["n"],
                            freq=100 * totals["freq"] / totals["n"])),
          open(HERE + "/lens/runs/BENCH-V0.json", "w"), indent=1)
print("wrote %s/lens/runs/BENCH-V0.json" % HERE)
