"""Gate for the from-scratch BPE: correct first, efficient second, and only then worth wiring in.

Checks, in the order that matters:

  T1 EXACT ROUND TRIP.  decode(encode(x)) == x, byte for byte, for ordinary text, code with identifiers,
     emoji, CJK, punctuation soup, digits, a JSON blob, a URL, and 4 kB of random bytes. If any of these
     fails, the tokeniser silently corrupts input and nothing else it claims matters.

  T2 NOTHING IS UNKNOWN.  Every id produced is a real vocabulary entry and every input byte survives.
     This is the property the word vocabulary lacks (5.93% of training tokens are <unk> = information gone).

  T3 EFFICIENCY.  Bytes per token on text the merges never saw, compared against the current word tokeniser
     on the same text (its tokens-per-character and its <unk> rate). A tokeniser that costs more tokens for
     the same text, without removing <unk>, would be a downgrade dressed up as a fix.

  T4 IT LEARNED REAL PIECES.  Print the most common learned pieces and a few decodings, so the pieces can be
     inspected rather than assumed: whitespace-aware word starts, punctuation, code fragments.

Run:  python3 tools/bpe_gate.py [--merges N] [--kb KB]
"""
import gzip
import json
import os
import sys

import numpy as np

HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, HERE)
sys.path.insert(0, HERE + "/lens/scripts")
from bpe_from_scratch import train_bpe, encode, decode  # noqa: E402

MERGES = 600
KB = 1200
for i, a in enumerate(sys.argv):
    if a == "--merges":
        MERGES = int(sys.argv[i + 1])
    if a == "--kb":
        KB = int(sys.argv[i + 1])

OUT = HERE + "/data/bpe"
os.makedirs(OUT, exist_ok=True)
SAMPLE = OUT + "/sample.txt"

if not os.path.exists(SAMPLE):
    n = 0
    with gzip.open(HERE + "/data/chat/hh_rlhf_helpful_train.jsonl.gz", "rt") as f, open(SAMPLE, "w") as g:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            g.write((d.get("chosen") or "") + "\n")
            n += 1
            if n >= 40000:
                break
    print("wrote %s from our own hh-rlhf text (%d conversations)" % (SAMPLE, n))

raw = open(SAMPLE, "rb").read()
train_bytes = raw[: KB * 1024]
held_bytes = raw[KB * 1024: KB * 1024 + 400_000]
print("train slice %d bytes | held-out slice %d bytes (never used for merges)" % (len(train_bytes), len(held_bytes)))

print("\n--- learning merges (this is the whole algorithm, run for real) ---")
merges, vocab = train_bpe(train_bytes, 256 + MERGES)
print("vocabulary: %d symbols (%d merges)" % (len(vocab), len(merges)))

print("\n--- T4 the learned pieces, inspected ---")
use = sorted(range(256, len(vocab)), key=lambda i: -len(vocab[i]))[:8]
print("  longest learned pieces: %s" % [vocab[i].decode("utf-8", "replace") for i in use])
frag = [vocab[i].decode("utf-8", "replace") for i in range(256, min(len(vocab), 256 + 40))]
print("  first learned pieces  : %s" % frag[:25])

print("\n--- T1 exact round trip ---")
CASES = {
    "english": b"the model should learn to spell words it has never seen",
    "code": b"def get_user_name(user_id: int) -> str:\n    return USERS[user_id].name\n",
    "identifiers": b"snake_case_name camelCaseName HTTPResponse 42 items_2_count",
    "emoji": "a rocket 🚀 and a fire 🔥 and a family 👨‍👩‍👧‍👦".encode(),
    "cjk": "模型应该学会拼写它从未见过的单词".encode(),
    "punctuation": b"!!!???...---'''<<<>>>(((()))){}{}{}[]",
    "digits": b"0 1 2 3 42 3.14159 1234567890 2026-11-11",
    "json": b'{"key": "value", "n": [1, 2, 3], "ok": true}',
    "url": b"https://example.com/path?query=1&other=2#frag",
    "whitespace": b"line one\n\tindented\r\nblank line above",
    "random_bytes": bytes(np.random.default_rng(0).integers(0, 256, 4096, dtype=np.uint8)),
}
fails = []
for name, blob in CASES.items():
    ids = encode(blob, merges)
    back = decode(ids, vocab)
    ok = back == blob
    print("  %-14s %5d bytes -> %4d tokens  round trip %s" % (name, len(blob), len(ids), "OK" if ok else "BROKEN"))
    if not ok:
        fails.append(name)

print("\n--- T2 nothing unknown ---")
max_id = max(256 + len(merges) - 1, 255)
all_ok = True
for name, blob in CASES.items():
    ids = encode(blob, merges)
    bad = [i for i in ids if i < 0 or i > max_id]
    if bad:
        all_ok = False
        print("  %-14s OUT OF RANGE ids: %s" % (name, bad[:5]))
print("  every id is a real vocabulary entry: %s" % ("YES" if all_ok else "NO"))
print("  <unk> token exists: NO (there is no such symbol in a byte vocabulary)")

print("\n--- T3 efficiency on held-out text ---")
ids = encode(held_bytes, merges)
bpt = len(held_bytes) / max(1, len(ids))
words = json.load(open(HERE + "/data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"))
wset = set(words)
import re  # noqa: E402
TOK = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
wtoks = TOK.findall(held_bytes.decode("utf-8", "replace").lower())
unk = sum(1 for t in wtoks if t not in wset)
print("  held-out bytes            : %d" % len(held_bytes))
print("  BPE tokens                : %d  -> %.2f bytes/token" % (len(ids), bpt))
print("  word tokens (current)     : %d  -> %.2f bytes/token" % (len(wtoks), len(held_bytes) / max(1, len(wtoks))))
print("  word tokeniser <unk> rate : %.2f%% of tokens destroyed" % (100 * unk / max(1, len(wtoks))))
print("  BPE tokens destroyed      : 0.00%% (impossible by construction)")

print()
print("T1 %s | T2 %s | T3 bpe %.2f bytes/token vs word %.2f bytes/token with %.2f%% unk"
      % ("PASS" if not fails else "FAIL " + str(fails),
         "PASS" if all_ok else "FAIL", bpt, len(held_bytes) / max(1, len(wtoks)), 100 * unk / max(1, len(wtoks))))
verdict = (not fails) and all_ok
print("VERDICT: %s" % ("the tokeniser is correct and removes <unk> entirely"
                       if verdict else "the tokeniser is not safe to use yet"))
sys.exit(0 if verdict else 1)
