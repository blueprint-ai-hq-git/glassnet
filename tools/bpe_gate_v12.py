"""Gate the REAL 12,000-entry BPE against the word tokeniser it would replace.

Same three checks as the smoke gate, now on the vocabulary we would actually ship, and on held-out text that comes
from a DIFFERENT source than the merges were learned from (the merges came from hh-rlhf; the text below is oasst1,
which was not in the 12 MB sample). That matters: measuring compression on text used to learn the merges flatters the
tokeniser.

  T1 exact round trip on hard inputs (code, emoji, CJK, punctuation, digits, JSON, URL, random bytes)
  T2 no unknown token at all
  T3 bytes per token versus the word vocabulary's 4.6ish - and the honest note that the word vocabulary pays for that
     compression with 2.5-6% of its tokens being <unk>, i.e. information destroyed. The comparison that decides is
     downstream: same model, same parameter budget, which is the next run.
"""
import gzip
import json
import os
import re
import sys

sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts")
from bpe_from_scratch import encode, decode, load, build_ranks  # noqa: E402

HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
VOC = HERE + "/data/bpe/bpe_v12000.json"
if not os.path.exists(VOC):
    print("no vocabulary at %s - nothing to gate" % VOC)
    sys.exit(2)

merges, vocab, meta = load(VOC)
ranks = build_ranks(merges)
print("=" * 96)
print("REAL BPE GATE - %d vocabulary entries from %s" % (len(vocab), meta.get("train_file", "?")))
print("=" * 96)

print("\n--- T4 the learned pieces ---")
longest = sorted(range(256, len(vocab)), key=lambda i: -len(vocab[i]))[:10]
print("  longest pieces: %s" % [vocab[i].decode("utf-8", "replace") for i in longest])
common = [vocab[i].decode("utf-8", "replace") for i in range(256, min(len(vocab), 300))]
print("  early pieces  : %s" % common[:30])

CASES = {
    "english": b"the model should learn to spell words it has never seen",
    "code": b"def get_user_name(user_id: int) -> str:\n    return USERS[user_id].name\n",
    "identifiers": b"snake_case_name camelCaseName HTTPResponse 42 items_2_count",
    "emoji": "a rocket \U0001F680 and a fire \U0001F525 and family \U0001F468\u200D\U0001F469\u200D\U0001F467".encode(),
    "cjk": "\u6a21\u578b\u5e94\u8be5\u5b66\u4f1a\u62fc\u5199\u5b83\u4ece\u672a\u89c1\u8fc7\u7684\u5355\u8bcd".encode(),
    "punctuation": b"!!!???...---'''<<<>>>(((()))){}{}{}[]",
    "digits": b"0 1 2 3 42 3.14159 1234567890 2026-11-11",
    "json": b'{"key": "value", "n": [1, 2, 3], "ok": true}',
    "url": b"https://example.com/path?query=1&other=2#frag",
    "random_bytes": bytes(range(256)) * 16,
}
print("\n--- T1 exact round trip ---")
fails = []
for name, blob in CASES.items():
    ids = encode(blob, merges, ranks)
    ok = decode(ids, vocab) == blob
    print("  %-13s %5d bytes -> %4d tokens  %s" % (name, len(blob), len(ids), "OK" if ok else "BROKEN"))
    if not ok:
        fails.append(name)

print("\n--- T2 nothing unknown ---")
hi = len(vocab) - 1
bad = []
for name, blob in CASES.items():
    bad += [i for i in encode(blob, merges, ranks) if i < 0 or i > hi]
print("  out-of-range ids: %s" % (bad[:5] if bad else "none"))
print("  <unk> symbol exists: NO")

print("\n--- T3 efficiency on text from a DIFFERENT source (oasst1, not used for merges) ---")
held = []
n = 0
p = HERE + "/data/chat/oasst1_trees.jsonl.gz"
if os.path.exists(p):
    with gzip.open(p, "rt") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = d.get("text") or d.get("prompt") or ""
            if not str(t).strip():
                continue
            held.append(str(t) + "\n")
            n += len(str(t))
            if n >= 400_000:
                break
held_bytes = "".join(held).encode()
if len(held_bytes) < 10_000:
    print("  no held-out text available, skipping T3")
    sys.exit(1 if fails else 0)

ids = encode(held_bytes, merges, ranks)
words = json.load(open(HERE + "/data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"))
wset = set(words)
TOK = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
wtoks = TOK.findall(held_bytes.decode("utf-8", "replace").lower())
unk = sum(1 for t in wtoks if t not in wset)
print("  held-out bytes            : %d" % len(held_bytes))
print("  BPE tokens                : %d -> %.2f bytes/token" % (len(ids), len(held_bytes) / len(ids)))
print("  word tokens               : %d -> %.2f bytes/token" % (len(wtoks), len(held_bytes) / len(wtoks)))
print("  word <unk> rate           : %.2f%% of tokens destroyed" % (100 * unk / len(wtoks)))
print("  BPE tokens destroyed      : 0.00%")
ratio = (len(held_bytes) / len(ids)) / (len(held_bytes) / len(wtoks))
print("  BPE needs %.2fx the number of tokens the word list needs (lower is better; 1.00 = equal)" % (1 / ratio))

print()
print("T1 %s | T2 %s | T3 BPE %.2f bytes/token vs word %.2f bytes/token, word loses %.2f%% of tokens to <unk>"
      % ("PASS" if not fails else "FAIL " + str(fails),
         "PASS" if not bad else "FAIL",
         len(held_bytes) / len(ids), len(held_bytes) / len(wtoks), 100 * unk / len(wtoks)))
print("VERDICT: %s" % ("tokeniser is correct and has no unknown token; sequence-length cost above decides the trade"
                       if not fails and not bad else "tokeniser is not safe to ship yet"))
sys.exit(0 if (not fails and not bad) else 1)
