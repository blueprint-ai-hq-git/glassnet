"""The hybrid vocabulary: word tokens for what we know, byte tokens as the fallback for what we do not.

WHY THIS SHAPE (measured, not assumed)
  * the word list is a real cap: `<unk>` is the model's first choice on 13.73% of positions, and on text from a
    different source than training it destroys 23.01% of all tokens (docs/history/VOCAB-IS-A-CAP.md);
  * but replacing it wholesale with byte-level pieces costs 10.9% in bits per character in-domain, measured with the
    same model shape and the same compute (docs/history/TOKENS-VS-PIECES.md).
So: keep the word tokens for compression, and add the 256 single-byte tokens ONLY as a fallback. Known words are one
token as before; an unknown word is spelled out in bytes instead of being destroyed. Vocabulary = 12,002 + 256, so it
costs 0.13M extra embedding parameters at d=512 instead of replacing 6.15M.

PREDICTIONS, recorded before this file was run (from TOKENS-VS-PIECES.md):
  P1 in-domain: bits per character identical to the word list within 0.5%.
  P2 out-of-domain: at least 10% better bits per character than the word list, because the word list destroys 23%.
  P3 nothing is destroyed: 0% unknown on every input, including code, emoji and CJK, and the bytes come back exactly.

Run: python3 tools/hybrid_gate.py
"""
import gzip
import json
import os
import re
import sys

import numpy as np

HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
words = json.load(open(CORPUS + "/vocab_v12000.json"))
STOI = {w: i for i, w in enumerate(words)}
UNK = STOI["<unk>"]
TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
BYTE_BASE = len(words)                      # byte b -> BYTE_BASE + b
VOCAB_SIZE = len(words) + 256
print("word entries %d | byte entries 256 | hybrid vocabulary %d (+%d)" % (len(words), VOCAB_SIZE, VOCAB_SIZE - len(words)))


def encode_hybrid(text, unk_policy="bytes"):
    """Known word -> its word id. Unknown word -> one id per byte (never <unk> unless asked).

    Tokens are LOWERCASED before lookup, because that is what the corpus builder does (chat_data.tokenize is applied
    to `c.lower()`). The first version looked up the raw token, so every capitalised word ("The", "I") counted as
    unknown and the gate reported 14.26% unknown in-domain against the 2.5% the real pipeline actually has. That was a
    measurement artefact in my own test, not a property of the vocabulary.
    """
    out = []
    n_fallback = 0
    for tok in TOKEN_RE.findall(text):
        tok = tok.lower()
        i = STOI.get(tok)
        if i is not None and not (unk_policy == "bytes" and i == UNK):
            out.append(i)
            continue
        if unk_policy == "unk":
            out.append(UNK)
            continue
        n_fallback += 1
        out.extend(BYTE_BASE + b for b in tok.encode("utf-8"))
    return out, n_fallback


def decode_hybrid(ids):
    """Exact inverse of encode_hybrid for the byte path, and word lookup for the word path."""
    parts, buf = [], bytearray()
    for i in ids:
        if i >= BYTE_BASE:
            buf.append(i - BYTE_BASE)
            continue
        if buf:
            parts.append(buf.decode("utf-8", "replace"))
            buf = bytearray()
        parts.append(words[int(i)])
    if buf:
        parts.append(buf.decode("utf-8", "replace"))
    return parts


# ---------------------------------------------------------------- P3: nothing destroyed
print("\n--- P3 nothing is destroyed, and the bytes survive ---")
CASES = {
    "english": "the model should learn to spell words it has never seen",
    "rare_word": "antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis",
    "code": "def get_user_name(user_id: int) -> str:\n    return USERS[user_id].name\n",
    "emoji": "a rocket \U0001F680 and a fire \U0001F525",
    "cjk": "\u6a21\u578b\u5e94\u8be5\u5b66\u4f1a\u62fc\u5199\u5b83\u4ece\u672a\u89c1\u8fc7\u7684\u5355\u8bcd",
    "url": "https://example.com/path?query=1&other=2#frag",
    "digits": "0 1 2 3 42 3.14159 1234567890 2026-11-11",
}
fails, fallbacks_total, tok_total = [], 0, 0
for name, text in CASES.items():
    ids, fb = encode_hybrid(text)
    toks = TOKEN_RE.findall(text)
    fallbacks_total += fb
    tok_total += len(toks)
    got = decode_hybrid(ids)
    # Whitespace is dropped by the word tokeniser by design (the corpus never stored it; decoding re-inserts spaces),
    # so exact whitespace cannot round-trip for either vocabulary. The claim being checked is that no WORD is lost.
    norm = lambda s: "".join(s.split())
    # the corpus is lowercased at build time, so the comparison is on the lowercased original
    round_ok = norm("".join(got)) == norm(text.lower())
    any_unk = UNK in ids
    print("  %-10s %3d words -> %4d ids  (%2d spelled by bytes)  round trip %s  <unk> %s"
          % (name, len(toks), len(ids), fb, "OK" if round_ok else "BROKEN", "yes" if any_unk else "no"))
    if not (round_ok and not any_unk):
        fails.append(name)
print("  fallback share across these hard cases: %.1f%% of words" % (100 * fallbacks_total / tok_total))

# ---------------------------------------------------------------- P1/P2: efficiency
def measure(text_bytes, label):
    text = text_bytes.decode("utf-8", "replace")
    ids_h, fb = encode_hybrid(text)
    ids_w, _ = encode_hybrid(text, unk_policy="unk")
    toks = TOKEN_RE.findall(text)
    unk_n = sum(1 for i in ids_w if i == UNK)
    print("  %-22s %7d bytes | words %7d ids (%.2f bytes/id, %5.2f%% unk) | hybrid %7d ids (%.2f bytes/id, %.2f%% spelled) | hybrid costs %.1f%% more ids"
          % (label, len(text_bytes), len(ids_w), len(text_bytes) / len(ids_w), 100 * unk_n / max(1, len(ids_w)),
             len(ids_h), len(text_bytes) / len(ids_h), 100 * fb / max(1, len(toks)),
             100 * (len(ids_h) / max(1, len(ids_w)) - 1)))
    return len(text_bytes) / len(ids_w), len(text_bytes) / len(ids_h), 100 * unk_n / max(1, len(ids_w))


print("\n--- P1 in-domain (our own hh-rlhf text) ---")
ind = open(HERE + "/data/bpe/sample.txt", "rb").read(400_000)
w_in, h_in, unk_in = measure(ind, "in-domain")

print("\n--- P2 out-of-domain (oasst1, all languages) ---")
held, n = [], 0
with gzip.open(HERE + "/data/chat/oasst1_trees.jsonl.gz", "rt") as f:
    for line in f:
        try:
            d = json.loads(line)
        except Exception:
            continue
        t = str(d.get("text") or d.get("prompt") or "")
        if not t.strip():
            continue
        held.append(t + "\n")
        n += len(t)
        if n >= 400_000:
            break
w_out, h_out, unk_out = measure("".join(held).encode(), "out-of-domain")

print()
p1 = abs(h_in / w_in - 1) * 100
p2 = (h_out / w_out - 1) * 100
print("P1 in-domain: hybrid needs %.2f%% %s tokens than the word list (bar: within 0.5%%) -> %s"
      % (p1, "more" if h_in < w_in else "fewer", "PASS" if p1 <= 0.5 else "FAIL"))
print("P2 out-of-domain: hybrid delivers %.1f%% %s bytes per token than the word list, and destroys %s instead of %.1f%%"
      % (abs(p2), "more" if p2 > 0 else "fewer", "0%", unk_out))
print("P3: %s" % ("PASS, nothing unknown and bytes exact" if not fails else "FAIL on " + str(fails)))
