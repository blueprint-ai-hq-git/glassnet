#!/usr/bin/env python3
"""pool_answer_stats.py - answer-shape stats for a pooled chat jsonl.

Measures, per source, what the assistant answers look like in a pool:
end-of-answer <eos>, token length of the answer, and whether short direct
answers exist for the 5 eval_speech probe classes.

Usage: python3 pool_answer_stats.py data/pool10M/pool.jsonl
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer

tok = BPETokenizer.load("data/chat/tokenizer.json")
path = sys.argv[1] if len(sys.argv) > 1 else "data/pool10M/pool.jsonl"

rows = []
for line in open(path, encoding="utf-8"):
    line = line.strip()
    if line:
        rows.append(json.loads(line))

PROBE_CLASSES = {
    "name": re.compile(r"\b(your name|who are you|what are you called)\b", re.I),
    "greeting": re.compile(r"\b(how are you|how's it going|nice to meet you)\b", re.I),
    "tell_about": re.compile(r"^(tell me about|what can you tell me about|describe)\b", re.I),
    "arith": re.compile(r"\b\d+\s*[\+\-\*/]\s*\d+\b|\bwhat is \d+\s*(plus|minus|times)\b", re.I),
    "capital": re.compile(r"\bcapital of\b", re.I),
}

n_rows = 0
n_ans = 0
n_eos = 0
n_q_answer = 0
ans_lens = []
per_src = {}
probe_hits = {k: 0 for k in PROBE_CLASSES}
probe_short = {k: 0 for k in PROBE_CLASSES}
probe_any = 0
short_eos = 0  # answers <= 24 tokens that end with <eos>

for r in rows:
    n_rows += 1
    src = r.get("src", "?")
    text = r.get("text", "")
    per_src.setdefault(src, {"rows": 0, "ans": 0, "eos": 0, "short_eos": 0})
    per_src[src]["rows"] += 1
    if "<assistant>" not in text:
        continue
    user, _, ans = text.rpartition("<assistant>")
    user = user.replace("<user>", "").strip()
    ans = ans.strip()
    n_ans += 1
    per_src[src]["ans"] += 1
    has_eos = ans.endswith("<eos>")
    if has_eos:
        n_eos += 1
        per_src[src]["eos"] += 1
    body = ans[:-5].strip() if has_eos else ans
    ids = tok.encode(body)
    L = len(ids)
    ans_lens.append(L)
    if L <= 24 and has_eos:
        short_eos += 1
        per_src[src]["short_eos"] += 1
    if body.rstrip().endswith("?"):
        n_q_answer += 1
    for k, rx in PROBE_CLASSES.items():
        if rx.search(user):
            probe_hits[k] += 1
            probe_any += 1
            if L <= 24 and has_eos:
                probe_short[k] += 1
            break

ans_lens.sort()


def pct(xs, q):
    if not xs:
        return 0
    return xs[min(len(xs) - 1, int(q * len(xs)))]


print("FILE: %s" % path)
print("rows=%d  rows_with_assistant=%d  answer_ends_<eos>=%d (%.1f%%)"
      % (n_rows, n_ans, n_eos, 100.0 * n_eos / max(1, n_ans)))
print("answer tokens: median=%d  p25=%d  p75=%d  p90=%d  max=%d"
      % (pct(ans_lens, 0.5), pct(ans_lens, 0.25), pct(ans_lens, 0.75), pct(ans_lens, 0.90),
         ans_lens[-1] if ans_lens else 0))
for cut in (16, 24, 32, 48, 64):
    c = sum(1 for x in ans_lens if x <= cut)
    print("  <= %d tokens: %d (%.1f%%)" % (cut, c, 100.0 * c / max(1, n_ans)))
ce = sum(1 for x in ans_lens if x <= 24)
print("answers <=24 tok AND end <eos>: %d (%.1f%% of answers)" % (short_eos, 100.0 * short_eos / max(1, n_ans)))
print("answers that are themselves a question: %d (%.1f%%)" % (n_q_answer, 100.0 * n_q_answer / max(1, n_ans)))
print("per source:")
for s, d in sorted(per_src.items()):
    print("  %-22s rows=%-6d ans=%-6d eos=%-6d short_eos<=24=%d"
          % (s, d["rows"], d["ans"], d["eos"], d["short_eos"]))
print("probe-class user questions present in pool:")
for k in PROBE_CLASSES:
    print("  %-11s rows=%-4d of which short(<eos,<=24 tok)=%d" % (k, probe_hits[k], probe_short[k]))
print("rows matching any probe class: %d" % probe_any)
