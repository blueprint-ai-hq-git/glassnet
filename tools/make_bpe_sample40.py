"""Bigger, more diverse BPE training sample: hh-rlhf plus oasst1 plus our code/math text, up to 40 MB.

The 12 MB hh-only sample gave 1.76 bytes/token at 12,000 pieces, and my prediction of 2.6 failed. Two candidate
causes: not enough text (merges spent on one domain), or too small a vocabulary. This builds the bigger sample so the
next run separates them: same algorithm, 40 MB of mixed text, 16,000 pieces.
"""
import gzip, json, os
OUT = "/run/media/yahya/HARD DISK 4/GlassNet/data/bpe"
os.makedirs(OUT, exist_ok=True)
TARGET = 40_000_000
buf, n = [], 0
def add(t):
    global n
    if not t or not str(t).strip():
        return
    buf.append(str(t) + "\n"); n += len(str(t))

for name in ("hh_rlhf_helpful_train.jsonl.gz", "hh_rlhf_harmless_train.jsonl.gz"):
    p = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/" + name
    if not os.path.exists(p): continue
    with gzip.open(p, "rt") as f:
        for line in f:
            try: d = json.loads(line)
            except Exception: continue
            add(d.get("chosen"))
            if n >= TARGET: break
    if n >= TARGET: break

p = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/oasst1_trees.jsonl.gz"
if os.path.exists(p) and n < TARGET:
    with gzip.open(p, "rt") as f:
        for line in f:
            try: d = json.loads(line)
            except Exception: continue
            add(d.get("text") or d.get("prompt"))
            if n >= TARGET: break

p = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/code_sources.json"
if os.path.exists(p) and n < TARGET:
    try:
        cs = json.load(open(p))
        for item in (cs if isinstance(cs, list) else cs.values()):
            add(item if isinstance(item, str) else json.dumps(item)[:4000])
            if n >= TARGET: break
    except Exception as e:
        print("code_sources skipped:", e)

open(OUT + "/sample40.txt", "w").write("".join(buf))
print("wrote %s  %d bytes, %d lines" % (OUT + "/sample40.txt", os.path.getsize(OUT + "/sample40.txt"), len(buf)))
