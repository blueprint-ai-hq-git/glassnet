"""Build the BPE training sample from our own corpus text. No downloads, no outside data."""
import gzip, json, os
OUT = "/run/media/yahya/HARD DISK 4/GlassNet/data/bpe"
os.makedirs(OUT, exist_ok=True)
TARGET = 12_000_000
buf = []
n = 0
for name in ("hh_rlhf_helpful_train.jsonl.gz", "hh_rlhf_harmless_train.jsonl.gz"):
    p = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/" + name
    if not os.path.exists(p):
        continue
    with gzip.open(p, "rt") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = d.get("chosen") or ""
            if not t.strip():
                continue
            buf.append(t + "\n")
            n += len(t)
            if n >= TARGET:
                break
    if n >= TARGET:
        break
p = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/oasst1_trees.jsonl.gz"
if os.path.exists(p) and n < TARGET:
    with gzip.open(p, "rt") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            st = d.get("text") or (d.get("prompt") or "")
            if not str(st).strip():
                continue
            buf.append(str(st) + "\n")
            n += len(str(st))
            if n >= TARGET:
                break
open(OUT + "/sample12.txt", "w").write("".join(buf))
print("wrote %s  %d bytes, %d lines" % (OUT + "/sample12.txt", os.path.getsize(OUT + "/sample12.txt"), len(buf)))
