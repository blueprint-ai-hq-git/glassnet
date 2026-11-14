"""Compare the two BPE builds on identical held-out text, and round-trip the new one.

old vocab: data/bpe/bpe_v12000.json      whitespace as its own chunk  (1.63 bytes/token measured)
new vocab: data/bpe/bpe_v12000_sp.json   whitespace attached to the next chunk
Both are 12,000 entries, so the parameter cost is identical and the only difference is how good the pieces are.
"""
import gzip, json, os, sys
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet"); sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts")
from bpe_from_scratch import encode, decode, load, build_ranks
HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
held = []
n = 0
with gzip.open(HERE + "/data/chat/oasst1_trees.jsonl.gz", "rt") as f:
    for line in f:
        try:
            d = json.loads(line)
        except Exception:
            continue
        t = d.get("text") or d.get("prompt") or ""
        if not str(t).strip():
            continue
        held.append(str(t) + "\n"); n += len(str(t))
        if n >= 400000:
            break
blob = "".join(held).encode()
print("held-out text: %d bytes (oasst1, never used for merges)" % len(blob))
for tag, path in (("old", HERE + "/data/bpe/bpe_v12000.json"), ("new", HERE + "/data/bpe/bpe_v12000_sp.json")):
    if not os.path.exists(path):
        print("  %s: missing %s" % (tag, path)); continue
    merges, vocab, meta = load(path)
    ranks = build_ranks(merges)
    ids = encode(blob, merges, ranks)
    ok = decode(ids, vocab) == blob
    print("  %s  %d entries  %.2f bytes/token  round-trip %s  longest piece %r"
          % (tag, len(vocab), len(blob) / len(ids), "OK" if ok else "BROKEN",
             vocab[max(range(256, len(vocab)), key=lambda i: len(vocab[i]))].decode("utf-8", "replace")))
