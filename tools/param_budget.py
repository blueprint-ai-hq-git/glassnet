"""Parameter arithmetic for candidate custom architectures. Numbers, not guesses."""

def block(d, ff, heads, kv_heads):
    hd = d // heads
    attn = d * (heads * hd) + d * (kv_heads * hd) * 2 + (heads * hd) * d
    bias = 2 * (heads * hd) + 2 * (kv_heads * hd)
    mlp = 3 * d * ff
    norms = 2 * d
    return attn + bias + mlp + norms

def total(d, ff, heads, kv, layers, vocab, K):
    emb = vocab * d
    tr = layers * block(d, ff, heads, kv)
    concept = d * K + K
    answer = K * vocab + vocab
    return emb + tr + concept + answer, emb, tr, concept, answer

cands = [
    ("A d256 L6 ff1024 h4 kv1 V16k", dict(d=256, ff=1024, heads=4, kv=1, layers=6, vocab=16000, K=64)),
    ("B d384 L8 ff1536 h6 kv2 V16k", dict(d=384, ff=1536, heads=6, kv=2, layers=8, vocab=16000, K=64)),
    ("C d512 L8 ff2048 h8 kv2 V16k", dict(d=512, ff=2048, heads=8, kv=2, layers=8, vocab=16000, K=64)),
    ("D d384 L12 ff1536 h6 kv2 V16k", dict(d=384, ff=1536, heads=6, kv=2, layers=12, vocab=16000, K=64)),
    ("E d512 L12 ff2048 h8 kv2 V16k", dict(d=512, ff=2048, heads=8, kv=2, layers=12, vocab=16000, K=64)),
]
print("%-32s %12s %11s %11s %9s %10s" % ("candidate", "total", "embed", "blocks", "concept", "answer"))
for name, c in cands:
    tot, emb, tr, con, ans = total(**c)
    print("%-32s %12s %11s %11s %9s %10s" % (name, "{:,}".format(tot), "{:,}".format(emb), "{:,}".format(tr), "{:,}".format(con), "{:,}".format(ans)))
print()
print("shipped chat model: 14,674,913 params | his hard limit: under 50,000,000")
print()
for name, c in cands:
    tot = total(**c)[0]
    print("%-32s fp32 weights %.0f MB  | activations at B=512, L=%d, T=512 approx %.0f MB" % (
        name, tot * 4 / 1e6, c["layers"], (512 * 512 * c["d"] * 4 * 6) / 1e6))
