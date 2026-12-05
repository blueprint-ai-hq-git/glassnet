#!/usr/bin/env python3
"""Are the CHAT concepts redundant? The image defect, checked on the chat side.

On images the defect was correlated continuous labels: two concepts measuring nearly the same thing, so no pair of neurons can both
mean their own name (8 pairs above 0.80 correlation in the shipped set). The chat concepts are token lists, so the same defect shows
up as OVERLAPPING VOCABULARY: if two concepts share most of their words, a window containing one nearly always contains the other,
and the two concept neurons are being asked to separate things the labels do not separate.

This is set arithmetic on the definitions. No data, no model, no training.
"""
import ast, os, itertools

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODULES = ["chat_concepts.py", "chat_concepts_wide.py"]


def defs_of(path):
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "DEFS":
            return ast.literal_eval(node.value)
    return {}


def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(len(A | B), 1)


for mod in MODULES:
    p = os.path.join(ROOT, "lens", "scripts", mod)
    if not os.path.exists(p):
        continue
    D = defs_of(p)
    names = list(D)
    print("=" * 92)
    print("%s : %d concepts" % (mod, len(names)))
    print("=" * 92)
    pairs = []
    for a, b in itertools.combinations(names, 2):
        j = jaccard(D[a], D[b])
        shared = sorted(set(D[a]) & set(D[b]))
        if j > 0.0:
            pairs.append((j, a, b, shared))
    pairs.sort(reverse=True)
    if not pairs:
        print("no two concepts share a single token - the label set is disjoint by construction")
    else:
        print("%-34s %-34s  jaccard  shared tokens" % ("concept A", "concept B"))
        for j, a, b, shared in pairs[:10]:
            print("%-34s %-34s  %.2f     %s" % (a[:34], b[:34], j, ",".join(shared)[:40]))
    print("\nconcepts in a chain with ANY overlap: %d of %d"
          % (len(set([x[1] for x in pairs] + [x[2] for x in pairs])), len(names)))
    print("pairs with jaccard > 0.50 (near-duplicates): %d"
          % sum(1 for j, *_ in pairs if j > 0.50))
    print("pairs with jaccard > 0.20 (substantial overlap): %d"
          % sum(1 for j, *_ in pairs if j > 0.20))
    sizes = sorted(len(v) for v in D.values())
    print("tokens per concept: min %d  median %d  max %d" % (sizes[0], sizes[len(sizes)//2], sizes[-1]))
    print()
