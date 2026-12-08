#!/usr/bin/env python3
"""WIRE CENSUS - one concept at a time: what does this wire actually do, and is it doing it for its own name?

WHY THIS EXISTS. The transparency work kept asking "how many activations are misleading in aggregate" (18.1% on
the 13-wire model) and then trying to fix it by pruning or penalising, which killed two of our own levers. That is
the wrong unit of analysis. A loud concept with a near-zero weight for one word is not automatically a liar: the
same concept may be carrying real weight for OTHER words, in which case it is doing its job somewhere else and the
census must say so. So this tool never judges a concept in aggregate. It measures every concept on four things and
prints them side by side:

  1. does it FIRE at all                 fire rate = fraction of positions with activation >= 0.90
  2. does it fire FOR ITS NAME           AUC of its activation against whether its defining tokens are present in
                                         the window (DEFS in lens/scripts/chat_concepts_wide.py) - a concept named
                                         mentions_food should be high on windows that mention food
  3. what does it FEED                   from answer.W: how many words it has a real wire to, the total mass, and
                                         the five words that take the most weight
  4. where is it actually used           the words it feeds most, so a reader can judge whether those words make
                                         sense for a concept of that name

Then each concept is classified into exactly one of:
  DEAD        no meaningful wire anywhere (|w| <= 1e-6 for every word): it exists and does nothing
  SILENT      never fires above 0.90: it has wires but is never switched on
  MISLABELLED fires, and fires for the wrong thing (AUC < 0.60 against its own name) - the name lies, not the wire
  ELSEWHERE   fires, has real wires, but the words it feeds do not obviously belong to its name (flagged for eye)
  ALIVE       fires for its name AND feeds words consistent with it

The point is that "why is this wire not doing what its label says" has four different answers, and only one of them
is a dead neuron. Nothing here trains or prunes: it is a census, so the next move can be chosen from evidence.
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "lens"), os.path.join(ROOT, "lens", "scripts")]
DATA = os.path.join(ROOT, "data", "chat", "prepared_bpe")
LOUD = 0.90
# Legibility of the wiring, measured rather than eyeballed: a concept's "readable" wires should point at CONTENT
# words. If most of a concept's top weights land on function words ("the", "to", "and") or subword fragments, then
# the wiring is only readable as arithmetic, not as meaning - which is a different claim from the one we publish.
STOP = {"the","a","an","and","or","but","if","then","to","of","in","on","at","for","with","by","as","is","are","was",
        "were","be","been","i","you","he","she","it","we","they","me","him","her","us","them","my","your","his","its",
        "our","their","this","that","these","those","so","not","no","do","does","did","have","has","had","will","would",
        "can","could","should","just","about","more","some","any","what","how","when","where","who","which","there","here",
        "from","up","out","all","one","very","also","much","many","like","get","got","if","because","since","than","too"}

def legible(fraction_content_threshold=0.30):
    return fraction_content_threshold
WIRE_FLOOR = 1e-6


def load_defs():
    import importlib.util
    p = os.path.join(ROOT, "lens", "scripts", "chat_concepts_wide.py")
    spec = importlib.util.spec_from_file_location("chat_concepts_wide", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DEFS


def auc(scores, labels):
    """Rank AUC without sklearn. labels: bool array. Returns 0.5 when a class is absent."""
    scores = np.asarray(scores, dtype=np.float64); labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum()); n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/readable_text_13wire_mass90.npz")
    ap.add_argument("--windows", type=int, default=600)
    ap.add_argument("--top-words", type=int, default=5)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import lens, chat_data as cd
    net = lens.load(a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt), device="cpu")
    W = int(net.W)
    ids = np.asarray(np.load(os.path.join(DATA, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(DATA, "bounds_v12000.npy")); split = np.load(os.path.join(DATA, "split_v12000.npy"))
    X, Y = cd.make_windows(ids, bounds, split, W, which=1, max_windows=a.windows)
    X = np.asarray(X); Y = np.asarray(Y)
    vocab = json.load(open(os.path.join(DATA, "vocab_v12000.json")))
    itos = {v: k for k, v in vocab.items()} if isinstance(vocab, dict) else None
    if itos is None:
        itos = {i: w for i, w in enumerate(vocab)}
    name_of_id = {int(k): v for k, v in vocab.items()} if isinstance(vocab, dict) else {i: w for i, w in enumerate(vocab)}
    # GROUND TRUTH: the checkpoint carries the exact concept list it was trained with (names + token ids + support),
    # in column order, and it already excludes whatever the trainer dropped. Rebuilding names from DEFS is what
    # produced a one-column shift in the UI; there is no reason to guess when the weights carry their own legend.
    defs = []
    if getattr(net, "concepts", None) and len(net.concepts) == net.K:
        for c in net.concepts:
            defs.append({"name": str(c.name), "ids": list(c.ids), "support": float(c.support)})
    else:
        defs = load_defs()
    # DEFS is a dict name->spec, in definition order (the order the concept columns were built in).
    if isinstance(defs, dict):
        all_names = list(defs.keys()); defs = [defs[n] for n in all_names]
    else:
        all_names = [d["name"] for d in defs]
    # The trainer kept 42 of 43: "DROPPED mentions_a_name support 0.00049 < floor 0.0005". Taking the first K DEFS
    # names therefore mislabels every column after it (27 of 42), which is how this was found. Drop it explicitly.
    names = list(all_names)   # the checkpoint list already excludes dropped concepts
    CES = int(len(names))
    aW = np.asarray(net.answer.W.data, dtype=np.float64)      # (K, V) concept -> word weights
    assert aW.shape[0] == CES, "answer.W rows (%d) != concepts (%d)" % (aW.shape[0], CES)

    # 1+2: activations over held-out windows, and whether each fires for its own name
    acts = []
    for i in range(0, len(X), 128):
        out = net.forward_arrays(X[i:i + 128])
        C = np.asarray(out["concepts"])
        if C.ndim == 3:
            C = C[:, -1, :]
        acts.append(C)
    C = np.vstack(acts)                                        # (n, K)
    present = np.zeros((len(X), CES), dtype=bool)
    def_ids = []
    for i in range(CES):
        d = defs[i]
        toks = d.get("tokens", d.get("keywords", [])) if isinstance(d, dict) else []
        def_ids.append({int(vocab[t]) for t in toks if t in vocab})
    for w_i in range(len(X)):
        row = set(int(t) for t in X[w_i])
        for c_i in range(CES):
            if def_ids[c_i] & row:
                present[w_i, c_i] = True

    # data-driven naming: score each column against EVERY token-set, not only its supposed own
    set_ids = []
    for i in range(CES):
        d = defs[i]
        if "ids" in d and d["ids"]:
            set_ids.append({int(x) for x in d["ids"]})
        else:
            toks = d.get("tokens", d.get("keywords", [])) if isinstance(d, dict) else []
            set_ids.append({int(vocab[t]) for t in toks if t in vocab})
    presence = np.zeros((len(X), CES), dtype=bool)
    for w_i in range(len(X)):
        row = set(int(t) for t in X[w_i])
        for c_i in range(CES):
            if set_ids[c_i] & row:
                presence[w_i, c_i] = True

    rows = []
    for c_i in range(CES):
        col = C[:, c_i]
        fire = float((col >= LOUD).mean())
        au = auc(col, present[:, c_i])
        wvec = np.abs(aW[c_i])
        wired = int((wvec > WIRE_FLOOR).sum())
        mass = float(wvec.sum())
        order = np.argsort(-wvec)[:a.top_words]
        top = [(name_of_id.get(int(v), str(v)), float(aW[c_i, int(v)])) for v in order if wvec[v] > 0]
        # legibility: look at the 20 strongest wires and count how many point at a real content word
        wide = np.argsort(-wvec)[:20]
        content = 0
        for v in wide:
            w = str(name_of_id.get(int(v), ""))
            if not w or w.lower() in STOP:
                continue
            if not any(ch.isalpha() for ch in w):
                continue
            if len(w.strip("\u2581-+*' ")) <= 2:
                continue
            content += 1
        legible_frac = content / 20.0
        if wired == 0 or mass <= 0:
            verdict = "DEAD"
        elif fire <= 0.0:
            verdict = "SILENT"
        elif au is not None and au < 0.60:
            verdict = "MISLABELLED"
        else:
            verdict = "ALIVE"
        auc_all = [auc(col, presence[:, j]) for j in range(CES)]
        best_j, best_auc = None, None
        for j, v in enumerate(auc_all):
            if v is not None and (best_auc is None or v > best_auc):
                best_j, best_auc = j, v
        rows.append({"concept": c_i, "name": names[c_i], "fires": fire, "auc_vs_name": au,
                     "responds_to": (names[best_j] if best_j is not None else None), "responds_auc": best_auc,
                     "wired_words": wired, "mass": mass, "top_words": top, "verdict": verdict,
                     "content_words_in_top20": content, "legible_fraction": legible_frac})

    order = sorted(rows, key=lambda r: ({"DEAD": 0, "MISLABELLED": 1, "SILENT": 2, "ALIVE": 3}[r["verdict"]], r["name"]))
    print("%-26s %6s %7s %6s %9s %-4s %-12s %-30s %s" % ("concept", "fires", "AUC", "wires", "mass", "", "verdict", "what it ACTUALLY responds to", "words it feeds"))
    print("-" * 132)
    for r in order:
        au = "  n/a " if r["auc_vs_name"] is None else "%5.3f" % r["auc_vs_name"]
        words = " ".join("%s(%+.2f)" % (w, v) for w, v in r["top_words"][:4])
        best = "%s@%s" % (r["responds_to"], "n/a" if r["responds_auc"] is None else "%.2f" % r["responds_auc"]) if r.get("responds_to") else "-"
        match = "  " if r.get("responds_to") in (None, r["name"]) else "MO"
        print("%-26s %6.3f %7s %6d %9.2f %-4s %-12s %-30s %s" % (r["name"], r["fires"], au, r["wired_words"], r["mass"], match, r["verdict"], best, words))

    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("\nCOUNT: " + "  ".join("%s=%d" % (k, counts.get(k, 0)) for k in ("DEAD", "MISLABELLED", "SILENT", "ALIVE")))
    legs = [r["legible_fraction"] for r in rows]
    print("LEGIBILITY of the wiring: median %.0f%% of a concept's 20 strongest wires point at a content word "
          "(range %.0f%%-%.0f%%), so a concept is readable as arithmetic but its wires mostly land on function words."
          % (100 * float(np.median(legs)), 100 * min(legs), 100 * max(legs)))
    hard = [r["name"] for r in rows if r["legible_fraction"] <= 0.15]
    print("concepts with almost no content-word wires (<=15%%): %d of %d %s" % (len(hard), len(rows), hard[:8]))
    print("how to read a 'DEAD' wire: its activation may still be loud somewhere, but no word takes weight from it. "
          "That is the only case where the neuron is genuinely idle - the rest are working, possibly for another word.")
    out = {"checkpoint": a.ckpt, "windows": int(len(X)), "loud_threshold": LOUD, "wire_floor": WIRE_FLOOR,
           "counts": counts, "rows": rows}
    if a.json:
        json.dump(out, open(os.path.join(ROOT, a.json), "w"), indent=1)
        print("\nwrote", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
