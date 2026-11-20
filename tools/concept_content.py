"""What does each concept neuron actually DO? Print the words it promotes and check them against its trained list.

The honesty gap (docs/history/SHIPPED-VERIFY.md) says concepts are 0.999 faithful to their trained word lists and 0.59-0.64 honest on
unseen synonyms. This answers the concrete version of that question, per neuron: when concept c fires, WHICH TOKENS does it push up?

A concept's effect on the logits is exactly its row of answer.W, so no sampling or ablation is needed and nothing is reconstructed by
hand: the matrix is the model's own.

Usage: python tools/concept_content.py --ckpt PATH [--top 12]
"""
import sys, os, argparse, json
import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    os.chdir(ROOT)
    import chat_data
    d = chat_data.build()
    vocab = d["vocab"]
    c = np.load(a.ckpt, allow_pickle=True)
    W = c["answer.W"].astype(np.float64)
    spec = json.load(open("lens/runs/chat/concept_spec_wide60.json"))
    names = [x["name"] for x in spec["kept"]]
    words = {x["name"]: set(x["words"]) for x in spec["kept"]}
    vmap = {w: i for i, w in enumerate(vocab)}
    # A FIXED, STATED heuristic for "code or maths token". Pure-symbol tokens, plus a named keyword list. Anything else counts as prose.
    CODE_KW = set("""python import def self print arr sqrt frac pi solve equation sides unit answer param public list
        return class while for if else elif none true false lambda int str float range len sum max min abs round
        alpha beta gamma delta theta sigma mu lambda var let const function void null nil end begin mathbf mathrm
        cdot times cdot pm leq geq neq approx infty sum prod int lim log ln exp sin cos tan""".split())
    def is_code(tok):
        t = (tok or "").strip()
        if not t:
            return False
        if not any(ch.isalnum() for ch in t):
            return True
        return t.lower() in CODE_KW
    K = W.shape[0]
    print("checkpoint: %s | concepts %d | answer.W %s" % (os.path.basename(a.ckpt), K, W.shape))
    print("\nper concept: the %d tokens it promotes most, and how many of its own trained tokens appear there" % a.top)
    hits, promoted_all = 0, []
    code_concepts, code_shares = 0, []
    for i, nm in enumerate(names[:K]):
        row = W[i]
        order = np.argsort(row)[::-1][:a.top]
        toks = [vocab[j] for j in order]
        promoted_all.append(set(toks))
        own = words.get(nm, set())
        overlap = own & set(toks)
        if overlap:
            hits += 1
        n_code = sum(1 for t in toks if is_code(t))
        code_shares.append(n_code / max(1, len(toks)))
        if n_code:
            code_concepts += 1
        print("  %-20s promotes: %s" % (nm, " ".join(repr(t) for t in toks[:8])))
        if overlap:
            print("  %-20s   own tokens promoted: %s" % ("", ", ".join(sorted(overlap))))
    print("\nC1 check: concepts whose own trained tokens appear in their top-%d promoted set: %d of %d" % (a.top, hits, K))
    # C2: are the concepts distinct, or do they all promote the same generic tokens?
    uniq = len({frozenset(s) for s in promoted_all})
    print("C2 check: distinct promoted sets: %d of %d concepts" % (uniq, K))
    print("C1 aggregate: concepts promoting >=1 of their own tokens: %d of %d" % (hits, K))
    print("C2 aggregate: concepts with >=1 code/math token in their top set: %d of %d" % (code_concepts, K))
    print("C3 aggregate: median code/math share of a concept's top set: %.3f" % float(np.median(code_shares)))
    json.dump({"ckpt": a.ckpt, "own_token_hits": hits, "distinct_sets": uniq, "K": K},
              open("lens/runs/CONCEPT-CONTENT.json", "w"), indent=1)


if __name__ == "__main__":
    main()
