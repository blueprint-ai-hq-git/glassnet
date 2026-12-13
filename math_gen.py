"""math_gen.py - Track B: procedural arithmetic & logic generator.
Every call draws FRESH random numbers/entities, so memorizing examples is useless -
the model must learn the actual procedures. English-only. Returns plain strings the
whole-example trainer formats with role markers. Used by Stage-A SFT, the ORPO
counterfactual generator, and the generalization benchmark (unseen draws)."""
import numpy as np

ENTITIES = ["apples", "camels", "books", "marbles", "coins", "trees", "cars",
            "workers", "candles", "flasks", "oranges", "stones", "engines",
            "boxes", "shells", "fans", "lanterns", "ropes", "bottles", "rulers"]
NAMES = ["Liam", "Maya", "Noah", "Zara", "Owen", "Lina", "Eshan", "Priya",
         "Tomas", "Aiko", "Yusuf", "Clara", "Ravi", "Nadia", "Omar", "Freya",
         "Diego", "Sana", "Ivan", "Lena"]

KINDS = ("add", "sub", "mul", "cmp", "multi")


def _fmt(n):
    return str(int(n))


def gen_add(rng):
    a, b = rng.integers(100, 99999, size=2)
    return {"q": "What is %d + %d? Show just the final sum." % (a, b),
            "a": "%d + %d = %d." % (a, b, a + b), "kind": "add", "nums": (a, b), "ans": a + b}


def gen_sub(rng):
    a, b = rng.integers(100, 99999, size=2)
    if a < b:
        a, b = b, a
    return {"q": "Compute %d - %d. Only the final result." % (a, b),
            "a": "%d - %d = %d." % (a, b, a - b), "kind": "sub", "nums": (a, b), "ans": a - b}


def gen_mul(rng):
    style = rng.integers(0, 2)
    if style == 0:
        a, b = rng.integers(11, 999), rng.integers(2, 99)
    else:
        a, b = rng.integers(100, 999), rng.integers(2, 9)
    return {"q": "Multiply: %d x %d. Final product only." % (a, b),
            "a": "%d x %d = %d." % (a, b, a * b), "kind": "mul", "nums": (a, b), "ans": a * b}


def gen_cmp(rng):
    a, b = rng.integers(100, 999999, size=2)
    while a == b:
        b = rng.integers(100, 999999)
    big, small = max(a, b), min(a, b)
    return {"q": "Which number is larger: %d or %d?" % (a, b),
            "a": "%d is larger than %d." % (big, small), "kind": "cmp",
            "nums": (a, b), "ans": big}


def gen_multi(rng):
    name = str(rng.choice(NAMES))
    ent = str(rng.choice(ENTITIES))
    a, b, c = rng.integers(20, 9000, size=3)
    ans = a + b - c
    return {"q": ("%s had %d %s. She bought %d more %s, then gave away %d %s. "
                  "How many %s does she have now?") % (name, a, ent, b, ent, c, ent, ent),
            "a": "She has %d %s now." % (ans, ent), "kind": "multi",
            "nums": (a, b, c), "ans": ans}


GENS = {"add": gen_add, "sub": gen_sub, "mul": gen_mul, "cmp": gen_cmp, "multi": gen_multi}


def gen_batch(kind, n, seed=None):
    """Fresh examples; seed=None means truly random every batch (anti-memorization)."""
    rng = np.random.default_rng(seed)
    return [GENS[kind](rng) for _ in range(n)]


def gen_mixed(n, seed=None):
    base = int(np.random.default_rng().integers(0, 2**31)) if seed is None else seed
    rng = np.random.default_rng(base)
    kinds = rng.choice(KINDS, size=n)
    return [GENS[k](np.random.default_rng(base + 977 + i)) for i, k in enumerate(kinds)]


# ---------------- needle/recall generator (Track A) ----------------
CODE_WORDS = ["zephyr", "quicksilver", "violet", "copper", "ember", "cobalt", "saffron",
              "marigold", "lantern", "kettle", "compass", "harbor", "orchid", "beacon"]
SUFFIXES = ["-7", "-2", "-9", " prime", " mk2", "-delta", "-zero", " nova"]


def gen_recall_conv(seed=None, n_facts=3):
    """A short conversation with n_facts buried atomic facts + a final quiz turn.
    Facts are fresh per call. Returns dict with conv turns, facts, quiz, answer."""
    rng = np.random.default_rng(seed)
    facts = []
    for _ in range(n_facts):
        code = str(rng.choice(CODE_WORDS)) + str(rng.choice(SUFFIXES))
        num = int(rng.integers(10, 99999))
        facts.append({"code": code, "num": num})
    turns = []
    for i, f in enumerate(facts):
        turns.append("<user> Quick one: my %s check number is %d. Remember it." % (f["code"], f["num"]))
        turns.append("<assistant> Stored: the %s check number is %d. I'll keep it." % (f["code"], f["num"]))
    fillers = [
        "<user> Anyway, what do you think about rainy days?\n<assistant> They can be calm and slow - good for reading.",
        "<user> I might go for a walk later.\n<assistant> A walk sounds good after all this talk.",
        "<user> The kettle is on over here.\n<assistant> Tea makes everything better.",
    ]
    rng.shuffle(np.array(fillers, dtype=object))
    turns += list(fillers[:2])
    ask_i = int(rng.integers(0, n_facts))
    f = facts[ask_i]
    quiz = "<user> Wait, what was my %s check number again?" % f["code"]
    ans = "Your %s check number was %d." % (f["code"], f["num"])
    turns.append(quiz)
    turns.append("<assistant> " + ans)
    return {"turns": turns, "fact": f, "quiz": quiz, "ans": ans, "n_turns": len(turns)}


if __name__ == "__main__":
    r = np.random.default_rng(0)
    for ex in gen_mixed(3, seed=1):
        print("[%s] %s -> %s" % (ex["kind"], ex["q"][:80], ex["a"]))
    rc = gen_recall_conv(seed=5)
    print("--- recall conv (%d turns):" % rc["n_turns"])
    print("  " + "\n  ".join(rc["turns"][:4]) + " ...")
    print("  quiz:", rc["quiz"], "| ans:", rc["ans"])
