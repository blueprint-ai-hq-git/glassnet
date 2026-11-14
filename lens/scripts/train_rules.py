"""Phase 2: the layer that was missing. Concepts -> SPARSE RULES -> answer.

The morning brief asks for three layers:
  A  concept layer, one neuron per NAMED concept, trained against that concept's label
  B  sparse rule layer, each rule wired to only 2-3 concepts, encouraged with an L1 penalty and pruned afterwards
  C  answer layer, each token a small weighted sum of rules

The project shipped A and C and skipped B, which is why `explain()` could only list concepts and not say "I said X
because of rule #7 and rule #12". This script builds B for real and measures the four gate numbers:

  G1 accuracy against the same model with the rule layer removed (the ablation)
  G2 average connections per rule, before and after pruning
  G3 how many rules a human has to read
  G4 whether each concept neuron still means what its name says

Everything is our own ops from lens/tensor.py. No library gradients, no autograd.

Every op used here is already gradient-checked in this repo (add, matmul, mul, relu, sigmoid, softmax_ce, sum_all);
the L1 term is written with relu only, because |w| = relu(w) + relu(-w) and there is no abs op.
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(HERE, "data", "chat", "prepared_mix_ctrl_honest"))

import lens.tensor as T
import chat_data as cd

W_WIN = 32
C = 36            # concept neurons, each with a name
R = int(os.environ.get("RULES", "96"))   # rules a human could read; the ablation found ~10 of 96 carry the model
K = 3             # concepts per rule
L1 = 0.30         # sparsity pressure on the concept->rule wires
# AR_L1: sparsity pressure on the rule->ANSWER rows. This was never applied before: the existing L1 only shrinks the
# concept->rule wires, so a rule could keep full answer weights while contributing nothing. Measured consequence: at 24
# rules one rule had a per-rule ablation loss of -0.650 (removing it RAISED accuracy by 0.65 points) and at 48/96 rules the
# median rule was worth exactly 0.000. A rule that helps nothing should be prunable by the objective itself.
AR_L1 = float(os.environ.get("AR_L1", "0"))
# TIED ANSWERS: the rule->answer matrix becomes a function of the CONCEPTS instead of a free (R, V) block.
# Why: with a free Ar, each rule owns a 12,002-dim vector, so a reader can verify WHEN a rule fires but not WHY that implies
# a particular word - the push direction is an arbitrary parameter unrelated to the rule's two named concepts. Tying it means
# the effective answer row of a rule is exactly the SUM of its wired concepts' output rows, so "this rule pushes X because
# concept A pushes X and concept B does not" becomes a checkable sentence. Parameter count also drops R*V -> C*V.
TIED = os.environ.get("TIED", "0") == "1"
# SEED control. Every number reported before this was ONE seed: the init, ablation-model and batch RNGs were hardcoded
# (7 / 11 / 3), so differences of half a point between arms could not be distinguished from run-to-run noise.
SEED = int(os.environ.get("SEED", "0"))
BATCH = 256
STEPS = int(os.environ.get("STEPS", "3000"))
LR = float(os.environ.get("LR", "0.30"))
POOL = os.environ.get("POOL", "mean")   # "last" keeps word order; "mean" is a bag of words; "both" is both
CONC_W = float(os.environ.get("CONC_W", "1.0"))   # weight on the concept-label loss
# Optional SCHEDULE: hold the concept loss high for the first CONC_WARM steps, then drop to CONC_LO. The idea is that a
# concept neuron that becomes honest early may stay honest while the token objective recovers the accuracy that the high
# weight costs: measured on 12 concepts, constant 1x gave 16.65% accuracy / 71.8% honesty, constant 5x gave 13.47% / 92.0%.
CONC_HI = float(os.environ.get("CONC_HI", CONC_W))
CONC_LO = float(os.environ.get("CONC_LO", "1.0"))
CONC_WARM = int(os.environ.get("CONC_WARM", "0"))

torch_free = True       # a reminder to anyone reading: nothing here imports a framework


def load():
    d = cd.build()
    corpus = os.environ["CHAT_DATA_DIR"]
    split = np.asarray(np.load(os.path.join(corpus, "split_matched_v1.npy")))
    if len(split) != len(d["bounds"]) - 1:
        raise SystemExit("split/corpus mismatch")
    Xtr, ytr = cd.make_windows(d["ids"], d["bounds"], split, W_WIN, which=0, max_windows=200000, seed=1)
    Xva, yva = cd.make_windows(d["ids"], d["bounds"], split, W_WIN, which=1, max_windows=4000, seed=2)
    with open(os.path.join(corpus, "vocab_v12000.json"), "r", encoding="utf-8") as f:
        v = json.load(f)
    if isinstance(v, dict):
        itos = [None] * (max(v.values()) + 1)
        for tok, i in v.items():
            itos[int(i)] = tok
    else:                       # the file is a plain list of tokens in id order
        itos = list(v)
    return (np.asarray(Xtr, dtype=np.int64), np.asarray(ytr, dtype=np.int64),
            np.asarray(Xva, dtype=np.int64), np.asarray(yva, dtype=np.int64), itos)


def concept_labels(X, ids, extra=None):
    """One column per concept. Computed from the ids, never guessed.

    `extra` adds POSITIONAL/STRUCTURAL columns to the token-presence ones. The reason: every token-presence concept is a
    bag-of-words property true in a median 16.3% of windows, and a next-token rule cannot use "contains the" as a reason
    as well as it can use "the last token is a question mark". Measured honesty for the bag-of-words set peaked at 84.0%
    and needed a 5x loss weight to get there, costing 1.86 points of accuracy.
    """
    L = np.zeros((len(X), len(ids) + (0 if extra is None else len(extra))), dtype=np.float32)
    for j, t in enumerate(ids):
        L[:, j] = (X == t).any(axis=1).astype(np.float32)
    if extra is not None:
        for k, fn in enumerate(extra):
            L[:, len(ids) + k] = fn(X)
    return L


KEEP = None     # concept column indices actually used; None = all 36 (SEL=1 loads them from honest_concepts.json)
# SEMANTIC WIRING: with COOC=1 a rule may only be wired to two concepts that actually co-occur in TRAINING data. The
# measured defect: of the 20 most influential rules in the unconstrained model, 5 joined statistically independent
# concepts and 3 joined pairs that are logically impossible (lift 0.00 for "last token is punctuation AND last token is a
# digit"). Those rules are readable in form and empty in content, and accuracy cannot tell the difference.
COOC = os.environ.get("COOC", "0") == "1"
LIFT_MIN = float(os.environ.get("LIFT_MIN", "1.5"))
MIN_COUNT = int(os.environ.get("MIN_COUNT", "20"))
LIFT = None     # (C, C) co-occurrence lift measured on training windows; set in main() before build()
FACET_ID = None     # facet label per concept ("shape"/"content"/"position"/"earlier"); enables CROSSFACET wiring
CROSSFACET = os.environ.get("CROSSFACET", "0") == "1"


def labels_sel(X, ids, extra=None):
    """Labels for the concepts in use. SEL=1 keeps only the concepts whose TRAIN-split probe said they are learnable,
    so every name in the model is one the input can actually support."""
    L = concept_labels(X, ids, extra)
    return L if KEEP is None else L[:, KEEP]


def pair_concepts(stoi):
    """The PAIR concept set, defined once so training and every analysis tool use the same functions.

    Every concept here is positional or a token pair, never a bag-of-words token count: with single-token concepts only
    16 of 66 concept pairs reached lift 1.5, so a rule joining them could not mean anything.
    """
    _dig = np.asarray([stoi[d] for d in "0123456789" if d in stoi], dtype=np.int64)
    _sym = np.asarray([stoi[c] for c in ",.?!:;'\"-()[]{}<>/*+=`_@#$%&|~^" if c in stoi], dtype=np.int64)
    _st = stoi.get("<|im_start|>", -1); _en = stoi.get("<|im_end|>", -1)
    _tag = np.asarray([t for t in (_st, _en) if t >= 0], dtype=np.int64)
    cands = [
        ("last token is punctuation",         lambda X: np.isin(X[:, -1], _sym).astype(np.float32)),
        ("last token is a digit",             lambda X: np.isin(X[:, -1], _dig).astype(np.float32)),
        ("last token is '?'",                 lambda X: (X[:, -1] == stoi.get("?", -1)).astype(np.float32)),
        ("last token is '.'",                 lambda X: (X[:, -1] == stoi.get(".", -1)).astype(np.float32)),
        ("previous token is punctuation",     lambda X: np.isin(X[:, -2], _sym).astype(np.float32)),
        ("previous token is a digit",         lambda X: np.isin(X[:, -2], _dig).astype(np.float32)),
        ("token before previous is punct",    lambda X: np.isin(X[:, -3], _sym).astype(np.float32)),
        ("last two tokens both punctuation",  lambda X: (np.isin(X[:, -1], _sym) & np.isin(X[:, -2], _sym)).astype(np.float32)),
        ("last two tokens both digits",       lambda X: (np.isin(X[:, -1], _dig) & np.isin(X[:, -2], _dig)).astype(np.float32)),
        ("last token repeats previous",       lambda X: (X[:, -1] == X[:, -2]).astype(np.float32)),
        ("window ends with a chat tag pair",  lambda X: (np.isin(X[:, -1], _tag) | np.isin(X[:, -2], _tag)).astype(np.float32) if len(_tag) else np.zeros(len(X), np.float32)),
        ("tag in last four positions",        lambda X: (np.isin(X[:, -4:], _tag).any(axis=1)).astype(np.float32) if len(_tag) else np.zeros(len(X), np.float32)),
    ]
    return [n for n, _ in cands], [f for _, f in cands]


def facet_concepts(stoi, itos):
    """Concepts chosen as near-independent FACETS, so a rule that ANDs two of them can mean something.

    Measured reason: with 12 positional/pair concepts the median rule pair lift was 0.72 and the heaviest rule was
    "previous token is punctuation AND last two tokens both digits" (lift 0.00, impossible). Concepts about the same token
    are mutually exclusive by construction, so their conjunctions are contradictions or tautologies. These 12 split into
    four FACETS - shape of the last token, content anywhere in the window, position of the chat tag, punctuation earlier in
    the window - so pairs from different facets can genuinely co-occur.
    """
    _dig = np.asarray([stoi[d] for d in "0123456789" if d in stoi], dtype=np.int64)
    _sym = np.asarray([stoi[c] for c in ",.?!:;'\"-()[]{}<>/*+=`_@#$%&|~^" if c in stoi], dtype=np.int64)
    _tag = np.asarray([t for t in (stoi.get("<|im_start|>", -1), stoi.get("<|im_end|>", -1)) if t >= 0], dtype=np.int64)
    _cap = np.asarray([i for i, t in enumerate(itos) if t and t.strip() and t.strip()[0].isupper()], dtype=np.int64)
    _long = np.asarray([i for i, t in enumerate(itos) if t and len(t.strip()) >= 6], dtype=np.int64)
    _long3 = np.asarray([i for i, t in enumerate(itos) if t and len(t.strip()) >= 3], dtype=np.int64)
    _apos = np.asarray([i for i, t in enumerate(itos) if t and ("'" in t or chr(8217) in t)], dtype=np.int64)
    cands = [
        # facet 1: SHAPE of the last token
        ("shape: last token is punctuation",  lambda X: np.isin(X[:, -1], _sym).astype(np.float32)),
        ("shape: last token is a digit",      lambda X: np.isin(X[:, -1], _dig).astype(np.float32)),
        ("shape: last token is capitalised",  lambda X: np.isin(X[:, -1], _cap).astype(np.float32)),
        ("shape: last token is 6+ chars",     lambda X: np.isin(X[:, -1], _long).astype(np.float32)),
        # facet 2: CONTENT anywhere in the window
        ("content: window has '$'",           lambda X: (X == stoi.get("$", -1)).any(axis=1).astype(np.float32)),
        ("content: window has '{'",           lambda X: (X == stoi.get("{", -1)).any(axis=1).astype(np.float32)),
        ("content: window has '\\'",          lambda X: (X == stoi.get("\\", -1)).any(axis=1).astype(np.float32)),
        ("content: window has <unk>",         lambda X: (X == stoi.get("<unk>", 0)).any(axis=1).astype(np.float32)),
        # facet 3: POSITION of structure
        ("position: chat tag in last 4",      lambda X: (np.isin(X[:, -4:], _tag).any(axis=1)).astype(np.float32) if len(_tag) else np.zeros(len(X), np.float32)),
        ("position: chat tag in last 8",      lambda X: (np.isin(X[:, -8:], _tag).any(axis=1)).astype(np.float32) if len(_tag) else np.zeros(len(X), np.float32)),
        # facet 4: EARLIER punctuation
        ("earlier: token at -2 is punct",     lambda X: np.isin(X[:, -2], _sym).astype(np.float32)),
        ("earlier: token at -3 is punct",     lambda X: np.isin(X[:, -3], _sym).astype(np.float32)),
        # --- 12 more, APPENDED so every earlier checkpoint still maps by name. With tied answers the answer matrix has rank
        # at most C, so the concept count is a hard channel width: 11 concepts is a narrow gate for 12,002 outputs.
        ("shape: last token is 3+ chars",     lambda X: np.isin(X[:, -1], _long3).astype(np.float32)),
        ("shape: last token has apostrophe",  lambda X: np.isin(X[:, -1], _apos).astype(np.float32)),
        ("shape: last token is a chat tag",   lambda X: np.isin(X[:, -1], _tag).astype(np.float32) if len(_tag) else np.zeros(len(X), np.float32)),
        ("content: window has ','",           lambda X: (X == stoi.get(",", -1)).any(axis=1).astype(np.float32)),
        ("content: window has '.'",           lambda X: (X == stoi.get(".", -1)).any(axis=1).astype(np.float32)),
        ("content: window has quote",         lambda X: (X == stoi.get(chr(34), -1)).any(axis=1).astype(np.float32)),
        ("content: window has 'the'",         lambda X: (X == stoi.get("the", -1)).any(axis=1).astype(np.float32)),
        ("position: chat tag in last 16",     lambda X: (np.isin(X[:, -16:], _tag).any(axis=1)).astype(np.float32) if len(_tag) else np.zeros(len(X), np.float32)),
        ("position: chat tag IS last token",  lambda X: np.isin(X[:, -1], _tag).astype(np.float32) if len(_tag) else np.zeros(len(X), np.float32)),
        ("earlier: token at -4 is punct",     lambda X: np.isin(X[:, -4], _sym).astype(np.float32)),
        ("earlier: token at -2 is a digit",   lambda X: np.isin(X[:, -2], _dig).astype(np.float32)),
        ("earlier: -2 and -3 both punct",     lambda X: (np.isin(X[:, -2], _sym) & np.isin(X[:, -3], _sym)).astype(np.float32)),
    ]
    return [n for n, _ in cands], [f for _, f in cands]


def clear_rule_mask(rng, shape=None, k=None):
    # NOTE: defaults must not be (C, R) here - Python evaluates default arguments once at definition time, which froze
    # the mask at 36 concept rows and crashed the 12-concept arm with a (12,96) vs (36,96) broadcast.
    shape = (C, R) if shape is None else shape
    k = K if k is None else k
    """Each rule is wired to exactly k concepts from the start, so "2-3 connections" is structural, not hoped for."""
    m = np.zeros(shape, dtype=np.float32)
    if CROSSFACET and FACET_ID is not None and len(FACET_ID) == shape[0]:
        # A rule must join two concepts from DIFFERENT facets. Same-facet positional concepts are mutually exclusive by
        # construction (a token is punctuation XOR a digit XOR long), so those conjunctions are contradictions (lift 0) or
        # tautologies. Measured: the model's second-heaviest rule was "shape: last token is punctuation AND shape: last
        # token is 6+ chars" at lift 0.00 whenever such a pair was available.
        pairs = [(i, j) for i in range(shape[0]) for j in range(i + 1, shape[0]) if FACET_ID[i] != FACET_ID[j]]
        # DISTINCT PAIRS: sample rule wire-sets WITHOUT replacement when there are enough legal pairs. With replacement,
        # two rules can share an identical concept pair; under tied answers their answer rows are then literally identical,
        # which is what made every rule dispensable (median per-rule ablation loss 0.000 on three seeds). Distinct pairs
        # remove the cheapest form of redundancy without touching anything else.
        if os.environ.get("DISTINCT_PAIRS", "0") == "1" and len(pairs) >= shape[1]:
            perm = rng.permutation(len(pairs))[:shape[1]]
        else:
            perm = rng.choice(len(pairs), size=shape[1], replace=True)
        pick = perm
        for r, ci in enumerate(pick):
            i, j = pairs[int(ci)]
            m[i, r] = 1.0; m[j, r] = 1.0
            if k > 2:
                rest = [c for c in range(shape[0]) if FACET_ID[c] not in (FACET_ID[i], FACET_ID[j])] or \
                       [c for c in range(shape[0]) if c not in (i, j)]
                for c in rng.choice(rest, size=min(k - 2, len(rest)), replace=False):
                    m[c, r] = 1.0
        print("CROSSFACET: every rule joins concepts from different facets (%d legal pairs)" % len(pairs), flush=True)
        return m
    if COOC and LIFT is not None and shape[0] == LIFT.shape[0]:
        cand = [(i, j) for i in range(shape[0]) for j in range(i + 1, shape[0])
                if LIFT[i, j] >= LIFT_MIN and LIFT[i, j] > 0]
        if not cand:
            raise SystemExit("COOC: no concept pair reaches lift %.2f - refusing to fall back to random wiring, because a "
                             "silently unwired mask looks identical to a working one on accuracy alone" % LIFT_MIN)
        else:
            w = np.asarray([LIFT[i, j] for i, j in cand], dtype=np.float64)
            w = w / w.sum()
            pick = rng.choice(len(cand), size=shape[1], replace=True, p=w)
            for r, ci in enumerate(pick):
                i, j = cand[int(ci)]
                m[i, r] = 1.0
                m[j, r] = 1.0
                if k > 2:                       # keep the declared width honest if k>2
                    rest = [c for c in range(shape[0]) if c not in (i, j)]
                    for c in rng.choice(rest, size=k - 2, replace=False):
                        m[c, r] = 1.0
            print("COOC: wired every rule to a concept pair with lift >= %.2f (%d candidate pairs, counts >= %d)"
                  % (LIFT_MIN, len(cand), MIN_COUNT), flush=True)
            return m
    for r in range(shape[1]):
        picks = rng.choice(shape[0], size=k, replace=False)
        m[picks, r] = 1.0
    return m


def build(V, D, rng):
    global LIFT
    p = {}
    p["emb"] = T.Tensor(rng.standard_normal((V, D)).astype(np.float32) * 0.02, requires_grad=True, name="emb")
    pin = D * 2 if POOL == "both" else D       # POOL=both feeds mean and last-token embeddings together
    p["Wc"] = T.Tensor((rng.standard_normal((pin, C)) / np.sqrt(pin)).astype(np.float32), requires_grad=True,
                       name="Wc")
    p["bc"] = T.Tensor(np.zeros(C, dtype=np.float32), requires_grad=True, name="bc")
    mask = clear_rule_mask(rng, (C, R), K)
    p["Wr"] = T.Tensor(((rng.standard_normal((C, R)) / np.sqrt(K)) * mask).astype(np.float32), requires_grad=True,
                       name="Wr")
    p["br"] = T.Tensor(np.zeros(R, dtype=np.float32), requires_grad=True, name="br")
    if TIED:
        p["Ao"] = T.Tensor((rng.standard_normal((C, V)) / np.sqrt(C)).astype(np.float32) * 0.5, requires_grad=True,
                           name="Ao")
        p["maskT"] = T.Tensor(np.ascontiguousarray(mask.T.copy()), requires_grad=False)
    else:
        p["Ar"] = T.Tensor((rng.standard_normal((R, V)) / np.sqrt(R)).astype(np.float32) * 0.5, requires_grad=True,
                           name="Ar")
    p["mask"] = mask
    return p


def forward(p, X, mask_t):
    """emb -> mean over the window -> concept layer -> SPARSE RULES -> answer. Every op is ours.

    Mean pooling is written the long way, by summing one embedding lookup per position and scaling by 1/W, because our
    tensor module has no reduce-along-axis op for a 3-D stack. 32 lookups per batch is cheap and it is honest arithmetic.
    """
    V, D = p["emb"].shape
    Wn = X.shape[1]
    # ids must be (n, 1) here, not (n,): the embedding backward reshapes its gradient to (N, W, D) and a flat index
    # array gives "array is not broadcastable to correct shape"
    parts = [T.embedding(p["emb"], np.asarray(X[:, t:t + 1], dtype=np.int64), 1, D) for t in range(Wn)]
    summed = parts[0]
    for q in parts[1:]:
        summed = T.add(summed, q)
    pooled = T.scale_cols(summed, T.Tensor(np.full(D, 1.0 / Wn, dtype=np.float32), requires_grad=False))
    if POOL == "both":
        # BOTH is the point: the concept layer names window contents ("this window contains the") so it needs the WINDOW,
        # while the rule layer needs ORDER so it needs the LAST token. Feeding only one of them makes the other worse -
        # measured: mean pool gave concept honesty 86.5% but accuracy 9.20%, last-token pool gave accuracy 15.38% but
        # honesty 70.7%. Both is a (n, 2D) concept input.
        last = T.embedding(p["emb"], np.asarray(X[:, Wn - 1:Wn], dtype=np.int64), 1, D)
        pooled = T.concat([pooled, last], axis=1)
        concepts = T.sigmoid(T.add(T.matmul(pooled, p["Wc"]), p["bc"]))
        Wmasked = T.mul(p["Wr"], mask_t)
        rules = T.relu(T.add(T.matmul(concepts, Wmasked), p["br"]))
        logits = T.matmul(rules, T.matmul(p["maskT"], p["Ao"])) if TIED else T.matmul(rules, p["Ar"])
        return concepts, rules, logits, Wmasked
    if POOL == "last":
        # ORDER PRESERVED. Mean pooling over 32 tokens destroys word order and a next-token predictor cannot beat the
        # frequency prior without it. This branch was missing from THIS function for one run: my earlier patch matched
        # the ablation function and silently did nothing here, which showed up as two "different" runs printing
        # identical losses. Identical losses across a changed input is the tell that the change never applied.
        pooled = T.embedding(p["emb"], np.asarray(X[:, Wn - 1:Wn], dtype=np.int64), 1, D)
    concepts = T.sigmoid(T.add(T.matmul(pooled, p["Wc"]), p["bc"]))
    Wmasked = T.mul(p["Wr"], mask_t)
    rules = T.relu(T.add(T.matmul(concepts, Wmasked), p["br"]))
    logits = T.matmul(rules, T.matmul(p["maskT"], p["Ao"])) if TIED else T.matmul(rules, p["Ar"])
    return concepts, rules, logits, Wmasked


def l1_of(Wmasked):
    """|w| = relu(w) + relu(-w), summed. sub() needs matching shapes, so the zero is built at Wmasked's shape.

    The mask is already applied, so only real connections are penalised - a rule with 3 wires pays for 3 wires.
    """
    w = np.asarray(T.backend.to_cpu(Wmasked.data))
    zero = T.Tensor(T.backend.to_dev(np.zeros_like(w)), requires_grad=False)
    return T.add(T.sum_all(T.relu(Wmasked)), T.sum_all(T.relu(T.sub(zero, Wmasked))))


def mse(a, y):
    """Mean squared error as a SCALAR tensor. Scalar-times-scalar keeps the loss a shape () tensor, which is what
    softmax_ce returns; a (1,1) result cannot be added to it (add only allows equal shapes)."""
    d = T.sub(a, T.Tensor(y, requires_grad=False))
    return T.mul(T.sum_all(T.mul(d, d)), T.Tensor(np.asarray(1.0 / y.size, dtype=np.float32), requires_grad=False))


def evaluate(p, X, y, ids, mask_t, extra=None):
    """Accuracy plus BALANCED concept accuracy.

    Plain accuracy on a concept is a trap here: the median concept in this set is true in only 16.3% of windows, so a
    neuron that always says NO scores 83.7% and looks better than the 79.2% the model actually scored. Measured, then
    replaced with balanced accuracy = mean(recall on positives, recall on negatives), which a dead neuron cannot game
    (it scores 50%).
    """
    hit = 0
    # Size the counters from the LABEL WIDTH the model actually produces, never from a name list. Three crashes in two
    # days came from this: len(ids) ignored the positional columns (26 vs 36), then the name list ignored SEL's slice
    # (36 vs 12). The authoritative width is what labels_sel returns for one batch.
    _probe_lab = labels_sel(X[:1], ids, extra)
    C_ = _probe_lab.shape[1]
    tp = np.zeros(C_); pos = np.zeros(C_); tn = np.zeros(C_); neg = np.zeros(C_)
    for i in range(0, len(X), 200):
        xb, yb = X[i:i + 200], y[i:i + 200]
        concepts, _, logits, _ = forward(p, xb, mask_t)
        lg = np.asarray(T.backend.to_cpu(logits.data), dtype=np.float64)
        hit += int((lg.argmax(axis=1) == yb).sum())
        pred = (np.asarray(T.backend.to_cpu(concepts.data), dtype=np.float64) > 0.5).astype(np.float64)
        lab = labels_sel(xb, ids, extra)
        tp += (pred * lab).sum(axis=0)
        pos += lab.sum(axis=0)
        tn += ((1 - pred) * (1 - lab)).sum(axis=0)
        neg += (1 - lab).sum(axis=0)
    tpr = np.divide(tp, pos, out=np.full(C_, 0.5), where=pos > 0)
    tnr = np.divide(tn, neg, out=np.full(C_, 0.5), where=neg > 0)
    bal = 100.0 * 0.5 * (tpr + tnr)
    return 100.0 * hit / len(X), bal


def main():
    global C, KEEP, LIFT, FACET_ID   # LIFT must be global: without this the mask branch silently fell back to random wiring
    Xtr, ytr, Xva, yva, itos = load()
    V = len(itos)
    D = 128
    rng = np.random.default_rng(7 + SEED)

    # concept ids: the 36 most frequent tokens, each with a name a person can check
    counts = np.bincount(Xtr.ravel(), minlength=V)
    order = [int(i) for i in np.argsort(counts)[::-1] if itos[int(i)] and itos[int(i)].strip()]
    # RICH=1: half the concepts become positional/structural, which a next-token rule can use as a reason
    rich = os.environ.get("RICH", "0") == "1"
    stoi = {t: i for i, t in enumerate(itos) if t is not None}
    pair = os.environ.get("PAIR", "0") == "1"
    facet = os.environ.get("FACET", "0") == "1"
    if facet:
        C = int(os.environ.get("FACET_C", 12))
        names_all, fns_all = facet_concepts(stoi, itos)
        C = min(C, len(names_all))
        extra = fns_all[:C]
        names = names_all[:C]
        if os.environ.get("FACET_SEL", "0") == "1":
            # Drop any concept the DATA cannot support, before training. Measured: 'shape: last token is capitalised' is
            # present in 0.00% of 20,000 training windows (the corpus vocabulary is lowercased), so its concept neuron could
            # only ever sit at 50% honesty - reported earlier as a "dead concept" when the label itself was empty.
            n = min(20000, len(Xtr))
            L = np.zeros((n, C), dtype=np.float32)
            for k in range(C):
                L[:, k] = extra[k](np.asarray(Xtr[:n], dtype=np.int64))
            prev = L.mean(axis=0)
            keep_mask = prev > 0.0
            dropped = [names[k] for k in range(C) if not keep_mask[k]]
            kept = [k for k in range(C) if keep_mask[k]]
            extra = [extra[k] for k in kept]
            names = [names[k] for k in kept]
            C = len(names)
            print("FACET_SEL: dropped %d concept(s) with zero prevalence on %d TRAIN windows: %s"
                  % (len(dropped), n, "; ".join(dropped) if dropped else "none"), flush=True)
            print("FACET_SEL: prevalence of the kept set: %s"
                  % ", ".join("%s %.2f%%" % (names[k], 100.0 * prev[kept[k]]) for k in range(C)), flush=True)
        ids = []
        FACET_ID = [n.split(":")[0] for n in names]
        print("FACET: %d concepts across 4 facets (shape/content/position/earlier): %s" % (C, "; ".join(names)), flush=True)
    elif pair:
        # PAIR=1: every concept is POSITIONAL or a token PAIR. Definitions live in pair_concepts() at module scope so the
        # training script and every analysis tool share one copy - the pilot run of this arm was void because the local
        # copy had a duplicated concept ("last two tokens both punctuation" and "punctuation then punctuation" were the
        # same test), leaving 11 distinct concepts named 12.
        C = int(os.environ.get("PAIR_C", 12))
        names_all, fns_all = pair_concepts(stoi)
        C = min(C, len(names_all))
        extra = fns_all[:C]
        names = names_all[:C]
        ids = []
        print("PAIR: %d distinct positional/pair concepts: %s" % (C, "; ".join(names)), flush=True)
    if rich:
        n_tok = C - 10          # 10 positional predicates below, so 26 token concepts keep the total at C=36
        ids = order[:n_tok]
        names = ["window contains '%s'" % itos[i].strip() for i in ids]
        digit_ids = np.asarray([stoi[d] for d in "0123456789" if d in stoi], dtype=np.int64)
        sym_ids = np.asarray([stoi[c] for c in ",.?!:;'\"-()[]{}<>/*+=`_@#$%&|~^" if c in stoi], dtype=np.int64)
        im_start = stoi.get("<|im_start|>", -1)
        im_end = stoi.get("<|im_end|>", -1)
        unk = stoi.get("<unk>", 0)

        def f_last_punct(X):
            last = X[:, -1]
            return np.isin(last, sym_ids).astype(np.float32)

        def f_last_digit(X):
            return np.isin(X[:, -1], digit_ids).astype(np.float32)

        def f_last_q(X):
            return (X[:, -1] == stoi.get("?", -1)).astype(np.float32)

        def f_last_dot(X):
            return (X[:, -1] == stoi.get(".", -1)).astype(np.float32)

        def f_has_start(X):
            return (X == im_start).any(axis=1).astype(np.float32) if im_start >= 0 else np.zeros(len(X), np.float32)

        def f_has_end(X):
            return (X == im_end).any(axis=1).astype(np.float32) if im_end >= 0 else np.zeros(len(X), np.float32)

        def f_three_punct(X):
            return (np.isin(X, sym_ids).sum(axis=1) >= 3).astype(np.float32)

        def f_adjacent_duplicate(X):
            return (X[:, 1:] == X[:, :-1]).any(axis=1).astype(np.float32)

        def f_has_unk(X):
            return (X == unk).any(axis=1).astype(np.float32)

        def f_last_two_same(X):
            return (X[:, -1] == X[:, -2]).astype(np.float32)

        extra = [f_last_punct, f_last_digit, f_last_q, f_last_dot, f_has_start, f_has_end,
                 f_three_punct, f_adjacent_duplicate, f_has_unk, f_last_two_same]
        names += ["last token is punctuation", "last token is a digit", "last token is '?'", "last token is '.'",
                  "window contains <|im_start|>", "window contains <|im_end|>", "window has 3+ punctuation tokens",
                  "window has adjacent duplicate tokens", "window contains <unk>", "last two tokens are identical"]
        ids = list(ids)
    elif not pair and not facet:
        ids = order[:C]
        names = ["window contains '%s'" % itos[i].strip() for i in ids]
        extra = None
    # GUARD: the concept branch chain silently overwrote a requested concept set THREE times today (pair, facet), each
    # time caught only by inspecting the saved checkpoint. Assert the set is self-consistent before any training starts.
    assert len(names) == C, "concept set has %d names but C=%d" % (len(names), C)
    assert len(set(names)) == C, "concept set contains duplicate names: %s" % names
    _probe = labels_sel(np.asarray(Xtr[:2], dtype=np.int64), ids, extra)
    assert _probe.shape[1] == C, "labels produce %d columns but C=%d - the requested concept set was overwritten" % (_probe.shape[1], C)
    print("concept set verified: %d distinct concepts, labels produce %d columns: %s"
          % (C, _probe.shape[1], "; ".join(names[:3]) + (" ..." if C > 3 else "")), flush=True)
    if os.environ.get("SEL", "0") == "1":
        sel = json.load(open(os.path.join(HERE, "lens", "runs", "honest_concepts.json")))
        KEEP = list(sel["keep"])
        C = len(KEEP)
        names = [names[j] for j in KEEP]
        ids = list(ids) if isinstance(ids, list) else ids
        print("SEL: keeping %d of 36 concepts, chosen by a TRAIN-split probe only: %s"
              % (C, "; ".join(names)), flush=True)
    print("concepts: %d, rules: %d, connections per rule: %d (structural), SEED %d" % (C, R, K, SEED), flush=True)

    if COOC:
        # lift measured on TRAINING windows only, so the wiring rule cannot see the held-out split
        Lsub = labels_sel(Xtr[:20000], ids, extra)
        pc = np.clip(Lsub.mean(axis=0), 1e-6, 1 - 1e-6)
        joint = (Lsub.T @ Lsub) / len(Lsub)
        LIFT = joint / np.outer(pc, pc)
        for i in range(LIFT.shape[0]):
            for j in range(LIFT.shape[0]):
                if i != j and joint[i, j] * len(Lsub) < MIN_COUNT:
                    LIFT[i, j] = 0.0
        print("COOC: lift matrix from %d TRAIN windows" % len(Lsub), flush=True)
        assert LIFT is not None, "LIFT did not reach module scope"
    p = build(V, D, rng)
    mask_t = T.Tensor(p["mask"], requires_grad=False)
    params = [p[k] for k in (("emb", "Wc", "bc", "Wr", "br", "Ao") if TIED else ("emb", "Wc", "bc", "Wr", "br", "Ar"))]
    nparam = sum(int(np.prod(pp.shape)) for pp in params)
    print("parameters: %d" % nparam, flush=True)

    # ablation reference: the same network with the rule layer removed (concepts -> answer directly)
    p_abl = build(V, D, np.random.default_rng(11 + SEED))
    p_abl["A0"] = T.Tensor((rng.standard_normal((C, V)) / np.sqrt(C)).astype(np.float32) * 0.5, requires_grad=True,
                           name="A0")
    abl_params = [p_abl[k] for k in ("emb", "Wc", "bc", "A0")]

    def forward_abl(p_, X):
        Wn = X.shape[1]
        if POOL == "both":
            _last = T.embedding(p_["emb"], np.asarray(X[:, Wn - 1:Wn], dtype=np.int64), 1, D)
        if POOL == "last":
            pooled = T.embedding(p_["emb"], np.asarray(X[:, Wn - 1:Wn], dtype=np.int64), 1, D)
        else:
            parts = [T.embedding(p_["emb"], np.asarray(X[:, t:t + 1], dtype=np.int64), 1, D) for t in range(Wn)]
            summed = parts[0]
            for q in parts[1:]:
                summed = T.add(summed, q)
            pooled = T.scale_cols(summed, T.Tensor(np.full(D, 1.0 / Wn, dtype=np.float32), requires_grad=False))
        if POOL == "both":
            pooled = T.concat([pooled, _last], axis=1)
        concepts = T.sigmoid(T.add(T.matmul(pooled, p_["Wc"]), p_["bc"]))
        return concepts, T.matmul(concepts, p_["A0"])

    def train(p_, prm, steps, with_rules=True, tag=""):
        m = {pp.name: np.zeros_like(np.asarray(T.backend.to_cpu(pp.data))) for pp in prm}
        v = {pp.name: np.zeros_like(m[pp.name]) for pp in prm}
        r = np.random.default_rng(3 + SEED)
        for step in range(1, steps + 1):
            idx = r.integers(0, len(Xtr), size=BATCH)
            xb, yb = Xtr[idx], ytr[idx]
            lab = labels_sel(xb, ids, extra)
            if with_rules:
                concepts, rules, logits, Wmasked = forward(p_, xb, mask_t)
            else:
                concepts, logits = forward_abl(p_, xb)
                Wmasked = None
            cw = (CONC_HI if step <= CONC_WARM else CONC_LO) if CONC_WARM > 0 else CONC_W
            loss = T.add(T.softmax_ce(logits, yb), T.mul(mse(concepts, lab), T.Tensor(np.asarray(cw, dtype=np.float32), requires_grad=False)))
            if with_rules:
                loss = T.add(loss, T.mul(l1_of(Wmasked),
                                         T.Tensor(np.asarray(L1 / (C * R), dtype=np.float32), requires_grad=False)))
                if AR_L1 > 0:
                    # per-ROW pressure: l1 of each rule's answer row, averaged over rules, so whole rows can die
                    _ar = p_["Ao"] if TIED else p_["Ar"]
                    _zero = T.Tensor(T.backend.to_dev(np.zeros_like(np.asarray(T.backend.to_cpu(_ar.data)))),
                                     requires_grad=False)
                    _rowmass = T.sum_all(T.add(T.relu(_ar), T.relu(T.sub(_zero, _ar))))
                    loss = T.add(loss, T.mul(_rowmass, T.Tensor(np.asarray(AR_L1 / (R * V), dtype=np.float32),
                                                                requires_grad=False)))
            for pp in prm:
                pp.grad = None
            loss.backward()
            for pp in prm:
                g = np.asarray(T.backend.to_cpu(pp.grad), dtype=np.float32)
                m[pp.name] = 0.9 * m[pp.name] + 0.1 * g
                v[pp.name] = 0.999 * v[pp.name] + 0.001 * (g * g)
                mh = m[pp.name] / (1 - 0.9 ** step)
                vh = v[pp.name] / (1 - 0.999 ** step)
                pp.data = pp.data - T.backend.to_dev((LR * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32))
            if step % 500 == 0:
                print("  %s step %d  loss %.4f" % (tag, step, float(np.asarray(T.backend.to_cpu(loss.data)))), flush=True)

    t0 = time.time()
    train(p, params, STEPS, True, "rules")
    acc, cacc = evaluate(p, Xva, yva, ids, mask_t, extra)
    mode_id = int(np.bincount(ytr).argmax())
    const = 100.0 * float((yva == mode_id).mean())
    print("\nBASELINE    : always predicting token id %d scores %.2f%% on the same held-out windows"
          % (mode_id, const), flush=True)
    # the honest bar for a concept: always-NO scores 1-prevalence, i.e. high; a dead neuron scores 50 on balanced
    lab_all = labels_sel(Xva, ids, extra)
    prev = lab_all.mean(axis=0)
    plain_always_no = 100.0 * (1.0 - prev).mean()
    print("CONCEPT BAR : always answering NO would score %.1f%% plain accuracy, and a dead neuron scores 50.0%% balanced"
          % plain_always_no, flush=True)
    print("WITH rules  : held-out next-token accuracy %.2f%%   concept BALANCED accuracy %.1f%% (mean over %d concepts)"
          % (acc, cacc.mean(), C), flush=True)
    train(p_abl, abl_params, STEPS, False, "ablation")
    hit = 0
    for i in range(0, len(Xva), 200):
        _, lg_t = forward_abl(p_abl, Xva[i:i + 200])
        lg = np.asarray(T.backend.to_cpu(lg_t.data), dtype=np.float64)
        hit += int((lg.argmax(axis=1) == yva[i:i + 200]).sum())
    acc_abl = 100.0 * hit / len(Xva)
    print("WITHOUT rules: held-out next-token accuracy %.2f%%  (ablation: concept layer straight to the answer)"
          % acc_abl, flush=True)

    # G2/G3: prune each rule to its 2 strongest concepts and report what is left to read
    Wr = np.asarray(T.backend.to_cpu(p["Wr"].data), dtype=np.float64)
    mask = p["mask"]
    before = int(mask.sum() / R)
    for r in range(R):
        cols = np.flatnonzero(mask[:, r])
        order_r = cols[np.argsort(-np.abs(Wr[cols, r]))]
        for c in order_r[2:]:
            Wr[c, r] = 0.0
    after = int((np.abs(Wr) > 0).sum() / R)
    print("connections per rule: %d before pruning, %d after (prune to 2)" % (before, after))
    used = int((np.abs(Wr).sum(axis=0) > 0).sum())
    print("rules a human must read: %d of %d fire at all; each rule names its 2 concepts" % (used, R))

    # G4: concept honesty, per concept, on held-out data
    worst = np.argsort(cacc)[:5]
    print("\nconcept honesty, worst five:")
    for j in worst:
        print("  %-38s balanced %.1f%%  (true in %.1f%% of windows)" % (names[j], cacc[j], 100.0 * prev[j]))
    print("concept honesty: BALANCED mean %.1f%%, min %.1f%% (50 = a dead neuron, 100 = perfect)"
          % (cacc.mean(), cacc.min()))

    TAG = os.environ.get("TAG", "")     # per-run checkpoint tag: every run must keep its own weights
    OUT_CK = os.path.join(HERE, "lens", "runs", ("rules_%s.npz" % TAG) if TAG else "rules_v1.npz")
    np.savez(OUT_CK,
             emb=np.asarray(T.backend.to_cpu(p["emb"].data)), Wc=np.asarray(T.backend.to_cpu(p["Wc"].data)),
             bc=np.asarray(T.backend.to_cpu(p["bc"].data)), Wr=Wr, br=np.asarray(T.backend.to_cpu(p["br"].data)),
             # always save the EFFECTIVE (R, V) answer matrix so every analysis tool works unchanged; with TIED it is the
             # mask times the concept output rows, i.e. each rule's row is literally the sum of its concepts' rows
             Ar=(np.asarray(T.backend.to_cpu(T.matmul(p["maskT"], p["Ao"]).data)) if TIED
                 else np.asarray(T.backend.to_cpu(p["Ar"].data))), names=np.asarray(names), ids=np.asarray(ids),
             acc=acc, acc_ablation=acc_abl, conn_before=before, conn_after=after,
             concept_acc=cacc, cacc_mean=float(cacc.mean()))
    print("VERDICT: %s (with-rules %.2f%% vs trivial %.2f%% vs ablation %.2f%%)"
          % ("BEATS the trivial baseline" if acc > const else "DOES NOT BEAT the trivial baseline",
             acc, const, acc_abl))
    print("VERDICT: %s   (with-rules %.2f%% | trivial constant %.2f%% | ablation %.2f%%)"
          % ("BEATS the trivial baseline" if acc > const else "DOES NOT BEAT the trivial baseline",
             acc, const, acc_abl))
    print("\nsaved %s   (%.1f s total)" % (os.path.relpath(OUT_CK, HERE), time.time() - t0))


if __name__ == "__main__":
    main()
