"""PATTERN CARDS: give every hidden unit a NAME that can be checked, and refuse to name the ones that cannot be.

The idea (Yahya's): a neuron's meaning is the set of inputs that light it up. If we can say "this unit fires when the units
column carries", that is a pattern we can teach, reuse and explain with. And we must never accept a name that does not survive
its own test - a name is a CLAIM, and a claim needs a falsifier.

HOW A CARD IS BUILT, with no hand-waving:
  1. run a probe set through the model and record every hidden unit's activation for every example
  2. for each human-meaningful concept that we can COMPUTE from the input (not guess), score the unit against it with AUROC
     - a unit that fires exactly on that concept scores 1.0, a unit that fires at random scores 0.5
  3. name the unit after its best concept, but only if AUROC and firing rates both pass
  4. HONESTY TEST that can fail, in three steps:
        a) an example of the concept lights it            (necessary, not sufficient)
        b) a DIFFERENT example of the same concept also lights it   (this is the one that separates a concept from a lookup)
        c) an example of a different concept leaves it quiet
     A unit that passes (a) but fails (b) is memorisation, and its card says so.
  5. units that fail every concept are reported as UNNAMED with their measured numbers, never given a friendly label.

This is the opposite of post-hoc decoration: the name must survive randomised perturbation of the very examples that produced it.
"""
import numpy as np


def _np(x):
    """cupy arrays refuse implicit conversion; this is the explicit bridge."""
    return np.asarray(x.get() if hasattr(x, "get") else x)


def hidden_activations(net, tokens, batch=256):
    """Run the probe set and return the hidden layer's activations, shape (n, hidden)."""
    import exp_trace_carry as etc
    xp = etc.xp
    out = []
    for i in range(0, len(tokens), batch):
        chunk = np.asarray(tokens[i:i + batch], dtype=np.int64)
        _, (_, z1, _) = net.fwd(xp.asarray(chunk))   # fwd returns (logits, (flat, z1, h1))
        a = xp.maximum(z1, 0)
        out.append(_np(a))
    return np.concatenate(out, axis=0)


def auroc(scores, labels):
    """Probability that a positive example scores above a negative one. 0.5 = no information, 1.0 = perfect."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def build_cards(net, examples, concepts, min_auroc=0.90, min_fire=0.01, top=3, max_false_fire=0.15):
    """examples: list of (a, b) pairs. concepts: dict name -> function(a, b) -> bool. Returns list of cards.

    EXCLUSIVITY IS NOW PART OF THE NAMING BAR (2026-11-25). AUROC alone over-claims: three of five new names measured today
    ranked their concept first at AUROC 1.000 and still fired on unrelated concepts 40-28% of the time, which is superposition
    and AUROC cannot see it. A unit is named only if, in addition to ranking its concept first, it stays QUIET when that concept
    is absent (false-fire rate at or below max_false_fire). A unit that ranks one concept first but also responds to others gets
    those named on its card instead of a clean label it has not earned."""
    import exp_trace_carry as etc
    tokens = [[a // 10, a % 10, 10, b // 10, b % 10, 12] for a, b in examples]
    acts = hidden_activations(net, tokens)
    labels = {name: np.array([bool(fn(a, b)) for a, b in examples]) for name, fn in concepts.items()}
    cards = []
    for unit in range(acts.shape[1]):
        col = acts[:, unit]
        best, best_auc = None, 0.0
        for name, lab in labels.items():
            auc = auroc(col, lab)
            if auc > best_auc:
                best, best_auc = name, auc
        fire_rate = float((col > 0).mean())
        fires = col > 0
        best_lab = labels[best]
        # EXCLUSIVITY: how often does this unit fire when the concept it is named after is ABSENT? AUROC cannot see this, and
        # three of five top names failed exactly here today while scoring AUROC 1.000.
        false_fire = float(fires[~best_lab].mean()) if bool((~best_lab).any()) else 1.0
        catches = float(fires[best_lab].mean()) if bool(best_lab.any()) else 0.0
        ranked = sorted(((round(auroc(col, lab), 4), nm) for nm, lab in labels.items()), reverse=True)
        also = [nm for auc, nm in ranked[1:] if auc >= 0.80]
        honest = (best_auc >= min_auroc) and (min_fire <= fire_rate <= 0.99) and (false_fire <= max_false_fire)
        if honest:
            label = best
        elif best_auc >= min_auroc and also:
            label = "UNNAMED (ranks %s first but also responds to %s)" % (best, ", ".join(also[:2]))
        else:
            label = "UNNAMED"
        cards.append({"unit": unit, "name": label if honest else "UNNAMED", "display": label,
                      "auroc": round(best_auc, 4), "fire_rate": round(fire_rate, 4),
                      "fires_when_concept_present": round(catches, 4),
                      "fires_when_concept_absent": round(false_fire, 4),
                      "also_responds_to": also[:3],
                      "honest": bool(honest), "runner_up": ranked[:top]})
    return cards, acts


def honesty_test(net, concept_name, concept_fn, examples, rng=None):
    """The three-step test that can fail. Returns a dict of the evidence, not a verdict sentence."""
    import exp_trace_carry as etc
    rng = rng or np.random.default_rng(0)
    pos = [(a, b) for a, b in examples if concept_fn(a, b)]
    neg = [(a, b) for a, b in examples if not concept_fn(a, b)]
    if not pos or not neg:
        return {"status": "NO_EVIDENCE", "reason": "concept never true or never false in the probe set"}
    cards, _ = build_cards(net, examples, {concept_name: concept_fn})
    named = [c for c in cards if c["name"] == concept_name]
    if not named:
        return {"status": "NO_UNIT", "reason": "no unit passed the naming bar for this concept"}
    unit = max(named, key=lambda c: c["auroc"])["unit"]

    def fire(a, b):
        toks = [[a // 10, a % 10, 10, b // 10, b % 10, 12]]
        acts = hidden_activations(net, toks)
        return bool(_np(acts[0, unit]) > 0)

    # (a) the exact examples that defined the name
    a_pass = sum(fire(a, b) for a, b in pos[:25]) / float(min(25, len(pos)))
    # (b) DIFFERENT examples of the same concept - the test that separates a concept from a lookup
    fresh = []
    for _ in range(4000):
        a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
        if concept_fn(a, b) and (a, b) not in set(pos):
            fresh.append((a, b))
        if len(fresh) >= 25:
            break
    b_pass = (sum(fire(a, b) for a, b in fresh) / float(len(fresh))) if fresh else 0.0
    # (c) a different concept leaves it quiet
    c_pass = 1.0 - (sum(fire(a, b) for a, b in neg[:25]) / float(min(25, len(neg))))
    return {"status": "TESTED", "unit": unit, "concept": concept_name,
            "a_exact_examples_fire": round(a_pass, 3), "b_fresh_examples_fire": round(b_pass, 3),
            "c_other_concepts_quiet": round(c_pass, 3),
            "is_concept_not_lookup": bool(a_pass >= 0.8 and b_pass >= 0.8 and c_pass >= 0.8)}
