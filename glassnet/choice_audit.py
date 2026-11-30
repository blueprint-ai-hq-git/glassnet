"""Audit the part that CHOOSES, not just the vocabulary.

What was missing until now
--------------------------
`honesty()` audits the concept layer: which of the 14 named neurons really answer to their label. That is the vocabulary.
It says nothing about the second decision - given those concepts, why THIS class and not the runner-up. `explain()` prints
"I said coat because rule 7 and rule 12 fired", but that was decoration until someone tested whether removing rule 7 or 12
actually changes the answer. This module is that test.

How the choice is wired (exactly, no approximation)
--------------------------------------------------
The answer layer is linear in the rule activations:

    logit[v] = b_answer[v] + sum_r r[r] * W_answer[r, v]

so rule r's exact contribution to class v is `r[r] * W_answer[r, v]`. No gradient surrogate is needed: a rule can be
DELETED by zeroing its row of W_answer, which removes that rule's vote and nothing else. That is what makes a real
faithfulness test possible here and impossible in most models.

The null control is the whole point
-----------------------------------
Deleting the rule with the largest contribution will usually change a near-tie, so "it changed" is not evidence. Each
deletion is therefore compared against deleting a RANDOM rule matched on |contribution| (within a tolerance band), so the
question becomes: does the CITED rule matter more than an equally-sized rule the explanation did not cite? If the two
flip rates are the same, the explanation is not telling you what decided the answer.
"""
import numpy as np

from .tensor import Tensor, to_numpy


def _rule_activations(model, x_row):
    """Concept activations and rule activations for one example."""
    out = model.forward(Tensor(np.asarray(x_row, dtype=np.float32)[None, :]))
    h = to_numpy(out["concepts"].data)[0]
    r = to_numpy(out["rules"].data)[0]
    return h, r


def _logits_from_rules(r, W, b):
    return b + r @ W


def audit_choice(model, X, y, n=400, seed=0, cited_k=3, band=0.25, verbose=False):
    """Measure whether the evidence the explanation cites is the evidence that decided the answer.

    Returns a dict of counts and rates. Every rate has its own denominator printed beside it, because a rate without its
    denominator is the kind of number that lies quietly.
    """
    if getattr(model, "rules", None) is None:
        raise ValueError("this model has no rule layer, so there is no choice path to audit")
    rng = np.random.default_rng(seed)
    W = np.asarray(to_numpy(model.answer.W.data), dtype=np.float64)
    b = np.asarray(to_numpy(model.answer.b.data), dtype=np.float64)
    R = W.shape[0]
    idx = np.arange(len(X))
    if n and n < len(idx):
        idx = rng.choice(idx, size=n, replace=False)

    counts = dict(n=0, top1_flip=0, null1_flip=0, topk_flip=0, nullk_flip=0,
                  gap_down=0, cite_sign_matches=0, rules_used=0, single_rule_decided=0)
    margins = []
    shares = []
    for i in idx:
        h, r = _rule_activations(model, X[i])
        logits = _logits_from_rules(r, W, b)
        p = int(np.argmax(logits))
        q = int(np.argsort(-logits)[1])
        counts["n"] += 1
        margins.append(float(logits[p] - logits[q]))

        contrib = r * W[:, p]
        order = np.argsort(-np.abs(contrib))
        cited = list(order[:cited_k])
        counts["cite_sign_matches"] += int((contrib[cited] > 0).sum())
        counts["rules_used"] += len(cited)

        share = contrib[cited].sum() / (logits[p] - b[p] + 1e-12)
        shares.append(float(share))

        # --- deletion of the single most-cited rule
        W1 = W.copy()
        W1[cited[0], :] = 0.0
        counts["top1_flip"] += int(np.argmax(_logits_from_rules(r, W1, b)) != p)

        # --- null: a random rule of comparable size that the explanation did NOT cite
        want = abs(contrib[cited[0]])
        pool = [j for j in range(R) if j not in cited and abs(abs(contrib[j]) - want) <= band * max(want, 1e-9)]
        if not pool:
            pool = [j for j in range(R) if j not in cited]
        if pool:
            j = int(rng.choice(pool))
            Wn = W.copy()
            Wn[j, :] = 0.0
            counts["null1_flip"] += int(np.argmax(_logits_from_rules(r, Wn, b)) != p)

        # --- deletion of the whole cited set, and the same-size random set
        Wk = W.copy()
        Wk[cited, :] = 0.0
        counts["topk_flip"] += int(np.argmax(_logits_from_rules(r, Wk, b)) != p)
        others = [j for j in range(R) if j not in cited]
        if len(others) >= len(cited):
            pick = rng.choice(others, size=len(cited), replace=False)
            Wnk = W.copy()
            Wnk[pick, :] = 0.0
            counts["nullk_flip"] += int(np.argmax(_logits_from_rules(r, Wnk, b)) != p)

        # --- does the cited evidence at least push the answer UP, i.e. is it evidence FOR, not against
        counts["gap_down"] += int(contrib[cited].sum() > 0)

        # --- is the decision carried by a single rule (readable) or smeared over many
        counts["single_rule_decided"] += int(abs(contrib[cited[0]]) > 0.5 * abs(contrib[cited]).sum())

    N = max(counts["n"], 1)
    out = {
        "examples": counts["n"],
        "cited_k": cited_k,
        "top1_flip_rate": counts["top1_flip"] / N,
        "null1_flip_rate": counts["null1_flip"] / N,
        "topk_flip_rate": counts["topk_flip"] / N,
        "nullk_flip_rate": counts["nullk_flip"] / N,
        "cited_pushes_up_rate": counts["gap_down"] / N,
        "single_rule_decided_rate": counts["single_rule_decided"] / N,
        "mean_margin": float(np.mean(margins)),
        "median_margin": float(np.median(margins)),
        "mean_cited_share_of_logit": float(np.mean(shares)),
        "counts": counts,
        "seed": seed,
        "band": band,
    }
    if verbose:
        print(format_audit(out))
    return out


def format_audit(a):
    L = []
    L.append("=" * 78)
    L.append("DOES THE EXPLANATION TELL YOU WHAT DECIDED THE ANSWER?")
    L.append("=" * 78)
    L.append("examples audited            : %d (seed %d)" % (a["examples"], a["seed"]))
    L.append("")
    L.append("Delete the ONE rule the explanation cites most:")
    L.append("  answer changes            : %5.1f%%  of %d" % (100 * a["top1_flip_rate"], a["examples"]))
    L.append("Delete a random rule of the SAME size it did not cite:")
    L.append("  answer changes            : %5.1f%%  of %d" % (100 * a["null1_flip_rate"], a["examples"]))
    L.append("")
    L.append("Delete ALL %d cited rules:" % a["cited_k"])
    L.append("  answer changes            : %5.1f%%  of %d" % (100 * a["topk_flip_rate"], a["examples"]))
    L.append("Delete %d random uncited rules:" % a["cited_k"])
    L.append("  answer changes            : %5.1f%%  of %d" % (100 * a["nullk_flip_rate"], a["examples"]))
    L.append("")
    L.append("  cited evidence pushes the answer UP : %5.1f%%" % (100 * a["cited_pushes_up_rate"]))
    L.append("  the answer rests on ONE rule        : %5.1f%%" % (100 * a["single_rule_decided_rate"]))
    L.append("  cited rules' contribution as a multiple of the winner's NET score : %.2fx" % a["mean_cited_share_of_logit"])
    L.append("    (above 1x is normal: uncited rules push the other way, so the cited ones have to overcome them too)")
    L.append("  median margin over the runner-up    : %+.4f" % a["median_margin"])
    L.append("")
    cited = a["top1_flip_rate"]
    nullm = a["null1_flip_rate"]
    if cited > nullm + 0.05:
        L.append("VERDICT: the cited evidence matters more than an equally sized rule it did not cite.")
    elif nullm > cited + 0.05:
        L.append("VERDICT: the explanation is pointing at the WRONG rules - matched random rules matter more.")
    else:
        L.append("VERDICT: cited and matched-random rules move the answer about equally, so the printed explanation")
        L.append("         does not identify what decided it. This is the honest reading of a decoration.")
    return "\n".join(L)
