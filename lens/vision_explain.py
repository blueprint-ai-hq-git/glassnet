"""explain() for the readable vision model - why did it answer, in named concepts a person can check.

The readable architecture's whole promise is that the middle layer is human-readable. That promise is only kept if the model can say WHICH named concepts produced an answer, so
this is the missing piece: the text, audio and speech models each had an explain(), the vision model had none.

THE DECOMPOSITION IS EXACT, not an approximation. The model computes

    logits = h @ answer.W + answer.b

so for the predicted class c:

    logit_c = answer.b[c] + sum_k h_k * answer.W[k, c]

Every term is the contribution of one named concept to one class. The residual is reported and is zero by construction; if it is not zero, something in the forward path has changed
and the explanation is not trustworthy.

Usage:
    from lens.vision_explain import explain_image
    print(explain_image(net, image_784))          # text
    explain_image(net, image_784, top_k=5, show_formula=True)
"""
import numpy as np

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def explain_image(net, image, top_k=4, show_formula=False, class_names=None):
    """Which named concepts produced this answer, and by how much.

    Returns a dict with the predicted class, its logit, the per-concept contributions sorted by how hard they pushed FOR the answer, the concepts that pushed AGAINST it, and
    the exactness residual.
    """
    names = class_names or CLASSES
    x = np.asarray(image, dtype=np.float32).reshape(1, -1)
    out = net.forward_arrays(x)
    h = out["concepts"][0].astype(np.float64)
    logits = out["logits"][0].astype(np.float64)
    W = net.answer.W.data.astype(np.float64)
    b = net.answer.b.data.astype(np.float64)

    pred = int(logits.argmax())
    contrib = h * W[:, pred]                       # (K,) exact contribution of each concept to THIS class
    resid = float(abs((b[pred] + contrib.sum()) - logits[pred]))
    order = np.argsort(-contrib)
    against = np.argsort(contrib)

    rows = []
    for k in order[:top_k]:
        rows.append({"index": int(k), "concept": net.concepts[k].name,
                     "formula": getattr(net.concepts[k], "formula", ""),
                     "activation": float(h[k]), "weight": float(W[k, pred]),
                     "contribution": float(contrib[k])})
    opp = []
    for k in against[:3]:
        if contrib[k] < 0:
            opp.append({"index": int(k), "concept": net.concepts[k].name,
                        "activation": float(h[k]), "weight": float(W[k, pred]),
                        "contribution": float(contrib[k])})
    all_sum = float(contrib.sum())                 # EVERY concept, positive and negative - this is the number that must equal logit - bias
    return {"predicted": pred, "predicted_name": names[pred] if pred < len(names) else str(pred),
            "all_contributions": all_sum,
            "listed_positive": float(sum(r["contribution"] for r in rows)),
            "listed_negative": float(sum(r["contribution"] for r in opp)),
            "logit": float(logits[pred]), "bias": float(b[pred]),
            "runners_up": [{"class": names[c] if c < len(names) else str(c), "logit": float(logits[c])}
                           for c in np.argsort(-logits)[1:3]],
            "for": rows, "against": opp, "residual": resid,
            "concepts_alive": int((h > 0.5).sum()), "n_concepts": int(len(h))}


def format_explanation(e, show_formula=False):
    """Plain-English rendering - the sentence the model can actually stand behind."""
    lines = ["I answer %s (score %.3f)." % (e["predicted_name"], e["logit"]),
             "Most of that came from these named concepts:"]
    for r in e["for"]:
        lines.append("  %-24s fires %.2f x weight %+.3f = %+.3f" % (r["concept"], r["activation"], r["weight"], r["contribution"]))
        if show_formula and r["formula"]:
            lines.append("      %s is computed as: %s" % (r["concept"], r["formula"]))
    if e["against"]:
        lines.append("These pushed AGAINST this answer:")
        for r in e["against"]:
            lines.append("  %-24s fires %.2f x weight %+.3f = %+.3f" % (r["concept"], r["activation"], r["weight"], r["contribution"]))
    # the arithmetic that must hold: bias + ALL concept contributions == logit
    lines.append("bias %+.3f + all %d concept contributions %+.6f = %.6f | measured score %.6f | residual %.2e" % (
        e["bias"], e["n_concepts"], e["all_contributions"], e["bias"] + e["all_contributions"], e["logit"], e["residual"]))
    lines.append("the concepts listed above account for %+.3f positive and %+.3f negative; the rest of the %d contribute the remainder" % (
        e["listed_positive"], e["listed_negative"], e["n_concepts"]))
    lines.append("%d of %d concepts are firing (above 0.5) for this image." % (e["concepts_alive"], e["n_concepts"]))
    return "\n".join(lines)
