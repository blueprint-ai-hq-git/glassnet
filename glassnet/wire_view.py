"""Test EVERY wire, one at a time, and find the lazy ones.

He asked for this specifically: not another aggregate score, but a view that tests each wire and points at the wire causing the problem - the
lazy wire, the one that costs accuracy or does nothing at all.

Why testing every wire is possible here and cheap
------------------------------------------------
The answer layer is linear in rule activations, so for a batch of images

    logits = b + R @ W_answer          R: (images, rules), W_answer: (rules, classes)

Cutting ONE wire - entry W_answer[r, c] - subtracts exactly one term from one column:

    logits_cut[:, c] = logits[:, c] - R[:, r] * W_answer[r, c]

so a single forward pass gives the input for all 300 wire tests and each test is one vector subtraction. No approximation, no sampling, no
gradient surrogate: every wire is tested on every evaluated image, exactly.

Same for the concept->rule wires: z = h @ W_rules, and cutting W_rules[k, r] moves that rule's pre-activation by -h[:, k] * W_rules[k, r].

What the words mean in this report
  decisive wire  - cutting it alone changes the answer for many images (it is doing work)
  lazy wire      - it has weight, but cutting it changes NOTHING: it never decides anything
  harmful wire   - cutting it IMPROVES accuracy: it is actively steering answers wrong
  dead wire      - weight is zero (already cut by pruning)
"""
import numpy as np

from .tensor import to_numpy


def _activations(net, X, batch=512):
    """Concept activations h and rule activations R for every image, in one pass over the data."""
    Hs, Rs = [], []
    for i in range(0, len(X), batch):
        out = net.predict(np.asarray(X[i:i + batch], dtype=np.float32))
        Hs.append(to_numpy(out["concepts"].data))
        Rs.append(to_numpy(out["rules"].data))
    return np.concatenate(Hs), np.concatenate(Rs)


def test_every_wire(net, X, y, report_accuracy_before=None):
    """Exhaustive single-wire ablation. Returns one row per wire, both levels, with its effect measured."""
    H, R = _activations(net, X)                      # (N, K), (N, R)
    W = np.asarray(to_numpy(net.answer.W.data), dtype=np.float64)     # (R, C)
    b = np.asarray(to_numpy(net.answer.b.data), dtype=np.float64)     # (C,)
    y = np.asarray(y)
    logits = b[None, :] + R @ W
    base_pred = logits.argmax(axis=1)
    base_acc = float((base_pred == y).mean())
    N = len(y)

    rows = []
    for r in range(W.shape[0]):
        for c in range(W.shape[1]):
            if W[r, c] == 0.0:
                rows.append(dict(level="rule->class", rule=int(r), cls=int(c), weight=0.0,
                                 flips=0, flip_rate=0.0, accuracy_delta=0.0, dead=True,
                                 fires_on=float((R[:, r] > 0.5).mean())))
                continue
            lg = logits.copy()
            lg[:, c] -= R[:, r] * W[r, c]            # exactly the one wire, removed
            pred = lg.argmax(axis=1)
            flips = int((pred != base_pred).sum())
            acc = float((pred == y).mean())
            broke = int(((base_pred == y) & (pred != y)).sum())        # it was right, now wrong
            fixed = int(((base_pred != y) & (pred == y)).sum())        # it was wrong, now right
            rows.append(dict(level="rule->class", rule=int(r), cls=int(c), weight=float(W[r, c]),
                             flips=flips, flip_rate=flips / N, accuracy_delta=acc - base_acc,
                             broke=broke, fixed=fixed,
                             dead=False, fires_on=float((R[:, r] > 0.5).mean())))

    # concept -> rule wires
    if getattr(net, "rules", None) is not None:
        Wr = np.asarray(to_numpy(net.rules.W.data), dtype=np.float64)
        # THE BIAS BELONGS IN HERE. The first version of this omitted the rule layer's bias, so the recomputed rule
        # activations were sigmoid(H @ W) instead of sigmoid(H @ W + b) and EVERY single cut looked catastrophic
        # (-78.9 points, 89.7% of images flipping) including cuts of weights that are zero. An instrument that says a
        # zero-weight wire decides 8,974 images is broken, not surprising.
        br = np.asarray(to_numpy(net.rules.b.data), dtype=np.float64)
        Z = H @ Wr + br[None, :]

        def _rule_act(pre):
            return pre if getattr(net, "rule_linear", False) else 1.0 / (1.0 + np.exp(-pre))
        for k in range(Wr.shape[0]):
            for r in range(Wr.shape[1]):
                if Wr[k, r] == 0.0:
                    continue
                Z2 = Z.copy()
                Z2[:, r] -= H[:, k] * Wr[k, r]
                R2 = _rule_act(Z2)
                lg = b[None, :] + R2 @ W
                pred = lg.argmax(axis=1)
                flips = int((pred != base_pred).sum())
                acc = float((pred == y).mean())
                broke = int(((base_pred == y) & (pred != y)).sum())
                fixed = int(((base_pred != y) & (pred == y)).sum())
                rows.append(dict(level="concept->rule", concept=int(k), rule=int(r),
                                 weight=float(Wr[k, r]), flips=flips, flip_rate=flips / N,
                                 accuracy_delta=acc - base_acc, broke=broke, fixed=fixed, dead=False,
                                 fires_on=float((H[:, k] > 0.5).mean())))

    summary = {
        "images": N,
        "accuracy_before": base_acc,
        "wires_rule_class": int(W.size),
        "wires_rule_class_dead": int((W == 0.0).sum()),
        "wires_concept_rule": int(sum(1 for x in rows if x["level"] == "concept->rule")),
        "dead_weight_share": float((W == 0.0).mean()),
    }
    return rows, summary


def classify(rows):
    """Split the tested wires into the four kinds a person can act on. Every rule is derived from the measurements, not asserted."""
    out = {"decisive": [], "lazy": [], "harmful": [], "dead": []}
    for x in rows:
        if x.get("dead"):
            out["dead"].append(x)
        elif x["accuracy_delta"] > 1e-9:
            out["harmful"].append(x)
        elif x["flips"] == 0 and abs(x["weight"]) > 1e-6:
            out["lazy"].append(x)
        else:
            out["decisive"].append(x)
    for k in out:
        out[k].sort(key=lambda d: (-abs(d["accuracy_delta"]), -d["flips"])) if k != "decisive" else \
            out[k].sort(key=lambda d: -d["flips"])
    return out


def format_wire_report(rows, summary, top=6):
    kinds = classify(rows)
    L = []
    L.append("=" * 78)
    L.append("EVERY WIRE, TESTED ONE AT A TIME")
    L.append("=" * 78)
    L.append("images evaluated      : %d" % summary["images"])
    L.append("accuracy before cuts  : %.2f%%" % (100 * summary["accuracy_before"]))
    L.append("rule->class wires     : %d, of which already dead (zero): %d (%.1f%%)"
             % (summary["wires_rule_class"], summary["wires_rule_class_dead"], 100 * summary["dead_weight_share"]))
    L.append("concept->rule wires   : %d nonzero" % summary["wires_concept_rule"])
    L.append("")
    L.append("  decisive (cutting it changes answers) : %d" % len(kinds["decisive"]))
    L.append("  LAZY (has weight, cutting changes NOTHING) : %d" % len(kinds["lazy"]))
    L.append("  harmful (cutting it IMPROVES accuracy)     : %d" % len(kinds["harmful"]))
    L.append("  dead (weight already zero)                 : %d" % len(kinds["dead"]))
    L.append("")
    if kinds["harmful"]:
        L.append("THE WIRES THAT ARE COSTING ACCURACY (cut them and the model gets better):")
        for x in kinds["harmful"][:top]:
            L.append("  %-13s %s  weight %+.3f  cutting it: %+.3f points (%d right answers saved, %d broken)"
                     % (x["level"], ("rule %d -> class %d" % (x["rule"], x["cls"])) if x["level"] == "rule->class"
                        else ("concept %d -> rule %d" % (x["concept"], x["rule"])),
                        x["weight"], 100 * x["accuracy_delta"], x.get("fixed", 0), x.get("broke", 0)))
        L.append("")
    if kinds["lazy"]:
        L.append("THE LAZY WIRES (they carry weight and decide nothing):")
        for x in sorted(kinds["lazy"], key=lambda d: -abs(d["weight"]))[:top]:
            L.append("  %-13s %s  weight %+.3f  fires on %.0f%% of images, decides 0"
                     % (x["level"], ("rule %d -> class %d" % (x["rule"], x["cls"])) if x["level"] == "rule->class"
                        else ("concept %d -> rule %d" % (x["concept"], x["rule"])),
                        x["weight"], 100 * x["fires_on"]))
        L.append("")
    if kinds["decisive"]:
        L.append("THE HARDEST WORKING WIRES:")
        for x in kinds["decisive"][:top]:
            L.append("  %-13s %s  weight %+.3f  decides %d images (%.2f%%), accuracy %+.3f points"
                     % (x["level"], ("rule %d -> class %d" % (x["rule"], x["cls"])) if x["level"] == "rule->class"
                        else ("concept %d -> rule %d" % (x["concept"], x["rule"])),
                        x["weight"], x["flips"], 100 * x["flip_rate"], 100 * x["accuracy_delta"]))
    return "\n".join(L)


def draw_wire_map(net, rows, path):
    """One picture: every rule->class wire coloured by what cutting it does. Harmful stands out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W = np.asarray(to_numpy(net.answer.W.data), dtype=np.float64)
    delta = np.zeros_like(W)
    for x in rows:
        if x["level"] == "rule->class":
            delta[x["rule"], x["cls"]] = 100 * x["accuracy_delta"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    im0 = ax[0].imshow(W, cmap="viridis", aspect="auto")
    ax[0].set_title("wire weights (rules -> classes)")
    ax[0].set_xlabel("class"); ax[0].set_ylabel("rule")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    lim = max(0.05, float(np.abs(delta).max()))
    im1 = ax[1].imshow(delta, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax[1].set_title("what cutting that one wire does (points of accuracy)\nblue = cutting it helps, red = cutting it hurts")
    ax[1].set_xlabel("class"); ax[1].set_ylabel("rule")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    for a in ax:
        a.set_xticks(range(W.shape[1]))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
