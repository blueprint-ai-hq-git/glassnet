"""GLASSNET WORKSHOP - open the trained model and change it by hand.

Why this exists: a model you can only read is interesting; a model you can reach into and correct is useful. This tool lets you look at
what the network actually learned and change it directly - a concept weight, a rule's pull on an answer - then see immediately what that
does to accuracy and to one example's prediction. No retraining, no gradients: you are the gradient now.

Commands
    list                          every concept, every rule, and how much each rule touches each answer
    show concept <name>           the rule weights that this concept pushes
    show rule <index>             which concepts feed this rule and how much it pushes each answer
    show answer <class>           which rules push a given answer and how hard
    set <a> <b> <value>           set one weight, e.g.  set rule 3 answer 6 2.5
    zero <a> <b>                  remove one connection, e.g.  zero concept horizontal_edges rule 3
    predict <index>               what the model says about one held-out image, and why
    accuracy                      held-out accuracy right now

Every mutation prints the accuracy before and after, so a change you cannot justify shows up as a number immediately.

    python3 tools/edit_model.py list
    python3 tools/edit_model.py zero concept horizontal_edges rule 3
    python3 tools/edit_model.py predict 17
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from glassnet.api import GlassNet  # noqa: E402
from glassnet.concepts import NAMES  # noqa: E402
from glassnet.data import LABELS  # noqa: E402

CKPT = os.environ.get("GN_CKPT", os.path.join(ROOT, "runs", "library", "model.npz"))


def load():
    m = GlassNet.load(CKPT)
    m.train(silent=True) if m.model is None else None
    return m


def concept_index(m, name):
    for i, n in enumerate(m.model.concept_names):
        if n == name:
            return i
    raise SystemExit("no concept called %r. Try: list" % name)


def cmd_list(m):
    net = m.model
    print("model: %s   accuracy %.2f%%   parameters %d"
          % (type(net).__name__, m.accuracy() * 100, sum(p.data.size for p in net.parameters())))
    print("\nconcepts (%d):" % len(net.concept_names))
    for i, n in enumerate(net.concept_names):
        print("  %2d  %s" % (i, n))
    print("\nrules: %d   answers: %d" % (net.rules.W.data.shape[1], net.answer.W.data.shape[1]))
    print("rule -> answer weights (which rules push which label, top 3 per rule):")
    W = net.answer.W.data
    for r in range(W.shape[0]):
        top = np.argsort(-np.abs(W[r]))[:3]
        print("  rule %2d: %s" % (r, ", ".join("%s %+.2f" % (LABELS[int(c)], W[r, c]) for c in top)))


def cmd_show(m, what, key):
    net = m.model
    if what == "concept":
        k = concept_index(m, key)
        col = net.rules.W.data[k]
        order = np.argsort(-np.abs(col))
        print("concept %s pushes these rules (top 8):" % key)
        for r in order[:8]:
            print("  rule %2d  %+.4f" % (r, col[r]))
    elif what == "rule":
        r = int(key)
        row = net.rules.W.data[:, r]
        py = net.answer.W.data[r]
        print("rule %d is fed by:" % r)
        for k in np.argsort(-np.abs(row))[:6]:
            print("  %-20s %+.4f" % (net.concept_names[k], row[k]))
        print("rule %d pushes answers:" % r)
        for c in np.argsort(-np.abs(py))[:6]:
            print("  %-12s %+.4f" % (LABELS[int(c)], py[c]))
    elif what == "answer":
        c = [i for i, n in enumerate(LABELS) if n == key][0]
        col = net.answer.W.data[:, c]
        print("answers %s is pushed by these rules (top 6):" % key)
        for r in np.argsort(-np.abs(col))[:6]:
            print("  rule %2d  %+.4f" % (r, col[r]))
    else:
        raise SystemExit("show what? concept | rule | answer")


def cmd_set(m, a, b, value):
    net = m.model
    before = m.accuracy() * 100
    A, B = int(b), float(value)
    if a == "rule":                     # set rule A -> answer B
        old = float(net.answer.W.data[A, int(B)])
        net.answer.W.data[A, int(B)] = float(value)
        print("rule %d -> answer %s : %+.4f -> %+.4f" % (A, LABELS[int(B)], old, float(value)))
    elif a == "concept":                # set concept A -> rule B
        old = float(net.rules.W.data[A, int(B)])
        net.rules.W.data[A, int(B)] = float(value)
        print("concept %d -> rule %d : %+.4f -> %+.4f" % (A, int(B), old, float(value)))
    else:
        raise SystemExit("set rule|concept <index> <target> <value>")
    after = m.accuracy() * 100
    print("accuracy %.2f%% -> %.2f%%  (delta %+.2f points)" % (before, after, after - before))


def cmd_zero(m, a, key, b):
    """Cut one connection out of the network and report what it cost.

    zero concept <name> rule <i>    remove the concept's push on that rule
    zero rule <i> answer <label>    remove that rule's push on that answer
    """
    net = m.model
    before = m.accuracy() * 100
    if a == "concept":
        k = concept_index(m, key)
        r = int(b)
        old = float(net.rules.W.data[k, r])
        net.rules.W.data[k, r] = 0.0
        print("removed %s -> rule %d (was %+.4f)" % (key, r, old))
    elif a == "rule":
        r = int(key)
        c = LABELS.index(b) if b in LABELS else int(b)
        old = float(net.answer.W.data[r, c])
        net.answer.W.data[r, c] = 0.0
        print("removed rule %d -> %s (was %+.4f)" % (r, LABELS[c], old))
    else:
        raise SystemExit("zero concept <name> rule <i>   or   zero rule <i> answer <label>")
    after = m.accuracy() * 100
    print("accuracy %.2f%% -> %.2f%%  (delta %+.2f points)" % (before, after, after - before))




def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    m = load()
    cmd = sys.argv[1]
    if cmd == "list":
        cmd_list(m)
    elif cmd == "show":
        cmd_show(m, sys.argv[2], sys.argv[3])
    elif cmd == "set":
        cmd_set(m, sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "zero":
        # two shapes:  zero concept <name> rule <i>      zero rule <i> answer <label>
        a = sys.argv[2]
        if a == "concept":
            if len(sys.argv) < 6 or sys.argv[4] != "rule":
                raise SystemExit("usage: zero concept <name> rule <index>")
            cmd_zero(m, "concept", sys.argv[3], sys.argv[5])
        elif a == "rule":
            if len(sys.argv) < 6 or sys.argv[4] != "answer":
                raise SystemExit("usage: zero rule <index> answer <label>")
            cmd_zero(m, "rule", sys.argv[3], sys.argv[5])
        else:
            raise SystemExit("usage: zero concept <name> rule <index>   |   zero rule <index> answer <label>")
    elif cmd == "accuracy":
        print("accuracy %.2f%%" % (m.accuracy() * 100))
    elif cmd == "predict":
        i = int(sys.argv[2])
        x = m.X_test[i]
        out = m.model.forward(x[None, :])
        p = np.asarray(out["logits"].data)[0]
        p = np.exp(p - p.max()); p /= p.sum()
        top = int(p.argmax())
        print("image %d: model says %s at %.1f%% (truth: %s)"
              % (i, LABELS[top], p[top] * 100, LABELS[int(m.y_test[i])]))
        a = np.asarray(out["concepts"].data)[0]
        print("concept activations: " + ", ".join("%s %.2f" % (n, v) for n, v in
                                                  sorted(zip(m.model.concept_names, a), key=lambda t: -t[1])[:6]))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
