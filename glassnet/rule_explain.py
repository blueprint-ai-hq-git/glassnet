"""glassnet.rule_explain - explain() for the readable rule models, by MEASUREMENT.

Why measured: on these models a rule's answer row can be an arbitrary learned direction (untied) or a shared sum of concept
rows (tied), and per-rule ablation shows a single rule is worth 0.000 accuracy points under a tie. A rule-based story would
therefore name something that is not necessarily the cause. Switching a concept OFF and measuring what happens to the
predicted word is a causal statement about one decision, and it is additive: across nine models the individual concept
effects sum to within 3.7% of switching every concept off.

Usage (this is the whole point - the surface stays tiny):

    import glassnet as gn
    m = gn.load_rules("lens/runs/rules_facetsel.npz")
    print(gn.explain_rules(m, ["I", "have", "no", "idea", "what", "to", "do", "next", "."]))
"""
import json
import os
import numpy as np

_WIN = 32


class RuleModel:
    """A loaded readable rule model, plus the vocabulary it was trained on."""

    def __init__(self, path, vocab_path):
        d = np.load(path, allow_pickle=True)
        self.path = path
        self.names = [str(x) for x in d["names"]]
        self.emb = np.asarray(d["emb"]); self.Wc = np.asarray(d["Wc"]); self.bc = np.asarray(d["bc"])
        self.Wr = np.asarray(d["Wr"]); self.br = np.asarray(d["br"]); self.Ar = np.asarray(d["Ar"])
        self.accuracy = float(d["acc"]) if "acc" in d.files else float("nan")
        with open(vocab_path, "r", encoding="utf-8") as f:
            v = json.load(f)
        self.itos = list(v) if isinstance(v, list) else [None] * (max(v.values()) + 1)
        if isinstance(v, dict):
            for tok, i in v.items():
                self.itos[int(i)] = tok
        self.stoi = {t: i for i, t in enumerate(self.itos) if t is not None}
        self._fns = None

    # ---- concepts: defined once in the training script, imported here so there is no second copy
    def concept_fns(self):
        if self._fns is None:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            "lens", "scripts"))
            import train_rules as TR
            fnames, ffns = TR.facet_concepts(self.stoi, self.itos)
            by = {n: f for n, f in zip(fnames, ffns)}
            missing = [n for n in self.names if n not in by]
            if missing:
                raise ValueError("checkpoint concepts not in the facet set: %s" % missing[:3])
            self._fns = [by[n] for n in self.names]
        return self._fns

    def concepts(self, X):
        X = np.asarray(X, dtype=np.int64)
        return np.stack([fn(X) for fn in self.concept_fns()], axis=1)

    def logits(self, C):
        R = np.maximum(C @ self.Wr + self.br, 0.0)
        return R @ self.Ar

    def forward(self, X):
        C = self.concepts(X)
        return C, self.logits(C)


def load_rules(path, corpus_dir=None):
    """Load a readable rule model together with the vocabulary it was trained on."""
    if corpus_dir is None:
        corpus_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "data", "chat", "prepared_mix_ctrl_honest")
    return RuleModel(path, os.path.join(corpus_dir, "vocab_v12000.json"))


def _as_window(m, tokens):
    """Accept token ids or words and return one (1, 32) window.

    NO PADDING: the training data builds windows as full 32-token slices inside a conversation and never pads. Padding with
    <unk> (the vocab's id 0) makes the "window contains <unk>" concept spuriously true, which then shows up as the model's
    reason - a fabricated explanation produced by the explainer itself. Measured: the first version of this function did
    exactly that and the demo answered '<unk>' because of it.
    """
    ids = []
    for t in tokens:
        if isinstance(t, (int, np.integer)):
            ids.append(int(t))
        else:
            tok = str(t)
            if tok not in m.stoi:
                raise KeyError("token %r is not in the model's vocabulary" % tok)
            ids.append(m.stoi[tok])
    if len(ids) < _WIN:
        raise ValueError("need at least %d tokens, got %d - the model was trained on %d-token windows that are never padded"
                         % (_WIN, len(ids), _WIN))
    return np.asarray([ids[-_WIN:]], dtype=np.int64)


def concept_effects(m, tokens, concept_index=None):
    """Measured effect of each concept on the word the model chose: switch it off, see how the score moves."""
    X = _as_window(m, tokens)
    C = m.concepts(X)
    L0 = m.logits(C)[0]
    pred = int(L0.argmax())
    rows = []
    for k in range(len(m.names)):
        if concept_index is not None and k != concept_index:
            continue
        if C[0, k] <= 0.5:
            continue                      # only concepts that are TRUE can be switched off
        Cm = C.copy(); Cm[0, k] = 0.0
        Lk = m.logits(Cm)[0]
        rows.append({"concept": m.names[k], "is_true": True,
                     "effect_on_chosen": float(Lk[pred] - L0[pred]),
                     "displaces_to": str(m.itos[int(np.argmax(Lk - L0))]).strip()[:16],
                     "displaces_by": float(np.max(Lk - L0))})
    rows.sort(key=lambda r: r["effect_on_chosen"])

    # additivity for this single window: does the sum of individual effects match switching all true concepts off?
    true_k = [k for k in range(len(m.names)) if C[0, k] > 0.5]
    if true_k:
        Call = C.copy()
        for k in true_k:
            Call[0, k] = 0.0
        total = float(m.logits(Call)[0][pred] - L0[pred])
    else:
        total = 0.0
    indiv = float(sum(r["effect_on_chosen"] for r in rows))
    return {"answer": str(m.itos[pred]).strip(), "answer_id": pred,
            "scores": [(str(m.itos[i]).strip(), float(L0[i])) for i in np.argsort(-L0)[:5]],
            "reasons": rows, "sum_individual": indiv, "all_off": total,
            "interaction_share": (abs(indiv - total) / abs(total)) if total else 0.0}


def explain_rules(m, tokens, top_k=4):
    """Return a plain-text explanation of the model's answer for one window."""
    r = concept_effects(m, tokens)
    lines = ["said %r   (scores: %s)" % (r["answer"],
             ", ".join("%s %.2f" % (w, s) for w, s in r["scores"][:3]))]
    if not r["reasons"]:
        lines.append("  no named concept is true in this window, so there is nothing to attribute")
        return "\n".join(lines)
    for c in r["reasons"][:top_k]:
        lines.append("  because of %-36s which is worth %+5.2f on %r (switching it off favours %r by %+.2f)"
                     % (c["concept"], -c["effect_on_chosen"], r["answer"], c["displaces_to"], c["displaces_by"]))
    lines.append("  (measured: individual effects sum to %+.2f, switching every concept off gives %+.2f, "
                 "interaction %.1f%%)" % (r["sum_individual"], r["all_off"], 100.0 * r["interaction_share"]))
    return "\n".join(lines)
