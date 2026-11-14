"""Phase 2 architecture: Concept layer (named neurons) -> Sparse rule layer
-> Answer layer.

loss = class cross-entropy + alpha * concept BCE + lam * L1 on the
concept->rule connections. After training, weak rule connections are pruned
to the top-`keep` per rule.

Phase 3's auto-pilot trainer will drive this same model (see phase2_train).
"""
import numpy as np

from .tensor import Tensor, sigmoid, relu, add, mul, abs_, sum_all, sum_axis
from .layers import Dense
from .losses import cross_entropy, bce_logits, l1_sum
from .concepts import NAMES as DEFAULT_CONCEPT_NAMES, K as DEFAULT_K


class GlassNetPhase2:
    """concept (784->K, sigmoid) -> rules (K->R[, sigmoid]) -> answer (R->10).
    Flags: concept_hidden>0 = a learned ReLU hidden layer feeds the named
    concept readouts (learned-but-audited; names stay on the outputs);
    rule_linear=True = rules are plain weighted sums (no sigmoid saturation)
    while keeping L1 + top-3 pruning for readability."""

    def __init__(self, K=None, R=20, rng=None, concept_names=None,
                 concept_hidden=0, rule_linear=False, no_rules=False,
                 classes=10, input_dim=784):
        if K is None:
            K = DEFAULT_K
        rng = rng if rng is not None else np.random.default_rng()
        self.K, self.R = int(K), int(R)
        self.classes = int(classes)
        self.input_dim = int(input_dim)
        self.concept_hidden = int(concept_hidden or 0)
        self.rule_linear = bool(rule_linear)
        self.no_rules = bool(no_rules)
        self.concept_names = list((concept_names or DEFAULT_CONCEPT_NAMES)[:K])
        if self.concept_hidden:
            self.concept_gate = Dense(input_dim, self.concept_hidden, rng=rng,
                                      name="concept_gate")
            self.concept = Dense(self.concept_hidden, K, rng=rng, name="concept")
        else:
            self.concept = Dense(input_dim, K, rng=rng, name="concept")
        if self.no_rules:
            self.rules = None
            self.answer = Dense(K, classes, rng=rng, name="answer")
        else:
            self.rules = Dense(K, R, rng=rng, name="rules")
            self.answer = Dense(R, classes, rng=rng, name="answer")

    def forward(self, x):
        if self.concept_hidden:
            z_c = self.concept(relu(self.concept_gate(x)))
        else:
            z_c = self.concept(x)        # pre-sigmoid (bce_logits wants this)
        h = sigmoid(z_c)             # concept activations — the named meanings
        # CONCEPT DROPOUT. Measured defect: concepts that change 0.00% of predictions survive deletion, a weight-coverage
        # penalty and dispersion-based selection, so deadness is produced by TRAINING - the answer path is free to ignore a
        # channel. Dropping a random subset of concepts during training removes that freedom: no rule may assume any single
        # concept is present. Applied only when self.training is True, so evaluation always uses the full concept vector; the
        # trainer sets and clears that flag explicitly and prints the flag state so a silent no-op is visible.
        if getattr(self, "training", False) and getattr(self, "concept_dropout", 0.0) > 0.0:
            rng = np.random.default_rng()
            mask = (rng.random(h.shape) >= self.concept_dropout).astype(h.data.dtype)
            # INVERTED dropout: rescale the survivors by 1/(1-p) so a training batch and an evaluation pass see the same
            # expected activation magnitude. Without this the first version of this experiment produced a train/test
            # mismatch and any accuracy loss could not be attributed to the idea - the correction is what makes the test fair.
            h = mul(h, Tensor(mask * (1.0 / (1.0 - self.concept_dropout))))
        if self.no_rules:
            r = h                    # classes read the named concepts directly
            logits = self.answer(h)
        else:
            if self.rule_linear:
                r = self.rules(h)    # linear rules (still pruned to 2-3)
            else:
                r = sigmoid(self.rules(h))
            # center_rules: the answer layer reads (r - 0.5). Motivated by a measured defect - 15 of 48 rules had near-zero
            # input weights, so sigmoid output a CONSTANT (0.5 with no bias, or 1/(1+e^-br) with one) and the answer row
            # turned that constant into a hidden class prior. Centering makes a constant rule contribute exactly nothing,
            # so "reads no concepts" and "does nothing" become the same statement again. Class priors still have a legitimate,
            # visible home: the answer bias.
            if getattr(self, "center_rules", False):
                r = r + (-0.5)
            logits = self.answer(r)
        return {"logits": logits, "concepts": h, "concept_pre": z_c, "rules": r}

    def loss(self, x, y, c, alpha=0.5, lam=0.02, return_parts=False, f=None,
             include_ce=True, cov_lam=0.0, cov_margin=0.30, rfloor=0.0, varfloor=0.0):
        f = f or self.forward(x)
        ce = cross_entropy(f["logits"], y) if include_ce else None
        cb = bce_logits(f["concept_pre"], c,
                        w=getattr(self, "_concept_w", None))
        if self.no_rules:
            l1 = lam * 0.0
        else:
            l1 = l1_sum(self.rules.W)
        # COVERAGE PENALTY. Measured defect: 3 of 12 concepts changed 0.00-0.01% of predictions, and DELETING them cost 8.62
        # points of accuracy - the concept layer is the only path from pixels to answers, so an unused concept is a wasted
        # channel rather than a removable one. This penalises any concept whose total incoming rule weight is below cov_margin,
        # which makes "every named concept is read by some rule" a training objective instead of a hope. Gradient flows through
        # abs_ and relu only, so it cannot leak into the answer layer.
        cov = 0.0
        if cov_lam and not self.no_rules:
            usage = sum_axis(abs_(self.rules.W), axis=1)                    # (K,) how much each concept is read
            floor = Tensor(np.full((usage.shape[0],), float(cov_margin), dtype=usage.data.dtype))
            short = relu(add(floor, mul(usage, -1.0)))                     # (K,) shortfall below the floor
            cov = sum_all(short)
        # RULE FLOOR. The six-lever ledger showed a concept is only as useful as the best rule that reads it, and that a rule with
        # no decision weight makes its concepts dead. This penalises any rule whose answer row is below a floor, so every rule is
        # pushed to carry weight instead of riding along. Coverage-aware pruning could not fix this after the fact (it preserved a
        # rule worth exactly 0.000 points), so the pressure has to be applied while the model trains.
        rf = 0.0
        if rfloor and not self.no_rules:
            mag = sum_axis(abs_(self.answer.W), axis=1)                 # (R,) total push of each rule onto the classes
            rf = sum_all(relu(add(Tensor(np.full((mag.shape[0],), float(rfloor), dtype=mag.data.dtype)),
                                  mul(mag, -1.0))))
        # OUTPUT-VARIANCE FLOOR, on the RIGHT quantity. A pre-run check falsified the answer-row floor (--rfloor) before it was ever
        # trained: in the shipped arm every rule already carries answer weight (min L1 1.747, median 5.648) yet some rules are worth
        # exactly 0.000 points, so weight is not the quantity that decides whether a rule does anything. A rule that emits a nearly
        # constant value across a batch makes no decisions and renders its concepts dead. This penalises per-rule OUTPUT variance
        # below a floor, which is the measured quantity (concepts whose activation barely moves cannot change an answer, and the
        # same holds one level up for rules). Gradient verified exact (0.00e+00) away from the relu kink.
        vf = 0.0
        if varfloor and not self.no_rules and f.get("rules") is not None:
            rr = f["rules"]
            B = rr.shape[0]
            mu = mul(sum_axis(rr, axis=0), 1.0 / B)
            dev = add(rr, mul(mu, -1.0))
            var = mul(sum_axis(mul(dev, dev), axis=0), 1.0 / B)
            vf = sum_all(relu(add(Tensor(np.full((var.shape[0],), float(varfloor), dtype=var.data.dtype)),
                                  mul(var, -1.0))))
        total = (cb * 0.0 if not include_ce else ce) + alpha * cb + lam * l1 + cov_lam * cov + rfloor + vf
        return (total, ce, cb, l1) if return_parts else total

    def parameters(self):
        if self.concept_hidden:
            heads = (self.concept_gate.parameters() + self.concept.parameters())
        else:
            heads = self.concept.parameters()
        if self.no_rules:
            return heads + self.answer.parameters()
        return heads + self.rules.parameters() + self.answer.parameters()

    def predict(self, x):
        return self.forward(Tensor(x))

    def prune_rule_connections(self, keep=3, floor=0.0):
        """Keep only the top-`keep` absolute connections per rule — no-op
        when the rule layer is absent (no_rules variant)."""
        if self.rules is None:
            return
        W = self.rules.W.data
        for r in range(W.shape[1]):
            idx = np.argsort(np.abs(W[:, r]))[::-1][:keep]
            vals = W[idx, r].copy()
            W[:, r] = 0.0
            W[idx, r] = vals
            if floor > 0.0:
                # MINIMUM CONTRIBUTION. Without this a rule keeps three weights of which two can be 0.01, so "2-3 concepts per
                # rule" is true in span and false in effect (measured 2026-11-14: at |w| > 0.50 the median rule reads ONE
                # concept, 27 of 32 rules read one or fewer). With a floor every rule either has two weights above it or is
                # honestly a single-concept rule.
                W[np.abs(W[:, r]) < floor, r] = 0.0

    def honest_connectivity(self, floor):
        """Count rules by how many concepts they REALLY read (|w| >= floor): multi / single / dead."""
        if self.rules is None:
            return {"multi": 0, "single": 0, "dead": 0, "rules": 0}
        cnt = (np.abs(self.rules.W.data) >= floor).sum(axis=0)
        return {"multi": int((cnt >= 2).sum()), "single": int((cnt == 1).sum()),
                "dead": int((cnt == 0).sum()), "rules": int(cnt.size)}

    def connection_stats(self, threshold=1e-4):
        if self.rules is None:
            return {"avg": 0.0, "min": 0, "max": 0,
                    "dead_rules": 0, "counts": []}
        W = self.rules.W.data
        counts = (np.abs(W) > threshold).sum(axis=0)
        return {"avg": float(counts.mean()), "min": int(counts.min()),
                "max": int(counts.max()),
                "dead_rules": int((counts == 0).sum()),
                "counts": [int(c) for c in counts]}

    def count_parameters(self):
        return sum(p.data.size for p in self.parameters())

    def save(self, path, **extra):
        layers = [self.concept]
        if self.concept_hidden:
            layers.insert(0, self.concept_gate)
        if not self.no_rules:
            layers.append(self.rules)
        layers.append(self.answer)
        out = {p.name: p.data for layer in layers
               for p in layer.parameters()}
        out["concept_hidden"] = np.int32(self.concept_hidden)
        out["rule_linear"] = np.int32(1 if self.rule_linear else 0)
        out["no_rules"] = np.int32(1 if self.no_rules else 0)
        out["input_dim"] = np.int32(self.input_dim)
        out.update(extra)
        np.savez(path, **out)

    @staticmethod
    def load(path, K=None, R=None):
        z = np.load(path)
        if K is None:
            K = z["concept.W"].shape[1]
        if R is None:
            R = (z["rules.W"].shape[1]
                 if "rules.W" in z.files else 0)
        ch = int(z["concept_hidden"]) if "concept_hidden" in z.files else 0
        rl = bool(int(z["rule_linear"])) if "rule_linear" in z.files else False
        nr = bool(int(z["no_rules"])) if "no_rules" in z.files else False
        n_c = int(z["answer.W"].shape[1])
        din = int(z["input_dim"]) if "input_dim" in z.files else 784
        net = GlassNetPhase2(K=K, R=R, concept_hidden=ch, rule_linear=rl,
                             no_rules=nr, classes=n_c, input_dim=din)
        layers = [net.concept]
        if ch:
            layers.insert(0, net.concept_gate)
        if net.rules is not None:
            layers.append(net.rules)
        layers.append(net.answer)
        for layer in layers:
            for p in layer.parameters():
                p.data[:] = z[p.name].astype(np.float32)
        return net


class NoRulesModel:
    """Ablation A3: concepts -> classes DIRECTLY (the rule layer removed)."""

    def __init__(self, K=None, rng=None):
        if K is None:
            K = DEFAULT_K
        rng = rng if rng is not None else np.random.default_rng()
        self.concept = Dense(784, K, rng=rng, name="concept")
        self.direct = Dense(K, 10, rng=rng, name="direct")

    def forward(self, x):
        z_c = self.concept(x)
        h = sigmoid(z_c)
        return {"logits": self.direct(h), "concepts": h, "concept_pre": z_c}

    def loss(self, x, y, c, alpha=0.5, return_parts=False, f=None):
        f = f or self.forward(x)
        ce = cross_entropy(f["logits"], y)
        cb = bce_logits(f["concept_pre"], c,
                        w=getattr(self, "_concept_w", None))
        total = ce + alpha * cb
        return (total, ce, cb) if return_parts else total

    def parameters(self):
        return self.concept.parameters() + self.direct.parameters()

    def predict(self, x):
        return self.forward(Tensor(x))

    def count_parameters(self):
        return sum(p.data.size for p in self.parameters())