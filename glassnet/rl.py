"""glassnet.rl - our own policy-gradient trainer with VERIFIABLE rewards.

Why this design: the previous RL arm lost to supervised learning (24.50% vs 24.17%) and made calibration worse
(ECE 0.340 vs 0.287). Two things were missing, and both are structural rather than tuning:

 1. The reward was a proxy (match the next token) instead of something checkable. Here the reward is exact: the model's
    answer to `a+b=` is either the right integer or it is not. No reward model, nothing to hack.
 2. A single reward per sequence carries no signal about which tokens were bad. This uses a GROUP of samples per prompt and
    scores each token by how much better its sequence did than the group average (advantage), which is what makes repeat and
    echo behaviour costly instead of invisible.

Extra terms, each with a stated reason:
 - repetition penalty in the reward: a model that repeats a digit to fill space scores 0 for that sample, so looping is not a
   free way to reach an answer.
 - entropy floor: if the sampled distribution collapses, every sample in the group is identical and the advantage is 0, so the
   gradient dies. A small entropy term keeps the group diverse enough to learn from.
 - confidence is measured, not assumed: ECE is reported next to accuracy for every arm.

Everything here uses only the from-scratch engine in glassnet.tensor (embedding, matmul, add, mul, relu, sum_axis) and one new
op written the same way as losses.cross_entropy: selected-token log-probability with a hand-written backward.
"""
import numpy as np

from .tensor import Tensor, add, matmul, mul, relu, embedding, sum_all, sum_axis

DIGITS = "0123456789"
VOCAB = list(DIGITS) + ["+", "="]
PAD = len(VOCAB)
END = PAD + 1
V = len(VOCAB) + 2
CTX = 6                      # longest prompt+answer prefix the model sees: a,+,b,=,d1,d2


def logp_selected(logits, labels, weights=None):
    """log-probability of the chosen token per row, as a differentiable Tensor (mean over rows).

    Same shape of implementation as losses.cross_entropy: forward in a numerically stable way, backward = (softmax - onehot).
    """
    n, _ = logits.data.shape
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    lp = np.log(p[np.arange(n), labels] + 1e-12)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    # np.float64, NOT float(): a Python float goes through the engine's default float32 cast, which quantises the loss value to
    # ~2.4e-7 steps and makes a finite-difference check read a staircase instead of a gradient (it did, and looked like a bug in
    # the backward pass).
    # np.asarray(..., float64) is required: a Python float or a np.float64 SCALAR is not an ndarray, so the engine routes it
    # through xp.asarray(..., _DEFAULT_DTYPE) and the loss value silently becomes float32 (quantised to ~2.4e-7 steps, which makes
    # a finite-difference check read a staircase). A 0-d ndarray keeps the dtype.
    out = Tensor(np.asarray(np.mean(-w * lp), dtype=np.float64), requires_grad=logits.requires_grad, _prev=(logits,))
    probs_flat = p.copy()
    probs_flat[np.arange(n), labels] -= 1.0
    probs_flat = probs_flat * w[:, None]

    def bw():
        g = out.grad
        if g is None:
            return
        # loss = mean(-w * log p[label]); d/dlogits = +w * (p - onehot) / n. The first version carried an extra minus sign and
        # the numerical check caught it (3.2e-01 against a 1e-8 bar) before any training run could use it.
        grad = g * probs_flat / n
        logits.grad = grad if logits.grad is None else logits.grad + grad

    out._backward = bw
    return out


class TinyAdd:
    """A small position-aware bag-of-tokens model: sum_t (E[tok_t] @ Wpos[t]) -> relu -> logits.

    No reshape op is used anywhere: every op here is a verified engine op (embedding, matmul, add, relu). The position-specific
    first-layer weights give the model the order information that 'a + b =' needs.
    """

    def __init__(self, d=16, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.hidden = d, hidden
        self.E = Tensor((rng.standard_normal((V, d)) * 0.3).astype(np.float32), requires_grad=True, name="E")
        self.Wpos = [Tensor((rng.standard_normal((d, hidden)) / np.sqrt(d)).astype(np.float32),
                            requires_grad=True, name="Wpos%d" % t) for t in range(CTX)]
        self.b1 = Tensor(np.zeros(hidden, dtype=np.float32), requires_grad=True, name="b1")
        self.W2 = Tensor((rng.standard_normal((hidden, V)) / np.sqrt(hidden)).astype(np.float32),
                         requires_grad=True, name="W2")
        self.b2 = Tensor(np.zeros(V, dtype=np.float32), requires_grad=True, name="b2")

    def parameters(self):
        return [self.E] + self.Wpos + [self.b1, self.W2, self.b2]

    def logits_from_ids(self, ids):
        acc = self.b1
        for t in range(ids.shape[1]):
            e = embedding(self.E, ids[:, t])
            acc = add(acc, matmul(e, self.Wpos[t]))
        h = relu(acc)
        return add(matmul(h, self.W2), self.b2)

    def count_parameters(self):
        return sum(int(p.data.size) for p in self.parameters())


# ---------------------------------------------------------------- task
def _tok(ch):
    return VOCAB.index(ch)


def encode_prompt(a, b):
    return [_tok(c) for c in ("%d+%d=" % (a, b))]


def _pad(seq):
    seq = seq[-CTX:]
    return [PAD] * (CTX - len(seq)) + seq


def make_pairs(n, hi=9, lo=0, rng=None):
    rng = rng or np.random.default_rng(0)
    return [(int(x), int(y)) for x, y in rng.integers(lo, hi + 1, size=(n, 2))]


def teacher_rows(pairs):
    """Rows for supervised training: one row per answer token, context = everything before it."""
    X, Y = [], []
    for a, b in pairs:
        prompt = encode_prompt(a, b)
        ans = [_tok(c) for c in str(a + b)]
        for i, tgt in enumerate(ans):
            X.append(_pad(prompt + ans[:i]))
            Y.append(tgt)
        # one termination row so the model learns to stop
        X.append(_pad(prompt + ans))
        Y.append(END)
    return np.array(X, dtype=np.int64), np.array(Y, dtype=np.int64)


def sample_answers(model, pairs, group=8, temperature=1.0, rng=None, max_len=2):
    """Sample `group` answers per prompt from the model's own distribution.

    Returns one dict per sample: {pair, seq, rows, toks} where `rows` are the exact contexts the tokens were sampled from and
    `toks` the sampled token ids, so a policy-gradient step can score those tokens without re-deriving anything (an earlier
    version re-derived them by position and that is exactly the kind of index arithmetic that silently scores the wrong rows).
    """
    rng = rng or np.random.default_rng(0)
    out = []
    for pi, (a, b) in enumerate(pairs):
        prompt = encode_prompt(a, b)
        for g in range(group):
            ctx, toks = list(prompt), []
            for _ in range(max_len):
                ids = np.array([_pad(ctx)], dtype=np.int64)
                lg = model.logits_from_ids(ids).data[0].astype(np.float64)
                lg = lg / max(temperature, 1e-6)
                lg = lg - lg.max()
                p = np.exp(lg)
                p = p / p.sum()
                p[PAD] = 0.0
                p[[_tok(c) for c in "+="]] = 0.0
                p[END] = 0.0 if not toks else p[END]          # END is legal only after at least one digit
                if p.sum() <= 0:
                    break
                p = p / p.sum()
                t = int(rng.choice(len(p), p=p))
                if t == END:
                    break
                if t >= len(DIGITS):
                    break
                toks.append(t)
                ctx.append(t)
            ctxs = []
            c = list(prompt)
            for t in toks:
                ctxs.append(_pad(c))
                c.append(t)
            out.append(dict(pair=(a, b), seq="".join(DIGITS[t] for t in toks), rows=ctxs, toks=list(toks)))
    return out


def reward_of(pair, seq):
    """Verifiable reward. Exact integer match, with looping and padding punished so they are not free strategies."""
    a, b = pair
    if not seq:
        return -0.5                      # answered nothing
    if len(seq) >= 2 and any(seq[i] == seq[i + 1] for i in range(len(seq) - 1)):
        return -0.4 * (1.0 if int(seq) != a + b else 1.0)   # repetition penalty, same either way
    return 1.0 if int(seq) == a + b else 0.0


def token_rewards(pair, seq):
    """DENSE per-token credit for the addition task, where correctness is checkable per digit.

    The sparse reward gives ONE bit per sampled sequence, which is why our RL lost to supervised twice: a supervised step labels
    every answer token, so 400 RL steps buy less than 400 supervised steps (docs/RL-V1-METHOD.md). Here every digit gets its own
    verifiable signal: +1 for a digit in the right place, -1 for a wrong one, -0.5 for a digit beyond the true answer's length.
    A sequence that is exactly right also gets +1 on its final token, so finishing correctly is rewarded rather than only
    "not being wrong".
    """
    a, b = pair
    target = str(a + b)
    if not seq:
        return [-0.5]                      # answered nothing: one punished decision
    rs = []
    for i, ch in enumerate(seq):
        if i < len(target):
            rs.append(1.0 if ch == target[i] else -1.0)
        else:
            rs.append(-0.5)                # extra digit past the true length
    if seq == target:
        rs[-1] += 1.0
    return rs


def kl_to_fixed(logits, ref_logits, beta=0.5):
    """KL(current policy || reference policy), with the reference treated as a CONSTANT.

    Sampling noise in a group of 8, nothing keeping the policy near one that works, and an entropy term on top: measured, 400
    policy-gradient steps cost a working capability 5.94 points on average (docs/RL-DEGRADES.md). The standard remedy is an anchor -
    this term - so the update cannot wander far from the policy that was working.

    Loss = beta * mean_rows [ sum_k p_k (log p_k - log q_k) ], p = softmax(logits), q = softmax(ref_logits) with ref constant.
    d Loss / d logits_i = beta/n * p_i [ (log p_i - log q_i) - KL_row ]
    """
    n, V = logits.data.shape
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    zr = ref_logits - ref_logits.max(axis=1, keepdims=True)
    er = np.exp(zr)
    q = er / er.sum(axis=1, keepdims=True)
    logp = np.log(p + 1e-12)
    logq = np.log(q + 1e-12)
    row_kl = np.sum(p * (logp - logq), axis=1)
    out = Tensor(np.asarray(beta * float(np.mean(row_kl)), dtype=np.float64), requires_grad=logits.requires_grad,
                 _prev=(logits,))
    dlog = (beta / n) * p * ((logp - logq) - row_kl[:, None])

    def bw():
        g = out.grad
        if g is None:
            return
        grad = g * dlog
        logits.grad = grad if logits.grad is None else logits.grad + grad

    out._backward = bw
    return out


def greedy_answer(model, a, b, max_len=2):
    ctx, toks, probs = encode_prompt(a, b), [], []
    for _ in range(max_len):
        ids = np.array([_pad(ctx)], dtype=np.int64)
        lg = model.logits_from_ids(ids).data[0].astype(np.float64)
        lg[PAD] = -1e9
        lg[[_tok("+"), _tok("=")]] = -1e9
        if not toks:
            lg[END] = -1e9
        t = int(np.argmax(lg))
        z = lg - lg.max()
        p = np.exp(z)
        p = p / p.sum()
        probs.append(float(p[t]))
        if t == END or t >= len(DIGITS):
            break
        toks.append(t)
        ctx.append(t)
    return "".join(DIGITS[t] for t in toks), (probs[0] if probs else 0.0)


def evaluate(model, pairs):
    """Exact match, repetition rate, and expected calibration error of the first-token confidence."""
    correct = rep = 0
    confs, hits = [], []
    for a, b in pairs:
        s, conf = greedy_answer(model, a, b)
        ok = (s == str(a + b))
        correct += ok
        if len(s) >= 2 and any(s[i] == s[i + 1] for i in range(len(s) - 1)):
            rep += 1
        confs.append(conf)
        hits.append(1.0 if ok else 0.0)
    confs, hits = np.array(confs), np.array(hits)
    ece = 0.0
    for lo in np.arange(0.0, 1.0, 0.1):
        m = (confs >= lo) & (confs < lo + 0.1)
        if m.sum() > 0:
            ece += m.mean() * abs(hits[m].mean() - confs[m].mean())
    n = len(pairs)
    return dict(acc=100.0 * correct / n, repetition=100.0 * rep / n, ece=float(ece), n=n)


def entropy_term(logits):
    """Mean predictive entropy of the policy, as a differentiable Tensor (MAXIMISED by subtracting it from the loss).

    Why it is here: the first version of this trainer used a bare group-advantage policy gradient, and it collapsed. Measured on
    three seeds and two learning rates it reached 0.0% accuracy with ECE 0.998 - it locked onto one confident wrong digit and
    never moved, because a policy gradient with no entropy or anchoring term has nothing pushing it to keep exploring.

    Gradient: with p = softmax(z) and H_row = -sum_j p_j log p_j,  dH/dz_j = -p_j (log p_j + H_row).
    """
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    lp = np.log(p + 1e-12)
    h_row = -(p * lp).sum(axis=1)
    out = Tensor(np.asarray(np.mean(h_row), dtype=np.float64), requires_grad=logits.requires_grad, _prev=(logits,))
    n = p.shape[0]
    grad_table = -p * (lp + h_row[:, None]) / n

    def bw():
        if out.grad is None:
            return
        g = out.grad * grad_table
        logits.grad = g if logits.grad is None else logits.grad + g

    out._backward = bw
    return out


def entropy_floor(logits, logits_ref_entropy, beta=0.05):
    """HINGE entropy term: push entropy UP only while it is BELOW a floor, never maximised otherwise.

    The first version added a constant `-beta * H` bonus. Measured: at beta 0.05 and 0.20 that term was worth 0.10-0.42 nats
    against a policy loss of ~0.2-0.3, so it dominated, dragged the policy toward uniform and cost 29 accuracy points
    (51.12% -> 20.56%). A constant bonus is the wrong shape: what is needed is a floor that only acts when the policy has
    collapsed, which is the same lesson the coverage penalty taught one level down.
    """
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    lp = np.log(p + 1e-12)
    h_row = -(p * lp).sum(axis=1)
    short = np.maximum(0.0, logits_ref_entropy - h_row)          # only the shortfall
    out = Tensor(np.asarray(np.mean(short), dtype=np.float64), requires_grad=logits.requires_grad, _prev=(logits,))
    n = p.shape[0]
    active = (short > 0).astype(np.float64)
    # shortfall = max(0, floor - H), and d(-H)/dz = +p (log p + H). The first version carried a minus here (the sign the
    # MAXIMISED-entropy term needs) and the numerical check caught it before any training used it.
    grad_table = p * (lp + h_row[:, None]) / n * active[:, None]

    def bw():
        if out.grad is None:
            return
        g = out.grad * grad_table
        logits.grad = g if logits.grad is None else logits.grad + g

    out._backward = bw
    return out

# =====================================================================================================================
# LENS-PG v2 - our own policy-gradient method. Added 2026-11-14 on Yahya's instruction: "improve the RL method fully,
# take inspiration from regular RL, add it, then make our own methods and our own custom settings so the model works
# more efficiently and learns more efficiently."
#
# WHAT WAS MEASURED AND WHY THIS EXISTS (all from the project's own records):
#   docs/history/RL-DENSITY.md   dense per-token reward beat sparse 19.95 +/- 1.11 vs 18.84 +/- 1.00, but closed only 12%
#                                of the 14-point gap to supervised (28.06 +/- 2.21)
#   docs/history/RL-GEN-VERIFY   verifier-only arms: "mean reward -0.006, advantage exactly zero" and acc_gen 0.00 in 9/9
#   docs/history/RL-KL-ANCHOR    a KL anchor stops damage (beta 5 +0.64, beta 20 +2.04) but is not better
# The common cause is arithmetic, not tuning: when every sample in a group scores the same, the advantage is exactly zero
# and the gradient is exactly zero. No amount of extra steps fixes that. So v2 adds the three things standard RL does and
# v1 did not:
#   1. a GROUP-RELATIVE baseline with a variance gate (the GRPO idea, our own scaling) - groups whose reward variance is
#      zero are DROPPED and counted, instead of quietly contributing zero gradient;
#   2. a DIFFICULTY CURRICULUM - a task is only sampled while the model's own success rate on it is inside a band;
#      a task the model always gets right, or never gets right, produces zero advantage by construction;
#   3. REPETITION CONTROL as a first-class reward term, because a model that repeats one token scores well on partial
#      credit while saying nothing - this is the failure mode Yahya called out directly.
# Our own settings, all named and measured rather than inherited: LENS_G_GROUP samples per prompt, LENS_BAND the
# curriculum band, LENS_REP n-gram order for the repetition penalty, LENS_ADV_CLIP the advantage clip.
# =====================================================================================================================

LENS_G_GROUP = 16          # samples per prompt (v1 used 8; more samples = more chance of a non-zero group variance)
LENS_BAND = (0.10, 0.90)   # curriculum band: only sample prompts whose current success rate is inside this
LENS_REP = 3               # n-gram order for the repetition penalty
LENS_ADV_CLIP = 3.0        # advantages are clipped to +/- this after normalisation


def group_advantage(rewards, group_size, clip=LENS_ADV_CLIP):
    """Group-relative advantage with a variance gate. THE core fix for "advantage exactly zero".

    rewards     : 1-D sequence of float rewards, laid out in consecutive groups of `group_size` (samples of one prompt)
    returns     : (advantages, stats) where advantages is the same length as rewards, and stats counts what happened.

    For each group: advantage = (r - mean) / (std + eps). If a group's rewards are all identical the advantage is zero
    for every sample in it, so those groups are marked dead and their advantages are returned as 0.0 - but COUNTED, so a
    run can report "412 of 800 groups produced no learning signal" instead of pretending it trained on all 800.
    """
    import numpy as _np
    r = _np.asarray(rewards, dtype=_np.float64)
    if r.shape[0] % group_size:
        raise ValueError("rewards length %d is not a multiple of group_size %d" % (r.shape[0], group_size))
    n_groups = r.shape[0] // group_size
    adv = _np.zeros_like(r)
    dead = 0
    var_sum = 0.0
    for g in range(n_groups):
        sl = slice(g * group_size, (g + 1) * group_size)
        rg = r[sl]
        mu = rg.mean()
        sd = rg.std()
        var_sum += float(sd)
        if sd < 1e-8:
            dead += 1
            continue
        a = (rg - mu) / (sd + 1e-8)
        adv[sl] = _np.clip(a, -clip, clip)
    stats = {"groups": n_groups, "dead_groups": dead, "alive_groups": n_groups - dead,
             "dead_fraction": (dead / n_groups) if n_groups else 0.0,
             "mean_group_std": (var_sum / n_groups) if n_groups else 0.0,
             "mean_abs_advantage": float(_np.abs(adv).mean()) if adv.size else 0.0}
    return adv, stats


def repetition_penalty(seq, order=LENS_REP):
    """Fraction of the sequence's n-grams that are repeats. 0.0 = no repetition, 1.0 = every n-gram already seen.

    Yahya's instruction was explicit about repetition. Partial credit rewards any right digit, so a model can score
    without saying anything new; this term prices that in. Counted on the sampled answer only.
    """
    s = list(seq)
    if len(s) < order + 1:
        return 0.0
    grams = [tuple(s[i:i + order]) for i in range(len(s) - order + 1)]
    seen = set()
    rep = 0
    for g in grams:
        if g in seen:
            rep += 1
        else:
            seen.add(g)
    return rep / len(grams)


def in_curriculum(success_rate, band=LENS_BAND):
    """Is this prompt worth sampling right now? (lo <= success_rate <= hi)

    A prompt the model always solves gives every sample reward 1.0 -> zero variance -> zero advantage.
    A prompt it never solves gives every sample 0.0 -> same thing. Both look like "training" and teach nothing, which is
    exactly the 9/9 acc_gen 0.00 signature. The band is ours: LENS_BAND = (0.10, 0.90).
    """
    lo, hi = band
    return lo <= success_rate <= hi


def task_success_rates(correctness, task_ids):
    """Per-task success rate from per-sample correctness and the task each sample belongs to."""
    import numpy as _np
    corr = _np.asarray(correctness, dtype=_np.float64)
    ids = _np.asarray(task_ids)
    out = {}
    for t in _np.unique(ids):
        m = ids == t
        out[int(t)] = float(corr[m].mean()) if m.any() else 0.0
    return out
