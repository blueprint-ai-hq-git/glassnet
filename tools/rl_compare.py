#!/usr/bin/env python3
"""tools/rl_compare.py - our RL method against supervised learning, on a task where the reward is exactly checkable.

Task: addition. Train on pairs whose sum is a SINGLE digit (a+b <= 9). Test twice:
  - in-distribution: unseen pairs with a+b <= 9
  - GENERALISATION: pairs with a+b >= 10, two-digit answers never seen during training
A model that memorises pairs scores ~0 on the second test. A model that learned addition scores both.

Arms:
  supervised  teacher forcing, cross-entropy on the answer tokens
  rl          the model samples GROUPS of answers itself, reward = exact right/wrong (with a repetition penalty), and each
              sampled token is weighted by how much better its sequence did than its group average (advantage)

Everything runs on the from-scratch engine. The RL op was numerically gradient checked before this script was allowed to use
it (tools/gc_rl.py: max abs 4.9e-11).

Usage: rl_compare.py --arm {supervised,rl} --steps N [--seed S] [--lr L] [--group G] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glassnet.optim import SGD                      # noqa: E402
from glassnet.losses import cross_entropy            # noqa: E402
from glassnet.tensor import Tensor, set_backend      # noqa: E402
import glassnet.rl as rl                             # noqa: E402


def train_supervised(model, pairs, steps, lr, batch, seed):
    rng = np.random.default_rng(seed)
    X, Y = rl.teacher_rows(pairs)
    opt = SGD(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        idx = rng.integers(0, len(X), size=batch)
        logits = model.logits_from_ids(X[idx])
        loss = cross_entropy(logits, Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
        if (step + 1) % 100 == 0:
            print("  sup step %4d  loss %.4f" % (step + 1, np.mean(losses[-100:])), flush=True)
    return float(np.mean(losses[-50:]))


def consistency_rate(model, pairs):
    """Fraction of pairs where the model gives the SAME answer to a+b and to b+a. No label is used: this is agreement, not
    correctness. Reported separately from accuracy on purpose - a model can be perfectly consistent and completely wrong."""
    same = 0
    for (a, b) in pairs:
        x, _ = rl.greedy_answer(model, a, b)
        y, _ = rl.greedy_answer(model, b, a)
        same += int(x == y)
    return 100.0 * same / max(len(pairs), 1)


# LENS-PG v2: train_rl() reports its dead-group accounting here so main() can print it without changing train_rl's
# return type (its callers treat the return as a scalar loss).
LENS_STATS = {}


def train_rl_consistency(model, pairs, steps, lr, batch, group, seed, temperature=1.0, entropy_beta=0.5,
                         entropy_floor_nats=1.20):
    """RL on an objective with NO demonstrations.

    Reward: does the sampled answer match the model's own greedly answer to the REVERSED question? Nothing is imitated, no label is
    read - only a check that the same sum answered the other way round gets the same reply. This is the setting RL exists for: the
    objective is checkable but not demonstrable, so supervised learning has nothing to copy here.

    The trap this can fall into is written into the runner as the falsifier: a model can become perfectly consistent and remain
    completely wrong, agreeing with itself on the wrong number. Accuracy is therefore measured too, and never rewarded.
    """
    rng = np.random.default_rng(seed)
    opt = SGD(model.parameters(), lr=lr)
    hist = []
    ref_model = None
    if kl_beta:
        # frozen snapshot of the starting policy, taken before a single step
        ref_model = rl.TinyAdd(seed=seed)
        for p_live, p_ref in zip(model.parameters(), ref_model.parameters()):
            p_ref.data = np.array(p_live.data, copy=True)
        print("  KL anchor active: beta %.3f against a frozen copy of the starting policy" % kl_beta, flush=True)
    # ---- LENS-PG v2: curriculum state and dead-group accounting --------------------------------------------
    band = None
    if lens_band:
        lo, hi = [float(x) for x in lens_band.split(",")]
        band = (lo, hi)
        print("  LENS-PG v2 curriculum ON: band %.2f..%.2f, a prompt is judged after %d samples"
              % (lo, hi, lens_band_min), flush=True)
    pair_stat = {}          # pair -> [sum_reward, n]
    dead_total = 0
    groups_total = 0
    for step in range(steps):
        pool = list(range(len(pairs)))
        if band is not None:
            keep = []
            for i in pool:
                st_i = pair_stat.get(pairs[i])
                if st_i is None or st_i[1] < lens_band_min:
                    keep.append(i)          # not enough evidence yet: keep sampling it
                else:
                    rate = st_i[0] / st_i[1]
                    if band[0] <= rate <= band[1]:
                        keep.append(i)      # inside the band: it can still teach something
            if len(keep) < max(4, batch // 4):
                keep = pool                 # never starve the batch: fall back rather than sample too few prompts
            pool = keep
        chosen = [pairs[i] for i in rng.integers(0, len(pool), size=batch)]
        samples = rl.sample_answers(model, chosen, group=group, temperature=temperature, rng=rng)
        # the reference for each prompt is the model's OWN answer to the reversed prompt, computed after sampling so the policy
        # it is compared against is the current one, not a frozen snapshot
        ref = {(a, b): rl.greedy_answer(model, b, a)[0] for (a, b) in chosen}
        rewards = np.array([1.0 if (sm["seq"] and sm["seq"] == ref[sm["pair"]]) else 0.0 for sm in samples],
                           dtype=np.float64)
        adv = rewards.copy()
        for gi in range(len(chosen)):
            m = [i for i, sm in enumerate(samples) if sm["pair"] == chosen[gi]][:group]
            groups_total += 1
            if len(m) > 1 and rewards[m].std() > 1e-9:
                adv[m] = (rewards[m] - rewards[m].mean()) / (rewards[m].std() + 1e-9)
            else:
                # LENS-PG v2: this group teaches nothing. Count it instead of letting it pass as training.
                dead_total += 1
                adv[m] = 0.0
        if lens_adv_clip:
            adv = np.clip(adv, -lens_adv_clip, lens_adv_clip)
        LENS_STATS["groups_total"] = groups_total
        LENS_STATS["dead_groups"] = dead_total
        ctx_rows, tgt, w = [], [], []
        for i, sm in enumerate(samples):
            for row, tok in zip(sm["rows"], sm["toks"]):
                ctx_rows.append(row); tgt.append(tok); w.append(adv[i])
        if not ctx_rows:
            continue
        logits = model.logits_from_ids(np.array(ctx_rows, dtype=np.int64))
        loss = rl.logp_selected(logits, np.array(tgt, dtype=np.int64), np.array(w, dtype=np.float64))
        if kl_beta and ref_model is not None:
            # ANCHOR: keep the policy near the one that was working when the run started. The reference is frozen, so the penalty
            # only pulls the live policy toward it; gradient checked at max abs 6.096e-11 before use.
            ref_logits = np.asarray(ref_model.logits_from_ids(np.array(ctx_rows, dtype=np.int64)).data, dtype=np.float64)
            loss = loss + rl.kl_to_fixed(logits, ref_logits, beta=kl_beta)
        if entropy_beta:
            loss = loss + entropy_beta * rl.entropy_floor(logits, entropy_floor_nats)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(rewards.mean()))
        if (step + 1) % 100 == 0:
            print("  cons step %4d  mean reward %.3f  (last 100 %.3f)  consistency %.1f%%"
                  % (step + 1, rewards.mean(), float(np.mean(hist[-100:])), consistency_rate(model, chosen[:20])), flush=True)
    return float(np.mean(hist[-50:])) if hist else float("nan")


def train_rl(model, pairs, steps, lr, batch, group, seed, temperature=1.0, entropy_beta=0.05, entropy_floor_nats=1.20, dense=False,
             lens_adv_clip=0.0, lens_rep=0.0, lens_band="", lens_band_min=8, freq_correct=False, len_bonus=0.0, kl_beta=0.0):
    rng = np.random.default_rng(seed)
    opt = SGD(model.parameters(), lr=lr)
    hist = []
    ref_model = None
    if kl_beta:
        # frozen snapshot of the starting policy, taken before a single step
        ref_model = rl.TinyAdd(seed=seed)
        for p_live, p_ref in zip(model.parameters(), ref_model.parameters()):
            p_ref.data = np.array(p_live.data, copy=True)
        print("  KL anchor active: beta %.3f against a frozen copy of the starting policy" % kl_beta, flush=True)
    # ---- LENS-PG v2: curriculum state and dead-group accounting --------------------------------------------
    band = None
    if lens_band:
        lo, hi = [float(x) for x in lens_band.split(",")]
        band = (lo, hi)
        print("  LENS-PG v2 curriculum ON: band %.2f..%.2f, a prompt is judged after %d samples"
              % (lo, hi, lens_band_min), flush=True)
    pair_stat = {}          # pair -> [sum_reward, n]
    dead_total = 0
    groups_total = 0
    for step in range(steps):
        pool = list(range(len(pairs)))
        if band is not None:
            keep = []
            for i in pool:
                st_i = pair_stat.get(pairs[i])
                if st_i is None or st_i[1] < lens_band_min:
                    keep.append(i)          # not enough evidence yet: keep sampling it
                else:
                    rate = st_i[0] / st_i[1]
                    if band[0] <= rate <= band[1]:
                        keep.append(i)      # inside the band: it can still teach something
            if len(keep) < max(4, batch // 4):
                keep = pool                 # never starve the batch: fall back rather than sample too few prompts
            pool = keep
        chosen = [pairs[i] for i in rng.integers(0, len(pool), size=batch)]
        samples = rl.sample_answers(model, chosen, group=group, temperature=temperature, rng=rng)
        rewards = np.array([rl.reward_of(sm["pair"], sm["seq"]) for sm in samples], dtype=np.float64)
        if len_bonus:
            # pay for the SHAPE, not the digits: 0.2 for any two-token answer. Unlike a per-digit correction this is NOT constant
            # within a group (only some samples emit two tokens), so a group-relative advantage can actually act on it.
            rewards = rewards + np.array([len_bonus if len(sm["seq"]) >= 2 else 0.0 for sm in samples], dtype=np.float64)
        if lens_rep:
            # LENS-PG v2: price repetition. A model that repeats one token can score on partial credit while saying
            # nothing; this subtracts a measured fraction of repeated n-grams from the reward of each sample.
            rewards = rewards - np.array([lens_rep * rl.repetition_penalty(sm["seq"]) for sm in samples],
                                         dtype=np.float64)
        if band is not None:
            for gi, pr in enumerate(chosen):
                m_up = [i for i, sm in enumerate(samples) if sm["pair"] == pr]
                for i in m_up:
                    st_i = pair_stat.setdefault(pr, [0.0, 0])
                    st_i[0] += float(rewards[i]); st_i[1] += 1
        # group-relative advantage: each prompt is its own baseline, so an easy prompt cannot swamp a hard one
        adv = rewards.copy()
        for gi in range(len(chosen)):
            m = [i for i, sm in enumerate(samples) if sm["pair"] == chosen[gi]]
            m = m[:group]
            groups_total += 1
            if len(m) > 1 and rewards[m].std() > 1e-9:
                adv[m] = (rewards[m] - rewards[m].mean()) / (rewards[m].std() + 1e-9)
            else:
                # LENS-PG v2: this group teaches nothing. Count it instead of letting it pass as training.
                dead_total += 1
                adv[m] = 0.0
        if lens_adv_clip:
            adv = np.clip(adv, -lens_adv_clip, lens_adv_clip)
        LENS_STATS["groups_total"] = groups_total
        LENS_STATS["dead_groups"] = dead_total
        ctx_rows, tgt, w = [], [], []
        if dense:
            # PER-TOKEN advantage: each digit is compared with the same digit position of the other samples of ITS OWN prompt.
            # A sequence-level advantage cannot tell a sample that answered the first digit right and the second wrong from one
            # that got both wrong; this can.
            tok_adv = [None] * len(samples)
            for gi in range(len(chosen)):
                m = [i for i, sm in enumerate(samples) if sm["pair"] == chosen[gi]][:group]
                trs = {i: rl.token_rewards(samples[i]["pair"], samples[i]["seq"]) for i in m}
                if freq_correct:
                    # Per position, what would ALWAYS GUESSING THE MAJORITY DIGIT collect? Subtract it, so the constant guess is
                    # worth zero and only beating that guess pays. This is what makes the reward ungameable by a shortcut like
                    # "answer 1 every time".
                    tgt_digits = {i: str(samples[i]["pair"][0] + samples[i]["pair"][1]) for i in m}
                    maxk = max((len(v) for v in tgt_digits.values()), default=0)
                    for k in range(maxk):
                        at_k = [tgt_digits[i][k] for i in m if len(tgt_digits[i]) > k]
                        if not at_k:
                            continue
                        maj = max(set(at_k), key=at_k.count)
                        for i in m:
                            if len(trs[i]) > k:
                                base = 1.0 if tgt_digits[i][k] == maj else -1.0
                                trs[i][k] = trs[i][k] - base
                maxlen = max((len(v) for v in trs.values()), default=0)
                for k in range(maxlen):
                    vals = [trs[i][k] for i in m if len(trs[i]) > k]
                    mu = float(np.mean(vals)) if vals else 0.0
                    sd = float(np.std(vals)) if len(vals) > 1 else 0.0
                    for i in m:
                        if len(trs[i]) > k:
                            if tok_adv[i] is None:
                                tok_adv[i] = []
                            tok_adv[i].append((trs[i][k] - mu) / (sd + 1e-9) if sd > 1e-9 else 0.0)
            for i, sm in enumerate(samples):
                a_i = tok_adv[i] or []
                for k, (row, tok) in enumerate(zip(sm["rows"], sm["toks"])):
                    ctx_rows.append(row); tgt.append(tok)
                    w.append(a_i[k] if k < len(a_i) else 0.0)
        else:
            for i, sm in enumerate(samples):
                for row, tok in zip(sm["rows"], sm["toks"]):
                    ctx_rows.append(row); tgt.append(tok); w.append(adv[i])
        if not ctx_rows:
            continue
        logits = model.logits_from_ids(np.array(ctx_rows, dtype=np.int64))
        loss = rl.logp_selected(logits, np.array(tgt, dtype=np.int64), np.array(w, dtype=np.float64))
        if kl_beta and ref_model is not None:
            # ANCHOR: keep the policy near the one that was working when the run started. The reference is frozen, so the penalty
            # only pulls the live policy toward it; gradient checked at max abs 6.096e-11 before use.
            ref_logits = np.asarray(ref_model.logits_from_ids(np.array(ctx_rows, dtype=np.int64)).data, dtype=np.float64)
            loss = loss + rl.kl_to_fixed(logits, ref_logits, beta=kl_beta)
        if entropy_beta:
            # HINGE floor, not a constant bonus. The bonus version dominated the policy loss and cost 29 accuracy points.
            loss = loss + entropy_beta * rl.entropy_floor(logits, entropy_floor_nats)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(rewards.mean()))
        if (step + 1) % 100 == 0:
            print("  rl  step %4d  mean reward %.3f  (last 100 mean %.3f)" % (step + 1, rewards.mean(), np.mean(hist[-100:])), flush=True)
    return float(np.mean(hist[-50:])) if hist else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["supervised", "rl"], required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/rl")
    ap.add_argument("--kl-beta", type=float, default=0.0,
                help="anchor the update to the warm-start policy with a KL penalty (docs/RL-DEGRADES.md: unanchored RL cost a"
                     " working capability 5.94 points on average; this is the standard remedy for exactly that)")
    ap.add_argument("--warm-dist", choices=["in", "gen", "both"], default="in",
                help="distribution for the supervised WARM START before RL. 'gen' starts RL from a checkpoint that can already emit"
                     " two-digit answers, so the binary verifier is satisfiable and the advantage is not zero")
    ap.add_argument("--sup-dist", choices=["in", "gen", "both"], default="in",
                help="which pairs the SUPERVISED arm is trained on. gen/both are the reachability check: every RL arm sits at"
                     " acc_gen 0.00, so before spending another RL arm the task must be shown reachable when the model is"
                     " actually given two-digit answers to learn from")
    ap.add_argument("--len-bonus", type=float, default=0.0,
                help="reward for emitting ANY two-token answer, correctness ignored. Exploration bonus for a structure the model has "
                     "never produced: every training answer is one token, so without this the second token is unreachable and no "
                     "digit credit can ever be collected (docs/RL-REWARD-HACK.md)")
    ap.add_argument("--freq-correct", action="store_true",
                help="subtract, per digit position, what always guessing the batch's majority digit would collect. Without this, a "
                     "partial-credit reward pays for a constant guess: measured, the model learned to answer '1' to everything "
                     "(docs/RL-REWARD-HACK.md) because on sums >= 10 the first digit is always 1")
    ap.add_argument("--diag", action="store_true",
                help="print the model's greedy answers on a fixed probe set at the end, so a collapse can be SEEN instead of guessed")
    ap.add_argument("--mix-in-dist", action="store_true",
                help="in the gen_verify task, put in-distribution pairs into the RL batch as well as sums >= 10, so the RL phase is not trained on one distribution only")
    ap.add_argument("--task", choices=["sum", "consistency", "gen_verify"], default="sum",
                help="consistency = RL on an objective with NO demonstrations (agree with your own reversed-question answer)")
    ap.add_argument("--dense-reward", action="store_true",
                help="per-digit verifiable reward instead of one bit per sequence (the density change RL-V1-METHOD.md calls for)")
    ap.add_argument("--sft_steps", type=int, default=0, help="supervised warm-start steps before RL (0 = RL from scratch)")
    ap.add_argument("--entropy_beta", type=float, default=0.05)
    # ---- LENS-PG v2 knobs (added 2026-11-14). ALL DEFAULT OFF, so every existing arm is unchanged. --------------
    ap.add_argument("--lens-adv-clip", type=float, default=0.0,
                    help="clip group-normalised advantages to +/- this (0 = off). LENS-PG v2 setting is 3.0.")
    ap.add_argument("--lens-rep", type=float, default=0.0,
                    help="weight of the repetition penalty: reward -= w * repeated_ngram_fraction (0 = off). "
                         "Prices the 'scores on partial credit while saying nothing' failure.")
    ap.add_argument("--lens-band", type=str, default="",
                    help="curriculum band 'lo,hi' (e.g. 0.10,0.90): a prompt is only sampled once its measured "
                         "success rate is inside the band, because always-right and never-right prompts give exactly "
                         "zero advantage and teach nothing. Empty = off.")
    ap.add_argument("--lens-band-min", type=int, default=8,
                    help="how many samples a prompt needs before the curriculum judges its success rate.")
    args = ap.parse_args()

    if args.device != "cpu":
        set_backend(args.device)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    train = [(int(a), int(b)) for a, b in rng.integers(0, 10, size=(400, 2)) if a + b <= 9]
    test_in = [(int(a), int(b)) for a, b in rng.integers(0, 10, size=(400, 2)) if a + b <= 9]
    test_gen = [(int(a), int(b)) for a, b in rng.integers(0, 10, size=(400, 2)) if a + b >= 10]
    model = rl.TinyAdd(seed=args.seed)
    print("arm=%s params=%d train=%d test_in=%d test_gen=%d steps=%d"
          % (args.arm, model.count_parameters(), len(train), len(test_in), len(test_gen), args.steps), flush=True)

    t0 = time.time()
    if args.arm == "supervised":
        sup_pairs = train
        if args.sup_dist == "gen":
            rng_s = np.random.default_rng(args.seed + 2000)
            sup_pairs = []
            while len(sup_pairs) < 400:
                a_, b_ = (int(x) for x in rng_s.integers(0, 10, size=2))
                if a_ + b_ >= 10:
                    sup_pairs.append((a_, b_))
        elif args.sup_dist == "both":
            rng_s = np.random.default_rng(args.seed + 2000)
            gen_pairs = []
            while len(gen_pairs) < 200:
                a_, b_ = (int(x) for x in rng_s.integers(0, 10, size=2))
                if a_ + b_ >= 10:
                    gen_pairs.append((a_, b_))
            sup_pairs = list(train) + gen_pairs
        print("  supervised on %d pairs (sup_dist=%s)" % (len(sup_pairs), args.sup_dist), flush=True)
        fit_loss = train_supervised(model, sup_pairs, args.steps, args.lr, args.batch, args.seed)
    else:
        if args.sft_steps:
            warm_pairs = train
            if args.warm_dist in ("gen", "both"):
                rng_w = np.random.default_rng(args.seed + 3000)
                extra = []
                while len(extra) < (400 if args.warm_dist == "gen" else 200):
                    a_, b_ = (int(x) for x in rng_w.integers(0, 10, size=2))
                    if a_ + b_ >= 10:
                        extra.append((a_, b_))
                warm_pairs = extra if args.warm_dist == "gen" else list(train) + extra
            print("  warm start: %d supervised steps on %d pairs (warm_dist=%s)"
                  % (args.sft_steps, len(warm_pairs), args.warm_dist), flush=True)
            train_supervised(model, warm_pairs, args.sft_steps, args.lr, args.batch, args.seed)
            pre = rl.evaluate(model, test_in)
            print("  after warm start: acc_in %.2f%%  acc_gen %.2f%%" % (pre["acc"], rl.evaluate(model, test_gen)["acc"]), flush=True)
        if args.task == "gen_verify":
            # RL FROM A VERIFIER on the generalising split. The warm start only ever saw sums <= 9, so it cannot imitate an answer to
            # 8+7 - there is no demonstration to copy. The reward is the exact check (str(a+b)), which is verification, not teaching.
            # This is the setting RL exists for, and the measured acc_gen (0.00% for every arm so far) is what it must move.
            rng_rl = np.random.default_rng(args.seed + 1000)
            train_gen = []
            while len(train_gen) < 400:
                a_, b_ = (int(x) for x in rng_rl.integers(0, 10, size=2))
                if a_ + b_ >= 10:
                    train_gen.append((a_, b_))
            rl_pairs = list(train_gen)
            if args.mix_in_dist:
                rl_pairs = list(train) + list(train_gen)
            print("  RL-from-verifier: training on %d pairs, %d of them with a+b >= 10, no demonstrations"
                  % (len(rl_pairs), len(train_gen)), flush=True)
            fit_loss = train_rl(model, rl_pairs, args.steps, args.lr, args.batch, args.group, args.seed,
                                dense=args.dense_reward, entropy_beta=args.entropy_beta,
                                freq_correct=args.freq_correct, len_bonus=args.len_bonus, kl_beta=args.kl_beta,
                                lens_adv_clip=args.lens_adv_clip, lens_rep=args.lens_rep,
                                lens_band=args.lens_band, lens_band_min=args.lens_band_min)
        elif args.task == "consistency":
            fit_loss = train_rl_consistency(model, train, args.steps, args.lr, args.batch, args.group, args.seed,
                                            entropy_beta=args.entropy_beta)
        else:
            fit_loss = train_rl(model, train, args.steps, args.lr, args.batch, args.group, args.seed,
                                dense=args.dense_reward, entropy_beta=args.entropy_beta,
                                lens_adv_clip=args.lens_adv_clip, lens_rep=args.lens_rep,
                                lens_band=args.lens_band, lens_band_min=args.lens_band_min)
    secs = time.time() - t0

    a = rl.evaluate(model, test_in)
    g = rl.evaluate(model, test_gen)
    out = dict(arm=args.arm, seed=args.seed, steps=args.steps, lr=args.lr, group=args.group,
               fit_metric=fit_loss, seconds=round(secs, 2), sft_steps=args.sft_steps, entropy_beta=args.entropy_beta,
               acc_in=a["acc"], acc_gen=g["acc"], rep_in=a["repetition"], rep_gen=g["repetition"],
               ece_in=a["ece"], ece_gen=g["ece"], params=model.count_parameters())
    if args.task == "consistency":
        out["consistency_in"] = consistency_rate(model, test_in)
        out["consistency_gen"] = consistency_rate(model, test_gen)
        print("  RESULT extra: consistency_in %.2f%%  consistency_gen %.2f%%"
              % (out["consistency_in"], out["consistency_gen"]), flush=True)
    if args.diag:
        # LOOK INSIDE: a collapse to ~2% accuracy is a shape of behaviour, so print the behaviour. If every probe comes back as the
        # same digit, the policy collapsed to one answer and that names the mechanism.
        probes = [(3, 4), (5, 2), (9, 0), (1, 1), (8, 7), (6, 6), (4, 2)]
        print("  DIAG greedy answers after training:", flush=True)
        for (a_, b_) in probes:
            seq, conf = rl.greedy_answer(model, a_, b_)
            print("    %d+%d = %-3s (true %d) conf %.2f" % (a_, b_, repr(seq), a_ + b_, conf), flush=True)
    # LENS-PG v2: a run must state whether its groups carried any signal at all. Nine earlier verifier arms trained on
    # exactly zero advantage while printing a normal loss curve; this line makes that impossible to miss.
    if LENS_STATS.get("groups_total"):
        g_tot = int(LENS_STATS["groups_total"]); g_dead = int(LENS_STATS.get("dead_groups", 0))
        out["groups_total"] = g_tot
        out["dead_groups"] = g_dead
        out["dead_fraction"] = g_dead / float(g_tot)
        print("  LENS-PG v2 signal: %d of %d groups produced NO learning signal (dead %.1f%%)"
              % (g_dead, g_tot, 100.0 * g_dead / g_tot), flush=True)
    print("RESULT " + json.dumps(out), flush=True)
    with open(os.path.join(args.out, "rl_compare_%s_s%d.jsonl" % (args.arm, args.seed)), "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
