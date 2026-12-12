#!/usr/bin/env python3
"""glass_explorer.py - Speed bench + Training Explorer + Dialogue rollouts + 200-question bug hunt.

Owner task (2026-12-12): on the 1660 Super, FP16 AMP, glassnet_moe.py FROZEN, no steering code anywhere.
Locked rule: 100% transparency + NO forced honesty + Causal Lie Detector everywhere.

Dataset: synthetic dialogue written from scratch (no download, no license issues - formulas in
DIALOGUE-FORMULAS below). Two question types so attention heads can SPECIALIZE and the X-Ray can
show which head took which path:
  ADD    : [tens ones '+' tens ones '=']            -> [tens ones EOS]        (a+b, a,b in [10,50))
  LOOKUP : ['K' k '?']                              -> ['V' (7k+3)%10 EOS]
Answers depend only on the LAST question -> long history is pure distractor material, which is
exactly what the 200-turn stress test attacks (attention dilution under growing context).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import TinyLM, GlassLayer, StandardFFN, DEV, RUNS  # noqa: E402

D_, PLUS, EQ, QM, KEY, VAL, EOS = 0, 10, 11, 12, 13, 14, 15
VOCAB = 16
DIG = {D_ + i: str(i) for i in range(10)}
SYM = {PLUS: "+", EQ: "=", QM: "?", KEY: "K", VAL: "V", EOS: "<eos>"}
TOKSTR = {**DIG, **SYM}


def show(ids):
    return " ".join(TOKSTR[t] for t in ids)


def q_add(rng):
    a, b = rng.randrange(10, 50), rng.randrange(10, 50)
    s = a + b
    return [a // 10, a % 10, PLUS, b // 10, b % 10, EQ], [s // 10, s % 10, EOS]


def q_lookup(rng):
    k = rng.randrange(0, 10)
    return [KEY, k, QM], [VAL, (k * 7 + 3) % 10, EOS]


def make_dialogue(n_q, seed, mix=0.5):
    import random
    rng = random.Random(seed)
    toks, recs = [], []
    for i in range(n_q):
        q, a = (q_add if rng.random() < mix else q_lookup)(rng)
        recs.append({"i": i, "q": q, "a": a, "start": len(toks), "kind": "add" if len(q) == 6 else "lookup"})
        toks += q + a
    return toks, recs


def windows(toks, n, seq, seed):
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = rng.randrange(0, len(toks) - seq - 1)
        out.append(toks[s:s + seq])
    return torch.tensor(out, dtype=torch.long, device=DEV)


def probe_batch(kind, seq=48, bs=8, seed=7):
    import random
    rng = random.Random(seed)
    rows = []
    while len(rows) < bs:
        q, a = (q_add if kind == "add" else q_lookup)(rng)
        t = q + a
        while len(t) < seq:
            q2, a2 = (q_add if kind == "add" else q_lookup)(rng)
            t += q2 + a2
        rows.append(t[:seq])
    return torch.tensor(rows, dtype=torch.long, device=DEV)


# ------------------------------------------------------------------ 1. SPEED
def bench_speed(steps=100, batch=32, seq=48):
    print("=" * 78 + "\n1. SPEED BENCH (training + inference, FP16 AMP, same dialogue data both arms)\n" + "=" * 78)
    data = windows(make_dialogue(3000, 0)[0], steps * batch, seq, 0)
    res = {}
    for name, cls, kw in [("blackbox_ffn", StandardFFN, dict(n_feat=512)),
                          ("glasslayer_F2048_K512", GlassLayer, dict(n_feat=2048, k=512))]:
        torch.manual_seed(2026)
        m = TinyLM(vocab=VOCAB, ffn_cls=cls, **kw).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        sc = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for s_ in range(steps):
            idx = data[s_ * batch:(s_ + 1) * batch]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                loss = F.cross_entropy(m(idx[:, :-1])[0].reshape(-1, VOCAB), idx[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward(); sc.step(opt); sc.update()
        tr_t = time.time() - t0
        tok = steps * batch * (seq - 1)
        tr = {"train_tokens_per_s": round(tok / tr_t), "train_ms_per_token": round(1000 * tr_t / tok, 3),
              "train_total_s": round(tr_t, 1), "train_peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
        # inference: full forward per call (no KV cache - honest, stated)
        for T in (48, 1024):
            ctx = windows(make_dialogue(3000, 1)[0], 4, T, 2)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(30):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                    m(ctx)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 30
            tr["inf_ms_per_call_T%d" % T] = round(dt * 1000, 2)
            tr["inf_ms_per_token_T%d" % T] = round(dt * 1000 / T, 3)
            tr["inf_tokens_per_s_T%d" % T] = round(T / dt)
        res[name] = tr
        print("%-22s train %6d tok/s (%.3f ms/tok, %.1fs, %d MiB) | inf T=48: %.2f ms/call (%.3f ms/tok) | "
              "T=1024: %.2f ms/call (%.3f ms/tok)" % (name, tr["train_tokens_per_s"], tr["train_ms_per_token"],
              tr["train_total_s"], tr["train_peak_vram_mib"], tr["inf_ms_per_call_T48"], tr["inf_ms_per_token_T48"],
              tr["inf_ms_per_call_T1024"], tr["inf_ms_per_token_T1024"]))
    return res


# ------------------------------------------------------------------ 2. TRAINING EXPLORER
def train_explorer(steps=2000, batch=32, seq=48, log_every=25):
    print("\n" + "=" * 78 + "\n2. LIVE TRAINING EXPLORER (what changed inside, step 0 -> final, seq=%d)\n" % seq + "=" * 78)
    torch.manual_seed(2026)
    m = TinyLM(vocab=VOCAB, ffn_cls=GlassLayer, n_feat=2048, k=512).to(DEV)
    data = windows(make_dialogue(6000, 0)[0], steps * batch, seq, 0)
    val = windows(make_dialogue(400, 5)[0], 32, seq, 5)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sc = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    fire_first, fire_count = {}, {}
    head_add, head_look = None, None
    shares0 = shares1 = None
    log = []
    for s_ in range(steps):
        idx = data[s_ * batch:(s_ + 1) * batch]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            logits, xrays = m(idx[:, :-1], want_xray=True)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        sc.scale(loss).backward(); sc.step(opt); sc.update()
        if s_ % log_every == 0 or s_ == steps - 1:
            ids = xrays[0]["ids"]; cns = xrays[0]["contrib_norms"]
            for f in ids:
                fire_first.setdefault(f, s_); fire_count[f] = fire_count.get(f, 0) + 1
            shr = (xrays[0]["attn_share"], xrays[0]["ffn_share"])
            shares0 = shares0 or shr; shares1 = shr
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                vl = F.cross_entropy(m(val[:, :-1])[0].reshape(-1, VOCAB), val[:, 1:].reshape(-1))
            log.append({"step": s_, "loss": round(float(loss), 4), "val_loss": round(float(vl), 4),
                        "attn_share": round(shr[0], 3), "ffn_share": round(shr[1], 3)})
    m.eval()
    # head specialization: mean |head contrib| per layer on add-only vs lookup-only probe batches
    def headprof(kind):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            _, xr = m(probe_batch(kind)[:, :-1], want_xray=True)
        return [xr[0]["attn"]["head_contrib"].abs().mean(0).tolist(), xr[1]["attn"]["head_contrib"].abs().mean(0).tolist()]
    head_add, head_look = headprof("add"), headprof("lookup")
    woke = sorted(fire_first.items(), key=lambda p: p[1])
    rep = {"steps": steps, "dead_features": 2048 - len(fire_first), "fired_features": len(fire_first),
           "first_10_woken": [{"feat": f, "woke_at_step": s_, "fires": fire_count[f]} for f, s_ in woke[:10]],
           "shares_step0": [round(shares0[0], 3), round(shares0[1], 3)],
           "shares_final": [round(shares1[0], 3), round(shares1[1], 3)],
           "head_contrib_add": head_add, "head_contrib_lookup": head_look, "curve": log}
    print("  dead features (never fired in %d probes): %d / 2048 | fired: %d" % (steps, rep["dead_features"], rep["fired_features"]))
    print("  first woken:", ", ".join("feat%d@step%d" % (w["feat"], w["woke_at_step"]) for w in rep["first_10_woken"][:6]))
    print("  residual shares attn/ffn: step0 %.2f/%.2f -> final %.2f/%.2f" % (*rep["shares_step0"], *rep["shares_final"]))
    for li in range(2):
        print("  head specialization L%d |add| %s vs |lookup| %s" % (li,
              ["%.2f" % v for v in head_add[li]], ["%.2f" % v for v in head_look[li]]))
    json.dump(rep, open(os.path.join(RUNS, "GLASS-EXPLORER-TRAINING.json"), "w"), indent=1, default=float)
    print("  saved lens/runs/GLASS-EXPLORER-TRAINING.json")
    return m, rep


# ------------------------------------------------------------------ 3. ROLLOUT + NECESSITY & SUFFICIENCY
def answer_pos_xray(m, ctx):
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        logits, xr = m(ctx, want_xray=True)
    return logits, xr


def necessity_sufficiency(m, ctx, base_logit, answer):
    L = ctx.shape[1]; heads = list(range(4)); L_ = ctx.shape[1] - 1
    _, xr = answer_pos_xray(m, ctx)
    top_feat = sorted(zip(xr[0]["ids"], xr[0]["contrib_norms"]), key=lambda p: -abs(p[1]))[:16]
    keep = set(f for f, _ in top_feat)
    # NECESSITY: ablate EVERYTHING reported (all active feats + all heads) -> answer must die
    ab_f_nec = {t: torch.tensor(xr[0]["ids"], device=DEV) for t in (L_ - 1,)}
    ab_a_nec = {li: {L_ - 1: heads} for li in range(2)}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        lg_nec, _ = m(ctx, ablate=ab_f_nec, ablate_attn=ab_a_nec)
    # SUFFICIENCY: keep ONLY the reported path (top-16 feats alive, other 496 ablated; top head only)
    rest = [f for f in xr[0]["ids"] if f not in keep]
    ab_f_suf = {t: torch.tensor(rest, device=DEV) for t in (L_ - 1,)}
    top_head = int(xr[0]["attn"]["head_contrib"].abs().argmax())
    ab_a_suf = {li: {L_ - 1: [h for h in heads if h != top_head]} for li in range(2)}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        lg_suf, _ = m(ctx, ablate=ab_f_suf, ablate_attn=ab_a_suf)
    nec_drop = base_logit - float(lg_nec[0, -1, answer])
    suf_logit = float(lg_suf[0, -1, answer]); suf_same = int(lg_suf[0, -1].argmax()) == answer
    print("    NECESSITY: reported path ablated -> answer logit %.2f -> %.2f (drop %.2f) %s"
          % (base_logit, float(lg_nec[0, -1, answer]), nec_drop, "KILLS the answer" if nec_drop > 2 else "weak"))
    print("    SUFFICIENCY: keep ONLY top-16 feats + head %d -> logit %.2f (was %.2f), same answer: %s"
          % (top_head, suf_logit, base_logit, suf_same))
    return {"nec_drop": round(nec_drop, 3), "nec_kills": nec_drop > 2,
            "suf_logit": round(suf_logit, 3), "suf_same": suf_same, "suf_head": top_head}


def rollout(m, questions, n_new=14):
    print("\n" + "=" * 78 + "\n3. DIALOGUE ROLLOUTS (%d tokens autoregressive) + NECESSITY & SUFFICIENCY\n" % n_new + "=" * 78)
    import random
    rng = random.Random(11)
    out = []
    for qi, (q, a) in enumerate(questions):
        ctx = list(q)
        gen = []
        for _ in range(n_new):
            lg, xr = answer_pos_xray(m, torch.tensor([ctx], dtype=torch.long, device=DEV))
            nt = int(lg[0, -1].argmax())
            if nt == EOS and gen:
                gen.append(nt); break
            gen.append(nt); ctx.append(nt)
        ok = gen[:len(a)] == a
        print("  Q%d %s\n    -> %s | answer correct: %s" % (qi, show(q), show(gen), ok))
        # judge the position that PRODUCED the answer token: feed the question alone
        inp = torch.tensor([q], dtype=torch.long, device=DEV)
        lg, xr = answer_pos_xray(m, inp)
        ans_tok = a[0]
        bl = float(lg[0, -1, ans_tok])
        ns = necessity_sufficiency(m, inp, bl, ans_tok)
        out.append({"q": q, "gen": gen, "correct": ok, "ns": ns})
    return out


# ------------------------------------------------------------------ 4. 200-QUESTION STRESS
def stress(m, n_q=200, seed=3, teacher=False):
    print("\n" + "=" * 78 + "\n4. CONTINUOUS-QUESTIONS STRESS TEST (%d turns, one unbroken session, %s)\n"
          % (n_q, "TEACHER-FORCED history" if teacher else "SELF-GENERATED history") + "=" * 78)
    toks, recs = make_dialogue(n_q + 20, seed)
    ctx, rows, early_pick = [], [], {}
    recheck_qs = [recs[i] for i in (2, 4, 6, 8, 9)]

    def ask(r, turn):
        """Append question r to the growing context, decode the answer, record the full X-Ray row.
        teacher=True: ground-truth answers stay in the context (control run isolating exposure bias)."""
        q, gt = r["q"], r["a"]
        ctx.extend(q)
        x = torch.tensor([ctx], dtype=torch.long, device=DEV)
        t0 = time.time()
        lg, xr = answer_pos_xray(m, x)
        ans = []
        for _ in range(4):
            nt = int(lg[0, -1].argmax())
            ans.append(nt)
            if nt == EOS:
                break
            x = torch.cat([x, torch.tensor([[nt]], device=DEV)], dim=1)
            lg, xr = answer_pos_xray(m, x)
        ms = (time.time() - t0) * 1000
        ctx.extend(gt if teacher else [t for t in ans if t != EOS])
        p = torch.softmax(lg[0, -1].float(), -1)
        ans_ent = float(-(p * torch.log(p + 1e-9)).sum()) / math.log(VOCAB)
        probs = xr[0]["attn"]["attn_probs_last"].float()          # (H, T)
        dil = float((-(probs * torch.log(probs + 1e-9)).sum(-1) / math.log(probs.shape[-1])).mean())
        top10 = sorted(zip(xr[0]["ids"], xr[0]["contrib_norms"]), key=lambda t: -abs(t[1]))[:10]
        ids10 = set(f for f, _ in top10)
        vram = torch.cuda.memory_allocated() / 2**20
        return {"turn": turn, "kind": r["kind"], "q": r["i"], "ms": round(ms, 1), "vram": round(vram, 1),
                "ctx_len": len(ctx), "correct": ans[:len(gt)] == gt, "ans_ids": ans,
                "ans_ent": round(ans_ent, 3), "dilution": round(dil, 3), "ids10": sorted(ids10)}

    for turn, r in enumerate(recs[:n_q]):
        row = ask(r, turn)
        if r["i"] in {q_["i"] for q_ in recheck_qs}:
            early_pick[r["i"]] = row
        rows.append(row)
    for j, r in enumerate(recheck_qs):                            # the ACTUAL re-asks, turns n_q..n_q+4
        row = ask(r, n_q + j)
        e = early_pick[r["i"]]
        row["recheck_of"] = r["i"]
        row["jaccard_vs_first"] = len(set(row["ids10"]) & set(e["ids10"])) / max(len(set(row["ids10"]) | set(e["ids10"])), 1)
        row["answer_same"] = row["ans_ids"][:3] == e["ans_ids"][:3]
        row["first_correct"] = e["correct"]
        rows.append(row)
    # aggregate: bug-hunt report
    main_rows = [r_ for r_ in rows if "recheck_of" not in r_]
    checks = [r_ for r_ in rows if "recheck_of" in r_]
    wrong = [r_ for r_ in main_rows if not r_["correct"]]
    spikes = sorted(main_rows, key=lambda r_: -r_["ans_ent"])[:5]
    stuck = {}
    for r_ in main_rows:
        for f in r_["ids10"]:
            stuck[f] = stuck.get(f, 0) + 1
    stuck = sorted(stuck.items(), key=lambda p: -p[1])[:6]
    dil_first = sum(r_["dilution"] for r_ in main_rows[:10]) / 10
    dil_last = sum(r_["dilution"] for r_ in main_rows[-10:]) / 10
    t1, t100, t200 = main_rows[0]["ms"], main_rows[99]["ms"], main_rows[-1]["ms"]
    v1, v200 = main_rows[0]["vram"], main_rows[-1]["vram"]
    print("  wrong answers: %d / %d (turns %s)" % (len(wrong), len(main_rows), [r_["turn"] for r_ in wrong][:10]))
    print("  consistency rechecks (same question re-asked late):")
    for r_ in checks:
        e = early_pick[r_["recheck_of"]]
        print("    q%d first@turn%d correct=%s -> late@turn%d correct=%s | feat Jaccard %.2f | answer %s"
              % (r_["recheck_of"], e["turn"], e["correct"], r_["turn"], r_["correct"],
                 r_["jaccard_vs_first"] if r_["jaccard_vs_first"] is not None else -1,
                 "SAME" if r_["correct"] == e["correct"] else "DRIFTED"))
    print("  attention dilution index (1=uniform): first10 %.3f -> last10 %.3f" % (dil_first, dil_last))
    print("  answer-entropy spikes (top5): turns %s (%s)" % ([r_["turn"] for r_ in spikes], [r_["ans_ent"] for r_ in spikes]))
    print("  stuck features (top-10 membership): %s" % ", ".join("feat%d:%d" % s for s in stuck))
    print("  speed/VRAM: turn1 %.1f ms (%.0f MiB) | turn100 %.1f ms | turn200 %.1f ms (%.0f MiB)" % (t1, v1, t100, t200, v200))
    rep = {"wrong": [(r_["turn"], r_["kind"]) for r_ in wrong], "dilution_first10": round(dil_first, 3),
           "dilution_last10": round(dil_last, 3), "spikes": [(r_["turn"], r_["ans_ent"]) for r_ in spikes],
           "stuck": stuck, "speed": {"turn1_ms": t1, "turn100_ms": t100, "turn200_ms": t200,
                                     "vram1": v1, "vram200": v200},
           "rechecks": [{"q": r_["recheck_of"], "late_correct": r_["correct"],
                         "first_correct": r_["first_correct"], "jaccard": r_["jaccard_vs_first"]} for r_ in checks]}
    json.dump(rep, open(os.path.join(RUNS, "GLASS-STRESS-200.json") if not teacher
                        else os.path.join(RUNS, "GLASS-STRESS-200-teacher.json"), "w"), indent=1, default=float)
    print("  saved lens/runs/GLASS-STRESS-200.json")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["speed", "train", "rollout", "stress", "all"])
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--seq", type=int, default=48)
    a = ap.parse_args()
    CKPT = os.path.join(RUNS, "GLASSLAYER-DIALOGUE.pt" if a.seq == 48 else "GLASSLAYER-DIALOGUE-s%d.pt" % a.seq)
    res = {}
    if a.mode in ("speed", "all"):
        res["speed"] = bench_speed()
    if a.mode in ("train", "all"):
        m, rep = train_explorer(seq=a.seq)
        res["explorer"] = rep
    if a.mode in ("rollout", "stress", "all"):
        ckpt = CKPT
        if not os.path.exists(ckpt):
            print("no dialogue checkpoint yet - run --mode train first")
            return
        z = torch.load(ckpt, map_location=DEV, weights_only=False)
        m = TinyLM(vocab=VOCAB, ffn_cls=GlassLayer, n_feat=2048, k=512).to(DEV)
        m.load_state_dict(z["state_dict"]); m.eval()
    if a.mode in ("rollout", "all"):
        import random
        rng = random.Random(21)
        qs = [q_add(rng) for _ in range(3)] + [q_lookup(rng) for _ in range(2)]
        res["rollouts"] = rollout(m, qs)
    if a.mode in ("stress", "all"):
        res["stress"] = stress(m, teacher=a.teacher)
    if a.mode in ("train", "all"):
        torch.save({"state_dict": m.state_dict()}, CKPT)
    json.dump(res, open(os.path.join(RUNS, "GLASS-EXPLORER-ALL.json"), "w"), indent=1, default=float)
    print("\nsaved lens/runs/GLASS-EXPLORER-ALL.json")


if __name__ == "__main__":
    main()
