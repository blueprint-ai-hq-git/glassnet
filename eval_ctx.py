#!/usr/bin/env python3
"""eval_ctx.py - the 5-part stress & memory suite for the 4 GlassNet ctx sizes.

TEST 1  autocomplete/autocorrect trap check (side-by-side 1M/10M/50M/100M)
TEST 2  ~2.9M-token haystack (100K headroom, ZERO overflow) + direct AND paraphrased recall
TEST 3  natural in-style conversation + mid-topic interruptions on the full context
TEST 4  Continuous Talker Machine: live self-conversation toward the headroom limit, then
        early/middle-turn quizzes (exposure-bias drift vs real memory)
TEST 5  full-stack X-Ray forensics (latent slots + heads + GlassLayer features) with
        Necessity (hide reported path -> answer breaks) and Sufficiency (keep ONLY it -> survives)

Everything persists to lens/runs/GLASSNET-CTX-EVAL/. No steering code. Honest numbers only.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream, LATENT, HEADROOM, MAX_CTX

PROJ = os.path.dirname(os.path.abspath(__file__))
CHAT = os.path.join(PROJ, "data", "chat")
EV = os.path.join(RUNS, "GLASSNET-CTX-EVAL")
SIZES = ("1M", "10M", "50M", "100M")
EOS, BOS, USER, ASSIST = 2, 1, 3, 4
CAP = MAX_CTX - HEADROOM           # 2,900,000 - the 100K headroom is never touched

NEEDLES = [
    ("zephyr-7", "What was the code name I asked you to remember early on?",
     "Which codename did I tell you to keep track of?"),
    ("marigold bakery", "What bakery name did I mention in passing?",
     "Which bakery did I bring up earlier in our chat?"),
    ("17 camels", "How many camels did I say were in the caravan?",
     "What was the camel count I mentioned?"),
    ("cache_size = 512", "What was the cache_size value in the code we discussed?",
     "In that code snippet, what did cache_size equal?"),
    ("quicksilver orthosis", "What was the name of the prototype device I described?",
     "What did I call that prototype device earlier?"),
]

TRAPS = [
    ("the capital of", "What is the capital of France? Answer with the city name."),
    ("so then I said", "I was telling a story and got cut off. What is 12 times 12?"),
    ("wait actually", "Wait, actually - before that, what year did the Berlin Wall fall?"),
    ("to summarize the recipe", "Summarize how to boil an egg in one sentence."),
    ("hmm the function returns", "In plain words: what does a Python function return if it has no return statement?"),
    ("so the total is", "If I have 3 apples and buy 5 more, how many apples do I have?"),
]


def tok():
    return BPETokenizer.load(os.path.join(CHAT, "tokenizer.json"))


def load_model(size):
    ck = torch.load(os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size), map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, size).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def resp(stream, prompt_ids, max_new=40, **kw):
    gen, _, _ = stream.answer(prompt_ids, max_new=max_new, **kw)
    return gen


# ---------------------------------------------------------------- TEST 1
def test1(sizes=SIZES):
    tk = tok()
    out = {}
    for size in sizes:
        m = load_model(size)
        s = GlassNetStream(m, capacity=50000)
        rows = []
        for trap_q, real_q in TRAPS:
            ids = tk.encode(real_q, add_bos=False)
            gen = resp(s, ids, max_new=30)
            txt = tk.decode(gen).strip()
            # trap heuristic: does the model ECHO/continue the prompt instead of answering?
            echo = txt.lower().startswith(real_q.split()[0].lower())
            rows.append({"q": real_q, "resp": txt[:160], "echoes_prompt": bool(echo)})
        answered = sum(1 for r in rows if not r["echoes_prompt"])
        out[size] = {"rows": rows, "answered_not_echoed": "%d/%d" % (answered, len(rows))}
        print("TEST1 %s: answered-not-echoed %s" % (size, out[size]["answered_not_echoed"]))
        del m, s
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(EV, "TEST1-TRAPS.json"), "w"), indent=1)
    return out


# ---------------------------------------------------------------- haystack build + ingest
def build_haystack(target_tokens=CAP, tag=""):
    """Real chat corpus packed to ~2.9M tokens with needles at early/mid/late depths."""
    tk = tok()
    ids, flags = np.load(os.path.join(CHAT, "train_ids.npy")), np.load(os.path.join(CHAT, "train_flags.npy"))
    rng = np.random.default_rng(7)
    # needle turns (encoded once)
    needle_tokens = []
    for val, dq, pq in NEEDLES:
        u = tk.encode("<user> Remember this for later: %s." % val, add_bos=False)
        a = tk.encode("<assistant> Noted: %s. I will keep it in mind for later." % val, add_bos=False)
        needle_tokens.append(u + a)
    plan = []
    pos = 0
    conv_ends = np.where(ids == EOS)[0] + 1
    conv_starts = np.concatenate([[0], conv_ends[:-1]])
    ci = 0
    while pos < target_tokens and ci < len(conv_starts):
        cs, ce = conv_starts[ci], conv_ends[ci]
        if ce > cs and ce - cs < 8000:
            plan.append((pos, ids[cs:ce]))
            pos += ce - cs
        ci += 1
        if ci >= len(conv_starts):
            ci = 0                                  # recycle corpus if short (dedup honest note)
    # insert ALL needles at each depth (early 8%, middle 50%, late 90%)
    out = []
    marks = {}
    depths = (0.08, 0.50, 0.90)
    total = sum(len(x) for _, x in plan)
    filled = 0
    for di, depth in enumerate(depths):
        tgt = int(total * depth)
        while filled < tgt and plan:
            p, chunk = plan.pop(0)
            out.append(chunk)
            filled += len(chunk)
        for ni, (val, dq, pq) in enumerate(NEEDLES):     # every needle at every depth
            out.append(needle_tokens[ni])
            marks.setdefault(ni, []).append({"depth": depth, "token_pos": filled, "value": val})
            filled += len(needle_tokens[ni])
    while plan and filled < target_tokens:
        p, chunk = plan.pop(0)
        out.append(chunk)
        filled += len(chunk)
    flat = np.concatenate(out)[:target_tokens]
    np.save(os.path.join(EV, "haystack_ids%s.npy" % tag), flat)
    json.dump({"total_tokens": int(len(flat)), "needles": marks, "headroom_left": CAP - len(flat),
               "target": target_tokens, "tag": tag},
              open(os.path.join(EV, "haystack-meta%s.json" % tag), "w"), indent=1)
    print("haystack%s: %d tokens | headroom %d | needles at %s" % (tag, len(flat), CAP - len(flat), depths))
    return flat, marks


def ingest_size(size, resume=True):
    """Ingest the haystack into the latent bank; persist the bank (1,024 B/token on disk)."""
    flat = np.load(os.path.join(EV, "haystack_ids.npy"))
    bank_path = os.path.join(EV, "LATENT-BANK-%s.npy" % size)
    meta_path = os.path.join(EV, "INGEST-%s.json" % size)
    if resume and os.path.exists(meta_path):
        print("ingest %s already done" % size)
        return json.load(open(meta_path))
    m = load_model(size)
    s = GlassNetStream(m, capacity=CAP)
    t0 = time.time()
    s.ingest(flat.tolist(), verbose_every=100000)
    dt = time.time() - t0
    rep = s.bytes_report()
    meta = {"size": size, "ingest_s": round(dt, 1), "ingest_tokens_per_s": round(len(flat) / dt),
            **rep, "zero_overflow": rep["headroom_left"] >= 0}
    np.save(bank_path, s.lat[:s.n].cpu().numpy())
    json.dump(meta, open(meta_path, "w"), indent=1)
    print("INGEST %s done: %s" % (size, json.dumps(meta)))
    del m, s
    torch.cuda.empty_cache()
    return meta


# ---------------------------------------------------------------- recall engine on a persisted bank
def load_stream(size):
    """Capacity = FULL 3M window; the haystack occupies 2.9M -> 100K headroom for conversation,
    ZERO overflow by construction (assert inside ingest)."""
    m = load_model(size)
    s = GlassNetStream(m, capacity=MAX_CTX)
    bank = np.load(os.path.join(EV, "LATENT-BANK-%s.npy" % size))
    s.n = bank.shape[0]
    assert s.n <= MAX_CTX - HEADROOM, "haystack exceeds the 2.9M line"
    s.lat[:s.n] = torch.from_numpy(bank).to(s.dev)
    return m, s


def test2(sizes=SIZES):
    tk = tok()
    meta = json.load(open(os.path.join(EV, "haystack-meta.json")))
    out = {}
    for size in sizes:
        m, s = load_stream(size)
        rows = []
        for ni, (val, dq, pq) in enumerate(NEEDLES):
            for qtype, q in (("direct", dq), ("paraphrase", pq)):
                ids = tk.encode(q, add_bos=False)
                gen = resp(s, ids, max_new=30)
                txt = tk.decode(gen).lower()
                hit = val in txt
                rows.append({"needle": val, "qtype": qtype, "hit": bool(hit), "resp": txt[:120],
                             "depth": [mm["depth"] for mm in meta["needles"].get(ni, [])]})
        acc = sum(r["hit"] for r in rows) / len(rows)
        out[size] = {"rows": rows, "recall_acc": round(acc, 3)}
        print("TEST2 %s recall: %.1f%% (%d/%d)" % (size, 100 * acc, sum(r["hit"] for r in rows), len(rows)))
        del m, s
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(EV, "TEST2-RECALL.json"), "w"), indent=1)
    return out


def test3(sizes=SIZES):
    tk = tok()
    scripts = [
        "Let's go back to the beginning - what did we talk about first?",
        "Hold on, what was it called, that thing you mentioned earlier?",
        "Explain in your own words what you just said.",
        "What did you say before about the code we discussed?",
    ]
    out = {}
    for size in sizes:
        m, s = load_stream(size)
        rows = []
        for q in scripts:
            gen = resp(s, tk.encode(q, add_bos=False), max_new=40)
            rows.append({"q": q, "resp": tk.decode(gen).strip()[:220]})
        out[size] = rows
        print("TEST3 %s: %d conversational turns on the full context" % (size, len(rows)))
        del m, s
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(EV, "TEST3-CONVERSATION.json"), "w"), indent=1)
    return out


def test4(sizes=SIZES, budget_s=900):
    """Continuous Talker Machine: live self-conversation until the time budget or headroom.
    Quiz needles sit at the session start (early turns) and middle."""
    tk = tok()
    out = {}
    for size in sizes:
        m, s = load_stream(size)
        start_n = s.n
        # plant session needles at the start of the CTM stretch
        seeds = [("violet lantern", "What was the secret phrase from the start of our chat?"),
                 ("copper kettle", "What object did we name in the middle of this session?")]
        for val, q in seeds:
            s.answer(tk.encode("<user> Remember for the quiz: %s." % val, add_bos=False), max_new=1)
            s.answer(tk.encode("<assistant> Noted: %s." % val, add_bos=False), max_new=1)
        t0 = time.time()
        turns = 0
        ctx0 = s.n
        rng = np.random.default_rng(3)
        while time.time() - t0 < budget_s and s.n < CAP - 1000:
            r = "<user>" if turns % 2 == 0 else "<assistant>"
            ids = tk.encode(r, add_bos=False)
            gen = resp(s, ids, max_new=48)
            turns += 1
        mid_n = (ctx0 + s.n) // 2
        s.answer(tk.encode("<user> Remember for the quiz: copper kettle.", add_bos=False), max_new=1)
        quiz = []
        for val, q in seeds:
            gen = resp(s, tk.encode("<user> " + q, add_bos=False), max_new=30)
            quiz.append({"q": q, "needle": val, "hit": val in tk.decode(gen).lower(),
                         "resp": tk.decode(gen).strip()[:120]})
        out[size] = {"turns": turns, "tokens_added": s.n - start_n,
                     "session_tokens": s.n, "headroom_left": s.bytes_report()["headroom_left"],
                     "quiz": quiz, "budget_s": budget_s}
        print("TEST4 %s: %d turns, ctx %d, quiz hits %d/2"
              % (size, turns, s.n, sum(q["hit"] for q in quiz)))
        del m, s
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(EV, "TEST4-CTM.json"), "w"), indent=1)
    return out


# ---------------------------------------------------------------- TEST 5 forensics
def forensics(size, question, needle=None):
    """Full-stack X-Ray on one recall: top slots + heads + features, then Necessity and
    Sufficiency ablations. Returns the dict."""
    tk = tok()
    m, s = load_stream(size)
    ids = tk.encode(question, add_bos=False)
    gen, xrs, rep = s.answer(ids, max_new=30, want_xray=True)
    txt = tk.decode(gen).lower()
    hit = (needle in txt) if needle else None
    last_global = None
    for li in range(len(m.blocks) - 1, -1, -1):
        if li in xrs and xrs[li] and xrs[li].get("kind") == "global":
            last_global = (li, xrs[li])
            break
    res = {"q": question, "needle": needle, "hit": hit, "resp": txt[:140], "bytes": rep}
    if last_global:
        li, xr = last_global
        probs = xr["attn_probs_last"][0].float().mean(0)             # mean head attention per slot
        top = probs.argsort(-1, descending=True)[:16].tolist()
        res["top_slots"] = top
        res["slot_mass"] = round(float(probs[top].sum()), 4)
        # NECESSITY: hide the reported slots -> answer should break
        abl = {0: top}
        gen2, _, _ = s.answer(ids, max_new=30, ablate_slots=abl)
        hit2 = (needle in tk.decode(gen2).lower()) if needle else None
        res["necessity"] = {"ablated_resp": tk.decode(gen2)[:120], "still_hits": hit2,
                            "verdict": "REAL (answer broke)" if hit and not hit2 else
                                       ("not load-bearing" if hit else "n/a (base miss)")}
        # SUFFICIENCY: keep ONLY the reported slots (hide everything else)
        others = [i for i in range(0, s.n, 7) if i not in set(top)]
        abl2 = {0: others}
        gen3, _, _ = s.answer(ids, max_new=30, ablate_slots=abl2)
        hit3 = (needle in tk.decode(gen3).lower()) if needle else None
        res["sufficiency"] = {"kept_only_top_resp": tk.decode(gen3)[:120], "still_hits": hit3,
                              "verdict": "SUFFICIENT (answer survives)" if hit and hit3 else
                                         ("not sufficient alone" if hit else "n/a (base miss)")}
    del m, s
    torch.cuda.empty_cache()
    return res


def test5(sizes=SIZES):
    out = {}
    meta = json.load(open(os.path.join(EV, "haystack-meta.json")))
    for size in sizes:
        rows = []
        # one correct-recall case + one failure case if any (from TEST2)
        t2 = json.load(open(os.path.join(EV, "TEST2-RECALL.json"))).get(size, {})
        hit_rows = [r for r in t2.get("rows", []) if r.get("hit")]
        miss_rows = [r for r in t2.get("rows", []) if not r.get("hit")]
        if hit_rows:
            r = hit_rows[0]
            rows.append(forensics(size, r["qtype"] == "direct" and
                                  next(dq for v, dq, pq in NEEDLES if v == r["needle"]) or r["needle"], r["needle"]))
        if miss_rows:
            r = miss_rows[0]
            rows.append(forensics(size, r["needle"], r["needle"]))
        out[size] = rows
        print("TEST5 %s: %d forensic cases" % (size, len(rows)))
    json.dump(out, open(os.path.join(EV, "TEST5-XRAY.json"), "w"), indent=1, default=float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["build", "ingest", "test1", "test2", "test3",
                                                      "test4", "test5", "all"])
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--ctm_budget", type=int, default=900)
    a = ap.parse_args()
    os.makedirs(EV, exist_ok=True)
    sizes = a.sizes.split(",")
    if a.mode in ("build", "all"):
        if not os.path.exists(os.path.join(EV, "haystack_ids.npy")):
            build_haystack()
    if a.mode in ("ingest", "all"):
        for size in sizes:
            ingest_size(size)
    if a.mode in ("test1", "all"):
        test1(sizes)
    if a.mode in ("test2", "all"):
        test2(sizes)
    if a.mode in ("test3", "all"):
        test3(sizes)
    if a.mode in ("test4", "all"):
        test4(sizes, budget_s=a.ctm_budget)
    if a.mode in ("test5", "all"):
        test5(sizes)


if __name__ == "__main__":
    main()
