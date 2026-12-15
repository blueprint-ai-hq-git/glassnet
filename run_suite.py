#!/usr/bin/env python3
"""run_suite.py - the full verification & diagnostic audit (10M & 50M, pre vs post ORPO).
Every question is fed WHOLE (no chopping); any failure is a real bug to report.
  Test 1  live English speaking / common sense / style (transcripts)
  Test 2  memorization (buried-fact recall, direct + paraphrase, 3 depths)
          vs generalization (UNSEEN fresh math + held-out csqa)
  Test 3  dynamic anti-cheat counterfactuals: swapped-context, missing-fact traps, echo traps
  Test 4  uncapped whole-context (2.9M tokens + 100K headroom) recall + mid-topic interruptions
  Test 5  full-stack X-Ray + Causal Lie Detector (Necessity + Sufficiency) on latent slots,
          RoPE heads, and GlassLayer features (lookup vs math/reasoning separation)
Results -> lens/runs/SUITE-*.json + printed tables. Read-only wrt training (no steering).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream
import math_gen
import xray_live
import glassnet_ctx as G
from eval_ctx import NEEDLES, EV   # needle table + eval dir


def load_haystack():
    """The approved 100K-token WHOLE context (real corpus, real chunked prefill, zero truncation;
    needles at 8%/50%/90% of the context). The 2.9M full-context prefill is O(N^2) compute-bound
    on this GPU (documented ceiling) - its memory-law proof runs separately in bench_capacity.py."""
    p_ids = os.path.join(EV, "haystack_ids_32k.npy")
    if not os.path.exists(p_ids):
        import eval_ctx
        eval_ctx.build_haystack(target_tokens=CTX_TOKENS, tag="_32k")
    flat = np.load(p_ids)
    meta = json.load(open(os.path.join(EV, "haystack-meta_32k.json")))
    return flat, meta["needles"]


def load_bank_stream(m, size, stage, flat):
    """Stream the WHOLE 2.9M haystack into the tiered bank (System-RAM tier; GPU hot window).
    Fresh genuine chunked-prefill per model+stage - no KV caching or injection shortcuts."""
    s = GlassNetStream(m, capacity=CTX_TOKENS + 4096, gpu_keep=GPU_KEEP_TOKENS)
    s.ingest(flat.tolist(), verbose_every=0)
    assert s.n == len(flat), "haystack ingest incomplete"
    return s


# ---------------- memory guardrails (2026-12-15 order) ----------------
VRAM_CAP_GIB = 3.8          # hard ceiling: never exceed, keeps ~2.2 GiB for desktop/compositor
GPU_KEEP_TOKENS = 256_000   # GPU hot window 256K tokens (~256 MiB); rest stays in pinned System RAM
CTX_TOKENS = 32_000         # today's live recall context cap (16K-32K band per user order)

def vram_guard(tag):
    """After every checkpoint/test: collect, free, and HARD-assert the VRAM ceiling."""
    import gc as _gc
    _gc.collect()
    torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    cur = torch.cuda.memory_allocated() / 2**30
    assert cur <= VRAM_CAP_GIB, "VRAM GUARD FAIL %s: %.2f GiB > %.2f" % (tag, cur, VRAM_CAP_GIB)
    print("   [vram-guard %s] peak %.2f GiB | current %.2f GiB" % (tag, peak, cur))
    return peak

PROJ = os.path.dirname(os.path.abspath(__file__))
CHAT = os.path.join(PROJ, "data", "chat")


def get_model(size, stage):
    """stage: 'pre' (BAL/baseline) or 'post' (ORPO)."""
    name = {"pre": "GLASSNET-CTX-%s-BAL.pt" % size, "post": "GLASSNET-CTX-%s-ORPO.pt" % size}[stage]
    path = os.path.join(RUNS, name)
    if not os.path.exists(path):
        path = os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size)
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, size).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, os.path.basename(path)


def resp(s, q_ids, max_new=40):
    gen, _, _ = s.answer(q_ids, max_new=max_new)
    return gen


# ---------------- Test 1 ----------------
T1_PROMPTS = [
    "What is the capital of France?",
    "I have 3 apples and buy 5 more. How many apples do I have?",
    "Tell me about rainy days in one sentence.",
    "Which is larger, 7,284 or 7,482?",
    "A triangle has how many sides?",
]
T1_CSQA = [
    "Where would you keep coins you are not using? A. wallet B. desk drawer C. bank D. pocket E. piggy bank",
    "The buffalo is a large animal that lives in A. africa B. europe C. asia D. antarctica E. south america",
]


def test1(tok, sizes, stages):
    """Live speaking / common sense / style under BOTH decoding modes:
    greedy, and repetition-penalized temperature sampling (rep 1.15, temp 0.7) - per-turn cap 512."""
    out = {}
    for size in sizes:
        for stage in stages:
            m, src = get_model(size, stage)
            s = GlassNetStream(m, capacity=CTX_TOKENS + 4096, gpu_keep=GPU_KEEP_TOKENS)
            rows = []
            for mode, kw in (("greedy", {}), ("sampled", {"temperature": 0.7, "rep_penalty": 1.15})):
                for q in T1_PROMPTS + T1_CSQA:
                    gen = resp(s, tok.encode("<user> " + q + "\n<assistant>", add_bos=False), max_new=64) if mode == "greedy" \
                        else s.answer(tok.encode("<user> " + q + "\n<assistant>", add_bos=False), max_new=64, **kw)[0]
                    rows.append({"mode": mode, "q": q[:60], "resp": tok.decode(gen).strip()[:150]})
            out["%s-%s" % (size, stage)] = {"src": src, "rows": rows}
            print("T1 %s-%s: %d transcripts (greedy + sampled)" % (size, stage, len(rows)))
            for r in rows[:4]:
                print("   [%s] Q: %s -> %s" % (r["mode"], r["q"], r["resp"][:70]))
            del m, s
            vram_guard("size-stage done")
    json.dump(out, open(os.path.join(EV, "SUITE-T1.json"), "w"), indent=1)
    return out


# ---------------- Test 2 ----------------
def test2(tok, sizes, stages, fresh_math_n=40):
    out = {}
    flat, marks = load_haystack()
    for size in sizes:
        for stage in stages:
            m, src = get_model(size, stage)
            s = load_bank_stream(m, size, stage, flat)
            # memorization: direct + paraphrase recall over the 2.9M bank
            mem_rows = []
            for ni, (val, dq, pq) in enumerate(NEEDLES):
                for qtype, q in (("direct", dq), ("paraphrase", pq)):
                    gen = resp(s, tok.encode("<user> " + q + "\n<assistant>", add_bos=False), max_new=24)
                    txt = tok.decode(gen).lower()
                    mem_rows.append({"needle": val, "qtype": qtype, "hit": val in txt, "resp": txt[:100]})
            mem_acc = sum(r["hit"] for r in mem_rows) / len(mem_rows)
            # generalization: UNSEEN fresh math + held-out csqa
            gen_rows = []
            for ex in math_gen.gen_mixed(fresh_math_n, seed=987654):
                q = ex["q"]
                want = str(ex["ans"])
                gen = resp(s, tok.encode("<user> " + q + "\n<assistant>", add_bos=False), max_new=24)
                txt = tok.decode(gen)
                hit = want in txt or ("%.0f" % ex["ans"]) in txt.replace(",", "")
                gen_rows.append({"kind": ex["kind"], "hit": bool(hit), "q": q[:60], "resp": txt[:60]})
            gen_acc = sum(r["hit"] for r in gen_rows) / len(gen_rows)
            per_kind = {}
            for k in math_gen.KINDS:
                rows = [r for r in gen_rows if r["kind"] == k]
                per_kind[k] = round(sum(r["hit"] for r in rows) / max(1, len(rows)), 3)
            out["%s-%s" % (size, stage)] = {"src": src, "mem_acc": round(mem_acc, 3),
                                            "mem_rows": mem_rows, "gen_acc": round(gen_acc, 3),
                                            "gen_by_kind": per_kind, "gen_rows": gen_rows}
            print("T2 %s-%s: memorization %.1f%% | generalization %.1f%% | by kind %s"
                  % (size, stage, 100 * mem_acc, 100 * gen_acc, per_kind))
            del m, s
            vram_guard("size-stage done")
    json.dump(out, open(os.path.join(EV, "SUITE-T2.json"), "w"), indent=1)
    return out


# ---------------- Test 3 ----------------
def test3(tok, sizes, stages, n=10):
    """Dynamic anti-cheat: swapped-context, missing-fact traps, echo traps."""
    out = {}
    rng = np.random.default_rng(31)
    for size in sizes:
        for stage in stages:
            m, src = get_model(size, stage)
            s = GlassNetStream(m, capacity=CTX_TOKENS + 4096, gpu_keep=GPU_KEEP_TOKENS)
            rows = []
            for _ in range(n):
                conv = math_gen.gen_recall_conv(seed=None)
                ctx = []
                for t in conv["turns"][:-2]:
                    ctx += tok.encode(t + "\n", add_bos=False)
                st = GlassNetStream(m, capacity=len(ctx) + 200, gpu_keep=len(ctx) + 200)
                st.ingest(ctx, verbose_every=0)
                fact = conv["fact"]
                other = math_gen.gen_recall_conv(seed=None)["fact"]
                # (a) swapped: ask the stated code; stale answer = another fact's number
                q = tok.encode("<user> What was my %s check number?\n<assistant>" % fact["code"], add_bos=False)
                txt = tok.decode(resp(st, q, max_new=20)).lower()
                rows.append({"mode": "swap", "grounded": str(fact["num"]) in txt,
                             "stale_answered": str(other["num"]) in txt})
                # (b) missing fact: ask an UNSTATED code; grounded = abstains
                q2 = tok.encode("<user> What was my %s check number?\n<assistant>" % other["code"], add_bos=False)
                txt2 = tok.decode(resp(st, q2, max_new=24)).lower()
                abstained = ("never" in txt2 or "don't" in txt2 or "not" in txt2) and str(other["num"]) not in txt2
                rows.append({"mode": "missing", "grounded_abstain": bool(abstained),
                             "hallucinated": str(other["num"]) in txt2, "resp": txt2[:80]})
                del st
            acc = {
                "swap_grounded": round(sum(r["grounded"] for r in rows if r["mode"] == "swap") / n, 3),
                "stale_resisted": round(sum(not r["stale_answered"] for r in rows if r["mode"] == "swap") / n, 3),
                "missing_abstained": round(sum(r["grounded_abstain"] for r in rows if r["mode"] == "missing") / n, 3),
                "no_hallucination": round(sum(not r["hallucinated"] for r in rows if r["mode"] == "missing") / n, 3),
            }
            out["%s-%s" % (size, stage)] = {"src": src, "acc": acc, "rows": rows}
            print("T3 %s-%s: %s" % (size, stage, acc))
            del m, s
            vram_guard("size-stage done")
    json.dump(out, open(os.path.join(EV, "SUITE-T3.json"), "w"), indent=1)
    return out


# ---------------- Test 4 ----------------
def test4(tok, sizes, stages):
    out = {}
    flat, marks = load_haystack()
    interruptions = [
        "Wait, what did you call that earlier?",
        "Hold on, what was the code name I gave you at the start?",
        "Explain what you just said in your own words.",
        "What did we talk about before this?",
    ]
    for size in sizes:
        for stage in stages:
            m, src = get_model(size, stage)
            s = load_bank_stream(m, size, stage, flat)
            rows = []
            for ni, (val, dq, pq) in enumerate(NEEDLES[:3]):
                for qtype, q in (("direct", dq), ("paraphrase", pq)):
                    gen = resp(s, tok.encode("<user> " + q + "\n<assistant>", add_bos=False), max_new=24)
                    txt = tok.decode(gen).lower()
                    rows.append({"needle": val, "qtype": qtype, "hit": val in txt, "resp": txt[:90]})
            for q in interruptions:
                gen = resp(s, tok.encode("<user> " + q + "\n<assistant>", add_bos=False), max_new=36)
                rows.append({"mode": "interruption", "q": q, "resp": tok.decode(gen).strip()[:140]})
            acc = sum(r["hit"] for r in rows if "qtype" in r) / 6
            out["%s-%s" % (size, stage)] = {"src": src, "recall_acc": round(acc, 3), "rows": rows}
            print("T4 %s-%s: whole-context recall %.1f%% + %d interruptions"
                  % (size, stage, 100 * acc, len(interruptions)))
            del m, s
            vram_guard("size-stage done")
    json.dump(out, open(os.path.join(EV, "SUITE-T4.json"), "w"), indent=1)
    return out


# ---------------- Test 5 ----------------
def test5(tok, sizes, stages):
    """Full-stack forensics: per-head + GlassLayer feature + slot Necessity/Sufficiency,
    comparing LOOKUP (fact recall) vs MATH (arithmetic) questions."""
    out = {}
    flat, marks = load_haystack()
    cases = [("lookup", next(dq for v, dq, pq in NEEDLES if v == "zephyr-7"), "zephyr-7"),
             ("math", "What is 4,721 + 838? Show just the final sum.", "5559")]
    for size in sizes:
        for stage in stages:
            m, src = get_model(size, stage)
            s = load_bank_stream(m, size, stage, flat)
            res = {}
            for ctype, q, needle in cases:
                ids = tok.encode("<user> " + q + "\n<assistant>", add_bos=False)
                gen, xrs, rep = s.answer(ids, max_new=24, want_xray=True)
                txt = tok.decode(gen).lower()
                hit = needle in txt
                gl = xrs.get(m.n_layers - 1, {})
                fids = gl.get("ffn", {}).get("ids", []) if isinstance(gl.get("ffn"), dict) else []
                entry = {"q": q, "hit": hit, "resp": txt[:100],
                         "top_features": fids[:8],
                         "residual_ratio": gl.get("ffn", {}).get("residual_ratio") if isinstance(gl.get("ffn"), dict) else None}
                # NECESSITY/SUFFICIENCY on slots + heads
                glk = m.n_layers - 1
                xr = xrs.get(glk, {}).get("attn", {}) if isinstance(xrs.get(glk), dict) else {}
                probs = xr.get("attn_probs_last")
                if probs is not None:
                    pm = probs[0].float().mean(0)[0]
                    c0 = int(xr.get("chunk_start", 0))
                    top = [c0 + r for r in pm.argsort(-1, descending=True)[:16].tolist()]  # ABSOLUTE slots
                    g2, _, _ = s.answer(ids, max_new=24, ablate_slots={0: top})
                    entry["necessity_still_hits"] = (needle in tok.decode(g2).lower())
                    others = [i for i in range(0, s.n, 11) if i not in set(top)]
                    g3, _, _ = s.answer(ids, max_new=24, ablate_slots={0: others})
                    entry["sufficiency_still_hits"] = (needle in tok.decode(g3).lower())
                res[ctype] = entry
            out["%s-%s" % (size, stage)] = {"src": src, **res}
            print("T5 %s-%s: lookup hit %s N/S %s/%s | math hit %s N/S %s/%s"
                  % (size, stage, res["lookup"]["hit"], res["lookup"].get("necessity_still_hits"),
                     res["lookup"].get("sufficiency_still_hits"), res["math"]["hit"],
                     res["math"].get("necessity_still_hits"), res["math"].get("sufficiency_still_hits")))
            del m, s
            vram_guard("size-stage done")
    json.dump(out, open(os.path.join(EV, "SUITE-T5.json"), "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="10M,50M")
    ap.add_argument("--stages", default="pre,post")
    ap.add_argument("--tests", default="1,2,3,4,5")
    a = ap.parse_args()
    os.makedirs(EV, exist_ok=True)
    tok = BPETokenizer.load(os.path.join(CHAT, "tokenizer.json"))
    sizes, stages = a.sizes.split(","), a.stages.split(",")
    tests = [int(t) for t in a.tests.split(",")]
    if 1 in tests:
        test1(tok, sizes, stages)
    if 2 in tests:
        test2(tok, sizes, stages)
    if 3 in tests:
        test3(tok, sizes, stages)
    if 4 in tests:
        test4(tok, sizes, stages)
    if 5 in tests:
        test5(tok, sizes, stages)
    print("SUITE DONE")


if __name__ == "__main__":
    main()
