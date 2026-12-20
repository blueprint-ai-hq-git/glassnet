#!/usr/bin/env python3
"""dense_day_sft.py - DENSE SPEAK DAY, Phase B (user order 2026-12-18):
chat-heavy SFT of the dense 50M ctx model from the PRETRAINED base (not the salad BAL),
using our OWN AdamW32 (the optimizer that unlocked b08), no-replay RNG, held-out val
every 250 steps, live talk-probe every 250 steps (Paris / 19 / greeting / water),
best-val checkpointing + rolling saves every 500 steps. Honest numbers only."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx
from data_whole import WholeSampler, load_whole_corpus
from math_gen import gen_mixed
from distill_b08_session_v2 import AdamW32
from train_balanced import encode_pair, batch_ex, sft_step, CH

TOKF = "data/chat/tokenizer.json"
SIZE = os.environ.get("SPEAK_SIZE", "50M")
BASE_CK = os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % SIZE)
OUT_DIR = os.environ.get("SPEAK_OUT", os.path.join(RUNS, "roll-SPEAK-%s" % SIZE))
STEPS = int(os.environ.get("SPEAK_STEPS", "12000"))
LR = float(os.environ.get("SPEAK_LR", "1e-4"))
MIX_P = [0.70, 0.15, 0.10, 0.05]          # chat, csqa, math(own synth), book
TRACKS = ["chat", "csqa", "math", "book"]
VAL_EVERY = 250
CK_EVERY = 250
CHUNK = CH


def talk_probe(m, tok):
    m.eval()
    outs = []
    for p in ("The capital of France is", "12 + 7 =",
              "<user> hi, how are you today?<assistant>"):
        ids = tok.encode(p, add_bos=False)
        x = torch.tensor(ids, device=DEV).unsqueeze(0)
        gen = []
        for _ in range(40):
            logits, _ = m.forward_train(x)
            last = logits[0, -1].float().clone()
            for t in gen[-8:]:
                last[t] /= 1.15
            nt = int(torch.multinomial(torch.softmax(last / 0.7, -1), 1))
            if nt == 2:
                break
            gen.append(nt)
            x = torch.cat([x, torch.tensor([[nt]], device=DEV)], dim=1)
        outs.append(tok.decode(gen))
    m.train()
    return outs


def make_batch(track, sampler, tok, rng):
    if track == "chat":
        exs = sampler.by_kind["chat"][int(rng.integers(0, len(sampler.by_kind["chat"])))]
        ids, flags = np.array(exs["ids"]), np.array(exs["flags"])
    elif track == "csqa":
        exs = sampler.draw("csqa", 2048)
        ids = np.concatenate([np.array(e["ids"]) for e in exs])[:2048]
        fl = np.concatenate([np.array(e["flags"]) for e in exs])[:2048]
        flags = fl
    elif track == "math":
        exs = [encode_pair(tok, e["q"], e["a"]) for e in gen_mixed(8, seed=None)]
        ids = np.concatenate([np.array(i) for i, _ in exs])[:2048]
        flags = np.concatenate([np.array(f) for _, f in exs])[:2048]
    else:
        exs = sampler.by_kind["book"][int(rng.integers(0, len(sampler.by_kind["book"])))]
        ids, flags = np.array(exs["ids"]), np.array(exs["flags"])
    return ids, flags


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = BPETokenizer.load(TOKF)
    corpus = load_whole_corpus(tok)
    val_chat = [e for e in corpus if e["kind"] == "chat"][-16:]
    train_chat = [e for e in corpus if e["kind"] == "chat"][:-16]
    train_csqa = [e for e in corpus if e["kind"] == "csqa"][:-16]
    sampler = WholeSampler(train_chat + train_csqa + [e for e in corpus if e["kind"] == "book"],
                           seed=23)
    del corpus

    m = GlassNetCtx(5656, SIZE).to(DEV)
    m.train()
    if os.path.exists(BASE_CK):
        ck = torch.load(BASE_CK, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state_dict"])
        del ck
        print("loaded pretrained base %s" % SIZE, flush=True)
    else:
        print("no pretrained base for %s - training FRESH (honest)" % SIZE, flush=True)
    opt = AdamW32(list(m.parameters()), lr=LR, cpu_states=False)
    print("optimizer: OWN AdamW32 lr %g (no torch.optim)" % LR, flush=True)
    rng = np.random.default_rng(29)
    t0, best_val, hist, tok_seen = time.time(), float("inf"), [], 0
    # RESUME (nightly-shutdown law): pick up from latest.pt if it exists
    START = 0
    ckp = os.path.join(OUT_DIR, "latest.pt")
    if os.path.exists(ckp):
        ckr = torch.load(ckp, map_location="cpu", weights_only=False)
        m.load_state_dict(ckr["state_dict"])
        START = ckr["step"] + 1
        best_val = ckr.get("best_val", best_val)
        tok_seen = ckr.get("tok_seen", 0)
        try:
            opt.t = ckr.get("opt", {}).get("t", opt.t)
        except AttributeError:
            pass
        del ckr
        print("RESUMED from step %d | best_val %.4f (Adam moments restart fresh)"
              % (START, best_val), flush=True)

    def val():
        tot = 0.0
        m.eval()
        with torch.no_grad():
            for e in val_chat:
                ids = np.array(e["ids"][-2048:])
                fl = np.array(e["flags"][-2048:])
                y = ids.copy()
                x = ids[:-1]
                ym = y[1:]
                x = torch.tensor(x, device=DEV).unsqueeze(0)
                logits, _ = m.forward_train(x)
                ls = torch.nn.functional.cross_entropy(
                    logits[0].float(), torch.tensor(ym, device=DEV), reduction="none")
                mm = torch.tensor(fl[1:], device=DEV)
                tot += float((ls * mm).sum() / mm.sum().clamp_min(1.0))
        m.train()
        return tot / len(val_chat)

    base_val = val()
    print("BASELINE held-out chat CE (before SFT): %.4f" % base_val, flush=True)
    hist.append((-1, base_val))

    for step in range(START, STEPS):
        track = TRACKS[int(rng.choice(len(TRACKS), p=MIX_P))]
        ids, flags = make_batch(track, sampler, tok, rng)
        # chunk the example into <=512-token windows, batch them into ONE forward
        # (batch=1 was latency-bound at ~3.6 s/step; the model was trained with
        #  batches in the original 50M SFT, so B>1 is proven-safe)
        ntok = 0
        T = len(ids)
        s = 0
        chunks = []
        while s < T - 1:
            e = min(s + CHUNK, T)
            x, y = ids[s:e - 1], ids[s + 1:e]
            mm = flags[s + 1:e]
            if len(x) >= 2:
                chunks.append((x, y, mm))
            s = e - 1
        if chunks:
            # VRAM law: 100M ctx at B=5,T=512 OOMed (4.7 GiB). Cap the packed
            # batch at 2 chunks x 512 tokens (~2.4 GiB) - still ~2x throughput.
            chunks = chunks[:2]
            L = max(len(c[0]) for c in chunks)
            X = np.zeros((len(chunks), L), dtype=np.int64)
            Y = np.zeros((len(chunks), L), dtype=np.int64)
            M = np.zeros((len(chunks), L), dtype=np.float32)
            for i, (x, y, mm) in enumerate(chunks):
                X[i, :len(x)], Y[i, :len(y)], M[i, :len(mm)] = x, y, mm
            loss, k = sft_step(m, opt, (torch.tensor(X, device=DEV),
                                        torch.tensor(Y, device=DEV),
                                        torch.tensor(M, device=DEV)), None)
            ntok = int(k)
            if not np.isfinite(loss):
                opt.zero_grad(set_to_none=True)
        tok_seen += ntok
        if step % 25 == 0:
            print("step %d | %s | ce %.4f | tok %.3fM | %.0fs"
                  % (step, track, loss if np.isfinite(loss) else -1,
                     tok_seen / 1e6, time.time() - t0), flush=True)
        if (step + 1) % VAL_EVERY == 0:
            v = val()
            hist.append((step, v))
            pr = talk_probe(m, tok)
            print("VAL step %d | held-out chat CE %.4f | best %.4f" % (step, v, min(best_val, v)))
            for o in pr:
                print("   PROBE: %r" % o[:120], flush=True)
            if v < best_val:
                best_val = v
                torch.save({"state_dict": m.state_dict(), "step": step, "best_val": best_val},
                           os.path.join(OUT_DIR, "best.pt"))
        if (step + 1) % CK_EVERY == 0:
            torch.save({"state_dict": m.state_dict(), "opt": {"t": opt.t},
                        "step": step, "best_val": best_val, "tok_seen": tok_seen},
                       os.path.join(OUT_DIR, "latest.pt"))
    torch.save({"state_dict": m.state_dict(), "step": STEPS, "best_val": best_val},
               os.path.join(OUT_DIR, "final.pt"))
    json.dump({"steps": STEPS, "lr": LR, "mix": MIX_P, "base_val": base_val,
               "best_val": best_val, "hist": hist},
              open(os.path.join(OUT_DIR, "speak_meta.json"), "w"), indent=1)
    print("DENSE SFT DONE | base %.4f -> best %.4f" % (base_val, best_val))


if __name__ == "__main__":
    run()
