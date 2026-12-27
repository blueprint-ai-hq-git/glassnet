#!/usr/bin/env python3
"""train_balanced.py - Stage A: balanced whole-example SFT (10M + 50M ONLY; 100M skipped per spec).
Track B 30%: fresh procedural math/logic every batch (memorization-proof).
Track chat 25% / csqa 20%: whole multi-turn dialogues + MIT-licensed common-sense QA.
Track A recall 15%: fresh buried-fact conversations, half with stochastic local-window
  hiding (the quiz answer cannot be copied from recent tokens - recall must go through
  the 1,024 B/token latent bank).
Track book 10%: PD whole chapters streamed chunk-by-chunk (whole example, never chopped).
Every 500 steps: rolling checkpoints (latest 3 + best-val) + live X-Ray probe
  (feature health, residual ratios, canary Necessity/Sufficiency) + GPU temp + tok/s + ETA.
Power cap unavailable without root -> cooldown pauses every 2000 steps instead.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream, stream_train_step
import math_gen
import xray_live
from data_whole import WholeSampler, load_whole_corpus

PROJ = os.path.dirname(os.path.abspath(__file__))
CHAT = os.path.join(PROJ, "data", "chat")
SIZES = ("10M", "50M")
EOS, USER, ASSIST = 2, 3, 4
CH = 512


def gpu_temp():
    """GPU temp: pynvml -> sysfs thermal (hwmon*) -> clean -1 (never crashes the run)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
    except Exception:
        pass
    try:
        for base in ("/sys/class/hwmon",):
            for d in sorted(os.listdir(base)):
                name_path = os.path.join(base, d, "name")
                try:
                    name = open(name_path).read().strip().lower()
                except Exception:
                    continue
                if "gpu" in name or d == "hwmon4":
                    for f in sorted(os.listdir(os.path.join(base, d))):
                        if f.startswith("temp") and f.endswith("_input"):
                            return int(open(os.path.join(base, d, f)).read().strip()) // 1000
    except Exception:
        pass
    return -1


def encode_pair(tok, q, a):
    """<user> q \\n <assistant> a -> (ids, flags); flags=1 on assistant content only."""
    w = tok.encode("<user> " + q + "\n<assistant>", add_bos=False)
    a_ids = tok.encode(" " + a + "\n", add_bos=False)
    return w + a_ids, [0.0] * len(w) + [1.0] * len(a_ids)


def batch_ex(tok, examples, dev):
    """Pad a list of {ids, flags} whole examples into one batch. NO truncation.
    Mask shift: loss position t predicts token t+1, so the flag of token t+1 weights it."""
    B = len(examples)
    T = max(len(x["ids"]) for x in examples)
    xi = np.zeros((B, T), dtype=np.int64)
    yi = np.zeros((B, T), dtype=np.int64)
    mi = np.zeros((B, T), dtype=np.float32)
    for b, x in enumerate(examples):
        L = len(x["ids"])
        xi[b, :L] = x["ids"]
        if L > 1:
            yi[b, :L - 1] = x["ids"][1:]
        yi[b, L - 1] = EOS                                   # next-token targets, EOS-terminated
        mi[b, :L - 1] = x["flags"][1:]
    return (torch.from_numpy(xi).to(dev), torch.from_numpy(yi).to(dev), torch.from_numpy(mi).to(dev))


def sft_step(m, opt, batch, scaler=None):
    x, y, mask = batch
    # 2026-12-27 SPEED FIX: fp16 autocast is 4.6x SLOWER than plain fp32 on the GTX 1660 Super
    # (no tensor cores). Measured, same weights/batch: fp16 autocast 2.16s/step (949 tok/s),
    # fp32 0.47s/step (4356 tok/s); loss 8.7938 vs 8.7945, gradnorm 2.22 vs 2.17 (same step).
    # bench_autocast.py / bench_fp16_vs_fp32.py, log lens/runs/bench_autocast.txt.
    # fp32 is the project default anyway (no bfloat16 rule). Set SFT_AMP=1 to re-enable fp16.
    _amp = os.environ.get("SFT_AMP", "0") == "1"
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda") and _amp):
        logits, _ = m.forward_train(x)
        ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="none")
        loss = (ls * mask.reshape(-1)).sum() / mask.sum().clamp_min(1.0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if not torch.isfinite(torch.tensor(float(gn))):
        opt.zero_grad(set_to_none=True)          # NaN guard: skip this update, keep training
        return float("nan"), int(mask.sum())
    opt.step()
    m.zero_grad(set_to_none=True)
    return float(loss.detach()), int(mask.sum())


def run(size, tok, corpus, steps=4000, lr=2e-4, tag="BAL"):
    torch.manual_seed(2026)
    m = GlassNetCtx(5656, size).to(DEV)
    m.train()
    rng = np.random.default_rng(7)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    sampler = WholeSampler(corpus, seed=11)
    ck_dir = os.path.join(RUNS, "roll-%s-%s" % (tag, size))
    os.makedirs(ck_dir, exist_ok=True)
    start, best_val, tok_count, t0, peak = 0, float("inf"), 0, time.time(), 0
    rolls = sorted([f for f in os.listdir(ck_dir) if f.startswith("step")])
    if rolls:
        st = torch.load(os.path.join(ck_dir, rolls[-1]), map_location=DEV, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start, best_val, tok_count = st["step"], st.get("best_val", float("inf")), st.get("tok", 0)
        print("   %s %s RESUMED step %d" % (tag, size, start))
    else:
        # seed from the best existing weights: legacy SFT rolling ckpt, else the trained model file
        legacy = os.path.join(RUNS, "roll-%s" % size)
        lrolls = sorted([f for f in os.listdir(legacy) if f.startswith("step")]) if os.path.isdir(legacy) else []
        src = os.path.join(legacy, lrolls[-1]) if lrolls else os.path.join(RUNS, "GLASSNET-CTX-%s.pt" % size)
        if os.path.exists(src):
            st = torch.load(src, map_location=DEV, weights_only=False)
            m.load_state_dict(st["model"] if "model" in st else st["state_dict"])
            if "opt" in st:
                opt.load_state_dict(st["opt"])
            start = st.get("step", 0)
            print("   %s %s SEEDED from %s (prev step %s)" % (tag, size, os.path.basename(src), start))
    logs = []
    for step in range(start, steps):
        track = rng.choice(["math", "chat", "csqa", "recall", "recall", "book"],
                           p=[0.30, 0.25, 0.20, 0.10, 0.05, 0.10])
        ntok = 0
        if track == "math":
            exs = [encode_pair(tok, e["q"], e["a"]) for e in math_gen.gen_mixed(8, seed=None)]
            loss, ntok = sft_step(m, opt, batch_ex(tok, [{"ids": i, "flags": f} for i, f in exs], DEV), scaler)
        elif track == "recall":
            # whole conv per example; half the convs get stochastic local-window hiding:
            # the needle turn's tokens are INVISIBLE to local attention, so the quiz answer
            # can only be recalled through the 1,024 B/token latent bank (anti-cheat).
            loss, ntok = 0.0, 0
            for _ in range(3):
                conv = math_gen.gen_recall_conv(seed=None)
                ids, flags, hide = [], [], []
                for t in conv["turns"]:
                    w = tok.encode(t + "\n", add_bos=False)
                    flags += [0.0] * len(w)
                    if t.startswith("<assistant>"):
                        flags[-len(w):-1] = [1.0] * (len(w) - 1)
                    if t.startswith("<user> Quick one"):
                        hide += list(range(len(ids), len(ids) + len(w)))
                    ids += w
                use_hide = hide if rng.random() < 0.5 else None
                st = GlassNetStream(m, capacity=len(ids) + 4, gpu_keep=len(ids) + 4)
                st.m.train()
                lm = np.array(flags, dtype=np.float32)
                lm_shift = np.zeros_like(lm); lm_shift[:-1] = lm[1:]
                lv, _ = stream_train_step(m, st, ids, ids[1:] + [EOS], lm_shift.tolist(),
                                          local_hide=use_hide)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                gn_ok = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
                if gn_ok:
                    opt.step()
                else:
                    lv = float("nan")                    # NaN guard: skip update, log honestly
                opt.zero_grad(set_to_none=True)
                loss += lv / 3
                ntok += len(ids)
                del st
            torch.cuda.empty_cache()
        elif track == "book":
            ex = sampler.draw("book", 1)[0]
            st = GlassNetStream(m, capacity=len(ex["ids"]) + CH, gpu_keep=len(ex["ids"]) + CH)
            st.m.train()
            L = len(ex["ids"])
            done = 0
            for c0 in range(0, L, CH):
                chunk = ex["ids"][c0:c0 + CH]
                tg = chunk[1:] + [EOS]
                lm = list(ex["flags"][c0 + 1:c0 + CH + 1]) + [0.0] * (len(chunk) - min(len(chunk), L - c0 - 1))
                loss, _ = stream_train_step(m, st, chunk, tg, lm, ret_out=False)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                gn_ok = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
                if gn_ok:
                    opt.step()
                else:
                    loss = float("nan")                  # NaN guard: skip update, log honestly
                opt.zero_grad(set_to_none=True)
                done += len(chunk)
                tok_count += len(chunk)
            del st
            torch.cuda.empty_cache()
            loss, ntok = loss, done
        else:
            kind = "chat" if track == "chat" else "csqa"
            exs = sampler.draw(kind, max_tokens=4096)
            # length-sorted PACKED micro-batches: sort by length, pack under a strict padded-token
            # budget (~6,144) so a whole long chat never pads short ones to 4,096. Examples stay WHOLE.
            exs = sorted(exs, key=lambda e: len(e["ids"]), reverse=True)
            packs, cur = [], []
            for e in exs:
                L = len(e["ids"])
                if L > 6144:                              # whole >budget example: bs=1 with its own step
                    packs.append([e])
                    continue
                if cur and (len(cur) + 1) * max(L, len(cur[0]["ids"])) > 6144:
                    packs.append(cur)
                    cur = []
                cur.append(e)
            if cur:
                packs.append(cur)
            loss, ntok = 0.0, 0
            for pk in packs:
                lv, nv = sft_step(m, opt, batch_ex(tok, pk, DEV), scaler)
                loss += 0.0 if lv != lv else lv           # NaN-safe accumulate
                ntok += nv
        tok_count += ntok
        if step % 500 == 0 or step == steps - 1:
            m.eval()
            vloss, vn, vacc = 0.0, 0, 0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                for kind in ("csqa", "chat"):
                    exs = sampler.draw(kind, max_tokens=4096)
                    x, y, mask = batch_ex(tok, exs, DEV)
                    logits, _ = m.forward_train(x)
                    ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="none")
                    vloss += float((ls * mask.reshape(-1)).sum())
                    vacc += int(((logits.argmax(-1) == y) & mask.bool()).sum())
                    vn += int(mask.sum())
            val, acc = vloss / max(1, vn), vacc / max(1, vn)
            m.train()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
            eta = (time.time() - t0) / max(1, step - start) * (steps - step - 1)
            probe = xray_live.probe_all(m, tag="%s-%s@%d" % (tag, size, step))
            row = {"size": size, "tag": tag, "step": step, "loss": round(loss, 4),
                   "val": round(val, 4), "val_acc": round(acc, 4), "tok_s": round(tok_count / (time.time() - t0)),
                   "vram_mib": round(peak), "gpu_temp_c": gpu_temp(), "track": track,
                   "probe": {k: probe[k] for k in ("active_frac", "dead_feats", "residual_glass_ratio",
                                                   "necessity_drop", "suff_drop", "sufficiency_survives") if k in probe}}
            logs.append(row)
            print("STEP %s %s %d | loss %.4f | val %.4f | acc %.3f | tok/s %d | VRAM %d MiB | %dC | glass %.3f dead %d | N-drop %.3f S %.3f | ETA %.0f min"
                  % (tag, size, step, loss, val, acc, row["tok_s"], row["vram_mib"], row["gpu_temp_c"],
                     row["probe"].get("active_frac", -1), row["probe"].get("dead_feats", -1),
                     row["probe"].get("necessity_drop", -1), row["probe"].get("sufficiency_survives", -1), eta / 60))
            json.dump(logs, open(os.path.join(RUNS, "BAL-%s-%s.json" % (tag, size)), "w"), indent=1)
            torch.save({"step": step, "model": m.state_dict(), "opt": opt.state_dict(),
                        "best_val": best_val, "tok": tok_count}, os.path.join(ck_dir, "step%06d.pt" % step))
            rolls = [f for f in os.listdir(ck_dir) if f.startswith("step")]
            for f in sorted(rolls)[:-3]:
                os.remove(os.path.join(ck_dir, f))
            if val < best_val:
                best_val = val
                torch.save({"step": step, "model": m.state_dict(), "best_val": best_val},
                           os.path.join(ck_dir, "best.pt"))
            torch.save({"state_dict": m.state_dict(), "size": size, "step": step,
                        "best_val": best_val if np.isfinite(best_val) else None},
                       os.path.join(RUNS, "GLASSNET-CTX-%s-BAL.pt" % size))
        if step and step % 2000 == 0:                    # cooldown (no root for -pl)
            time.sleep(45)
    return {"size": size, "steps": steps, "best_val": best_val}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="10M,50M")
    ap.add_argument("--steps", default="4000,4000")
    a = ap.parse_args()
    tok = BPETokenizer.load(os.path.join(CHAT, "tokenizer.json"))
    corpus = load_whole_corpus(tok)
    smap = dict(zip(SIZES, [int(x) for x in a.steps.split(",")]))
    out = {}
    for size in a.sizes.split(","):
        print("== balanced SFT %s ==" % size)
        r = run(size, tok, corpus, steps=smap.get(size, 4000))
        out[size] = r
        json.dump(out, open(os.path.join(RUNS, "BAL-SUMMARY.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
