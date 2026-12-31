#!/usr/bin/env python3
"""train_pool.py - PHASE: new-data SFT on the verified pool (10M NEW tokens).
Same proven recipe as dense_day_sft (own AdamW32, packed batches <=2x512, held-out
val + talk probes every 250, RESUME from latest.pt). Pool rows are license-tagged
and mapped to tracks: chat (magpie/oasst), math (orca-math), book (openwebtext)."""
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
from distill_b08_session_v2 import AdamW32
from train_balanced import sft_step, CH
from dense_day_sft import talk_probe

POOL = os.environ.get("POOL_PATH", "data/pool10M/pool.jsonl")
# 2026-12-23: keep the held-out val IDENTICAL when training on a different pool, otherwise
# the CE numbers are not comparable across pools. POOL_VAL_FROM points at the val source.
POOL_VAL_FROM = os.environ.get("POOL_VAL_FROM", "")
SIZE = os.environ.get("POOL_SIZE", "100M")
OUT_DIR = os.environ.get("POOL_OUT", os.path.join(RUNS, "roll-POOL-%s" % SIZE))
STEPS = int(os.environ.get("POOL_STEPS", "18000"))
LR = float(os.environ.get("POOL_LR", "1e-4"))
TRACK_OF = {"smol-magpie-ultra": "chat", "oasst2": "chat",
            "orca-math": "math", "openwebtext": "book",
            # short-answer chat pool (2026-12-26): all of these are chat rows
            "facts": "chat", "smalltalk": "chat", "csqa": "chat",
            "gsm8k-short": "chat", "synth-math": "chat",
            "hh-rlhf": "chat",
            # big pool from local licensed data (build_big_pool.py, 2026-12-27)
            "slimorca": "chat", "ultrachat": "chat", "openorca": "chat",
            "metamathqa": "math", "openr1-math": "math",
            "openmathinstruct": "math", "magicoder": "code", "apps": "code",
            "opencodeinstruct": "code", "cosmopedia": "book", "gutenberg": "book",
            # base pool augmented with fresh short direct answers (build_shortbase_pool.py, 2026-12-26)
            "short-direct": "chat",
            # PART 2 private scratchpad arithmetic (part2/gen_scratch.py, own generator)
            "scratch-add": "math", "scratch-sub": "math", "scratch-mul": "math"}
# POOL_CHUNKS (2026-12-27): how many 512-token chunks per optimizer step (was hardcoded 2).
CHUNKS_PER_STEP = int(os.environ.get("POOL_CHUNKS", "2"))
VAL_EVERY, CK_EVERY = 250, 250
CHUNK = CH


def load_pool():
    rows = []
    with open(POOL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            rows.append((TRACK_OF.get(o["src"], "book"), o["text"], o["ntok"]))
    return rows


def _save(obj, path):
    """Atomic save: write a .tmp then rename, so a short write (disk full) never
    truncates an existing good checkpoint. 2026-12-26: seed 33 died on a non-atomic
    torch.save(direct to best.pt) with HARD DISK 4 at 0 free; the 207,845,376-byte
    best.pt left behind is a truncated zip that eval_speech cannot load."""
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    rows = load_pool()
    by_track = {}
    short_rows = []
    _SHORT_SRC = os.environ.get("POOL_SHORT_SRC", "short-direct")
    for tr, text, _ in rows:
        by_track.setdefault(tr, []).append(text)
    with open(POOL, encoding="utf-8") as _f:
        for _line in _f:
            _o = json.loads(_line)
            if _o["src"] == _SHORT_SRC:
                short_rows.append(_o["text"])
    # POOL_SHORT_P: probability that a chat-track step draws a short-direct row instead of a
    # uniform chat row. 0 = old behaviour. 2026-12-26: eval_short_train.py showed the arms stop
    # on only 6-11 of 30 of their OWN short training rows because uniform sampling over the
    # chat track visits each short row ~0.14 times in a 3000-step run.
    SHORT_P = float(os.environ.get("POOL_SHORT_P", "0.0"))
    print("[pool-sft] short-direct rows %d | POOL_SHORT_P %.2f" % (len(short_rows), SHORT_P),
          flush=True)
    print("[pool-sft] rows per track: %s" % {k: len(v) for k, v in by_track.items()},
          flush=True)
    # held-out val: last 16 chat rows (from POOL_VAL_FROM when set, so CE stays comparable)
    vpool = POOL_VAL_FROM or POOL
    vchat = [json.loads(l)["text"] for l in open(vpool, encoding="utf-8")
             if TRACK_OF.get(json.loads(l)["src"]) == "chat"]
    val_chat = [tok.encode(t, add_bos=False) for t in vchat[-16:]]
    tracks = [t for t in by_track if by_track[t]]
    # 2026-12-27: weighted track sampling, e.g. POOL_TRACK_W="chat:0.55,math:0.20,book:0.15,code:0.10"
    _tw = os.environ.get("POOL_TRACK_W", "")
    wt = None
    if _tw:
        _w = {}
        for _kv in _tw.split(","):
            _k, _v = _kv.split(":")
            _w[_k.strip()] = float(_v)
        tracks = [t for t in tracks if t in _w]
        wt = np.array([_w[t] for t in tracks], dtype=np.float64)
        wt = wt / wt.sum()
        print("[pool-sft] track weights %s" % dict(zip(tracks, np.round(wt, 3))), flush=True)

    m = GlassNetCtx(5656, SIZE).to(DEV)
    m.train()
    src = os.environ.get("POOL_SRC", os.path.join(RUNS, "roll-SPEAK-%s/final.pt" % SIZE))
    if not os.path.exists(src):
        src = os.environ.get("POOL_SRC", os.path.join(RUNS, "roll-SPEAK-%s/best.pt" % SIZE))
    ck = torch.load(src, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"])
    del ck
    print("[pool-sft] loaded %s" % os.path.basename(src), flush=True)
    opt = AdamW32(list(m.parameters()), lr=LR, cpu_states=False)
    # 2026-12-26: POOL_SEED makes the data stream reproducible and scalable (default 31 = old stream).
    SEED = int(os.environ.get("POOL_SEED", "31"))
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)
    t0, best_val, hist, tok_seen = time.time(), float("inf"), [], 0

    START = 0
    ckp = os.path.join(OUT_DIR, "latest.pt")
    if os.path.exists(ckp):
        ckr = torch.load(ckp, map_location="cpu", weights_only=False)
        m.load_state_dict(ckr["state_dict"])
        START, best_val = ckr["step"] + 1, ckr.get("best_val", best_val)
        tok_seen = ckr.get("tok_seen", 0)
        _o = ckr.get("opt", {}) or {}
        try:
            opt.t = _o.get("t", opt.t)
        except AttributeError:
            pass
        # 2026-12-27: restore the AdamW moments too. Before this only opt.t was saved, so every
        # resume restarted m,v at zero -> val CE spiked (11249 3.2961 -> 12499 3.4520 after the reboot).
        _m, _v = _o.get("m"), _o.get("v")
        if _m and _v and len(_m) == len(opt.m) and all(
                s.shape == x.shape for s, x in zip(_m, opt.m)):
            opt.m = [s.float().to(x.device) for s, x in zip(_m, opt.m)]
            opt.v = [s.float().to(x.device) for s, x in zip(_v, opt.v)]
            print("[pool-sft] restored AdamW moments (m,v) from step %d" % (ckr["step"] + 1),
                  flush=True)
        else:
            print("[pool-sft] NO saved AdamW moments in checkpoint -> m,v start at zero",
                  flush=True)
        # 2026-12-28: restore the RNG stream too. Before this the data sampler was re-seeded
        # (SEED default 31) on every resume, so steps 30500+ of bigpool2 replayed arm 1's data
        # row-for-row (verified: 120/120 index-aligned track agreement in big_pool_sft.log).
        _rs = ckr.get("rng")
        if _rs:
            try:
                torch.set_rng_state(_rs["torch"].to(torch.uint8))
                if torch.cuda.is_available() and _rs.get("cuda"):
                    # 2026-12-30: torch 2.12 set_rng_state_all rejects a CUDA-resident state tensor
                    # (TypeError: RNG state must be a torch.ByteTensor) and accepts the CPU uint8
                    # tensor - same call that failed every resume since 2026-12-28. Keep state on CPU.
                    torch.cuda.set_rng_state_all([s.to(torch.uint8) for s in _rs["cuda"]])
                rng.bit_generator.state = _rs["numpy"]
                print("[pool-sft] restored RNG stream from step %d" % (ckr["step"] + 1), flush=True)
            except Exception as _e:
                # sampler row for step S is a pure function of (SEED, S) since 2026-12-28, so data
                # order never depended on this; only dropout/model RNG is lost.
                print("[pool-sft] RNG restore failed: %r (data order unaffected: pure (SEED,S))" % (_e,), flush=True)
        else:
            print("[pool-sft] NO saved RNG state in checkpoint -> data stream REPLAYS from seed", flush=True)
        del ckr, _m, _v, _o, _rs
        print("[pool-sft] RESUMED from step %d | best %.4f" % (START, best_val), flush=True)

    def val():
        tot = 0.0
        m.eval()
        with torch.no_grad():
            for ids in val_chat:
                if len(ids) < 3:
                    continue
                x = torch.tensor(ids[:-1], device=DEV).unsqueeze(0)
                y = torch.tensor(ids[1:], device=DEV)
                lg = m.forward_train(x)[0]
                ls = torch.nn.functional.cross_entropy(
                    lg[0].float(), y, reduction="mean")
                tot += float(ls)
        m.train()
        return tot / max(1, len(val_chat))

    if START == 0:
        bv = val()
        print("[pool-sft] BASELINE held-out chat CE: %.4f" % bv, flush=True)
        hist.append((-1, bv))

    for step in range(START, STEPS):
        # 2026-12-28: the row for step S is a pure function of (SEED, S), NOT of the running
        # generator history. Any resume (with or without a saved RNG state) therefore lands on
        # exactly the row an uninterrupted run would have used - a resume can never replay the
        # stream from seed (the bigpool2 arm2 bug). Old generator kept only for checkpointing.
        sr = np.random.default_rng([SEED, step])
        tr = tracks[int(sr.choice(len(tracks), p=wt))] if wt is not None \
            else tracks[int(sr.integers(0, len(tracks)))]
        if tr == "chat" and SHORT_P > 0.0 and short_rows and sr.random() < SHORT_P:
            text = short_rows[int(sr.integers(0, len(short_rows)))]
        else:
            text = by_track[tr][int(sr.integers(0, len(by_track[tr])))]
        ids = tok.encode(text, add_bos=False)
        # loss mask: chat rows = assistant turns only (flag 1 after <assistant> id 4,
        # back to 0 at <user> id 3); math/book rows train on EVERY token (mask=1).
        # BUG 2026-12-20: default zeros made every math/book step a zero-loss no-op
        # (301/348 printed ce 0.0000, val flat 5.28) - caught by watching the log.
        if tr in ("chat", "code"):
            # code rows are also <user>/<assistant> pairs, so mask the same way
            flags = np.zeros(len(ids), dtype=np.float32)
            on = False
            for i, t in enumerate(ids):
                if t == 4:
                    on = True
                elif t == 3:
                    on = False
                # EOS is a TARGET (mask=1) so the model learns to STOP after an
                # answer, then we go dark until the next <assistant>.
                flags[i] = 1.0 if on else 0.0
                if t == 2:
                    on = False
        else:
            flags = np.ones(len(ids), dtype=np.float32)
        # 2026-12-22 EOS push: weight the <eos> TARGETS so the stop signal is not ~1%
        # of the loss. POOL_EOS_W=4 multiplies the loss weight on every id==2 target.
        _eosw = float(os.environ.get("POOL_EOS_W", "1.0"))
        if _eosw != 1.0:
            _ids = np.asarray(ids)
            flags = flags * np.where(_ids == 2, _eosw, 1.0).astype(np.float32)
        chunks = []
        T = len(ids)
        s = 0
        while s < T - 1:
            e = min(s + CHUNK, T)
            x, y = ids[s:e - 1], ids[s + 1:e]
            mm = flags[s + 1:e]
            if len(x) >= 2:
                chunks.append((x, y, mm))
            s = e - 1
        if chunks:
            # FIX 2026-12-22: was chunks[:2] = only the FIRST 1023 tokens of every row
            # (rows run to 2000 tok -> tails never trained). Random window now covers
            # the whole row over steps.
            if len(chunks) > CHUNKS_PER_STEP:
                k0 = int(sr.integers(0, len(chunks) - CHUNKS_PER_STEP + 1))
                chunks = chunks[k0:k0 + CHUNKS_PER_STEP]
            L = max(len(c[0]) for c in chunks)
            X = np.zeros((len(chunks), L), dtype=np.int64)
            Y = np.zeros((len(chunks), L), dtype=np.int64)
            M = np.zeros((len(chunks), L), dtype=np.float32)
            for i, (x, y, mm) in enumerate(chunks):
                X[i, :len(x)], Y[i, :len(y)], M[i, :len(mm)] = x, y, mm
            loss, k = sft_step(m, opt, (torch.tensor(X, device=DEV),
                                        torch.tensor(Y, device=DEV),
                                        torch.tensor(M, device=DEV)), None)
            tok_seen += int(k)
            if not np.isfinite(loss):
                opt.zero_grad(set_to_none=True)
        if step % 25 == 0:
            print("[pool-sft] step %d | %s | ce %.4f | tok %.3fM | %.0fs"
                  % (step, tr, loss if np.isfinite(loss) else -1,
                     tok_seen / 1e6, time.time() - t0), flush=True)
        if (step + 1) % VAL_EVERY == 0:
            v = val()
            hist.append((step, v))
            pr = talk_probe(m, tok)
            print("[pool-sft] VAL step %d | chat CE %.4f | best %.4f" % (step, v, min(best_val, v)))
            for o in pr:
                print("   PROBE: %r" % o[:120], flush=True)
            # 2026-12-28 TRAINING X-RAY (read-only, torch.no_grad): every VAL step also log the
            # inner state - % of GlassLayer features alive, residual/glass ratio per global layer,
            # canary Necessity (hide the reported slots -> answer logit drops) and Sufficiency.
            # Measured cost on the 100M model: glass_health 0.7 s + canary 0.4 s = 1.1 s per VAL
            # (VAL every 250 steps ~ 125 s of training) -> ~1% overhead. Never touches the loss.
            try:
                import xray_live
                xr = xray_live.probe_all(m, tag="pool@%d" % step)
                xr["step"] = step
                xr["val"] = round(v, 4)
                # 2026-12-28: path snapshot - the same fixed question every VAL, so the record
                # shows HOW the answer's path changes while it learns (rule 3: training X-ray).
                try:
                    _q = "<user> What is 2 + 2?<assistant>"
                    _qids = tok.encode(_q, add_bos=False)
                    with torch.no_grad():
                        _lg, _xr = m.forward_train(
                            torch.tensor(_qids, device=DEV).unsqueeze(0), want_xray=True)
                    _snap = {"question": _q, "top1_id": int(_lg[0, -1].argmax()),
                             "top8_ids_per_layer": {}}
                    for _li in range(m.n_layers):
                        _xx = _xr[_li] or {}
                        _snap["top8_ids_per_layer"]["L%d" % _li] = [
                            int(z) for z in (_xx.get("ids") or [])[:8]]
                    xr["path_snapshot"] = _snap
                except Exception as _e:
                    xr["path_snapshot_error"] = repr(_e)[:120]
                # weight growth per block (read-only): ||W1||, ||W2|| of each FFN
                try:
                    xr["ffn_w_norm"] = {
                        "L%d" % _li: [round(float(blk.ffn.W1.weight.detach().norm()), 2),
                                      round(float(blk.ffn.W2.weight.detach().norm()), 2)]
                        for _li, blk in enumerate(m.blocks)}
                except Exception:
                    pass
                with open(os.path.join(OUT_DIR, "xray_live.jsonl"), "a") as fx:
                    fx.write(json.dumps(xr) + "\n")
                print("   XRAY: active %.3f dead %s | N-drop %s | S %s | top1 %s"
                      % (xr.get("active_frac", -1), xr.get("dead_feats", "?"),
                         xr.get("necessity_drop", "?"), xr.get("sufficiency_survives", "?"),
                         xr.get("path_snapshot", {}).get("top1_id", "?")),
                      flush=True)
            except Exception as e:                       # observation must never kill training
                print("   XRAY failed: %r" % (e,), flush=True)
            if v < best_val:
                best_val = v
                _save({"state_dict": m.state_dict(), "step": step, "best_val": best_val},
                      os.path.join(OUT_DIR, "best.pt"))
        if (step + 1) % CK_EVERY == 0:
            # 2026-12-27: also checkpoint the AdamW moments (bf16 copies: v ~ 1e-8 would
            # underflow fp16, bf16 keeps the fp32 exponent; ~400 MB, not 800 MB).
            _save({"state_dict": m.state_dict(),
                   "opt": {"t": opt.t,
                           "m": [x.detach().to(torch.bfloat16).cpu() for x in opt.m],
                           "v": [x.detach().to(torch.bfloat16).cpu() for x in opt.v]},
                   "rng": {"torch": torch.get_rng_state().cpu(),
                           "cuda": ([s.cpu() for s in torch.cuda.get_rng_state_all()]
                                    if torch.cuda.is_available() else []),
                           "numpy": rng.bit_generator.state},
                   "step": step, "best_val": best_val, "tok_seen": tok_seen},
                  os.path.join(OUT_DIR, "latest.pt"))
    _save({"state_dict": m.state_dict(), "step": STEPS, "best_val": best_val},
          os.path.join(OUT_DIR, "final.pt"))
    json.dump({"steps": STEPS, "lr": LR, "pool": POOL, "best_val": best_val, "hist": hist},
              open(os.path.join(OUT_DIR, "pool_meta.json"), "w"), indent=1)
    print("[pool-sft] DONE | best %.4f" % best_val)


if __name__ == "__main__":
    run()
