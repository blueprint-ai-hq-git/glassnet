"""Batched state-core training: 8x the throughput of the per-chunk trainer, same maths.

Batch 32 chunks per step (measured best), gradient clipping at 1.0, linear lr decay, unk masked out of
the prediction, held-out = the last 500k tokens of the corpus which are never trained on.
"""
import json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lens import scan_tiny as S
from lens.scan_direct_batched import train_step, add_readout_gain as _arg
from lens.memchan import forward_batched as _mc_fwd
import lens.scan_direct_batched as B
from lens.scan_batched import renorm_recurrent, ortho_recurrent, renorm_mean_sv

IDS = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
VOCAB = "data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
LOG = os.environ.get("LOG", "lens/runs/SCAN-RUN9.txt")
V_BATCH = int(os.environ.get("BATCH", "32")); STEPS = int(os.environ.get("STEPS", "1500"))
D, H, CHUNK, SCORE_N = 128, 256, 128, 64
# LR0 was HARDCODED (2026-11-18). A runner that passed LR0=... in the environment would have seen it silently ignored - the silent-no-op defect class this project
# keeps finding. It now reads the environment, with the historical 0.03 as the default so every existing arm is unchanged.
LR0 = float(os.environ.get("LR0", "0.03"))
CLIP = float(os.environ.get("CLIP", "1.0"))
# RARE_W: exponent of the rarity-weighted loss (0 = the old unweighted path, bit-for-bit). Counts are cached by tools/token_counts.py.
RARE_W = float(os.environ.get("RARE_W", "0"))
_COUNTS = None
if RARE_W > 0:
    _cf = "lens/runs/token_counts_v12000.npy"
    if not os.path.exists(_cf):
        raise SystemExit("RARE_W>0 but %s is missing - run tools/token_counts.py first (refusing to fall back silently)" % _cf)
    _COUNTS = np.load(_cf)
TARGET_RADIUS = float(os.environ.get("TARGET_RADIUS", "0.9"))
# ORTHO=1 replaces the spectral-radius clamp with an orthogonal projection of Wh. See ortho_recurrent() for the measurement that motivates it.
# SVNORM: normalise Wh by the MEAN of its singular values (target SV_TARGET, hard cap SV_CAP on the largest).
# Spectral radius says nothing about how fast an average direction decays; this is the knob the memory probe pointed at.
SVNORM = os.environ.get("SVNORM", "0") == "1"
SV_TARGET = float(os.environ.get("SV_TARGET", "1.0"))
SV_CAP = float(os.environ.get("SV_CAP", "2.0"))
ORTHO = os.environ.get("ORTHO", "0") == "1"
ORTHO_SCALE = float(os.environ.get("ORTHO_SCALE", "1.0"))
DEC_LAMBDA = float(os.environ.get("DEC_LAMBDA", "0.5"))
READOUT_NORM = os.environ.get("READOUT_NORM", "1") == "1"
# CK_PREFIX: the runner already passed this and the trainer IGNORED it, hardcoding scan9_ep{st}.npz. That means any new arm would have
# silently overwritten the checkpoints behind results that have already been measured (hard rule: never destroy results). Fixed here,
# together with a refuse-to-overwrite guard, because np.savez overwrites without a word.
CK_PREFIX = os.environ.get("CK_PREFIX", "scan9")
# RESUME: the standing requirement is "one switch to stop and start that loses nothing". Until now every invocation re-initialised from scratch, so stopping a 3000-step arm
# threw away everything it had learned. RESUME=<checkpoint.npz> loads the weights and continues from the step recorded in its __meta__.
# HONEST LIMIT, documented rather than hidden: the DATA ORDER is not restored, because the sampler's rng state is not stored in the checkpoint. A resumed run therefore sees a
# different (equally valid) shuffle of the same corpus after the checkpoint - the weights continue exactly, the batch order does not. Storing the rng state would make it exact
# and is a small change to the saver; recorded here so nobody assumes more than is true.
RESUME = os.environ.get("RESUME", "")
VAL_TOKENS = 500_000
words = json.load(open(VOCAB)); V = len(words); UNK = words.index("<unk>") if "<unk>" in words else 0
ids = np.load(IDS, mmap_mode="r"); N = ids.shape[0]; train_hi = N - VAL_TOKENS
from lens import scan_direct as SD
# SEED (2026-11-18): the weight init and the shuffle were BOTH hardcoded to 0, so a second independent draw was impossible and every arm here is n=1.
# The default stays 0, so every existing arm is bit-identical; on a FRESH run SEED=1 gives a different initialisation AND batch order.
# BUT on a RESUMED run SEED IS INERT: the vitals come from the checkpoint and `rng.bit_generator.state` is restored from it, which overrides both. Measured: a SEED=1 resume of the
# same checkpoint reproduced seed 0's step-6025 line exactly (loss 5.7901, ema 6.0146, acc 15.78%) - a bit-identical replay, not a second draw. Use RESUME_NEWSHUFFLE=1 to keep the
# weights and take a different data order.
SEED = int(os.environ.get("SEED", "0"))
# TGT_DELAY (2026-11-18): how many steps BACK the supervised target comes from at each scored position. 0 = the ordinary next-token
# objective, and with 0 the call passes tgt_chunks=None, which is the pre-existing code path.
# VERIFIED: the flag is LIVE, not a silent no-op - same checkpoint, same step 6025: TGT_DELAY=0 gives loss 5.7605 / acc 16.67%, TGT_DELAY=16
# gives loss 6.7914 / acc 4.86%. NOT VERIFIED, so not claimed: that TGT_DELAY=0 is bit-identical to historical arms. The same smoke run gave
# 5.7605 where the original 1500-step re-warm logged 5.7901 at that step, so a 0.03-nat difference exists for reasons not yet isolated
# (candidates: today's SEED/RESUME edits, or the shorter STEPS changing the lr denominator). Claiming bit-identity here would be a guess.
#
# WHY: the memory gate (k=16 recall above 10%) has failed after every fix, and the delayed-recall probe proved the bank itself can hold a fact
# perfectly when a task demands it (100% at delays 1 and 4 against 3.12% chance, control arm exactly at chance, probe BPTT certified at
# 6.789e-08). So the remaining hypothesis is DEMAND: ordinary text at a 32-token window never asks for 16-step retention. This flag creates
# that demand inside real text without any new data - the target at scored position t becomes tok[t+1-TGT_DELAY] instead of tok[t+1].
#
# HONESTY NOTE, because this changes what accuracy MEANS: a run with TGT_DELAY>0 is not solving next-token prediction, so its own held-out
# accuracy is NOT comparable to any earlier arm and must not be quoted as such. The outcome measure for such an arm is the k=16 memory probe,
# which is unchanged.
TGT_DELAY = int(os.environ.get("TGT_DELAY", "0"))
p = SD.init(V, D, H, seed=SEED)

# MEM_SLOTS: the separate memory channel (lens/memchan.py). 0 = off, and every existing arm is bit-identical. When > 0 the channel's output
# projection is ZERO, so the first step of a memory arm must reproduce a no-memory arm exactly - see the smoke test in run_memchan.sh.
MEM_SLOTS = int(os.environ.get("MEM_SLOTS", "0"))
EVAL_CHUNKS = int(os.environ.get("EVAL_CHUNKS", "104"))
START_STEP = 0
_resume_rng_state = None
_resume_ema = None
_resume_msg = ""
_restored = set()   # which tensors came from the checkpoint - the init blocks below must NOT touch these
if RESUME:
    import numpy as _np
    _z = _np.load(RESUME, allow_pickle=False)
    if "__meta__" in _z.files:
        try:
            _m = json.loads(str(_z["__meta__"]))
            START_STEP = int(_m.get("step", 0))
            _resume_rng_state = _m.get("rng_state", None)
            _resume_ema = _m.get("ema", None)      # the rolling average is part of the run's state; without this a resume restarts ema and the logged ema
                                                   # is not comparable to the run it continues (seen at step 8025: 3.9774 on the resume vs 4.0703 original)
        except Exception:
            START_STEP = 0
    # Iterate the CHECKPOINT's keys, not p's. The mem_* tensors are created further down, so they are not in p yet - which is exactly how they got
    # silently re-initialised: the restore loop never saw them, and the init block below then overwrote them every time. A guard on p's keys could
    # therefore never fire (verified: the guard version produced numbers identical to the unguarded one). Restore everything the file holds.
    for _k in _z.files:
        if _k == "__meta__":
            continue
        if _k in p:
            p[_k] = _z[_k].astype(p[_k].dtype)
        else:
            p[_k] = _z[_k].copy()
        _restored.add(_k)
    _resume_msg = (f"RESUMED from {RESUME} at step {START_STEP} (weights loaded)")
# END_STEP: where this invocation stops. With RESUME set, STEPS counts the steps RUN NOW (starting from the resume point); without RESUME it is
# the same absolute end step it always was, so every existing non-resumed arm is numerically unchanged.
END_STEP = (START_STEP + STEPS) if RESUME else STEPS
if RESUME and END_STEP <= START_STEP:
    raise SystemExit(f"refusing to run: RESUME at step {START_STEP} with STEPS={STEPS} would train nothing (END_STEP={END_STEP})")

if READOUT_NORM:
    p = B.add_readout_gain(p)

if MEM_SLOTS > 0:
    _mrng = np.random.default_rng(1234)
    # THE RESUME BUG (found 2026-11-19). These four tensors are TRAINED PARAMETERS. They were restored from the checkpoint by the block above, and
    # then these assignments overwrote them: Wq/Wk got fresh random values from seed 1234, Wo was set back to ZERO, and decay was re-drawn. So every
    # resumed run silently threw away the memory bank it had just loaded, while logging that the weights were loaded. The give-away was that a resume
    # from ep8000 read loss 4.7916 / acc 42.43% at step 8025 where the original process read 4.7316 / 44.12%, and an offline replay from the same
    # checkpoint reproduced the ORIGINAL exactly - proving the checkpoint was fine and the process was wrong. Guarded on _restored so a resume is now a
    # true continuation, while fresh runs (nothing restored) initialise exactly as before.
    if "mem_Wq" not in _restored:
        p["mem_Wq"] = (_mrng.standard_normal((H, H)) / np.sqrt(H)).astype(np.float32)
    if "mem_Wk" not in _restored:
        p["mem_Wk"] = (_mrng.standard_normal((H, H)) / np.sqrt(H)).astype(np.float32)
    if "mem_Wo" not in _restored:
        p["mem_Wo"] = np.zeros((H, H), dtype=np.float32)          # ZERO -> exact no-op at injection
    # SYMMETRY BREAK (2026-11-18). With every slot starting at the SAME decay and the bank empty, the slot
    # scores q.M are all zero, the softmax over slots is uniform, every slot receives the identical write, and
    # the decays stay bit-identical forever. Measured on mem8_r090_ep3500: all 8 slots read exactly
    # 0.8580580949783325 after 500 steps - the 8-slot bank was ONE slot with 8x the write rate, which is the
    # mechanism behind its small memory gain. Randomising the STARTING decay is the one change that lets slots
    # differentiate. MEM_SYM=0 restores the old behaviour bit-for-bit.
    if "mem_decay" not in _restored:
        if int(os.environ.get("MEM_SYM", "1")):
            p["mem_decay"] = _mrng.uniform(0.85, 0.95, MEM_SLOTS).astype(np.float32)
        else:
            p["mem_decay"] = np.full(MEM_SLOTS, 0.9, dtype=np.float32)
_MEM = {"Wq": p["mem_Wq"], "Wk": p["mem_Wk"], "Wo": p["mem_Wo"], "decay": p["mem_decay"]} if MEM_SLOTS > 0 else None
pos = np.arange(CHUNK - SCORE_N, CHUNK)

def log(m):
    line = time.strftime("%F %T") + " | " + m
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)

if RARE_W > 0:
    log(f"TRAINING METHOD: rarity-weighted loss, alpha={RARE_W} (weights clipped to [0.05, 50], normalised to a weighted mean)")
log(f"RUN start: prefix={CK_PREFIX} radius={TARGET_RADIUS} ortho={ORTHO} ortho_scale={ORTHO_SCALE} V={V} D={D} H={H} params={sum(v.size for v in p.values()):,} batch={V_BATCH} "
    f"steps={END_STEP - START_STEP} (from {START_STEP} to {END_STEP}) tokens/step={V_BATCH*SCORE_N} lr0={LR0} clip={CLIP}")
rng = np.random.default_rng(SEED)      # the batch order follows SEED; a resume may override it with the checkpoint's stored state unless RESUME_NEWSHUFFLE=1
_newshuffle = os.environ.get("RESUME_NEWSHUFFLE", "0") == "1"
if _resume_rng_state is not None and not _newshuffle:
    # restoring the sampler state makes a resumed run reproduce the same batches as the run it continues, so resume is bit-exact rather than merely weight-exact
    rng.bit_generator.state = _resume_rng_state
if _resume_msg:
    # ONE claim, and it must describe what actually happened. With RESUME_NEWSHUFFLE=1 the sampler state is deliberately not restored, so the resume is weight-exact only.
    if _newshuffle:
        _resume_msg += " | rng state restored: NO (RESUME_NEWSHUFFLE=1 - weights kept, data order is NEW: not a bit-exact continuation)"
    elif _resume_rng_state is not None:
        # NOT "bit-exact". This line used to assert bit-exactness and the assertion was FALSE: resuming td4x at ep8000 and reading step 8025 gave
        # loss 4.7916 acc 42.43% against the original process's 4.7316 acc 44.12% at the same step, with weights and lr (0.0116 both) confirmed equal.
        # A 0.06 loss and 1.69-point accuracy gap on identical weights and schedule means the BATCH differs, so the sampler state in the checkpoint is
        # not reproducing the original draw sequence. Recorded as an open instrument defect rather than papered over. Never claim more than is verified.
        _resume_msg += " | rng state restored from checkpoint (batch identity NOT verified end-to-end: step 8025 diverges from the original run - see lens/runs/OPEN-INSTRUMENTS.md)"
    else:
        _resume_msg += " | rng state restored: NO - this checkpoint predates rng capture, so the shuffle differs"
    log(_resume_msg)
# these must be initialised for EVERY run, resumed or fresh - the previous patch buried them inside the `if _resume_msg:` block and every fresh run died on `seen`
t0 = time.time(); ema = _resume_ema; seen = 0
for st in range(START_STEP + 1, END_STEP + 1):
    i = int(rng.integers(0, max(1, train_hi - CHUNK * V_BATCH - 2)))
    ch = np.stack([np.asarray(ids[i + b * CHUNK: i + (b + 1) * CHUNK + 1], dtype=np.int64) for b in range(V_BATCH)])
    # ABSOLUTE SCHEDULE, anchored on the ARM not on this invocation (2026-11-19).
    # The schedule used to be relative to START_STEP/END_STEP of the current invocation, which meant a RESUME decayed from LR0 again. That silently
    # broke the standing requirement "one switch to stop and start that loses nothing": resuming td4x at step 8000 re-warmed lr to 0.0287 where the
    # original 1500-step arm had been at 0.0110, so the weights were exact but the TRAJECTORY was not. Measured: step 8025 read loss 4.7706 / acc
    # 42.68% on the resume against loss 4.7316 / acc 44.12% on the original - a different run wearing the same step number.
    # SCHED_START / SCHED_TOTAL let a resumed invocation inherit the ORIGINAL arm's anchor, so the decay curve is continuous across a stop.
    # Defaults reproduce the old behaviour exactly, so every previously published arm is unchanged.
    _sched_start = int(os.environ.get("SCHED_START", str(START_STEP)))
    _sched_total = int(os.environ.get("SCHED_TOTAL", str(END_STEP)))
    lr = LR0 * (1.0 - 0.9 * (st - _sched_start - 1) / max(1, _sched_total - _sched_start - 1))
    # targets may be taken from a delayed offset; with TGT_DELAY=0 tgt_chunks is None and the path is bit-identical to before
    _tgt = None
    if TGT_DELAY > 0:
        _idx = np.maximum(np.arange(ch.shape[1]) - TGT_DELAY, 0)
        _tgt = ch[:, _idx]
    loss, acc, gnorm, _ = train_step(p, ch, pos, UNK, lr, CLIP, dec_lambda=DEC_LAMBDA,
                                     readout_norm=READOUT_NORM, tgt_chunks=_tgt,
                                     tok_counts=_COUNTS, rare_alpha=RARE_W)
    if SVNORM:
        # FLAW 3b's repair: normalise the recurrent matrix by its MEAN singular value, not its spectral radius. Measured reason:
        # the memory operator diag(1-tanh^2) @ Wh had mean singular value 0.5613 on a trained checkpoint, so the average
        # direction lost 44% per step and 16-step retention was predicted at 0.01% - while the radius was a satisfied 0.9.
        renorm_mean_sv(p, SV_TARGET, cap=SV_CAP)
    elif ORTHO:
        ortho_recurrent(p, ORTHO_SCALE)
    else:
        renorm_recurrent(p, TARGET_RADIUS)
    seen += V_BATCH * CHUNK
    ema = loss if ema is None else 0.9 * ema + 0.1 * loss
    if st % 25 == 0:
        log(f"step {st}/{END_STEP} loss {loss:.4f} ema {ema:.4f} acc {acc*100:.2f}% gnorm {gnorm:.2f} lr {lr:.4f} tokens_seen {seen:,} {time.time()-t0:.0f}s")
    if st % 250 == 0:
        ck = f"lens/runs/chat/{CK_PREFIX}_ep{st}.npz"
        if os.path.exists(ck):
            raise SystemExit(f"REFUSING to overwrite existing checkpoint {ck} - results are never destroyed")
        np.savez(ck, **p, __meta__=json.dumps({"V": V, "D": D, "H": H, "step": st, "ck_prefix": CK_PREFIX, "seed": SEED, "mem_slots": MEM_SLOTS, "mem_sym": int(os.environ.get("MEM_SYM", "1")),
                                               "target_radius": TARGET_RADIUS, "ortho": ORTHO, "ortho_scale": ORTHO_SCALE,
                                               "rng_state": rng.bit_generator.state,
                                               "ema": (None if ema is None else float(ema))}))
        log(f"checkpoint {ck}")

def held_out(n=None):
    n = EVAL_CHUNKS if n is None else n
    rr = np.random.default_rng(999); tl, ta = 0.0, []
    for _ in range(n):
        i = int(rr.integers(train_hi, N - CHUNK - 2))
        ch = np.asarray(ids[i:i + CHUNK], dtype=np.int64)[None, :]
        xs = p["emb"][ch[:, :-1]].astype(np.float64); T = xs.shape[1]
        hs = np.zeros((1, T + 1, H))
        Mm = None                      # bound unconditionally: an unbound name inside the loop is a crash waiting for a refactor
        if _MEM is not None:
            Mm = np.zeros((1, MEM_SLOTS, H))
        for t in range(T):
            h_t = np.tanh(xs[:, t] @ p["Wx"] + hs[:, t] @ p["Wh"] + p["b"])
            if _MEM is not None:
                h_t, Mm, _ = _mc_fwd(_MEM, h_t, Mm)
            hs[:, t + 1] = h_t
        pos_h = np.arange(T - SCORE_N, T)          # positions that actually exist in this window
        lg = hs[:, pos_h + 1][0] @ p["Wa"] + p["ba"]; lg[:, UNK] = -1e9
        m = lg.max(axis=1, keepdims=True); z = np.exp(lg - m); pr = z / z.sum(axis=1, keepdims=True)
        tg = ch[0, 1:][pos_h]
        tl += float(-np.log(pr[np.arange(len(tg)), tg] + 1e-12).mean()); ta.append(float((pr.argmax(axis=1) == tg).mean()))
    return tl / n, float(np.mean(ta))

def talk(prompt, n=20, rep=1.15):
    stoi = {w: i for i, w in enumerate(words)}
    cur = [stoi.get(t, UNK) for t in re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", prompt.lower())]
    h = np.zeros(H); used = {}
    Mm = np.zeros((1, MEM_SLOTS, H)) if _MEM is not None else None
    for i in cur:
        h = np.tanh(p["emb"][i].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
        if _MEM is not None:
            h, Mm, _ = _mc_fwd(_MEM, h[None, :], Mm); h = h[0]
    out = []
    for _ in range(n):
        lg = (h @ p["Wa"] + p["ba"]).astype(np.float64).copy(); lg[UNK] = -1e9
        for t, c in used.items(): lg[t] -= np.log(rep) * c
        nx = int(lg.argmax()); out.append(words[nx] if nx < V else "?"); used[nx] = used.get(nx, 0) + 1
        h = np.tanh(p["emb"][nx].astype(np.float64) @ p["Wx"] + h @ p["Wh"] + p["b"])
        if _MEM is not None:
            h, Mm, _ = _mc_fwd(_MEM, h[None, :], Mm); h = h[0]
    return " ".join(out)

vl, va = held_out()
log(f"HELD-OUT loss {vl:.4f} acc {va*100:.2f}% (train ema {0.0 if ema is None else ema:.4f}) gap {vl-(0.0 if ema is None else ema):+.4f}")
log("CAN IT TALK (greedy, unk masked):")
for q in ["Human: hello , how are you ?\n\nAssistant:", "Human: what is your name ?\n\nAssistant:",
          "Human: what is the capital of france ?\n\nAssistant:", "Human: tell me about the sea .\n\nAssistant:"]:
    log("  H: " + q.split(chr(10))[0].replace("Human: ", "") + "  ||  A: " + talk(q))
log(f"{CK_PREFIX} COMPLETE (radius {TARGET_RADIUS})")
