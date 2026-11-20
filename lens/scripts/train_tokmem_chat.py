"""Train the real model WITH the token-space bank, jointly, on the real chat corpus. K=0 is the no-bank control.

His instruction: memory must be part of the model and be trained DURING training, and it must be readable. This driver is the
joint trainer; the readout of what the slots hold at the end of training is part of the result, not a bonus.
"""
import json, os, sys, time
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, P)
import lens.tokmem as TM
import lens.train_tokmem as TT

W = P + "/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
words = json.load(open(W + "/vocab_v12000.json"))
V = len(words)
UNK = words.index("<unk>") if "<unk>" in words else 0
N = len(ids)
VAL_TOKENS = 500_000
train_hi = N - VAL_TOKENS

D = int(os.environ.get("D", "128"))
H = int(os.environ.get("H", "256"))
K = int(os.environ.get("K", "16"))
STEPS = int(os.environ.get("STEPS", "600"))
BATCH = int(os.environ.get("BATCH", "16"))
CHUNK, SCORE = 128, 64
LR0 = float(os.environ.get("LR0", "0.03"))
CLIP = float(os.environ.get("CLIP", "1.0"))
SEED = int(os.environ.get("SEED", "0"))
TIE = os.environ.get("TIE", "0") == "1"
BANK_IMPL = os.environ.get("BANK_IMPL", "tokmem")
TT.BANK_IMPL = BANK_IMPL   # FLAW 1 repair: answer from the token embeddings, no H x V table
CK_PREFIX = os.environ.get("CK_PREFIX", "tokmem")
LOG = os.environ.get("LOG", "lens/runs/TOKMEM.txt")
EVAL_CHUNKS = int(os.environ.get("EVAL_CHUNKS", "104"))


def log(m):
    line = time.strftime("%F %T") + " | " + m
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


p = {k: v.astype(np.float64) for k, v in TT.init_model(V, D, H, seed=SEED, tie=TIE).items()}
if K > 0:
    _init_bank = TM.init_params(H, D, V, K, seed=SEED) if BANK_IMPL == "tokmem" else __import__("lens.winmem", fromlist=["init_params"]).init_params(H, D, K, seed=SEED)
# AGE KEY (opt-in, 2026-11-19): the readable window bank's read had no position/age term, so a full window read as a blend whose nearest real token is one of
# the K only 5.0% of the time at K=16. On the delayed-recall probe the key took delay-8 recall from 20.61% to 85.61% (+65.01) replicated at three seeds. This
# flag adds it end-to-end: age_emb starts at ZERO, which is a verified bit-exact no-op, so the arm begins identical to its control and diverges only if training
# moves the key. K*H = 2048 params at K=8 H=256, i.e. 0.12% of a 1.68M model.
AGE_KEY = int(os.environ.get("AGE_KEY", "0"))
# RANK BOOST (2026-11-19 20:45): the model is a top-50 predictor - ranks 21-50 at 24.05%, 50-100 at 0.22%, 100-500 at exactly 0.00% over 1,100 positions.
# RANK_BOOST up-weights positions whose TARGET ranks at or below RANK_MIN, and only those, so it targets the cliff without re-weighting the whole
# vocabulary (the rarity arms that did the latter were refuted with a dose-response). The weighted loss gradient is verified: worst abs 3.366e-10 over
# 84 params, and uniform weights reproduce the unweighted loss to 0.000e+00.
# TARGET OFFSET: how many steps ahead the supervised token sits. 1 = the shipped next-token objective; 2+ makes the target
# unreadable from the immediately preceding token, which is the only condition under which a memory window has anything to sell.
TOFF = int(os.environ.get("TARGET_OFFSET", "1"))
if TOFF < 1:
    raise SystemExit("TARGET_OFFSET must be >= 1")
RANK_BOOST = float(os.environ.get("RANK_BOOST", "1.0"))
RANK_MIN = int(os.environ.get("RANK_MIN", "50"))
_rank_of = None
if RANK_BOOST > 1.0:
    _cnt = np.load(os.path.join(os.path.dirname(__file__), "..", "..", "lens", "runs", "token_counts_v12000.npy")).astype(np.float64)
    _ord = np.argsort(-_cnt)
    _rank_of = np.empty(V, dtype=np.int64)
    _rank_of[_ord] = np.arange(V)
if BANK_IMPL != "window" and AGE_KEY:
    raise SystemExit("AGE_KEY=1 requires BANK_IMPL=window; refusing to run a flag that does nothing")
if AGE_KEY:
    # AGE_INIT (2026-11-19 18:35): the first end-to-end arm initialised age_emb at ZERO. It trained (|sum| 0.4544 -> 0.4617 over 250 steps) but only
    # reached max|.| 0.0025, while the keys it is added to have RMS 0.3987 - the age term was 0.1% of the key scale, a ratio of 1117x, so the
    # attention could not separate ages and the arm behaved EXACTLY like its control at every matched step (mean paired diff -0.004 pts, sd 0.11).
    # That is a null experiment, not a negative result. AGE_INIT sets the initial RMS to the measured key scale instead of zero.
    AGE_INIT = float(os.environ.get("AGE_INIT", "0"))
    if AGE_INIT > 0:
        _arng = np.random.default_rng(SEED + 9001)
        _init_bank["age_emb"] = (_arng.standard_normal((K, H)) * AGE_INIT).astype(np.float32)
    else:
        _init_bank["age_emb"] = np.zeros((K, H), dtype=np.float32)
# ---- RESUME (2026-11-19). This trainer had NO resume path: passing RESUME= was silently ignored and it trained from step 0, and there was no
# schedule restore either, so even a weight load would have re-warmed lr from LR0 (the bug fixed in train_scan9.py with SCHED_START/SCHED_TOTAL).
# That broke the standing requirement "one-switch stop/start that loses nothing" and cost an arm its last 975 steps when the machine was
# force-shut down. Semantics below: STEPS is the ABSOLUTE endpoint, the step number is read from the checkpoint's filename, and lr is computed
# from the absolute step against that same endpoint, so a resumed run follows the schedule the uninterrupted run would have followed.
RESUME = os.environ.get("RESUME", "")
RESUME_CHECK = os.environ.get("RESUME_CHECK", "0") == "1"
START_STEP = 0
if RESUME:
    if not os.path.exists(RESUME):
        raise SystemExit("RESUME REFUSED: no such file %s" % RESUME)
    _z = np.load(RESUME, allow_pickle=False)
    _missing = [k for k in p if k not in _z.files]
    _missing += [k for k in _init_bank if ("bank_" + k) not in _z.files]
    if _missing:
        raise SystemExit("RESUME REFUSED: checkpoint is missing %d tensors: %s" % (len(_missing), _missing[:8]))
    for k in p:
        p[k] = _z[k].astype(np.float32)
    for k in _init_bank:
        _init_bank[k] = _z["bank_" + k].astype(np.float32)
    _m = __import__("re").search(r"_ep(\d+)\.npz$", RESUME)
    if not _m:
        raise SystemExit("RESUME REFUSED: cannot read the step number from the filename %s" % RESUME)
    START_STEP = int(_m.group(1))
    if START_STEP >= STEPS:
        raise SystemExit("RESUME REFUSED: checkpoint is at step %d, endpoint is %d - nothing to do" % (START_STEP, STEPS))
    _lr0_step = LR0 * (1.0 - 0.9 * START_STEP / max(1, STEPS - 1))
    log("RESUME: loaded %d model + %d bank tensors from %s; continuing steps %d..%d; lr at first resumed step %.6f (absolute schedule, no re-warm); ema is NOT in the checkpoint so it restarts from this run's first loss, and the RNG/batch order is NOT restored - this continues the WEIGHTS faithfully but not the exact batch stream, so it is not bit-identical to an uninterrupted run (the same caveat that was falsified as 'bit-exact' in train_scan9)"
        % (len(p), len(_init_bank), RESUME, START_STEP + 1, STEPS, _lr0_step))
    if RESUME_CHECK:
        log("RESUME CHECK OK: every tensor matched, schedule anchored, nothing trained (RESUME_CHECK=1)")
        raise SystemExit(0)

# THE BANK IS BUILT HERE, INDEPENDENT OF RESUME (fixed 2026-11-19 18:50). The previous patch left this line inside the `if RESUME:` branch,
# so every non-resume run built bank = {} - parameters_bank 0, the window bank silently disabled. My own 1-step launch check printed
# params_bank=0 and caught it before the 6000-step arm spent hours training with no memory at all. The K>0 condition is the original one.
if K > 0:
    bank = {k: v.astype(np.float64) for k, v in _init_bank.items()}
else:
    bank = {}
pos = np.arange(CHUNK - SCORE, CHUNK)
rng = np.random.default_rng(SEED)

nbank = sum(v.size for v in bank.values())
log("RANK_BOOST=%.2f RANK_MIN=%d TARGET_OFFSET=%d" % (RANK_BOOST, RANK_MIN, TOFF))
log("AGE_KEY=%d AGE_INIT=%.4f" % (int(os.environ.get("AGE_KEY", "0")), float(os.environ.get("AGE_INIT", "0"))))
log("RUN start: prefix=%s K=%d D=%d H=%d params_model=%s params_bank=%s batch=%d steps=%d lr0=%s%s"
    % (CK_PREFIX, K, D, H, format(sum(v.size for v in p.values()), ","), format(nbank, ","), BATCH, STEPS, LR0,
       "  [NO-BANK CONTROL]" if K == 0 else ""))

ema = None
t0 = time.time()
for st in range(START_STEP + 1, STEPS + 1):
    i = int(rng.integers(0, max(1, train_hi - CHUNK * BATCH - 2)))
    ch = np.stack([np.asarray(ids[i + b * CHUNK: i + (b + 1) * CHUNK + TOFF], dtype=np.int64) for b in range(BATCH)])
    # ABSOLUTE schedule: identical to what the uninterrupted run would have used at this step, so a resume never re-warms the learning rate
    lr = LR0 * (1.0 - 0.9 * (st - 1) / max(1, STEPS - 1))
    if _rank_of is not None:
        _tg = ch[:, 1:][:, pos]
        _pos_w = 1.0 + (RANK_BOOST - 1.0) * (_rank_of[_tg] >= RANK_MIN).astype(np.float64)
    else:
        _pos_w = None
    loss, acc, (g, gbank), _, raw = TT.forward_backward(p, bank, ch, pos, UNK, K, clip=CLIP, tie=TIE, pos_w=_pos_w, target_offset=TOFF)
    TT.apply_update(p, bank, g, gbank, lr, CLIP)
    ema = loss if ema is None else 0.9 * ema + 0.1 * loss
    if st % 25 == 0:
        log("step %d/%d loss %.4f ema %.4f acc %.2f%% gnorm %.2f lr %.4f %ds"
            % (st, STEPS, loss, ema, acc * 100, raw, lr, time.time() - t0))
    # SAVE AT THE END TOO, not only on multiples of 250 (2026-11-19). The tied/untied arms ran to 600, which is not a multiple
    # of 250, so the graded endpoint left NO weights on disk: the reported held-out numbers had nothing behind them to re-check
    # or reuse. A finished run must always leave its final weights.
    if st % 250 == 0 or st == STEPS:
        ck = f"lens/runs/chat/{CK_PREFIX}_K{K}_ep{st}.npz"
        np.savez(ck, **p, **{("bank_" + k): v for k, v in bank.items()},
                 __meta__=json.dumps({"step": st, "K": K, "D": D, "H": H, "V": V, "seed": SEED,
                                      "rng_state": rng.bit_generator.state, "ema": float(ema)}))
        log("checkpoint %s" % ck)


def held_out(n=EVAL_CHUNKS):
    # THE CONSTANT IS COMPUTED HERE, ON THE SAME WINDOWS, WITH THE SAME DENOMINATOR AS THE MODEL (2026-11-19).
    # Root cause of a published error: this function returns accuracy with <unk> targets EXCLUDED (forward_backward weights them out,
    # wts = (tg != UNK)), while the band evaluator reports a constant over ALL positions - and lets the constant guess <unk>, which the
    # model never can because lg[UNK] = -1e9. Comparing the two produced "14.75 clears the 14.70 constant" for a model that is actually
    # BELOW it. <unk> is 5.19% of the validation region, so the mismatch is ~0.77 points - larger than most effects this project hunts.
    # Every run from now on reports model, constant and verdict together, computed in one pass.
    rr = np.random.default_rng(999)
    tot, cor, cnt = 0.0, 0, 0
    con_cor, con_cnt = 0, 0
    for _ in range(n):
        i = int(rr.integers(train_hi, N - CHUNK - 2))
        ch = np.asarray(ids[i:i + CHUNK + TOFF], dtype=np.int64)[None, :]
        # the held-out score MUST use the same target offset as training, or it grades a different task than the one being trained
        l, a, _, _, _ = TT.forward_backward(p, bank, ch, pos, UNK, K, want_grads=False, tie=TIE, target_offset=TOFF)
        tot += l
        cor += int(round(a * len(pos)))
        cnt += len(pos)
        tgt = ch[0, pos + 1]
        nz = tgt != UNK
        vals, cts = np.unique(tgt, return_counts=True)
        guess = int(vals[np.argmax(cts)])
        con_cor += int((guess == tgt[nz]).sum()); con_cnt += int(nz.sum())
    return tot / n, cor / max(cnt, 1), con_cor / max(con_cnt, 1)


vl, va, vc = held_out()
log("HELD-OUT loss %.4f acc %.2f%% (train ema %.4f) gap %+.4f" % (vl, va * 100, ema, vl - ema))
log("HELD-OUT vs CONSTANT (same windows, same <unk>-excluded denominator): model %.2f%% | constant %.2f%% | delta %+.2f -> %s"
    % (va * 100, vc * 100, (va - vc) * 100, "BEATS constant" if va > vc else "BELOW constant"))

if K > 0 and BANK_IMPL == "window":
    # WHAT DOES THE WINDOW HOLD? It holds real tokens, so there is nothing to decode - print the words directly.
    rr = np.random.default_rng(4242)
    i = int(rr.integers(train_hi, N - CHUNK - 2))
    tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
    emb = p["emb"].astype(np.float64)
    hs_all = np.zeros((CHUNK - 1, H)); h = np.zeros(H)
    for t in range(CHUNK - 1):
        h = np.tanh(emb[tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"]); hs_all[t] = h
    _, cache = __import__("lens.winmem", fromlist=["forward_sequence"]).forward_sequence(bank, emb, hs_all, tok[:-1], K)
    C, filled = cache[-1][5], cache[-1][7]
    log("WHAT THE WINDOW HOLDS (it is a window of real tokens, so this needs no decoding):")
    dec = []
    for s in range(K):
        if filled[s]:
            j = int(np.argmin(((emb - C[s]) ** 2).sum(axis=1)))
            dec.append(words[j])
        else:
            dec.append("(empty)")
    log("  window: " + " | ".join(dec))
elif K > 0:
    # WHAT DOES THE BANK HOLD? Decode the slots after reading a real held-out window.
    rr = np.random.default_rng(4242)
    i = int(rr.integers(train_hi, N - CHUNK - 2))
    tok = np.asarray(ids[i:i + CHUNK], dtype=np.int64)
    emb = p["emb"].astype(np.float64)
    hs = np.zeros((CHUNK - 1, H))
    for t in range(CHUNK - 1):
        pass
    hs_all = np.zeros((CHUNK - 1, H))
    h = np.zeros(H)
    for t in range(CHUNK - 1):
        h = np.tanh(emb[tok[t]] @ p["Wx"] + h @ p["Wh"] + p["b"])
        hs_all[t] = h
    out, cache = TM.forward_sequence(bank, emb, hs_all, tok[:-1], K)
    dec = TM.decode(bank, emb, cache)
    log("WHAT THE SLOTS HOLD (nearest vocabulary word to each slot's content):")
    for s, pairs in enumerate(dec):
        log("  slot %2d: %-16s sim %.3f   runner-up: %-16s sim %.3f"
            % (s, repr(words[pairs[0][0]]), pairs[0][1], repr(words[pairs[-1][0]]), pairs[-1][1]))

# ---- SELF-CHECK: re-score the FINAL CHECKPOINT with the independent evaluator and compare it to this run's own number.
# This closes two failures that both cost a rerun today: a graded endpoint whose weights were never saved (the save-on-multiple-of-250
# bug), and an evaluator that could not read the architecture it was judging (KeyError 'Wa' on the tied readout). If the independent
# tool cannot read the file, or the number disagrees by more than 2 points, that is logged loudly instead of being discovered later.
try:
    import subprocess as _sp
    _final = "lens/runs/chat/%s_K%d_ep%d.npz" % (CK_PREFIX, K, STEPS)
    _env = dict(os.environ)
    _env["EVAL_CHUNKS"] = str(EVAL_CHUNKS)
    _env.pop("PYTHONPATH", None); _env.pop("PYTHONHOME", None)
    _out = _sp.run([".venv-gpu/bin/python3", "-u", "tools/eval_any.py", _final],
                   capture_output=True, text=True, env=_env, timeout=900).stdout.strip()
    _last = [l for l in _out.splitlines() if _final.split("/")[-1] in l]
    if not _last:
        log("SELF-CHECK FAILED: the independent evaluator produced no line for %s. Its output was: %s" % (_final, _out[-300:]))
    else:
        import re as _re
        _m = _re.search(r"overall\s+([0-9.]+)%", _last[-1])
        _ind = float(_m.group(1)) if _m else float("nan")
        _own = va * 100
        _gap = abs(_ind - _own)
        log("SELF-CHECK: independent evaluator overall %.2f%% vs this run's %.2f%% (gap %.2f) -> %s"
            % (_ind, _own, _gap, "CONSISTENT" if _gap <= 2.0 else "MISMATCH - investigate before quoting"))
except Exception as _e:
    log("SELF-CHECK could not run (%s: %s)" % (type(_e).__name__, _e))
log("%s COMPLETE" % CK_PREFIX)
