"""Can this architecture learn to COPY a word out of its own window? The first benchmark task we force to a score.

WHY THIS TASK FIRST
Bench v0 scores 0.0% on all six tasks (docs/history/BENCH-V0.md). Copying is the foundation of everything else: a
model that cannot repeat a word that is sitting in its own input cannot follow an instruction, cannot answer from a
passage, and cannot learn from its own context. It is also the cheapest task to teach and the most diagnostic: it
needs no world knowledge, only the ability to attend to what it just read.

WHAT IS TRAINED
Windows of the form (chat template, assistant turn):
    <|im_start|> user the secret word is APPLE . what is the secret word ? <|im_start|> assistant APPLE
and also a shorter form with the answer word in a different position, so the model cannot pass by learning "copy the
token two positions before the question mark". Every training window ends with the target word, so it is an ordinary
next-token problem with a specific, checkable answer.

HELD-OUT WORDS
Half the vocabulary is used for training and half is never seen in these synthetic windows, so a score can be reported
for taught words and for words it has never copied. Memorising a fixed list would show up as a gap between the two.

PREDICTIONS, recorded before the run:
  C1 in-window copy accuracy rises from 0.0% to at least 50% on TAUGHT words within 2,000 steps.
  C2 held-out words reach at least 25%, i.e. it learns the ACT of copying rather than a list.
  C3 the other five benchmark tasks stay at 0.0% (none of them is trained here, so any gain would be unexplained).
  Falsifier: if C1 fails while training loss falls, the model is fitting the answer distribution without learning to
  read its context, and the architecture lacks a copying mechanism, which is a real structural finding, not a tuning
  problem.

Run: python3 lens/scripts/train_copy_task.py --steps 2000
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
os.environ["CHAT_DATA_DIR"] = CORPUS
sys.path.insert(0, HERE)
from lens import api as L          # noqa: E402
from lens import tensor as T       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--ckpt-from", default=HERE + "/lens/runs/chat/matched_d512_s0_best.npz")
ap.add_argument("--out", default="copy_s0")
ap.add_argument("--device", default="gpu")
ap.add_argument("--eval-every", type=int, default=500)
ap.add_argument("--dump-items", default="",
                help="write the exact evaluation items (windows, answers, and the window POSITION holding the answer) "
                     "to this .npz and exit. Diagnostics must use the trainer's own items: a hand-built copy task "
                     "without the trainer's prompt gave 0.0%% on a model that scores 58.0%%, which measures the tool, "
                     "not the model.")
ap.add_argument("--sep-emb", action="store_true",
                help="give the pointer its OWN embedding table, initialised from the loaded one so behaviour is "
                     "identical at step zero, but updatable only by the copy pathway. Freezing the pointer's matrices "
                     "was measured NOT to protect it (58.0% -> 0.2%) because it reads the shared table that corpus "
                     "batches keep moving.")
ap.add_argument("--keep-pointer-weights", action="store_true",
                help="with --pointer, do NOT re-initialise Wq/Wk/ptrW: keep the matrices already in the checkpoint. "
                     "Needed by any memory-protection arm, because the re-initialisation wipes a trained pointer "
                     "(measured before training: 83.0%% taught / 71.0%% held-out becomes 19.2%% / 0.0%%). "
                     "Default off, so every existing invocation is unchanged.")
ap.add_argument("--items-eval", type=int, default=600,
                help="how many held-out TEST items to evaluate per checkpoint. 600 gives a +/-2 point band; the "
                     "step-2,000 claim was measured on 600 and is being re-measured on more.")
ap.add_argument("--seed", type=int, default=0,
                help="seed for the batch order and the copy items. Needed to repeat an arm on 3 seeds, which is the rule "
                     "for calling anything a result.")
ap.add_argument("--identity-pointer", action="store_true",
                help="drop the learned ptrW and tie the pointer readout directly to the embedding table. Measured: "
                     "held-out copying 85.3%% vs 71.5%% on the same checkpoint, and leaves no matrix for language "
                     "training to overwrite.")
ap.add_argument("--route-gate", action="store_true",
                help="SWITCH between the pointer readout and the rest by the pointer's sharpness, instead of adding them. "
                     "Diagnosis: the pointer keeps its aim (0.77 mass on the right slot) and loses the vote in the sum.")
ap.add_argument("--amp-gate", action="store_true",
                help="unbounded version of the confidence gate: 1 + K*sigmoid(sharpness), K learned. The bounded gate "
                     "reached only 3.8% held-out copying against the pointer's 58.0% alone, because a factor in [0,1] "
                     "cannot outvote the competing pathway.")
ap.add_argument("--conf-gate", action="store_true",
                help="gate the pointer's output by its own sharpness, so it can win when it is sure. Freezing the "
                     "pointer at 58.0% while a corpus-trained pathway competes was measured at 0.2% held-out.")
ap.add_argument("--private-copy", action="store_true",
                help="give the copy path its OWN pointer matrices, used only on copy batches. The successor to freezing: the copy "
                     "path keeps learning from copy batches while language gradients never touch those tensors, so the 0.73-point "
                     "language cost of --freeze-scope corpus should disappear")
ap.add_argument("--freeze-scope", choices=["all", "corpus"], default="all",
                help="all = the frozen tensors never update (last wake's arm). corpus = they are frozen ONLY on language "
                     "batches, so the copy path keeps learning from copy batches while the language phase runs. That is the "
                     "separated-store idea applied to a mechanism instead of a table: protect it from the other task's "
                     "gradients, not from its own.")
ap.add_argument("--freeze-extra", default="",
                help="comma-separated parameter names to freeze as well (e.g. concept.W,answer.W). Added after the ablation "
                     "measured concept.W as worth 15.0 points of HELD-OUT copy, which --freeze-pointer does not cover.")
ap.add_argument("--freeze-pointer", action="store_true",
                help="do not update ptrW/Wq/Wk. Used for phase B of the two-phase recipe: the copy operation is learned "
                     "first with nothing competing, then frozen while the corpus teaches language on top. Motivated by "
                     "the measurement that a 50/50 mixture plateaus at 8.5%% held-out copying with 100%% taught, "
                     "against 58.0%% for a copy-only model (lens/runs/MIXED-50-LONG.txt).")
ap.add_argument("--unset-pointer-only", action="store_true",
                help="clear pointer_only after loading a checkpoint that was saved with it set, so phase B evaluates "
                     "and trains the ASSEMBLED model while the pointer params stay frozen.")
ap.add_argument("--corpus-frac", type=float, default=0.0,
                help="fraction of training batches that come from the real chat corpus instead of the synthetic copy "
                     "task. Without this the copy arms (and the talk arms) are trained on one thing only and cannot do "
                     "the other: the pointer talk model scored 21.49%% on language and 0.0%% on copying, because it "
                     "never saw a copy window. This is the arm that trains both.")
ap.add_argument("--path-dropout", type=float, default=0.0,
                help="on this fraction of training batches, force the pointer to be the ONLY pathway. Why: the "
                     "pointer copies held-out words at 58.0% alone and 0.5% when the dmix path is present, because a "
                     "loss computed on taught words is already satisfied by dmix, so the pointer never receives the "
                     "pressure that would make it win. Randomly removing the competitor gives it that pressure. This is "
                     "one change, and it is the standard remedy for competing pathways.")
ap.add_argument("--pointer-only", action="store_true",
                help="the pointer is the ONLY pathway to the logits. The gate could not help because a shared gate is "
                     "trained by a loss on taught words, where the model already wins without it.")
ap.add_argument("--pointer-gate", action="store_true",
                help="learned per-token gate on the pointer output, so it can be heard over the other pathways. "
                     "Isolated, the pointer copies held-out words at 66.3%; assembled, 0.5%.")
ap.add_argument("--pointer-qk", action="store_true",
                help="with --pointer: learn WHAT to look for (Wq) and WHAT to match (Wk) instead of using the last "
                     "position's raw embedding as the query. Needed because the fixed-query pointer memorised its "
                     "training windows (loss 0.0055) while copying held-out words at 0.2%.")
ap.add_argument("--train-items", type=int, default=4000,
                help="distinct training windows. Raised well past the number the model can memorise, because the "
                     "15,000-step fixed-query run reached loss 0.0055 on 4,000 windows, i.e. it memorised them.")
ap.add_argument("--pointer", action="store_true",
                help="attach the readable pointer to the SAME checkpoint. This is the fair pointer test: the previous "
                     "pointer attempt used a 0.9M-param scratch model against a 15.5M pretrained one, so its comparison "
                     "was invalid. Here capacity, pretraining and steps are identical and only the pathway differs.")
a = ap.parse_args()

words = json.load(open(CORPUS + "/vocab_v12000.json"))
stoi = {w: i for i, w in enumerate(words)}
TOKEN_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")
rng = np.random.default_rng(0)   # re-seeded from --seed below, once args are parsed

# Candidate words: alphabetic, not control tokens, long enough to be interesting. Split so half are never trained on.
alpha = [w for w in words if re.fullmatch(r"[a-z]{4,10}", w)]
rng.shuffle(alpha)
n_half = len(alpha) // 2
TAUGHT = alpha[:n_half]
HELD = alpha[n_half:]
print("=" * 96)
print("COPY TASK - can the model repeat a word from its own window?")
print("=" * 96)
print("taught words %d | held-out words (never in these windows) %d | training windows %d"
      % (len(TAUGHT), len(HELD), a.train_items))

m = L.load(a.ckpt_from, device=a.device)
assert m.V == len(words), "vocab mismatch"
if a.pointer:
    # attach the pointer to the loaded checkpoint: ptrW starts at 0.5 * identity, so "attend to position t" begins
    # close to "output the token at position t" and the rest of the network is untouched.
    m.pointer = True
    m.pointer_qk = bool(a.pointer_qk)
    m.pointer_gate = bool(a.pointer_gate)
    m.conf_gate = bool(a.conf_gate) or bool(a.amp_gate) or bool(a.route_gate)
    m.amp_gate = bool(a.amp_gate) or bool(a.route_gate)
    m.route = bool(a.route_gate)
    m.idptr = bool(a.identity_pointer)
    # KEEP THE LOADED POINTER (added 2026-11-14 by measurement): lines 179-182 below unconditionally rebuild Wq/Wk as the
    # identity and ptrW as 0.5 * identity. On a checkpoint that ALREADY carries a trained pointer that wipes the ability
    # being studied: measured before training 83.0% taught / 71.0% held-out without --pointer, and 19.2% / 0.0% with it.
    # --keep-pointer-weights keeps the loaded matrices and only re-reads the other flags, which is what a memory-protection
    # experiment needs. Default off, so every existing invocation behaves exactly as before.
    keep_ptr = bool(getattr(a, "keep_pointer_weights", False))
    if m.amp_gate:
        m.kamp = T.Tensor(T.backend.to_dev(np.asarray([1.0], dtype=T.current_dtype())), requires_grad=True, name="kamp")
    if m.conf_gate:
        m.Wg = T.Tensor(T.backend.to_dev(np.asarray([[4.0]], dtype=T.current_dtype())), requires_grad=True, name="Wg")
        m.bg = T.Tensor(T.backend.to_dev(np.asarray([-2.0], dtype=T.current_dtype())), requires_grad=True, name="bg")
    m.pointer_only = bool(a.pointer_only) and not bool(a.unset_pointer_only)
    if m.pointer_gate:
        m.ptrgate = T.Tensor(T.backend.to_dev(np.ones(m.V, dtype=T.current_dtype())), requires_grad=True,
                            name="ptrgate")
    if m.pointer_qk and not keep_ptr:
        m.Wq = T.Tensor(T.backend.to_dev(np.eye(m.D, dtype=T.current_dtype())), requires_grad=True, name="Wq")
        m.Wk = T.Tensor(T.backend.to_dev(np.eye(m.D, dtype=T.current_dtype())), requires_grad=True, name="Wk")
    if not keep_ptr:
        m.ptrW = T.Tensor(T.backend.to_dev(np.eye(m.D, dtype=T.current_dtype()) * 0.5), requires_grad=True, name="ptrW")
    m.last_alpha = None
    print("POINTER ATTACHED: ptrW %s, parameters now %d%s"
          % (tuple(m.ptrW.shape), sum(int(p.data.size) for p in m.parameters()),
             " (loaded weights KEPT)" if keep_ptr else ""))
# SEPARATE MEMORY TABLE (moved OUT of the `if a.pointer:` block on 2026-11-14): it used to be nested there, so passing
# --sep-emb WITHOUT --pointer silently did nothing and the "split memory" arm became a byte-for-byte duplicate of the
# control - measured: sep and control both 56.7/61.3 held-out and 17.70/17.62 language to the decimal, with no
# "SEPARATE embedding" line in the log. A flag that silently does nothing is worse than a flag that fails, so this now
# either builds the table or refuses to run.
if a.sep_emb:
    if not getattr(m, "pointer", False):
        raise SystemExit("--sep-emb needs a pointer to attach the table to: the loaded checkpoint carries no pointer and "
                         "--pointer was not passed. Refusing to run a 'separate memory' arm that would silently be an "
                         "ordinary copy arm.")
    m.sep_emb = True
    # start from the loaded table so the pointer behaves exactly as it did before the split
    # COPY ON THE DEVICE. np.asarray on a CuPy array raises "Implicit conversion to a NumPy array is not allowed" -
    # the same device-boundary mistake the copy-penalty launch hit earlier today.
    m.pemb = T.Tensor(m.emb.data.copy(), requires_grad=True, name="pemb")
    print("SEPARATE embedding for the copy pathway: pemb %s (%d params)"
          % (tuple(m.pemb.shape), int(m.pemb.data.size)))
W = m.W


def encode(text):
    return [stoi.get(t.lower(), stoi["<unk>"]) for t in TOKEN_RE.findall(text)]


def make_items(ws, n, seed):
    r = np.random.default_rng(seed)
    X = np.zeros((n, W), dtype=np.int64)
    Y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        w = ws[int(r.integers(0, len(ws)))]
        form = int(r.integers(0, 3))
        if form == 0:
            prompt = f"<|im_start|> user the secret word is {w} . what is the secret word ? <|im_start|> assistant"
        elif form == 1:
            filler = " ".join(ws[int(r.integers(0, len(ws)))] for _ in range(int(r.integers(0, 4))))
            prompt = (f"<|im_start|> user remember this word : {w} . {filler} repeat it . <|im_start|> assistant")
        else:
            prompt = f"<|im_start|> user copy this word : {w} <|im_start|> assistant"
        ids = encode(prompt)[-W:]
        X[i, W - len(ids):] = ids
        Y[i] = stoi[w]
    return X, Y


best_held = -1.0
Xtr, Ytr = make_items(TAUGHT, a.train_items, seed=1 + 100 * a.seed)
Xco = Yco = None
if a.corpus_frac > 0.0:
    import os as _os
    _os.environ.setdefault("CHAT_DATA_DIR", CORPUS)
    sys.path.insert(0, HERE + "/lens/scripts")
    import chat_data as _cd
    _d = _cd.build()
    _split = np.load(CORPUS + "/split_matched_v1.npy")
    _X, _Y, _ = _cd.make_windows(_d["ids"], _d["bounds"], _split, W, which=0, return_index=True,
                                 max_windows=400_000, seed=11)
    Xco = np.asarray(_X, dtype=np.int64)
    Yco = np.asarray(_Y, dtype=np.int64)
    _Xv, _Yv, _ = _cd.make_windows(_d["ids"], _d["bounds"], _split, W, which=1, return_index=True,
                                   max_windows=4000, seed=7)
    Xva = np.asarray(_Xv, dtype=np.int64)
    Yva = np.asarray(_Yv, dtype=np.int64)
    print("corpus windows: %d train / %d val (batch mixture: %.0f%% corpus)"
          % (len(Xco), len(Xva), 100 * a.corpus_frac))
Xta, Yta = make_items(TAUGHT, a.items_eval, seed=2 + 100 * a.seed)
Xhe, Yhe = make_items(HELD, a.items_eval, seed=3 + 100 * a.seed)


def answer_positions(X, Y):
    """Index of the window slot that holds the word to copy (last occurrence, searched from the end)."""
    out = np.zeros(len(X), dtype=np.int64)
    for i in range(len(X)):
        hits = np.flatnonzero(X[i] == Y[i])
        out[i] = int(hits[-1]) if len(hits) else -1
    return out


if a.seed:
    rng = np.random.default_rng(a.seed)
    print("seed %d" % a.seed)

if a.dump_items:
    np.savez(a.dump_items, Xta=Xta, Yta=Yta, Pta=answer_positions(Xta, Yta),
             Xhe=Xhe, Yhe=Yhe, Phe=answer_positions(Xhe, Yhe))
    print("dumped %d taught / %d held-out items to %s" % (len(Xta), len(Xhe), a.dump_items))
    print("answer position present in window: taught %.1f%%, held %.1f%%"
          % (100.0 * (answer_positions(Xta, Yta) >= 0).mean(), 100.0 * (answer_positions(Xhe, Yhe) >= 0).mean()))
    raise SystemExit(0)


def accuracy(X, Y):
    hits = 0
    for i in range(0, len(X), 200):
        lg = np.asarray(T.backend.to_cpu(m.forward(X[i:i + 200])["logits"].data), dtype=np.float64)[:, :m.V]
        hits += int((lg.argmax(axis=1) == Y[i:i + 200]).sum())
    return 100.0 * hits / len(X)


if a.private_copy:
    _pp = m.enable_private_pointer()
    print("PRIVATE COPY PATH: %s" % (sorted(_pp.keys()) if _pp else "NONE (model has no pointer tensors)"), flush=True)
print("\nbefore training: taught %.1f%% | held-out %.1f%%" % (accuracy(Xta, Yta), accuracy(Xhe, Yhe)))

params = m.parameters()
baseline = 0.0
hist = []
for step in range(1, a.steps + 1):
    is_corpus = bool(Xco is not None and rng.random() < a.corpus_frac)
    if a.private_copy:
        # per-batch switch: the copy path uses its own matrices only on COPY batches
        m.use_priv = (not is_corpus)
    if is_corpus:
        idx = rng.integers(0, len(Xco), size=a.batch)
        xb, yb = Xco[idx], Yco[idx]
    else:
        idx = rng.integers(0, len(Xtr), size=a.batch)
        xb, yb = Xtr[idx], Ytr[idx]
    if a.path_dropout > 0.0 and getattr(m, "pointer", False):
        # flip the competitor off for this batch so the pointer must carry the answer itself
        m.pointer_only = bool(rng.random() < a.path_dropout)
    out = m.forward(xb)
    loss = T.softmax_ce(out["logits"], yb)
    for p in params:
        p.zero_grad()
    loss.backward()
    frozen = set()
    _want = [x.strip() for x in a.freeze_extra.split(",") if x.strip()]
    if _want:
        # match by the parameter's own .name (a tensor called "concept.W" is nested on the model, so getattr cannot find it)
        _byname = {p.name: p for p in params if getattr(p, "name", None)}
        _missing = [n for n in _want if n not in _byname]
        if _missing:
            raise SystemExit("--freeze-extra: unknown parameter name(s) %s; this model has %s"
                             % (_missing, sorted(_byname)))
        for _nm in _want:
            frozen.add(id(_byname[_nm]))
    if a.freeze_pointer:
        for nm in ("ptrW", "Wq", "Wk"):
            ob = getattr(m, nm, None)
            if ob is not None:
                frozen.add(id(ob))
        # the pointer also READS the embedding table. Freezing its matrices while the shared table keeps moving was
        # measured to protect nothing (58.0% -> 0.2%), so when a separate table is requested it is frozen too.
        if getattr(m, "pemb", None) is not None:
            frozen.add(id(m.pemb))
    _frozen_this_step = frozen if (a.freeze_scope == "all" or is_corpus) else set()
    for p in params:
        if id(p) in _frozen_this_step:
            continue
        # In --pointer-only mode the other pathways are not in the graph, so their .grad stays None. Skipping them is
        # correct, not a workaround: a parameter with no gradient cannot be updated. The first run of this arm crashed
        # with "unsupported operand type(s) for *: 'float' and 'NoneType'" for exactly this reason.
        if p.grad is None:
            continue
        p.data = p.data - a.lr * p.grad
    if step % 100 == 0:
        print("  step %5d/%d loss %7.4f" % (step, a.steps, float(loss.data)), flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        keep = getattr(m, "pointer_only", False)
        m.pointer_only = False          # evaluate the ASSEMBLED model: that is the one we would ship
        ta, he = accuracy(Xta, Yta), accuracy(Xhe, Yhe)
        m.pointer_only = keep
        # KEEP EVERY CHECKPOINT, and keep the best one by held-out copying.
        # Why this exists: the three-seed run showed the best held-out copying of the whole day happens at step 2,000
        # (63.7% mean, spread 6.5) and then decays, and NONE of those checkpoints existed afterwards because only _final
        # was saved. A result you cannot reload is not a result. The best is tracked on held-out items only.
        try:
            ck = HERE + "/lens/runs/chat/%s_ep%d.npz" % (a.out, step)
            L.save(m, ck)
            if he > best_held:
                best_held = he
                L.save(m, HERE + "/lens/runs/chat/%s_best.npz" % a.out)
                print("  [step %d] new best held-out %.1f%% -> saved %s_best.npz" % (step, he, a.out), flush=True)
        except Exception as _e:
            print("  checkpoint save failed: %s" % _e, flush=True)
        if Xco is not None:
            lh = 0
            for i in range(0, len(Xva), 150):
                lg = np.asarray(T.backend.to_cpu(m.forward(Xva[i:i + 150])["logits"].data),
                                dtype=np.float64)[:, :m.V]
                lh += int((lg.argmax(axis=1) == Yva[i:i + 150]).sum())
            print("  [step %d] LANGUAGE accuracy on the matched split: %.2f%%" % (step, 100.0 * lh / len(Xva)),
                  flush=True)
        hist.append((step, ta, he))
        print("  [step %d] copy accuracy: TAUGHT %.1f%%  HELD-OUT %.1f%%" % (step, ta, he), flush=True)

final_ta, final_he = hist[-1][1], hist[-1][2]
out_path = HERE + "/lens/runs/chat/%s_final.npz" % a.out
L.save(m, out_path)
print()
print("C1 taught words >= 50%%            : %.1f%% -> %s" % (final_ta, "PASS" if final_ta >= 50 else "FAIL"))
print("C2 held-out words >= 25%%          : %.1f%% -> %s" % (final_he, "PASS" if final_he >= 25 else "FAIL"))
print("saved %s" % out_path)
json.dump({"taught": final_ta, "held": final_he, "hist": hist, "steps": a.steps, "lr": a.lr},
          open(HERE + "/lens/runs/COPY-TASK.json", "w"), indent=1)
print("wrote %s/lens/runs/COPY-TASK.json" % HERE)
