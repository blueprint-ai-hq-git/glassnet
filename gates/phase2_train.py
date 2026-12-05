"""PHASE 2 — main run: concept/rule/answer architecture on Fashion-MNIST.

Manual hyperparameters (Phase 3 automates them). Same schedule as the
Phase 1 baseline (10 epochs, batch 128, lr 0.1) so the ONLY change is the
architecture. Joint loss: class CE + alpha*concept BCE + lam*L1 on rule
connections. Weak connections pruned afterwards (top-`keep` per rule).

Run:  python3 phase2_train.py --seeds 0 1 2
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from glassnet.tensor import Tensor  # noqa: E402
from glassnet.optim import SGD  # noqa: E402
from glassnet.data import load as load_pixels  # noqa: E402
from glassnet.concepts import load as load_concepts  # noqa: E402
from glassnet.eval import accuracy, auroc  # noqa: E402
from glassnet.gates import gate1  # noqa: E402
from glassnet.phase2_model import GlassNetPhase2  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs", "phase2")
DATA_DIR = os.path.join(HERE, "data")


def train_seed(seed, args, Xtr, ytr, Ctr, Xte, yte, Cte, outdir, watcher=None):
    """Train one seed. watcher(info: dict) is called every 100 batches —
    that's where Phase 3's auto-pilot plugs in."""
    net = GlassNetPhase2(K=args.K, R=args.R, rng=np.random.default_rng(seed))
    if args.rule_linear:
        net.rule_linear = True
        print("[arch] LINEAR rules (no sigmoid saturation)", flush=True)
    if args.cdrop > 0.0:
        net.concept_dropout = float(args.cdrop)
        print("[arch] concept dropout p=%.2f (training only; evaluation uses the full concept vector)" % args.cdrop, flush=True)
    if args.center_rules:
        net.center_rules = True
        print("[arch] centered rule outputs: answer reads (rule - 0.5)", flush=True)
    _mul = {"concept": args.lmul} if args.lmul != 1.0 else None
    _params = net.parameters()
    if args.nobias:
        if hasattr(net, "rules") and not getattr(net, "no_rules", False):
            net.rules.b.data = net.rules.b.data * 0.0
        _params = [p for p in _params if p.name != "rules.b"]
        print("[opt] rule bias disabled: rules.b fixed at 0 and excluded from the optimiser", flush=True)
    opt = SGD(_params, lr=args.lr, lr_mul=_mul)
    # RULE-LAYER MASK (2026-11-14): concepts named in --rule-idle may not be read by any rule. Their rows in rules.W are zeroed
    # after every optimiser step, while the concept layer keeps training on all labels. This isolates the channel through which
    # concepts that no rule reads still influence accuracy.
    _idle_rows = []
    if getattr(args, "rule_idle", "") and getattr(net, "rules", None) is not None:
        _allnames = [n.strip() for n in (getattr(args, "concept_names", "") or "").split(",") if n.strip()]
        if not _allnames:
            import glassnet.concepts as _kc
            _allnames = list(_kc.NAMES)[:net.rules.W.data.shape[0]]
        for _n in [x.strip() for x in args.rule_idle.split(",") if x.strip()]:
            if _n in _allnames:
                _idle_rows.append(_allnames.index(_n))
            else:
                raise SystemExit("REFUSING TO RUN: --rule-idle names %r which is not in the concept set %s" % (_n, _allnames))
        if _idle_rows:
            print("[mask] the rule layer may NOT read: %s" % ", ".join(_allnames[i] for i in _idle_rows), flush=True)
    if _mul:
        print("[opt] concept-layer lr = %.4f (global lr %.4f x %.2f)" % (args.lr * args.lmul, args.lr, args.lmul), flush=True)
    rng_data = np.random.default_rng(seed * 777 + 1)
    n = Xtr.shape[0]
    rows = []
    step = 0
    best_test = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = rng_data.permutation(n)
        tot_loss, tot_ce, tot_cb, tot_l1, tot_correct, nb = 0.0, 0.0, 0.0, 0.0, 0, 0
        net.training = True if args.cdrop > 0.0 else False
        for i in range(0, n, args.batch):
            idx = order[i:i + args.batch]
            xb, yb, cb_t = Xtr[idx], ytr[idx], Ctr[idx]
            xb_t = Tensor(xb, name="batch")
            opt.zero_grad()
            f = net.forward(xb_t)
            total, ce, cb, l1 = net.loss(xb_t, yb, cb_t, alpha=args.alpha,
                                         lam=args.lam, return_parts=True, f=f,
                                         cov_lam=args.cov, cov_margin=args.cov_margin,
                                         rfloor=args.rfloor, varfloor=args.varfloor)
            total.backward()
            opt.step()
            if _idle_rows:
                net.rules.W.data[_idle_rows, :] = 0.0
            tot_loss += float(total.data)
            tot_ce += float(ce.data)
            tot_cb += float(cb.data)
            tot_l1 += float(l1.data)
            tot_correct += int(np.sum(f["logits"].data.argmax(1) == yb))
            nb += 1
            step += 1
            if watcher and step % 100 == 0:
                watcher({"step": step, "epoch": epoch, "net": net,
                         "train_loss": tot_loss / nb,
                         "train_acc": tot_correct / (nb * args.batch)})

        train_loss = tot_loss / nb
        train_acc = tot_correct / n
        test_acc = accuracy(net, Xte, yte)
        best_test = max(best_test, test_acc)
        # concept fidelity at epoch end (mean AUROC over the 14 named neurons)
        net.training = False        # evaluation must never see a dropout mask
        acts = net.predict(Xte)["concepts"].data
        aurocs = [auroc(acts[:, k], Cte[:, k] > 0.5) for k in range(args.K)]
        sparsity = float((np.abs(net.rules.W.data) < 1e-3).mean())
        secs = time.time() - t0
        rows.append({"epoch": epoch, "train_loss": train_loss,
                     "train_acc": train_acc, "test_acc": test_acc,
                     "concept_auroc": float(np.mean(aurocs)),
                     "sparsity": sparsity, "seconds": secs})
        print(f"seed {seed} ep {epoch:2d} | loss {train_loss:.4f} "
              f"| train {train_acc*100:5.2f}% | test {test_acc*100:5.2f}% "
              f"| cAUROC {np.mean(aurocs):.3f} | sparse {sparsity:.2f} | {secs:.1f}s",
              flush=True)
        net.save(os.path.join(outdir, f"ckpt_seed{seed}_epoch{epoch}.npz"),
                 epoch=epoch)

    pre_prune_acc = accuracy(net, Xte, yte)
    stats_before = net.connection_stats()
    net.prune_rule_connections(keep=args.keep, floor=args.wfloor)
    post_prune_acc = accuracy(net, Xte, yte)
    stats_after = net.connection_stats()

    with open(os.path.join(outdir, f"seed{seed}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    info = {"seed": seed, "pre_prune_acc": pre_prune_acc,
            "post_prune_acc": post_prune_acc, "best_test": best_test,
            "final_epoch_auroc": rows[-1]["concept_auroc"],
            "conns_avg": stats_after["avg"], "conns_min": stats_after["min"],
            "conns_max": stats_after["max"],
            "dead_rules": stats_after["dead_rules"],
            "conns_before_avg": stats_before["avg"]}
    with open(os.path.join(outdir, f"final_seed{seed}.json"), "w") as f:
        json.dump(info, f, indent=2)
    net.save(os.path.join(outdir, f"final_seed{seed}.npz"),
             pre_prune_acc=np.float64(pre_prune_acc),
             post_prune_acc=np.float64(post_prune_acc),
             center_rules=np.float64(1.0 if getattr(net, "center_rules", False) else 0.0))
    if hasattr(net, "honest_connectivity"):
        _hc = net.honest_connectivity(max(args.wfloor, 0.50))
        print("    rules by REAL connectivity (|w| >= %.2f): multi-concept %d | single-concept %d | dead %d of %d"
              % (max(args.wfloor, 0.50), _hc["multi"], _hc["single"], _hc["dead"], _hc["rules"]))
    print(f"seed {seed} | pre-prune {pre_prune_acc*100:.2f}% -> "
          f"post-prune {post_prune_acc*100:.2f}% | avg conns {stats_after['avg']:.2f} "
          f"| dead rules {stats_after['dead_rules']}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--K", type=int, default=14)
    ap.add_argument("--concept-names", default="",
                    help="comma-separated concept names to use INSTEAD of the shipped 14. Default empty = shipped 14 "
                         "(nothing changes for existing arms). Use tools/select_concept_set.py to pick a set whose labels are "
                         "mutually distinguishable; the shipped 14 have 8 pairs correlating above 0.80, which makes it "
                         "impossible for two concept neurons to both mean their own name.")
    ap.add_argument("--R", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.005)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--rule-idle", default="",
                    help="comma-separated concept names the RULE layer may not read. Their rows in rules.W are zeroed after every "
                         "optimiser step, while the concept layer still trains on all labels. Used to find the channel through "
                         "which concepts that no rule reads still influence accuracy.")
    ap.add_argument("--wfloor", type=float, default=0.0,
                    help="MINIMUM CONTRIBUTION for a connection to count. After the top-`keep` cut, weights with |w| < wfloor are "
                         "zeroed, so a rule either reads two concepts or is honestly single-concept. Default 0.0 = old behaviour "
                         "(which measured 27 of 32 rules reading one concept while reporting avg conns 3.00).")
    # --tag writes into runs/phase2_sweep/<tag> so a sweep can never overwrite the recorded Phase 2 results
    ap.add_argument("--tag", default="")
    # --lmul scales the learning rate of the concept layer only (parameters named concept.*), alpha untouched
    ap.add_argument("--lmul", type=float, default=1.0)
    # --nobias removes the rule layer's bias vector. Measured on the 48-rule honest arm: 15 of 48 rules read NOTHING (|Wr| ~
    # 1e-4, output constant across images) yet still pushed a class through answer.W (0.34-0.79). Those are class priors
    # wearing a rule's name - unreadable by construction. Zeroing the rule bias removes the only way a rule can be constant.
    ap.add_argument("--nobias", action="store_true")
    # --center_rules makes the answer layer read (rule - 0.5), so a rule that reads no concepts contributes exactly zero
    ap.add_argument("--center_rules", action="store_true")
    # --cov applies a coverage penalty: every concept must total at least --cov_margin of incoming rule weight
    ap.add_argument("--cov", type=float, default=0.0)
    ap.add_argument("--cov_margin", type=float, default=0.30)
    # --cdrop p: drop each concept with probability p during training only (0 disables)
    ap.add_argument("--cdrop", type=float, default=0.0)
    # --rule_linear makes the rule layer linear instead of sigmoid. The model always supported it but the trainer never
    # exposed it, so this whole branch of the architecture had never been trained or measured.
    ap.add_argument("--rule_linear", action="store_true")
    # --rfloor: minimum total answer-row weight each rule must carry, penalised during training
    ap.add_argument("--rfloor", type=float, default=0.0)
    # --varfloor F: penalise any rule whose output variance across the batch is below F
    ap.add_argument("--varfloor", type=float, default=0.0)
    args = ap.parse_args()

    global RUNS
    if getattr(args, "tag", ""):
        RUNS = os.path.join(os.path.dirname(HERE), "runs", "phase2_sweep", args.tag)
    os.makedirs(RUNS, exist_ok=True)
    print("[out] %s" % RUNS, flush=True)
    print("=" * 66)
    print("GATE 1 first (no training on broken gradients)")
    print("=" * 66)
    gate1()

    Xtr, ytr, Xte, yte = load_pixels(DATA_DIR)
    if args.concept_names:
        import glassnet.concepts as _KC
        _names = [n.strip() for n in args.concept_names.split(",") if n.strip()]
        _xtr = np.asarray(Xtr, np.float32); _xtr = _xtr / 255.0 if _xtr.max() > 1.5 else _xtr
        _xte = np.asarray(Xte, np.float32); _xte = _xte / 255.0 if _xte.max() > 1.5 else _xte
        Ctr, _lo, _hi = _KC.compute_selected(_xtr, _names)
        Cte, _lo2, _hi2 = _KC.compute_selected(_xte, _names, _lo, _hi)
        # labels must be re-binarised from the caller's own quantiles: compute_selected returns [0,1] scores, while the model's
        # concept head is trained with BCE against 0/1 targets, exactly like the shipped loader does.
        _thr = np.median(Ctr, axis=0)
        Ctr = (Ctr > _thr).astype(np.float32); Cte = (Cte > _thr).astype(np.float32)
        print("[concepts] custom set: %d names from --concept-names" % len(_names))
        args.K = len(_names)
    else:
        Ctr, Cte, lo, hi = load_concepts(DATA_DIR)
    print(f"[data] train {Xtr.shape} test {Xte.shape} concepts {Ctr.shape}")
    # REFUSE a K that does not match the label matrix. Found 2026-11-14: --K 12 built 12 concept neurons while
    # glassnet.concepts.load() always returns all 14 named concepts, so the joint loss died with
    # "operands could not be broadcast together with shapes (128,14) (128,12)" - or, if the shapes had happened to line up,
    # would have trained every concept against the wrong name. A flag that silently mismatches the labels is worse than no flag.
    if int(args.K) != Ctr.shape[1]:
        raise SystemExit(
            "REFUSING TO RUN: --K %d does not match the %d concept labels that glassnet.concepts.load() returns. "
            "The named concept set is fixed at %d (glassnet/concepts.py: K = 14); pass --K %d or extend the label set."
            % (int(args.K), Ctr.shape[1], Ctr.shape[1], Ctr.shape[1]))

    cfg = vars(args)
    with open(os.path.join(RUNS, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    info = {}
    t0 = time.time()
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        info[seed] = train_seed(seed, args, Xtr, ytr, Ctr, Xte, yte, Cte, RUNS)
    total = time.time() - t0

    # ---- report ----------------------------------------------------------
    pre = [info[s]["pre_prune_acc"] for s in args.seeds]
    post = [info[s]["post_prune_acc"] for s in args.seeds]
    conns = [info[s]["conns_avg"] for s in args.seeds]
    dead = [info[s]["dead_rules"] for s in args.seeds]
    au = [info[s]["final_epoch_auroc"] for s in args.seeds]
    lines = [
        "# PHASE 2 — readable architecture results",
        "",
        f"- arch: 784 -> {args.K} named concepts (sigmoid) -> {args.R} rules "
        f"(sigmoid, L1 + prune top-{args.keep}) -> 10 classes",
        f"- joint loss: CE + {args.alpha}*conceptBCE + {args.lam}*L1",
        f"- same schedule as baseline: {args.epochs} epochs, batch {args.batch}, "
        f"lr {args.lr}, seeds {args.seeds}",
        "",
        "| seed | test pre-prune | test post-prune | avg conns/rule | dead rules | concept AUROC |",
        "|------|---------------:|----------------:|---------------:|-----------:|--------------:|",
    ]
    for s in args.seeds:
        lines.append(f"| {s} | {info[s]['pre_prune_acc']*100:.2f}% | "
                     f"{info[s]['post_prune_acc']*100:.2f}% | {info[s]['conns_avg']:.2f} | "
                     f"{info[s]['dead_rules']} | {info[s]['final_epoch_auroc']:.3f} |")
    pmean, pstd = float(np.mean(pre)), float(np.std(pre))
    omean, ostd = float(np.mean(post)), float(np.std(post))
    lines += [
        "",
        f"**READABLE-MODEL ACC = post-prune test acc, mean ± std: "
        f"{omean*100:.2f}% ± {ostd*100:.2f}%**",
        f"(pre-prune: {pmean*100:.2f}% ± {pstd*100:.2f}%)",
        f"avg connections per rule: {float(np.mean(conns)):.2f} (target 2-3)",
        f"dead rules: {int(np.mean(dead))} of {args.R}",
        f"mean concept fidelity (AUROC, held-out): {float(np.mean(au)):.3f}",
        "",
    ]
    # compare with Phase 1 baseline
    bl_path = os.path.join(HERE, "runs", "phase1", "baseline_summary.json")
    if os.path.exists(bl_path):
        with open(bl_path) as f:
            bl = json.load(f)
        bl_finals = {int(k): v for k, v in bl["per_seed_final"].items()}
        diffs = [(info[s]["post_prune_acc"] - bl_finals[s]) * 100 for s in args.seeds]
        lines += [
            "vs the Phase 1 baseline (86.69% ± 0.59%, same seeds, same schedule):",
        ]
        for s, d in zip(args.seeds, diffs):
            lines.append(f"  seed {s}: {info[s]['post_prune_acc']*100:.2f}% vs "
                         f"{bl_finals[s]*100:.2f}% baseline -> {d:+.2f} pts")
        lines.append(f"  mean delta: {float(np.mean(diffs)):+.2f} pts "
                     f"(mean of {len(diffs)} seeds)")
    lines.append("")
    lines.append(f"command: python3 phase2_train.py --seeds {' '.join(map(str, args.seeds))}"
                 f" --epochs {args.epochs} --K {args.K} --R {args.R} --alpha {args.alpha}"
                 f" --lam {args.lam} --keep {args.keep}")
    rep = os.path.join(RUNS, "PHASE2-BASELINE.md")
    with open(rep, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[wrote] {rep}")
    print(f"TOTAL {total:.0f}s | readable-arch acc: {omean*100:.2f}% ± {ostd*100:.2f}% "
          f"(pre-prune {pmean*100:.2f}% ± {pstd*100:.2f}%) | conns/rule {float(np.mean(conns)):.2f}")


if __name__ == "__main__":
    main()