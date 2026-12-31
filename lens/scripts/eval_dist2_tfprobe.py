#!/usr/bin/env python3
"""eval_dist2_tfprobe.py - 2026-12-31: teacher-forced probe of the DIST2 recall floor.

Every generative DIST2 test so far returned 0: 0/10 at 32k and 100k haystack, 0/10 with
the needle adjacent (DIST2-SHORTCTL), 0/15 across copy/statement/needle frames
(DIST2-FORMCTL). A sampled generation can fail either because the model cannot retrieve
the value OR because it retrieves it and then decodes generic text. Teacher forcing
separates those two: we score the log-probability the model assigns to the GOLD answer
tokens, with the same filler / needle turns / queries / max-prefix as eval_dist2_shortctl.

Arms (same 5 needles, same 2 queries each, max 800-tok filler prefix):
  correct        5 needle turns as in shortctl -> gold value in context
  counterfactual same turns, needle i's slot holds needle i+1's value -> gold NOT in context
                 (also score the value that IS in the slot: cf_value)
  absent         no needle turns at all -> gold nowhere in context
  inline         gold value written in the query text itself (literal copy from the prompt)

Metric: mean log P(gold value tokens | context + query), per needle x query type, plus
mean over rows. Model = roll-DIST2-100M/final.pt, fp16, eval only, no training, no steering.
Writes lens/runs/DIST2-TFPROBE.{txt,json}.
"""
import json, os, sys, time
import numpy as np
import torch

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, PROJ)
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx, GlassNetStream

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
FILLER = 800


def filler(ids, start, n):
    """n tokens of corpus text starting at a conversation boundary (after the next <eos>)."""
    e = int(np.where(ids[start:start + 40000] == 2)[0][0]) + 1
    b = start + e
    return ids[b:b + n].tolist(), b + n


def needle_turn(tk, val):
    u = tk.encode("<user> Remember this for later: %s." % val, add_bos=False)
    a = tk.encode("<assistant> Noted: %s. I will keep it in mind for later." % val, add_bos=False)
    return u + a


@torch.no_grad()
def score_cont(m, s, q_ids, gold_ids):
    """Mean log P of gold_ids continuing the ingested history + q_ids (single teacher-forced
    prefill, exactly the layout answer() uses for its first generated token). Rewinds s.n so
    rows do not contaminate each other."""
    seq = q_ids + gold_ids
    x = torch.tensor(seq, dtype=torch.long, device=s.dev).unsqueeze(0)
    pos0 = s.n
    T = len(seq)
    h = m.emb(x)
    for li in range(m.n_local):
        h = h + s._run_local(li, h, pos0, T)
    lat = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
    s._write_lat(pos0, lat)
    for li in range(m.n_local, m.n_layers):
        h = m.blocks[li](h, pos0, None, base=s.ntk_base, bank_get=s._bank)[0]
    hn = m.final_norm(h)[0]
    logits = m.head(hn).float()
    logp = torch.log_softmax(logits, -1)
    ql = len(q_ids)
    g = torch.tensor(gold_ids, device=logits.device)
    lp = logp[ql - 1: ql - 1 + len(gold_ids)].gather(1, g[:, None]).squeeze(1)
    per = lp.tolist()
    s.n = pos0                       # rewind: the next row overwrites these slots fully
    return float(sum(per) / len(per)), per


def main():
    tk = BPETokenizer.load(os.path.join(PROJ, "data/chat/tokenizer.json"))
    ids = np.load(os.path.join(PROJ, "data/chat/train_ids.npy"), mmap_mode="r")
    f1, _ = filler(ids, 0, FILLER)

    turns = [needle_turn(tk, v[0]) for v in NEEDLES]
    turns_cf = [needle_turn(tk, NEEDLES[(i + 1) % len(NEEDLES)][0]) for i in range(len(NEEDLES))]

    prefixes = {
        "correct": f1 + [t for nt in turns for t in nt],
        "counterfactual": f1 + [t for nt in turns_cf for t in nt],
        "absent": f1,
    }

    ck = torch.load(os.path.join(PROJ, "lens/runs/roll-DIST2-100M/final.pt"),
                    map_location="cuda", weights_only=False)
    m = GlassNetCtx(5656, "100M").cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    amp = torch.autocast("cuda", dtype=torch.float16)

    out = {"ckpt": os.path.join(PROJ, "lens/runs/roll-DIST2-100M/final.pt"),
           "metric": "mean log P(gold value tokens | context+query)", "arms": {}}

    with amp:
        for arm, prefix in list(prefixes.items()) + [("inline", None)]:
            t0 = time.time()
            s = GlassNetStream(m, capacity=len(prefix) + 4000) if prefix is not None else None
            if s is not None:
                s.ingest(prefix)
            rows = []
            for i, (val, dq, pq) in enumerate(NEEDLES):
                gold = tk.encode(val, add_bos=False)
                cf_val = None
                if arm == "counterfactual":
                    cf_val = tk.encode(NEEDLES[(i + 1) % len(NEEDLES)][0], add_bos=False)
                for qtype, q in (("direct", dq), ("paraphrase", pq)):
                    if arm == "inline":
                        qin = tk.encode("%s The answer is %s." % (q, val), add_bos=False)
                        gs = GlassNetStream(m, capacity=len(f1) + 4000)
                        gs.ingest(f1)
                        lp, per = score_cont(m, gs, qin, gold)
                        del gs
                    else:
                        lp, per = score_cont(m, s, tk.encode(q, add_bos=False), gold)
                    row = {"needle": val, "qtype": qtype, "logp_gold": round(lp, 4),
                           "gold_tokens": gold, "per_tok": [round(x, 3) for x in per]}
                    if cf_val is not None:
                        lpc, _ = score_cont(m, s, tk.encode(q, add_bos=False), cf_val)
                        row["logp_cf_value"] = round(lpc, 4)
                    rows.append(row)
                    print("%-15s %-18s %-10s logp_gold=%7.3f %s" %
                          (arm, val, qtype, lp,
                           ("logp_cf=%7.3f" % row["logp_cf_value"]) if cf_val is not None else ""),
                          flush=True)
            mean = sum(r["logp_gold"] for r in rows) / len(rows)
            arm_out = {"rows": rows, "mean_logp_gold": round(mean, 4),
                       "seconds": round(time.time() - t0, 2)}
            if arm == "counterfactual":
                arm_out["mean_logp_cf_value"] = round(
                    sum(r["logp_cf_value"] for r in rows) / len(rows), 4)
                arm_out["rows_cf_above_gold"] = sum(
                    r["logp_cf_value"] > r["logp_gold"] for r in rows)
            out["arms"][arm] = arm_out
            print("ARM %-15s mean_logp_gold=%7.3f (%d rows, %.1f s)"
                  % (arm, mean, len(rows), time.time() - t0), flush=True)
            del s
            torch.cuda.empty_cache()

    json.dump(out, open(os.path.join(PROJ, "lens/runs/DIST2-TFPROBE.json"), "w"), indent=1)
    with open(os.path.join(PROJ, "lens/runs/DIST2-TFPROBE.txt"), "w") as f:
        f.write("DIST2 teacher-forced probe on roll-DIST2-100M/final.pt\n")
        f.write("metric: mean log P(gold value tokens | context + query), 5 needles x 2 query types\n")
        for arm, a in out["arms"].items():
            f.write("\n[%s] mean logp_gold = %.4f\n" % (arm, a["mean_logp_gold"]))
            if "mean_logp_cf_value" in a:
                f.write("    mean logp of the value actually in the slot = %.4f ; cf>gold on %d/10 rows\n"
                        % (a["mean_logp_cf_value"], a["rows_cf_above_gold"]))
            for r in a["rows"]:
                f.write("  %-20s %-10s logp_gold=%7.3f%s\n"
                        % (r["needle"], r["qtype"], r["logp_gold"],
                           ("  logp_cf=%7.3f" % r["logp_cf_value"]) if "logp_cf_value" in r else ""))
    print("WROTE lens/runs/DIST2-TFPROBE.{txt,json}")


if __name__ == "__main__":
    main()
