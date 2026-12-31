#!/usr/bin/env python3
"""profile_pool_recall.py - 2026-12-31: read-only profile of the DIST2 training pool
(data/poolDIST/pool.jsonl) on the ONE property the recall line depends on: does the
pool ever demonstrate "a value was stated earlier and is asked for later"?

Motivation: DIST2-SHORTCTL (needle adjacent, gap 0), DIST2-FORMCTL (3 frames) and
DIST2-TFPROBE (teacher-forced) all say roll-DIST2-100M/final.pt does not bind a value
from its own context even when the gold tokens are scored under teacher forcing
(correct -5.189 vs counterfactual -5.233, cf>gold 4/10). Before any needle-SFT arm,
measure whether the training data contains the task at all.

Numbers written (all counted from the file, nothing estimated):
  items                          total records
  user_turns_ge2 / ge3           multi-turn records
  answer_only_in_earlier_turn    last assistant answer shares a 4-word shingle with an
                                 EARLIER turn and NOT with the last user turn
                                 = the cross-turn recall pattern
  ans_shares_6word_shingle_with_prompt   answer text present in the prompt (extractive)

CPU only, read-only, no model loaded. Writes lens/runs/POOLDIST-RECALL-PROFILE.txt + .json
"""
import json, os

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
POOL = os.path.join(PROJ, "data/poolDIST/pool.jsonl")
OUT = os.path.join(PROJ, "lens/runs/POOLDIST-RECALL-PROFILE")


def shingles(txt, k):
    w = txt.split()
    return [" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))]


def main():
    n = multi = multi3 = single = cross = verb = short = 0
    examples = []
    with open(POOL) as f:
        for line in f:
            d = json.loads(line)
            t = d.get("text", "")
            n += 1
            parts = t.split("<user>")
            nu = len(parts) - 1
            if nu >= 2:
                multi += 1
            else:
                single += 1
            if nu >= 3:
                multi3 += 1
            if "<assistant>" not in t:
                continue
            head, last = t.rsplit("<assistant>", 1)
            last = last.replace("<eos>", "").strip()
            if len(last) < 20:
                short += 1
            else:
                if any(s in head for s in shingles(last, 6)):
                    verb += 1
            if nu < 2:
                continue
            lastuser = parts[-1].split("<assistant>")[0]
            earlier = "<user>".join(parts[1:-1])
            sh = shingles(last, 4)
            if sh and any(s in earlier for s in sh) and not any(s in lastuser for s in sh):
                cross += 1
                if len(examples) < 5:
                    examples.append(t[:260].replace("\n", " / "))

    res = {
        "pool": POOL,
        "items": n,
        "user_turns_ge2": multi,
        "user_turns_ge3": multi3,
        "single_turn": single,
        "pct_multiturn": round(100 * multi / n, 2),
        "answer_only_in_earlier_turn_not_last": cross,
        "pct_cross_turn_of_all": round(100 * cross / n, 2),
        "pct_cross_turn_of_multiturn": round(100 * cross / max(multi, 1), 2),
        "ans_shares_6word_shingle_with_prompt": verb,
        "pct_verbatim_overlap": round(100 * verb / n, 2),
        "short_or_empty_ans": short,
    }
    lines = [
        "POOLDIST recall-pattern profile (read-only, CPU only)",
        "pool: %s" % POOL,
        "",
        "items                                %d" % n,
        "multi-turn (>=2 user turns)          %d  (%.2f%%)" % (multi, res["pct_multiturn"]),
        "multi-turn (>=3 user turns)          %d" % multi3,
        "single-turn                          %d" % single,
        "answer ONLY in an earlier turn, not",
        "  in the last user turn (recall pat) %d  (%.2f%% of all, %.2f%% of multi-turn)"
        % (cross, res["pct_cross_turn_of_all"], res["pct_cross_turn_of_multiturn"]),
        "answer shares a 6-word shingle with prompt  %d  (%.2f%%)" % (verb, res["pct_verbatim_overlap"]),
        "short/empty final answer (<20 chars) %d" % short,
        "",
        "examples of the cross-turn pattern (first 5):",
    ] + ["  | " + e for e in examples]
    txt = "\n".join(lines) + "\n"
    with open(OUT + ".txt", "w") as f:
        f.write(txt)
    with open(OUT + ".json", "w") as f:
        json.dump(res, f, indent=1)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
