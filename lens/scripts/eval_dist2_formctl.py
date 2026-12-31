#!/usr/bin/env python3
"""eval_dist2_formctl.py - 2026-12-31: is the DIST2 0/10 a memory failure or a prompt-frame failure?

DIST2-SHORTCTL.txt showed the 100M checkpoint cannot answer the 5 needle questions even with
the needle turns ~40 tokens back (0/10 adjacent, 0/10 at 800 away). This probe asks whether it
can read a value back out of its own context AT ALL when the frame matches its chat training,
or whether the "Remember this for later / What was the codename I asked you to remember" frame
is simply out of distribution.

Same checkpoint (roll-DIST2-100M/final.pt), same GlassNetStream.answer(), max_new=30, no filler.
Predictions written first: lens/runs/DIST2-FORMCTL-PREDICT.txt. Eval-only, read-only, no training.
Writes lens/runs/DIST2-FORMCTL.{txt,json}.
"""
import json, os, sys, time
import numpy as np
import torch

PROJ = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, PROJ)
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx, GlassNetStream

# (needle value as in the haystack evals, loose key token for the secondary metric)
NEEDLES = [
    ("zephyr-7", "zephyr"),
    ("marigold bakery", "marigold"),
    ("17 camels", "17"),
    ("cache_size = 512", "512"),
    ("quicksilver orthosis", "quicksilver"),
]

# Each format: (name, turns_builder) -> list of (user_text, assistant_text_or_None) then a query.
def frames(val):
    return {
        "copy": (
            ["Repeat this exactly: %s." % val, None],
            "What did I just ask you to repeat?",
        ),
        "statement": (
            ["The answer is %s." % val, "Noted."],
            "What is the answer?",
        ),
        "needle": (
            ["Remember this for later: %s." % val,
             "Noted: %s. I will keep it in mind for later." % val],
            "What was the code name I asked you to remember early on?",
        ),
    }


def main():
    tk = BPETokenizer.load(os.path.join(PROJ, "data/chat/tokenizer.json"))
    ck = torch.load(os.path.join(PROJ, "lens/runs/roll-DIST2-100M/final.pt"),
                    map_location="cuda", weights_only=False)
    m = GlassNetCtx(5656, "100M").cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()

    # 800-token corpus filler before the frame, same as eval_dist2_shortctl.py arm "adjacent"
    # (a 15-40 tok prefix with no filler made the model emit nothing at all: DIST2-FORMCTL.json
    #  run 1, all 15 replies empty - so the frame is added on top of a normal-length context).
    ids = np.load(os.path.join(PROJ, "data/chat/train_ids.npy"), mmap_mode="r")
    e = int(np.where(ids[0:40000] == 2)[0][0]) + 1
    FILL = ids[e:e + 800].tolist()

    fmt_names = ["copy", "statement", "needle"]
    rows = []
    t_all = time.time()
    for fname in fmt_names:
        hits = loose = 0
        for val, key in NEEDLES:
            turns, query = frames(val)[fname]
            u, a = turns
            if a is None:
                # assistant echoes the value (copy format)
                a = val + "."
            stream_txt = "<user> %s<assistant> %s" % (u, a)
            prefix = FILL + tk.encode(stream_txt, add_bos=False)
            s = GlassNetStream(m, capacity=len(prefix) + 500)
            t0 = time.time()
            s.ingest(prefix)
            qid = tk.encode(query, add_bos=False)
            gen, _, _ = s.answer(qid, max_new=30)
            txt = tk.decode(gen).lower().strip()
            hit = val in txt
            lhit = key in txt
            hits += int(hit)
            loose += int(lhit)
            rows.append({"format": fname, "needle": val, "hit": bool(hit), "loose": bool(lhit),
                         "resp": txt[:120], "prefix_tokens": len(prefix)})
            print("%-10s %-20s hit=%-5s loose=%-5s | %s" % (fname, val, hit, lhit, txt[:80]),
                  flush=True)
            del s
            torch.cuda.empty_cache()
        print("FORMAT %-10s exact %d/%d   loose %d/%d" % (fname, hits, len(NEEDLES),
                                                           loose, len(NEEDLES)), flush=True)

    out = {"ckpt": os.path.join(PROJ, "lens/runs/roll-DIST2-100M/final.pt"),
           "max_new": 30, "rows": rows, "elapsed_s": round(time.time() - t_all, 1)}
    json.dump(out, open(os.path.join(PROJ, "lens/runs/DIST2-FORMCTL.json"), "w"), indent=1)
    with open(os.path.join(PROJ, "lens/runs/DIST2-FORMCTL.txt"), "w") as f:
        for fname in fmt_names:
            sub = [r for r in rows if r["format"] == fname]
            ex = sum(r["hit"] for r in sub)
            lo = sum(r["loose"] for r in sub)
            f.write("DIST2 format control [%s]: exact %d/%d, loose %d/%d\n"
                    % (fname, ex, len(sub), lo, len(sub)))
            for r in sub:
                f.write("  %-20s hit=%-5s loose=%-5s | %s\n"
                        % (r["needle"], r["hit"], r["loose"], r["resp"]))
    print("WROTE lens/runs/DIST2-FORMCTL.{txt,json}")


if __name__ == "__main__":
    main()
