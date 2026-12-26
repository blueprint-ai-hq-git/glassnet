#!/usr/bin/env python3
"""measure_eos_signal.py - replay train_pool.py's DATA STREAM (same rng, same
track sampling, same chunk window) and report how much of the loss weight mass
is actually on <eos> (id 2) targets.  No model, no GPU: pure CPU replay.

Why: the stop-ladder arms all fail stop_by_eos (0/5, 1/5, 0/5).  Before adding
another lever we need the honest size of the stop signal the trainer sees.

Usage: POOL_PATH=... POOL_SEED=1 POOL_EOS_W=4 POOL_STEPS=3000 python3 measure_eos_signal.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from train_balanced import CH

POOL = os.environ.get("POOL_PATH", "data/pool10M_shortbase/pool.jsonl")
STEPS = int(os.environ.get("POOL_STEPS", "3000"))
EOSW = float(os.environ.get("POOL_EOS_W", "4.0"))
SEED = int(os.environ.get("POOL_SEED", "1"))
SHORT_P = float(os.environ.get("POOL_SHORT_P", "0.0"))  # mirrors train_pool.py
SHORT_SRC = os.environ.get("POOL_SHORT_SRC", "short-direct")
CHUNK = CH
TRACK_OF = {"smol-magpie-ultra": "chat", "oasst2": "chat",
            "orca-math": "math", "openwebtext": "book",
            "short-direct": "chat"}


def main():
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    by_track, srcs = {}, {}
    short_pool = []
    with open(POOL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            tr = TRACK_OF.get(o["src"], "book")
            by_track.setdefault(tr, []).append(o["text"])
            srcs.setdefault(tr, []).append(o["src"])
            if o["src"] == SHORT_SRC:
                short_pool.append(o["text"])
    tracks = [t for t in by_track if by_track[t]]
    rng = np.random.default_rng(SEED)
    enc_cache = {}
    short_cache = {}

    def encode(tr, i):
        k = (tr, i)
        if k not in enc_cache:
            enc_cache[k] = tok.encode(by_track[tr][i], add_bos=False)
        return enc_cache[k]

    def encode_short(i):
        if i not in short_cache:
            short_cache[i] = tok.encode(short_pool[i], add_bos=False)
        return short_cache[i]

    n_eos_steps = 0
    eos_w_mass = 0.0
    tot_w_mass = 0.0
    chat_steps = 0
    short_rows_hit = 0
    eos_targets = 0
    chat_eos_targets = 0
    rows_seen = 0
    chat_rows = 0
    for step in range(STEPS):
        tr = tracks[int(rng.integers(0, len(tracks)))]
        # same rng draw order as train_pool.py:152-155 (short-direct branch first)
        if tr == "chat" and SHORT_P > 0.0 and short_pool and rng.random() < SHORT_P:
            src = SHORT_SRC
            ids = encode_short(int(rng.integers(0, len(short_pool))))
        else:
            i = int(rng.integers(0, len(by_track[tr])))
            src = srcs[tr][i]
            ids = encode(tr, i)
        if len(ids) >= 3:
            rows_seen += 1
            if tr == "chat":
                chat_rows += 1
                if src == SHORT_SRC:
                    short_rows_hit += 1
        if tr == "chat":
            chat_steps += 1
            flags = np.zeros(len(ids), dtype=np.float32)
            on = False
            for j, t in enumerate(ids):
                if t == 4:
                    on = True
                elif t == 3:
                    on = False
                flags[j] = 1.0 if on else 0.0
                if t == 2:
                    on = False
        else:
            flags = np.ones(len(ids), dtype=np.float32)
        _ids = np.asarray(ids)
        flags = flags * np.where(_ids == 2, EOSW, 1.0).astype(np.float32)
        chunks = []
        T = len(ids)
        s = 0
        while s < T - 1:
            e = min(s + CHUNK, T)
            x, y, mm = ids[s:e - 1], ids[s + 1:e], flags[s + 1:e]
            if len(x) >= 2:
                chunks.append((x, y, mm))
            s = e - 1
        if chunks:
            if len(chunks) > 2:
                k0 = int(rng.integers(0, len(chunks) - 1))
                chunks = chunks[k0:k0 + 2]
            Y = np.concatenate([np.asarray(c[1]) for c in chunks])
            M = np.concatenate([c[2] for c in chunks])
            n = int((Y == 2).sum())
            if n:
                n_eos_steps += 1
                eos_w_mass += float(M[Y == 2].sum())
                eos_targets += n
                if tr == "chat":
                    chat_eos_targets += n
            tot_w_mass += float(M.sum())

    print("pool %s | seed %d | EOSW %.1f | steps %d | SHORT_P %.2f"
          % (POOL, SEED, EOSW, STEPS, SHORT_P))
    print("rows sampled %d (chat %d, short-direct %d = %.1f%% of chat samples)"
          % (rows_seen, chat_rows, short_rows_hit,
             100.0 * short_rows_hit / max(1, chat_rows)))
    print("steps whose trained window holds >=1 <eos> target: %d / %d (%.1f%%)"
          % (n_eos_steps, STEPS, 100.0 * n_eos_steps / STEPS))
    print("eos targets in trained windows %d (chat %d), mean per step %.3f"
          % (eos_targets, chat_eos_targets, eos_targets / STEPS))
    print("EOS share of total loss weight mass: %.3f%%  (EOSW=%.1f)"
          % (100.0 * eos_w_mass / max(1e-9, tot_w_mass), EOSW))


if __name__ == "__main__":
    main()
