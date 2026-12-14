#!/usr/bin/env python3
"""circuits_report.py - read-only internal-circuit audit across the 3-way checkpoints.
For each model+stage: (1) GlassLayer feature fingerprints on 3 probe types (fact retrieval /
arithmetic / plain English) with want_xray, (2) shared-vs-exclusive neuron sets, (3) canary
Necessity & Sufficiency (read-only, torch.no_grad). Results -> lens/runs/CIRCUITS.json."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream
import xray_live

PROBES = {
    "fact_retrieval": "What is my zephyr-7 check number? It is 4821.",
    "arithmetic": "What is 4,721 + 838?",
    "plain_english": "Tell me about rainy days in one sentence.",
}


def fingerprint(m, tok, q):
    s = GlassNetStream(m, capacity=4096, gpu_keep=4096)
    ids = tok.encode(q, add_bos=False)
    gen, xrs, _ = s.answer(ids, max_new=8, want_xray=True)
    fp = {}
    for li, xr in xrs.items():
        ffn = xr.get("ffn", {}) if isinstance(xr, dict) else {}
        ids_f = ffn.get("ids", []) if isinstance(ffn, dict) else []
        fp[li] = sorted(set(int(i) for row in ids_f for i in row))[:24] if len(ids_f) else []
    del s
    torch.cuda.empty_cache()
    return fp


def main():
    tok = BPETokenizer.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "chat", "tokenizer.json"))
    out = {}
    ckpts = [
        ("10M", "preSFT", "GLASSNET-CTX-10M.pt"),
        ("10M", "sft4000", "GLASSNET-CTX-10M-BAL.pt"),
        ("10M", "orpo", "GLASSNET-CTX-10M-ORPO.pt"),
        ("50M", "sft4000", "GLASSNET-CTX-50M-BAL.pt"),
        ("50M", "orpo", "GLASSNET-CTX-50M-ORPO.pt"),
    ]
    for size, which, fname in ckpts:
        p = os.path.join(RUNS, fname)
        if not os.path.exists(p):
            continue
        ck = torch.load(p, map_location=DEV, weights_only=False)
        m = GlassNetCtx(5656, size).to(DEV)
        m.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck["model"])
        m.eval()
        entry = {"src": fname, "fingerprints": {}, "ns": None}
        for pk, q in PROBES.items():
            entry["fingerprints"][pk] = fingerprint(m, tok, q)
        # overlap analysis: neurons exclusive to fact-retrieval vs arithmetic vs english
        sets = {pk: set(f) for pk, f in
                [(pk, [i for li in entry["fingerprints"][pk].values() for i in li])
                 for pk in PROBES]}
        inter_all = sets["fact_retrieval"] & sets["arithmetic"] & sets["plain_english"]
        entry["exclusive"] = {pk: sorted(sets[pk] - inter_all)[:12] for pk in PROBES}
        entry["shared_all"] = sorted(inter_all)[:12]
        entry["counts"] = {pk: len(sets[pk]) for pk in PROBES}
        can = xray_live.probe_all(m, tag="%s-%s" % (size, which))
        entry["ns"] = {k: can.get(k) for k in ("necessity_drop", "sufficiency_survives",
                                               "suff_drop", "error")}
        entry["glass"] = {k: can.get(k) for k in ("active_frac", "dead_feats")}
        out["%s-%s" % (size, which)] = entry
        print("%s-%s | counts %s | shared %d | N %s S %s | dead %s" % (
            size, which, entry["counts"], len(entry["shared_all"]),
            entry["ns"]["necessity_drop"], entry["ns"]["sufficiency_survives"],
            entry["glass"]["dead_feats"]))
        del m
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(RUNS, "CIRCUITS.json"), "w"), indent=1)
    print("CIRCUITS DONE")


if __name__ == "__main__":
    main()
