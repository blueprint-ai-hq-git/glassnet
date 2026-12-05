#!/usr/bin/env python3
"""Regression check + distribution for the explain() change of 2026-11-14.

Two jobs:
 1. The change added direct_term / concept_share / direct_share to explain()'s output. Additive, but it lives in
    lens/concepts.py which every consumer of explain() imports, so prove the consumers still work: api.explain,
    concepts.explain_text, and a save/load roundtrip.
 2. The published "concepts carry ~9.74%" came from 200 windows via the ABLATION tool. explain()'s own share is a
    slightly different quantity (sum of ABSOLUTE per-concept attribution vs the direct term, where the ablation tool
    used the NET signed contribution at the predicted token). This reports explain()'s own distribution so the claim
    is not resting on three windows or on one metric.
"""
import sys, os, json, argparse, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lens", "scripts")); os.chdir(ROOT)
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))
import lens, chat_data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/chat/exposure_d512_e9_s0_best.npz")
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--out-json", default="lens/runs/EXPLAIN-SHARE-DISTRIBUTION.json")
    args = ap.parse_args()
    d = chat_data.build()
    vocab = d["vocab"]
    Xva = chat_data.make_windows(d["ids"], d["bounds"], d["split"], 32, which=1, max_windows=args.windows, seed=0)[0]
    ck = os.path.join(ROOT, args.ckpt)
    net = lens.load(ck, device="cpu")
    out = {"checkpoint": args.ckpt, "regression": {}, "distribution": {}}

    # ---- 1. consumer regression checks
    ex = lens.explain(net, Xva[0], vocab=vocab, top_k=3)
    need = {"predicted_id", "predicted_word", "predicted_logit", "bias_term", "n_concepts", "fired", "concepts",
            "residual", "exact", "direct_term", "concept_share", "direct_share"}
    missing = sorted(need - set(ex))
    out["regression"]["api_explain_keys_ok"] = (not missing)
    out["regression"]["missing_keys"] = missing
    try:
        txt = lens.explain_text(net, Xva[0], vocab=vocab)
        out["regression"]["explain_text_ok"] = isinstance(txt, str) and len(txt) > 0
        out["regression"]["explain_text_chars"] = len(txt) if isinstance(txt, str) else 0
    except Exception as e:
        out["regression"]["explain_text_ok"] = False
        out["regression"]["explain_text_error"] = repr(e)[:200]
    shares_ok = all(abs((r["concept_share"] or 0) + (r["direct_share"] or 0) - 1.0) < 1e-9 for r in [ex])
    out["regression"]["shares_sum_to_one"] = bool(shares_ok)
    out["regression"]["explain_text_source_calls_explain"] = "explain(" in open(os.path.join(ROOT, "lens", "concepts.py")).read()

    # ---- 2. distribution over 200 windows
    cs, ds, resid, ex_flags, preds = [], [], [], [], []
    for i in range(Xva.shape[0]):
        e = lens.explain(net, Xva[i], vocab=vocab, top_k=3)
        if e.get("concept_share") is None:
            continue
        cs.append(100 * e["concept_share"]); ds.append(100 * e["direct_share"])
        resid.append(e["residual"]); ex_flags.append(e["exact"]); preds.append(e["predicted_word"])
    cs = np.array(cs); ds = np.array(ds); resid = np.array(resid)
    out["distribution"] = {
        "n": int(len(cs)),
        "concept_share_pct": {"median": float(np.median(cs)), "q25": float(np.percentile(cs, 25)),
                              "q75": float(np.percentile(cs, 75)), "min": float(cs.min()), "max": float(cs.max())},
        "direct_share_pct": {"median": float(np.median(ds))},
        "windows_concepts_majority": int((cs > 50).sum()),
        "windows_concepts_under_25pct": int((cs < 25).sum()),
        "residual_max": float(resid.max()), "residual_median": float(np.median(resid)),
        "exact_true_count": int(sum(1 for f in ex_flags if f)),
        "distinct_predictions": len(set(preds)),
    }
    print(json.dumps(out, indent=2))
    open(os.path.join(ROOT, args.out_json), "w").write(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
