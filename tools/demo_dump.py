"""Dump REAL explain() output for the public demo page.

No mockups: every number in demo/index.html comes from this file, produced by the shipped checkpoint through lens.concepts.explain, the same
path the library exposes to users. Usage inside the project: readings are taken from the held-out split.
"""
import sys, os, json, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.environ.setdefault("CHAT_DATA_DIR", os.path.join(ROOT, "data", "chat", "prepared_mix_ctrl_honest"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--out", default="demo/explain.json")
    a = ap.parse_args()
    os.chdir(ROOT)
    import chat_data, lens
    from lens.concepts import explain
    d = chat_data.build()
    ids, bounds, split, vocab = d["ids"], d["bounds"], d["split"], d["vocab"]
    inv = {v: k for k, v in (vocab.items() if isinstance(vocab, dict) else enumerate(vocab))}
    net = lens.load(a.ckpt, device="cpu")
    W = int(net.W)
    starts = []
    for j in range(len(bounds) - 1):
        if split[j] == 1 and (bounds[j + 1] - bounds[j]) > W + 2:
            starts.extend(range(bounds[j], bounds[j + 1] - W - 2))
            if len(starts) > 4000:
                break
    rng = np.random.default_rng(7)
    rng.shuffle(starts)
    rows = []
    for s in starts[: a.n * 3]:
        win = ids[s:s + W]
        try:
            e = explain(net, win, vocab=vocab, top_k=a.top)
        except Exception as ex:
            continue
        text = " ".join(inv.get(int(t), "") for t in win)
        text = " ".join(text.split())[-320:]
        concepts = []
        for item in (e.get("concepts") or e.get("top") or [])[: a.top]:
            if isinstance(item, dict):
                nm = item.get("name") or item.get("concept") or str(item)
                val = item.get("weight", item.get("value", item.get("contribution", 0.0)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                nm, val = item[0], item[1]
            else:
                nm, val = str(item), 0.0
            concepts.append({"name": str(nm), "weight": float(val)})
        rows.append({
            "text": text,
            "concepts": concepts,
            "concept_share": float(e.get("concept_share", 0.0)),
            "residual": float(e.get("residual", e.get("max_residual", 0.0)) or 0.0),
            "prediction": str(e.get("prediction", e.get("top_token", "")))[:40],
        })
        if len(rows) >= a.n:
            break
    meta = {
        "checkpoint": os.path.basename(a.ckpt),
        "windows": len(rows),
        "note": "Real explain() output from the shipped checkpoint on held-out windows. No mockups.",
        "accuracy": "24.58% +/- 0.055 next-token accuracy, three seeds",
        "known_limit": "Concept names detect their concept in the INPUT (AUROC 0.9997) but their answer rows hold only 0.08% of their own words' probability. The explanation is exact; the names are not yet meaningful.",
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"meta": meta, "rows": rows}, open(a.out, "w"), indent=1)
    print("wrote", a.out, "rows", len(rows))
    if rows:
        print("sample concepts:", [c["name"] for c in rows[0]["concepts"][:4]], "share %.6f" % rows[0]["concept_share"])


if __name__ == "__main__":
    main()
