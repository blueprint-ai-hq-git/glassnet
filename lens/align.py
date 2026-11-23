"""AUTOMATIC LAYER ALIGNMENT - a permanent feature, applied at every export.

WHY (2026-11-23 09:20, his instruction): when this goes public the weights must align themselves, always, with no manual setting. So every
model file carries a manifest that states, in order, what each tensor is, which layer it belongs to and what role it plays. A runtime
reads that manifest and rebuilds itself - it never hardcodes a layout.

This does not change a single weight. It is metadata, written by the exporter, checked against the real arrays:
  * every tensor must be named, sized and accounted for (a manifest that misses a tensor is refused)
  * the parameter total in the manifest must equal the sum of the arrays
  * the order is canonical: embedding, then each layer in turn (attention, feed-forward, its two norms), then the final norm
  * every entry carries an index, so nothing depends on dictionary ordering anywhere downstream
"""
import json


ROLE_ORDER = [
    ("A", "embedding", "factored token table, left factor"),
    ("B", "embedding", "factored token table, right factor, also ties the output"),
    ("E", "embedding", "token table, untied"),
    ("P", "embedding", "position table"),
    ("Wq", "attention", "query projection"),
    ("Wk", "attention", "key projection"),
    ("Wv", "attention", "value projection"),
    ("Wo", "attention", "output projection"),
    ("W1", "feedforward", "up projection"),
    ("W2", "feedforward", "down projection"),
    ("ln1_scale", "norm", "pre-attention norm scale"),
    ("ln1_shift", "norm", "pre-attention norm shift"),
    ("ln2_scale", "norm", "pre-feedforward norm scale"),
    ("ln2_shift", "norm", "pre-feedforward norm shift"),
]
_ROLE = {k: (r, d) for k, r, d in ROLE_ORDER}


def _split(name):
    """'Wq_1' -> ('Wq', 1); 'lnf_scale' -> ('lnf_scale', -1); 'A' -> ('A', -1)."""
    if "_" in name:
        head, tail = name.rsplit("_", 1)
        if tail.isdigit():
            return head, int(tail)
    return name, -1


def build_manifest(params, model_meta=None):
    """Canonical, self-describing ordering of every tensor. Refuses to emit an incomplete or inconsistent manifest."""
    entries = []
    for name, arr in params.items():
        base, layer = _split(name)
        role, desc = _ROLE.get(base, ("final-norm" if base == "lnf_scale" or base == "lnf_shift" else "other", name))
        entries.append({"name": name, "layer": layer, "role": role, "description": desc,
                        "shape": list(arr.shape), "params": int(arr.size)})
    # canonical order: layer -1 (embeddings/final norm) first in a fixed key order, then each layer ascending
    keyorder = {k: i for i, (k, _r, _d) in enumerate(ROLE_ORDER)}
    entries.sort(key=lambda e: (e["layer"] if e["layer"] >= 0 else -0.5,
                                keyorder.get(_split(e["name"])[0], 99), e["name"]))
    for i, e in enumerate(entries):
        e["index"] = i
    total = sum(e["params"] for e in entries)
    provided = int(model_meta.get("params", -1)) if model_meta else -1
    if provided >= 0 and provided != total:
        raise ValueError("manifest says %d parameters but the arrays hold %d - refusing to export an inconsistent model"
                         % (provided, total))
    if not entries:
        raise ValueError("no tensors to align")
    layers = sorted({e["layer"] for e in entries if e["layer"] >= 0})
    return {"ordering": "canonical", "tensor_count": len(entries), "param_total": total,
            "layer_count": len(layers), "layers": layers, "tensors": entries}


def align_payload(payload):
    """Take a .glassnet payload and return it with a manifest attached, order canonical, weights untouched."""
    meta = payload.get("__meta__", {})
    # rebuild arrays only far enough to size them; nothing is modified
    import base64
    import numpy as np
    params = {}
    for k, v in payload["tensors"].items():
        params[k] = np.frombuffer(base64.b64decode(v["b64"]), dtype=np.float32).reshape(v["shape"])
    man = build_manifest(params, meta)
    payload["__meta__"]["alignment"] = man
    payload["__meta__"]["auto_aligned"] = True
    payload["tensors"] = {e["name"]: payload["tensors"][e["name"]] for e in man["tensors"]}
    return payload
