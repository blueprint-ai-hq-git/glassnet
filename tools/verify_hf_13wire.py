#!/usr/bin/env python3
"""VERIFY THE PUBLISHED 13-WIRE MODEL FROM THE HUB BYTES - can a stranger check what the card claims?

WHY. A model card is only worth the check behind it. This downloads the published file from Hugging Face, hashes it, loads it, and recomputes
the card's masked held-out accuracy from those downloaded bytes - not from the local copy that was uploaded. If the hub file and the card
disagree, this fails and says so.

What it asserts, in order:
  1. the downloaded sha256 equals the sha256 printed on the card
  2. the downloaded file has the same size as the card states
  3. the wiring statistics on the card reproduce (median / p90 / max wires per word, zero fraction)
  4. the masked held-out accuracy reproduces to within 0.0005
"""
import hashlib, json, os, sys
import numpy as np

# this file lives in tools/, so the project root is two levels up (a first version used three and could not import lens)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "lens"), os.path.join(ROOT, "lens", "scripts")]

REPO = "blueprint-ai-hq-main/glassnet-readable-13wire"
FILE = "readable_text_13wire_mass90.npz"
CLAIM = {"sha256": "d26eceebda251d7fa643eaebfc6a9f76ad1f8c28d6b8a3b94c446e514c408f47",
         "bytes": 8915482, "wires_median": 13, "wires_p90": 15, "wires_max": 17,
         "zero_fraction": 0.68657, "masked_accuracy": 0.5584}


def token():
    """Token from the environment, never from a hardcoded path: this file is published, and a public file that names a private
    credential location is exactly what the project's publish gate refuses (it refused this file's first version)."""
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    kf = os.environ.get("HF_KEYS_FILE")
    if kf and os.path.exists(os.path.expanduser(kf)):
        for line in open(os.path.expanduser(kf)):
            if line.strip().startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip()
    return None


def main():
    from huggingface_hub import hf_hub_download
    import lens, chat_data as cd
    from asst_mask import build_assistant_mask
    path = hf_hub_download(repo_id=REPO, filename=FILE, token=token(), force_download=True)
    blob = open(path, "rb").read()
    sha = hashlib.sha256(blob).hexdigest()
    print("downloaded from %s" % REPO)
    print("  sha256  %s  %s" % (sha, "MATCH" if sha == CLAIM["sha256"] else "MISMATCH (claimed %s)" % CLAIM["sha256"]))
    print("  bytes   %d  %s" % (len(blob), "MATCH" if len(blob) == CLAIM["bytes"] else "MISMATCH (claimed %d)" % CLAIM["bytes"]))
    ok = sha == CLAIM["sha256"] and len(blob) == CLAIM["bytes"]

    net = lens.load(path, device="cpu")
    A = np.abs(np.asarray(net.answer.W.data, dtype=np.float64))
    pw = (A > 0).sum(axis=0)
    got = {"wires_median": int(np.median(pw)), "wires_p90": int(np.percentile(pw, 90)),
           "wires_max": int(pw.max()), "zero_fraction": float((A == 0).mean())}
    for k, v in got.items():
        claim = CLAIM[k]
        same = abs(v - claim) <= (0.0005 if k == "zero_fraction" else 0)
        print("  %-13s %s  %s" % (k, v, "MATCH" if same else "MISMATCH (claimed %s)" % claim))
        ok = ok and same

    data = os.path.join(ROOT, "data", "chat", "prepared_bpe")
    W = int(net.W)
    ids = np.asarray(np.load(os.path.join(data, "ids_v12000.npy"), mmap_mode="r"))
    bounds = np.load(os.path.join(data, "bounds_v12000.npy")); split = np.load(os.path.join(data, "split_v12000.npy"))
    X, Y, sva = cd.make_windows(ids, bounds, split, W, which=1, return_index=True, max_windows=1500)
    X = np.asarray(X); Y = np.asarray(Y)
    vocab = json.load(open(os.path.join(data, "vocab_v12000.json")))
    is_asst, _ = build_assistant_mask(ids, bounds, vocab)
    m = is_asst[np.asarray(sva) + W]
    correct = total = 0
    for i in range(0, len(X), 128):
        L = np.asarray(net.forward_arrays(X[i:i + 128])["logits"])
        sel = m[i:i + 128]
        correct += int(((L.argmax(axis=1) == Y[i:i + 128]) & sel).sum()); total += int(sel.sum())
    acc = correct / max(total, 1)
    close = abs(acc - CLAIM["masked_accuracy"]) <= 0.0005
    print("  masked acc  %.6f over %d positions  %s" % (acc, total, "MATCH" if close else "MISMATCH (claimed %.4f)" % CLAIM["masked_accuracy"]))
    ok = ok and close
    print("\n%s" % ("PASS: the published file reproduces every figure on its card." if ok else "FAIL: the hub file disagrees with its card."))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
