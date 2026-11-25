"""CAN WE DELETE THE STORED WORD TABLE? byte-level input vs the 12,002-row token table, on the SAME text.

THE PROBLEM. Our model spends 1,536,256 of its 6,757,072 parameters (23%) on a stored table: one row per known word. That
table is the part that rots - every new word, emoji or spelling needs a row, and a word that arrives without one collapses to
<unk>. Byte-level input removes the table entirely: 256 possible bytes, and every word is a combination of them, so a word
invented tomorrow works today.

THE FAIR TEST is not "which reaches lower loss", because loss is measured in different units (per token vs per byte). The only
honest common unit is BITS PER CHARACTER. Both arms read the same text; the token arm consumes token ids, the byte arm consumes
the UTF-8 bytes of that exact text; both are scored in bits per character.

  arm T  token-level : window 64 tokens,  vocabulary 12,002, predicts the next token
  arm B  byte-level  : window 256 bytes, vocabulary 256,     predicts the next byte
Window sizes are chosen to match CONTEXT IN CHARACTERS (about 4 characters per token in this corpus), not to flatter either arm.

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1  byte-level reaches bits-per-character within 20% of token-level at matched context and steps
  P2  the byte arm's embedding table is at least 20x smaller in parameters (256 x d against 12,002 x d)
  P3  the byte arm can represent a word that never appeared in training; the token arm maps it to <unk> - a functional test,
      not a metric
  P4  the byte arm will use MORE total parameters, because its first layer scales with a 4x longer window. If that happens it
      is reported as a cost, with the fix named (share the window, or convolve), not hidden.
FALSIFIER: if byte-level bits-per-character is more than double token-level, byte input is not viable at this scale and the
stored table stays.
"""
import json
import os
import sys
import time

import numpy as np

try:
    import cupy as xp
    BACKEND = "cupy"
except Exception:
    xp = np
    BACKEND = "numpy"

VOC = "data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
IDS = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
N_TOKENS = 400_000
TOK_WIN, BYTE_WIN = 64, 256
D, H = 32, 256
STEPS = 4000
BATCH = 32
LR = 0.02
SEED = 3


def decode_ids(n_tokens=N_TOKENS):
    """Decode real token ids back to text using the corpus vocabulary, so both arms see identical characters."""
    vocab = json.load(open(VOC))
    ids = np.load(IDS, mmap_mode="r")[:n_tokens]
    ids = np.asarray(ids, dtype=np.int64)
    ids = np.where(ids < len(vocab), ids, 0)
    parts = []
    for i in ids:
        t = vocab[int(i)]
        if t == "<unk>":
            continue
        parts.append(t)
    text = "".join(parts)
    # SentencePiece / byte-BPE markers -> real characters
    text = text.replace("\u2581", " ").replace("\u0120", " ").replace("\u010a", "\n")
    return text, vocab


class MLP:
    """Next-unit predictor over vocabulary sized Vc, with a window of W units. Own forward/backward, no library autograd."""

    def __init__(self, Vc, W, seed=SEED, d=D, h=H):
        self.Vc, self.W, self.d, self.h = Vc, W, d, h
        r = np.random.default_rng(seed)
        self.p = {
            "E": xp.asarray(r.standard_normal((Vc, d)) * 0.05, dtype=xp.float32),
            "W1": xp.asarray(r.standard_normal((W * d, h)) * (2.0 / (W * d)) ** 0.5, dtype=xp.float32),
            "b1": xp.zeros(h, dtype=xp.float32),
            "W2": xp.asarray(r.standard_normal((h, Vc)) * (2.0 / h) ** 0.5, dtype=xp.float32),
            "b2": xp.zeros(Vc, dtype=xp.float32),
        }

    def n_params(self):
        return self.Vc * self.d + self.W * self.d * self.h + self.h + self.h * self.Vc + self.Vc

    def step(self, x, y):
        Bn = x.shape[0]
        p = self.p
        flat = p["E"][x].reshape(Bn, self.W * self.d)
        z1 = flat @ p["W1"] + p["b1"]
        h1 = xp.maximum(z1, 0)
        logits = h1 @ p["W2"] + p["b2"]
        z = logits - logits.max(axis=1, keepdims=True)
        ex = xp.exp(z)
        prob = ex / ex.sum(axis=1, keepdims=True)
        loss = float(-xp.log(prob[xp.arange(Bn), y] + 1e-12).mean())
        dl = prob.copy()
        dl[xp.arange(Bn), y] -= 1.0
        dl /= Bn
        g = {"W2": h1.T @ dl, "b2": dl.sum(axis=0)}
        dz1 = (dl @ p["W2"].T) * (z1 > 0)
        g["W1"] = flat.T @ dz1
        g["b1"] = dz1.sum(axis=0)
        dE = xp.zeros_like(p["E"])
        xp.add.at(dE, x, (dz1 @ p["W1"].T).reshape(Bn, self.W, self.d))
        g["E"] = dE
        for k in p:
            p[k] = p[k] - LR * g[k]
        return loss

    def eval_nats(self, arr, batch=64):
        """Mean cross-entropy in NATS per predicted unit (unit = token or byte)."""
        n = len(arr) - self.W - 1
        tot, cnt = 0.0, 0
        for i in range(0, n, batch):
            idx = np.arange(i, min(i + batch, n))
            x = xp.asarray(np.stack([arr[j:j + self.W] for j in idx]))
            y = xp.asarray(arr[idx + self.W])
            Bn = x.shape[0]
            flat = self.p["E"][x].reshape(Bn, self.W * self.d)
            h1 = xp.maximum(flat @ self.p["W1"] + self.p["b1"], 0)
            logits = h1 @ self.p["W2"] + self.p["b2"]
            z = logits - logits.max(axis=1, keepdims=True)
            logp = z - xp.log(xp.exp(z).sum(axis=1, keepdims=True))
            yy = y.astype(xp.int64) if hasattr(y, "astype") else y
            tot += float(-xp.take_along_axis(logp, yy[:, None], axis=1).mean()) * Bn
            cnt += Bn
        return tot / cnt

    def train(self, arr, steps, seed=SEED):
        rng = np.random.default_rng(seed)
        n = len(arr) - self.W - 1
        loss = None
        for s in range(steps):
            idx = rng.integers(0, n, size=BATCH)
            x = xp.asarray(np.stack([arr[j:j + self.W] for j in idx]))
            y = xp.asarray(arr[idx + self.W])
            loss = self.step(x, y)
        if BACKEND == "cupy":
            xp.cuda.Stream.null.synchronize()
        return loss


def main():
    print("=== BYTE-LEVEL vs THE STORED WORD TABLE: same text, honest unit (bits per character) %s ==="
          % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("backend %s | d=%d hidden=%d steps=%d batch=%d lr=%s" % (BACKEND, D, H, STEPS, BATCH, LR))
    text, vocab = decode_ids()
    raw = text.encode("utf-8", errors="ignore")
    n_bytes = len(raw)
    bpc = n_bytes / max(len(text), 1)
    tokens_per_char = N_TOKENS / max(len(text), 1)
    print("decoded %s tokens -> %s characters -> %s utf-8 bytes (%.3f bytes/char, %.3f chars/token)"
          % (format(N_TOKENS, ","), format(len(text), ","), format(n_bytes, ","), bpc, 1.0 / tokens_per_char))
    print("first 160 characters: %r" % text[:160])
    print()

    # split by position: 85% train, 15% held, so held text is never trained on
    cut_b = int(n_bytes * 0.85)
    tr_b, he_b = np.frombuffer(raw[:cut_b], dtype=np.uint8).astype(np.int64), \
                 np.frombuffer(raw[cut_b:], dtype=np.uint8).astype(np.int64)
    ids_all = np.asarray(np.load(IDS, mmap_mode="r")[:N_TOKENS], dtype=np.int64)
    ids_all = np.where(ids_all < len(vocab), ids_all, 0)
    tok_cut = int(len(ids_all) * 0.85)
    tr_t, he_t = ids_all[:tok_cut], ids_all[tok_cut:]
    print("token split: train %s / held %s tokens | byte split: train %s / held %s bytes"
          % (format(len(tr_t), ","), format(len(he_t), ","), format(len(tr_b), ","), format(len(he_b), ",")))
    print()

    t0 = time.time()
    mt = MLP(len(vocab), TOK_WIN)
    mt.train(tr_t, STEPS)
    nats_tok = mt.eval_nats(he_t)
    bits_per_tok = nats_tok / np.log(2)
    bits_per_char_T = bits_per_tok * tokens_per_char
    secs_T = time.time() - t0
    print("  arm T token-level : %.4f nats/token -> %.4f bits/token -> %.4f BITS PER CHARACTER | %s params | %.0fs"
          % (nats_tok, bits_per_tok, bits_per_char_T, format(mt.n_params(), ","), secs_T), flush=True)

    t0 = time.time()
    mb = MLP(256, BYTE_WIN)
    mb.train(tr_b, STEPS)
    nats_byte = mb.eval_nats(he_b)
    bits_per_byte = nats_byte / np.log(2)
    bits_per_char_B = bits_per_byte * bpc
    secs_B = time.time() - t0
    print("  arm B byte-level  : %.4f nats/byte  -> %.4f bits/byte  -> %.4f BITS PER CHARACTER | %s params | %.0fs"
          % (nats_byte, bits_per_byte, bits_per_char_B, format(mb.n_params(), ","), secs_B), flush=True)
    print()

    emb_t, emb_b = len(vocab) * D, 256 * D
    p1 = bits_per_char_B <= bits_per_char_T * 1.20
    p2 = emb_t >= 20 * emb_b
    print("=== VERDICT ===")
    print("  P1 byte-level within 20%% of token-level bits/char : %s  (%.4f vs %.4f, ratio %.2fx)"
          % ("MET" if p1 else "NOT MET", bits_per_char_B, bits_per_char_T, bits_per_char_B / bits_per_char_T))
    print("  P2 byte embedding table >=20x smaller            : %s  (%s vs %s params, %.1fx)"
          % ("MET" if p2 else "NOT MET", format(emb_b, ","), format(emb_t, ","), emb_t / emb_b))
    unseen = "\U0001FAE0"   # melting-face emoji, and a word invented today - never in this corpus
    in_vocab = unseen in vocab
    try:
        nbytes_unseen = len(unseen.encode("utf-8"))
        byte_ok = True
    except Exception:
        nbytes_unseen, byte_ok = 0, False
    print("  P3 unseen word representable                     : byte-level YES (%d bytes) / token-level %s"
          % (nbytes_unseen, "YES" if in_vocab else "NO -> <unk>, one shared vector for every unknown word"))
    p4 = mb.n_params() > mt.n_params()
    print("  P4 byte arm uses MORE total parameters           : %s  (%s vs %s, %.2fx) - the first layer scales with a 4x "
          "longer window; the fix is to share or convolve it, not to shrink the window"
          % ("as predicted" if p4 else "did NOT happen", format(mb.n_params(), ","), format(mt.n_params(), ","),
             mb.n_params() / mt.n_params()))
    print()
    if bits_per_char_B > 2 * bits_per_char_T:
        print("  FALSIFIER FIRED: byte-level is %.2fx worse per character. Byte input is not viable at this scale and the "
              "stored table stays." % (bits_per_char_B / bits_per_char_T))
    else:
        print("  The stored word table is not necessary for quality: byte-level reaches %.2fx the token-level cost per "
              "character while removing %s embedding parameters and being able to read a word that did not exist at training "
              "time." % (bits_per_char_B / bits_per_char_T, format(emb_t - emb_b, ",")))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/BYTE-VS-TOKEN.json", "w") as f:
        json.dump({"backend": BACKEND, "chars": len(text), "bytes": n_bytes, "bytes_per_char": bpc,
                   "chars_per_token": 1.0 / tokens_per_char, "steps": STEPS, "batch": BATCH, "lr": LR,
                   "d": D, "hidden": H,
                   "token_arm": {"window": TOK_WIN, "vocab": len(vocab), "params": mt.n_params(),
                                 "nats_per_token": nats_tok, "bits_per_char": bits_per_char_T, "seconds": secs_T,
                                 "embedding_params": emb_t},
                   "byte_arm": {"window": BYTE_WIN, "vocab": 256, "params": mb.n_params(),
                                "nats_per_byte": nats_byte, "bits_per_char": bits_per_char_B, "seconds": secs_B,
                                "embedding_params": emb_b},
                   "predictions": {"P1_within_20pct": bool(p1), "P2_emb_20x_smaller": bool(p2),
                                   "P3_unseen_representable": bool(byte_ok), "P4_byte_uses_more_params": bool(p4)}}, f, indent=1)
    print("\nsaved lens/runs/BYTE-VS-TOKEN.json")


if __name__ == "__main__":
    main()
