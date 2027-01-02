#!/usr/bin/env python3
"""glassnet_chat.py - Part-1 unified local chatbot core (STAGED 2026-12-15, zero retraining).
A clean terminal chat loop over the lossless 1,024 B/token tiered KV bank:
  - EVERY user turn and assistant reply is streamed into the SAME long-term bank
    (lossless, no summarization, no truncation; context length = System-RAM bound).
  - Modular projector interfaces for FROZEN Vision and Audio encoders: they translate
    non-text inputs into per-chunk 512-d fp16 latent slots that stream into the same
    bank (1,024 B/token), so images/audio live in the identical long-term memory.
    The encoders themselves are NOT part of this repo - only the interface contract.
  - Optional read-only X-Ray side panel (--xray): per-turn Necessity/Sufficiency +
    GlassLayer feature ids, strictly torch.no_grad(), never in any loss.

USAGE:
  python glassnet_chat.py --size 10M --ckpt GLASSNET-CTX-10M-ORPO.pt
  python glassnet_chat.py --size 50M --ckpt GLASSNET-CTX-50M-ORPO.pt --xray
  /new      clear the conversation (fresh stream)
  /explain  causal explain() for the last question (explain_chat.py: pre-answer, path,
            Necessity / random control / Sufficiency)
  /save     dump the transcript to lens/runs/chat-<timestamp>.txt
  /stats    bank byte report ((input+output) x 1,024 B/token accounting)
  /quit
"""
import argparse
import gc
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream

GPU_KEEP_TOKENS = 256_000          # ~256 MiB hot window (VRAM guardrail); rest in pinned RAM
MAX_NEW_CAP = 512                  # per-turn output cap (spec)
DEC = {"temperature": 0.7, "rep_penalty": 1.15}   # clean decoding settings


class VisionProjector:
    """CONTRACT for a frozen vision encoder + trainable-light projector (Part-1 interface).
    encode(image) -> (n_slots, 512) fp16 latents, streamed 1,024 B/token into the bank.
    NOT IMPLEMENTED here (no encoder weights in-repo); raises honestly until plugged in."""


    def encode(self, image):
        raise NotImplementedError("plug a frozen Vision encoder here; output (n,512) fp16 latents")


class AudioProjector:
    """CONTRACT for a frozen audio encoder (e.g. wav2vec-style) -> (n_slots, 512) fp16 latents."""


    def encode(self, waveform):
        raise NotImplementedError("plug a frozen Audio encoder here; output (n,512) fp16 latents")


def wrap_user(text):
    return "<user> " + text + "\n<assistant>"


# 2027-01-01: the 100M chat model was trained on the template "What is 47 + 89?" (spaces around
# the operator, capital W). Measured in part2/chat_diag.py: "What is 2 + 2?" -> "It is 4." but
# "what is 2+2 man!" -> echoes the question, "what is 2+2" -> "2+4". This normaliser maps common
# typing to the trained template so the user is not fighting the phrasing. --no-clean turns it
# off. It never changes a number or an operator, only spacing / capitalisation / filler words.
import re as _re

_FILLER = ("man", "bro", "buddy", "dude", "please", "pls", "plz", "yaar", "bhai", "lol")
_ARITH = _re.compile(
    r"^(?:what\s*(?:is|'s)|whats|calculate|compute|how\s+much\s+is)?\s*"
    r"(-?\d+)\s*(\+|-|x|\*|plus|minus|times|multiplied\s+by)\s*(-?\d+)$")


def clean_user(text):
    t = " ".join(text.strip().split())
    t_core = t.rstrip("!?., ").strip()
    tl = t_core.lower()
    words = tl.split()
    while words and words[-1] in _FILLER:
        words.pop()
    core_words = t_core.split()[:len(words)]
    tl = " ".join(words)
    t_core = " ".join(core_words)
    if not tl:
        return t
    m = _ARITH.match(tl)
    if m:
        op = {"plus": "+", "minus": "-", "times": "x", "*": "x",
              "multiplied by": "x"}.get(m.group(2), m.group(2))
        return "What is %s %s %s?" % (m.group(1), op, m.group(3))
    for lead in ("whats ", "what's ", "Whats ", "What's "):
        if tl.startswith(lead):
            t_core = "What is " + t_core[len(lead):]
            tl = t_core.lower()
    if tl.startswith(("what is", "what was", "where is", "who is", "when is", "how many", "how much")):
        return t_core[0].upper() + t_core[1:] + "?"
    if t.endswith("?"):
        return t_core[0].upper() + t_core[1:] + "?"
    return t


class SiglipVisionProjector(VisionProjector):
    """Real vision adapter: SigLIP-B/16 (LOCAL, Apache-2.0, encoders/siglip-b16).
    image -> patch embeddings (n=256 patches, d=768) -> linear to 512-d fp16 latents."""

    def __init__(self):
        from transformers import SiglipImageProcessor, SiglipVisionModel
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "encoders", "siglip-b16")
        # image tower + image processor ONLY (no tokenizer -> no protobuf dependency)
        self.proc = SiglipImageProcessor.from_pretrained(base)
        self.model = SiglipVisionModel.from_pretrained(base).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.proj = torch.nn.Linear(768, 512)

    def encode(self, image):
        with torch.no_grad():
            inp = self.proc(images=image, return_tensors="pt")
            feats = self.model(**inp).pooler_output                    # (1, 768)
        return self.proj(feats).detach().half().cpu().numpy()[None]    # (n=1, 512) fp16 slots


class WhisperAudioProjector(AudioProjector):
    """Real audio adapter: Whisper-tiny ENCODER (LOCAL, Apache-2.0, encoders/whisper-tiny).
    audio 16 kHz -> encoder hidden states (T=1500, d=384) -> linear to (n,512) fp16 slots."""

    def __init__(self):
        from transformers import WhisperFeatureExtractor, WhisperModel
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "encoders", "whisper-tiny")
        self.feat = WhisperFeatureExtractor.from_pretrained(base)
        self.model = WhisperModel.from_pretrained(base).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.proj = torch.nn.Linear(384, 512)

    def encode(self, waveform):
        import numpy as _np
        wav = _np.asarray(waveform, dtype=_np.float32)
        inp = self.feat(wav, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            hid = self.model.encoder(inp.input_features).last_hidden_state[0]  # (1500, 384)
        return self.proj(hid).detach().half().cpu().numpy()            # (n, 512) fp16 slots


PROJECTOR_REGISTRY = {
    # keyed by adapter name -> class that returns (n_slots, 512) fp16 latents per input
    "vision:none": VisionProjector,
    "audio:none": AudioProjector,
    "vision:siglip": SiglipVisionProjector,
    "audio:whisper": WhisperAudioProjector,
}


def session_save(s, path, transcript):
    import numpy as _np
    _np.savez(path + ".npz", lat_ram=_np.asarray(s.lat_ram), n=s.n)
    with open(path + ".txt", "w") as f:
        f.write(transcript)
    return "%s.npz (+ .txt)" % path


def session_load(m, path):
    import numpy as _np
    z = _np.load(path + ".npz")
    # 2026-12-31 (audit D6): assigning a numpy array to a torch half tensor raised TypeError,
    # and the GPU hot window (s.lat) was left all zeros -> _bank served zeros for every token.
    arr = torch.from_numpy(_np.asarray(z["lat_ram"], dtype=_np.float16))
    s = GlassNetStream(m, capacity=arr.shape[0], gpu_keep=GPU_KEEP_TOKENS)
    s.lat_ram[: arr.shape[0]] = arr
    s.n = int(z["n"])
    s.gpu_start = max(0, s.n - s.gpu_keep)
    s.lat.copy_(s.lat_ram[s.gpu_start:s.gpu_start + s.gpu_keep].to(s.dev))
    return s, open(path + ".txt").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="10M")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--xray", action="store_true", help="read-only X-Ray side panel")
    ap.add_argument("--temp", type=float, default=DEC["temperature"],
                    help="sampling temperature; 0.0 = greedy (the 100M chat checkpoint needs 0)")
    ap.add_argument("--rep", type=float, default=DEC["rep_penalty"], help="repetition penalty")
    ap.add_argument("--ctx", type=int, default=100_000,
                    help="context bank capacity in tokens (1,024 B/token -> a 1,000,000-token "
                         "window costs 1.02 GB RAM); e.g. --ctx 1000000")
    ap.add_argument("--multi", action="store_true",
                    help="keep the conversation in one stream (multi-turn drifts at 100M: "
                         "measured 2027-01-01). Default: one fresh stream per question")
    ap.add_argument("--no-clean", action="store_true",
                    help="send the text exactly as typed (no template normaliser)")
    a = ap.parse_args()
    DEC["temperature"] = float(a.temp)
    DEC["rep_penalty"] = float(a.rep)
    tok = BPETokenizer.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "chat", "tokenizer.json"))
    name = a.ckpt or "GLASSNET-CTX-%s-ORPO.pt" % a.size
    # 2026-12-31: an existing path is used as given (so a checkpoint downloaded from Hugging Face
    # works with --ckpt ./glassnet-100m-chat.pt); otherwise the name is looked up in lens/runs/.
    ck_path = a.ckpt if (a.ckpt and os.path.exists(a.ckpt)) else os.path.join(RUNS, name)
    if ck_path.endswith(".safetensors"):
        # 2027-01-02: safetensors is a plain header + raw bytes (no pickle, hub reads the shapes).
        # head.weight and emb.weight are the same tied tensor, so both keys are in the file
        # (identical copies) and load_state_dict accepts them.
        from safetensors.torch import load_file
        ck = {"state_dict": load_file(ck_path, device="cpu")}
    else:
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, a.size).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    s = GlassNetStream(m, capacity=a.ctx, gpu_keep=GPU_KEEP_TOKENS)
    print("glassnet_chat | %s (%s) | bank 1,024 B/token | hot window %d tok | /quit to exit"
          % (a.size, name, s.gpu_keep))
    turn = 0
    last_user = None
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/new":
            del s
            gc.collect()
            torch.cuda.empty_cache()
            s = GlassNetStream(m, capacity=a.ctx, gpu_keep=GPU_KEEP_TOKENS)
            turn = 0
            print("(fresh stream - bank cleared)")
            continue
        if user == "/stats":
            r = s.bytes_report()
            print("bank: %d tokens | %d B/token | total %.3f GiB | hot %d tok | headroom %d"
                  % (r["tokens"], r["latent_bytes_per_token"], r["total_kv_gib"],
                     r["gpu_hot_tokens"], r["headroom_left"]))
            continue
        if user == "/explain":
            # 2026-12-28: causal explain() for the last question - pre-answer top-5, the
            # feature path, Necessity / random control / Sufficiency (explain_chat.py).
            if last_user is None:
                print("(ask something first)")
                continue
            try:
                from explain_chat import explain_one
                explain_one(m, tok, last_user, k_top=4, dev=DEV)
            except Exception as e:
                print("[explain] failed: %r" % (e,))
            continue
        if user.startswith("/save"):
            p = user.split(" ", 1)[1] if " " in user else os.path.join(
                RUNS, "chat-%s" % time.strftime("%Y%m%d-%H%M%S"))
            print("saved -> %s" % session_save(s, p, ""))
            continue
        if user.startswith("/load"):
            p = user.split(" ", 1)[1].strip()
            s, _tr = session_load(m, p)
            turn = 1 if s.n > 0 else 0
            print("session restored: bank %d tokens" % s.n)
            continue
        if user.startswith("/img") or user.startswith("/audio"):
            kind = user.split(" ", 1)[0]
            adapter_cls = PROJECTOR_REGISTRY.get(kind[1:] + ":none")
            if adapter_cls is None:
                print("[multimodal] no adapter registered for %s" % kind[1:])
                continue
            try:
                slots = adapter_cls().encode(user.split(" ", 1)[1] if " " in user else "")
            except NotImplementedError as e:
                print("[multimodal] adapter staged, encoder not wired yet: %s" % e)
                continue
            s.ingest_latents(slots)   # (n,512) fp16 -> 1,024 B/token bank, same law
            continue
        turn += 1
        if a.no_clean is False:
            cleaned = clean_user(user)
            if cleaned != user:
                print("   (sent as: %s)" % cleaned)
            user = cleaned
        last_user = user
        if not a.multi and s.n > 0:
            # 2027-01-01: the 100M model is single-turn (measured drift in a shared stream);
            # default is a fresh bank per question. --multi keeps the history.
            del s
            gc.collect()
            torch.cuda.empty_cache()
            s = GlassNetStream(m, capacity=a.ctx, gpu_keep=GPU_KEEP_TOKENS)
            turn = 1
        # 2026-12-31: training's multi-turn rows are "<eos>\n<user>" (42,481 rows of poolBIG).
        # With no separator after the previous <eos> the model kept repeating the first answer
        # ("It is 4." for every question).
        pre = "\n" if turn > 1 else ""
        ids = tok.encode(pre + wrap_user(user), add_bos=False)
        t0 = time.time()
        gen, xrs, rep = s.answer(ids, max_new=64, max_new_cap=MAX_NEW_CAP, **DEC)
        reply = tok.decode(gen).strip()
        dt = time.time() - t0
        print("glassnet> %s" % reply if reply else "glassnet> (empty)")
        print("   [turn %d | %.1f s | bank %d tok = %.3f MiB | peak gpu %.2f GiB]"
              % (turn, dt, s.n, s.n * 1024 / 2**20,
                 torch.cuda.max_memory_allocated() / 2**30))
        assert torch.cuda.memory_allocated() / 2**30 <= 3.8, "VRAM cap exceeded in chat"
        if a.xray:
            import xray_live
            r = xray_live.probe_all(m, tag="chat-turn%d" % turn)
            print("   [xray read-only] N-drop %s | S-survives %s | glass %.3f dead %s"
                  % (r.get("necessity_drop"), r.get("sufficiency_survives"),
                     r.get("active_frac"), r.get("dead_feats")))
    print("bye")
    del s, m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
