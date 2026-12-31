#!/usr/bin/env python3
"""Independent CPU-only audit script for glassnet_ctx.py / rl4_dense.py / glassnet_chat.py.
Strictly CPU (CUDA_VISIBLE_DEVICES="") because another training run occupies the GPU."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("GLASSNET_TOPK", None)

import math
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from bpe import BPETokenizer
import glassnet_ctx as G
from glassnet_ctx import GlassNetCtx, GlassNetStream, WINDOW, LATENT, BASE, stream_train_step
from rl4_dense import BatchCached
import glassnet_chat as GC

assert not torch.cuda.is_available(), "Refusing to run with CUDA visible"
torch.manual_seed(42)


def heading(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def test_1_local_block_equiv_and_stream_train_step():
    heading("1. stream_train_step vs CtxBlock / forward_train (1M random model, CPU)")
    m = GlassNetCtx(128, "1M").eval()

    # Case A: T=64 <= WINDOW, pos0=0, no local_hide
    T = 64
    ids = torch.randint(5, 120, (T,)).tolist()
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        h_ref = m.emb(x)
        for li in range(m.n_local):
            h_ref, _ = m.blocks[li](h_ref, 0)
        ft_logits, _ = m.forward_train(x)
        ft_logits = ft_logits[0]

    # Run stream_train_step (with grad enabled as required by loss.backward())
    m.zero_grad(set_to_none=True)
    st = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
    y = ids[1:] + [2]
    mask = [1.0] * T
    _, aux = stream_train_step(m, st, ids, y, mask, local_hide=None, ret_out=True)
    diff_last = (aux["logits_last"] - ft_logits[-1]).abs().max().item()
    print(f"[A] pos0=0, T=64 (<=256): stream_train_step vs forward_train max|dlogit[-1]| = {diff_last:.6e}")

    # Also simulate pre-patch behavior (no n1, no FFN) on the same chunk to quantify the old bug
    with torch.no_grad():
        h_old = m.emb(x)
        for li in range(m.n_local):
            blk = m.blocks[li]
            q, k, v = blk.qkv(h_old).chunk(3, dim=-1)
            c, s = G.cs(0, T, m.d, BASE, "cpu")
            q, k = G._rope(q, c, s), G._rope(k, c, s)
            q = q.view(1, T, G.N_HEADS, blk.hd_l).transpose(1, 2)
            k = k.view(1, T, G.N_HEADS, blk.hd_l).transpose(1, 2)
            v = v.view(1, T, G.N_HEADS, blk.hd_l).transpose(1, 2)
            sc = q @ k.transpose(-1, -2) / math.sqrt(blk.hd_l)
            qpos = torch.arange(0, T)[:, None]
            kpos = qpos.t()
            keep = (kpos <= qpos) & (qpos - kpos < WINDOW)
            sc = sc.masked_fill(~keep[None, None], float("-inf"))
            att = torch.softmax(sc, -1) @ v
            h_old = h_old + blk.proj(att.transpose(1, 2).reshape(1, T, m.d))
        diff_old_local = (h_old - h_ref).abs().max().item()
        print(f"[A-old] pre-patch (no n1, no FFN) local h max|diff| vs CtxBlock = {diff_old_local:.6e}")

    # Case B: pos0=0, T=300 (> WINDOW=256) - compares CtxBlock.attention vs stream_train_step window mask
    T2 = 300
    ids2 = torch.randint(5, 120, (T2,)).tolist()
    x2 = torch.tensor(ids2, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        h_ft = m.emb(x2)
        for li in range(m.n_local):
            h_ft, _ = m.blocks[li](h_ft, 0)
        ft2_logits, _ = m.forward_train(x2)
        ft2_logits = ft2_logits[0]
    m.zero_grad(set_to_none=True)
    st2 = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
    _, aux2 = stream_train_step(m, st2, ids2, ids2[1:] + [2], [1.0] * T2, ret_out=True)
    diff_t300 = (aux2["logits_last"] - ft2_logits[-1]).abs().max().item()
    print(f"[B] pos0=0, T=300 (>256): stream_train_step vs forward_train max|dlogit[-1]| = {diff_t300:.6e}")

    # Case C: Verify exact cause of Case B: CtxBlock.attention has no lower-bound mask
    with torch.no_grad():
        blk0 = m.blocks[0]
        hn1, _ = blk0.n1(m.emb(x2), want_info=True)
        q, k, v = blk0.qkv(hn1).chunk(3, dim=-1)
        c, s = G.cs(0, T2, m.d, BASE, "cpu")
        q, k = G._rope(q, c, s), G._rope(k, c, s)
        q = q.view(1, T2, G.N_HEADS, blk0.hd_l).transpose(1, 2)
        k = k.view(1, T2, G.N_HEADS, blk0.hd_l).transpose(1, 2)
        v = v.view(1, T2, G.N_HEADS, blk0.hd_l).transpose(1, 2)
        sc = q @ k.transpose(-1, -2) / math.sqrt(blk0.hd_l)
        qpos = torch.arange(0, T2)[:, None]
        kpos = qpos.t()
        # With exact WINDOW mask:
        keep_w = (kpos <= qpos) & (qpos - kpos < WINDOW)
        att_w = (torch.softmax(sc.masked_fill(~keep_w[None, None], float("-inf")), -1) @ v).transpose(1, 2).reshape(1, T2, m.d)
        # Without lower-bound mask (causal only):
        keep_c = (kpos <= qpos)
        att_c = (torch.softmax(sc.masked_fill(~keep_c[None, None], float("-inf")), -1) @ v).transpose(1, 2).reshape(1, T2, m.d)
        a_ctx, _ = blk0.attention(hn1, 0)
        print(f"[C] CtxBlock.attention(T=300) vs causal-only max|diff| = {(a_ctx - blk0.proj(att_c)).abs().max().item():.6e}")
        print(f"[C] CtxBlock.attention(T=300) vs window-256  max|diff| = {(a_ctx - blk0.proj(att_w)).abs().max().item():.6e}")

    # Case D: stream_train_step second chunk (pos0=256, T=32) ignores previous chunk's local KV
    m.zero_grad(set_to_none=True)
    ids_full = torch.randint(5, 120, (288,)).tolist()
    st_chunk = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
    stream_train_step(m, st_chunk, ids_full[:256], ids_full[1:257], [0.0] * 256)
    _, aux_c2 = stream_train_step(m, st_chunk, ids_full[256:], ids_full[257:] + [2], [1.0] * 32, ret_out=True)
    # Compare against exact windowed local + same bank
    with torch.no_grad():
        st_ing = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
        # Run exact windowed reference manually for full 288 tokens
        h_ref2 = m.emb(torch.tensor(ids_full, dtype=torch.long).unsqueeze(0))
        for li in range(m.n_local):
            blk = m.blocks[li]
            hn1, _ = blk.n1(h_ref2, want_info=True)
            q, k, v = blk.qkv(hn1).chunk(3, dim=-1)
            c, s = G.cs(0, 288, m.d, BASE, "cpu")
            q, k = G._rope(q, c, s), G._rope(k, c, s)
            q = q.view(1, 288, G.N_HEADS, blk.hd_l).transpose(1, 2)
            k = k.view(1, 288, G.N_HEADS, blk.hd_l).transpose(1, 2)
            v = v.view(1, 288, G.N_HEADS, blk.hd_l).transpose(1, 2)
            sc = q @ k.transpose(-1, -2) / math.sqrt(blk.hd_l)
            qp = torch.arange(0, 288)[:, None]
            kp = qp.t()
            sc = sc.masked_fill(~((kp <= qp) & (qp - kp < WINDOW))[None, None], float("-inf"))
            att = (torch.softmax(sc, -1) @ v).transpose(1, 2).reshape(1, 288, m.d)
            x1 = h_ref2 + blk.proj(att)
            h2, _ = blk.n2(x1, want_info=True)
            f, _ = blk.ffn(h2, None)
            h_ref2 = x1 + f
        lat_r = m.w_lat(m.w_lat_norm(h_ref2))[0].to(torch.float16)
        h_g = h_ref2[:, 256:]
        for li in range(m.n_local, m.n_layers):
            h_g, _ = m.blocks[li](h_g, 256, lat_r, base=BASE)
        ref_c2_logit = m.head(m.final_norm(h_g))[0, -1]
    print(f"[D] pos0=256, T=32 chunked stream_train_step vs exact-windowed-288 max|dlogit[-1]| = {(aux_c2['logits_last'] - ref_c2_logit).abs().max().item():.6e}")


def test_2_run_local_ring_wrap_and_double_count():
    heading("2. GlassNetStream._run_local ring wrap-around & double-count bugs (1M random, CPU)")
    m = GlassNetCtx(128, "1M").eval()

    def exact_window_local_logits(seq_ids):
        T = len(seq_ids)
        x = torch.tensor(seq_ids, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            h = m.emb(x)
            for li in range(m.n_local):
                blk = m.blocks[li]
                hn1, _ = blk.n1(h, want_info=True)
                q, k, v = blk.qkv(hn1).chunk(3, dim=-1)
                c, s = G.cs(0, T, m.d, BASE, "cpu")
                q, k = G._rope(q, c, s), G._rope(k, c, s)
                q = q.view(1, T, G.N_HEADS, blk.hd_l).transpose(1, 2)
                k = k.view(1, T, G.N_HEADS, blk.hd_l).transpose(1, 2)
                v = v.view(1, T, G.N_HEADS, blk.hd_l).transpose(1, 2)
                sc = q @ k.transpose(-1, -2) / math.sqrt(blk.hd_l)
                qp = torch.arange(0, T)[:, None]
                kp = qp.t()
                sc = sc.masked_fill(~((kp <= qp) & (qp - kp < WINDOW))[None, None], float("-inf"))
                att = (torch.softmax(sc, -1) @ v).transpose(1, 2).reshape(1, T, m.d)
                x1 = h + blk.proj(att)
                h2, _ = blk.n2(x1, want_info=True)
                f, _ = blk.ffn(h2, None)
                h = x1 + f
            lat = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
            for li in range(m.n_local, m.n_layers):
                h, _ = m.blocks[li](h, 0, lat, base=BASE)
            return m.head(m.final_norm(h))[0, -1], h

    # Subcase A: T=256 (exactly WINDOW), ingest 256 then step 1 token at pos=256
    ids = torch.randint(5, 120, (257,)).tolist()
    ref_last, _ = exact_window_local_logits(ids)

    st = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
    st.ingest(ids[:256], verbose_every=0)
    with torch.no_grad():
        h1 = m.emb(torch.tensor([[ids[256]]]))
        for li in range(m.n_local):
            h1 = h1 + st._run_local(li, h1, 256, 1)
        lat1 = m.w_lat(m.w_lat_norm(h1))[0].to(torch.float16)
        st._write_lat(256, lat1)
        for li in range(m.n_local, m.n_layers):
            h1 = m.blocks[li](h1, 256, None, base=st.ntk_base, bank_get=st._bank)[0]
        got_last = m.head(m.final_norm(h1))[0, -1]
    d_double = (got_last - ref_last).abs().max().item()
    print(f"[A] pos0=256, T=1: GlassNetStream vs exact-window-256 max|dlogit| = {d_double:.6e}")
    # Also show BatchCached at pos=256
    bc = BatchCached(m, 1)
    _ = bc.prefill(ids[:256])
    bc_last = bc.step(torch.tensor([ids[256]]))[0]
    print(f"[A] pos0=256, T=1: BatchCached(fp16) vs exact-window-256 max|dlogit| = {(bc_last - ref_last).abs().max().item():.6e}")

    # Verify explicitly what slots _run_local reads at pos0=256, T=1:
    k0_abs = max(0, 256 + 0 - WINDOW)
    wpos = torch.arange(k0_abs, 256 + 1)
    slots = wpos % WINDOW
    print(f"[A] _run_local at pos0=256,T=1: len(wpos)={len(wpos)}, slots[0]={slots[0].item()}, slots[-1]={slots[-1].item()} (DUPLICATE slot {slots[0].item()}!)")

    # Subcase B: Ingest 200 tokens, then prompt of 60 tokens (pos0=200, T=60 -> pos0+T=260 > 256)
    ids_b = torch.randint(5, 120, (260,)).tolist()
    ref_b, _ = exact_window_local_logits(ids_b)
    # Run stream with ingest(200) + prompt(60)
    st_b = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
    st_b.ingest(ids_b[:200], verbose_every=0)
    with torch.no_grad():
        hb = m.emb(torch.tensor([ids_b[200:]]))
        for li in range(m.n_local):
            hb = hb + st_b._run_local(li, hb, 200, 60)
        latb = m.w_lat(m.w_lat_norm(hb))[0].to(torch.float16)
        st_b._write_lat(200, latb)
        for li in range(m.n_local, m.n_layers):
            hb = m.blocks[li](hb, 200, None, base=st_b.ntk_base, bank_get=st_b._bank)[0]
        got_b = m.head(m.final_norm(hb))[0, -1]
    print(f"[B] ingest(200) + prompt(60): GlassNetStream vs exact-window-256 max|dlogit| = {(got_b - ref_b).abs().max().item():.6e}")

    # Subcase C: CAUSAL LEAK test! Mutate token 259 (the LAST token) and check whether token 200's output changes!
    ids_c1 = ids_b[:]
    ids_c2 = ids_b[:]
    ids_c2[259] = (ids_c2[259] + 17) % 115 + 5  # change ONLY the last token (index 259)
    def run_turn2_local_pos0(seq):
        s = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
        s.ingest(seq[:200], verbose_every=0)
        with torch.no_grad():
            h = m.emb(torch.tensor([seq[200:]]))
            for li in range(m.n_local):
                h = h + s._run_local(li, h, 200, 60)
        return h[0, 0]  # position 200 output (MUST NOT depend on position 259!)
    out_200_c1 = run_turn2_local_pos0(ids_c1)
    out_200_c2 = run_turn2_local_pos0(ids_c2)
    leak = (out_200_c1 - out_200_c2).abs().max().item()
    print(f"[C] CAUSAL LEAK test (mutate tok 259, measure tok 200): max|diff| = {leak:.6e} (MUST be 0.0!)")

    # Subcase D: Single ingest chunk of T=512 (GlassNetStream.ingest uses CH=512 > WINDOW=256!)
    ids_d1 = torch.randint(5, 120, (512,)).tolist()
    ids_d2 = ids_d1[:]
    ids_d2[511] = (ids_d2[511] + 17) % 115 + 5  # mutate LAST token 511
    def run_ingest_pos0(seq):
        s = GlassNetStream(m, capacity=1024, device="cpu", gpu_keep=1024)
        with torch.no_grad():
            h = m.emb(torch.tensor([seq]))
            for li in range(m.n_local):
                h = h + s._run_local(li, h, 0, 512)
        return h[0, 255]  # position 255 reads slot 255 which was overwritten by token 511!
    leak_512 = (run_ingest_pos0(ids_d1) - run_ingest_pos0(ids_d2)).abs().max().item()
    print(f"[D] ingest(CH=512) CAUSAL LEAK test (mutate tok 511, measure tok 255): max|diff| = {leak_512:.6e} (MUST be 0.0!)")


def test_3_write_lat_and_bank():
    heading("3. _write_lat / _bank sliding window edge cases (CPU)")
    m = GlassNetCtx(128, "1M").eval()
    st = GlassNetStream(m, capacity=64, device="cpu", gpu_keep=16)

    # Write sequential chunks crossing gpu_keep=16: [0:10], [10:20], [20:40] (T=20 > gpu_keep=16), [40:45]
    all_lat = torch.randn(45, LATENT, dtype=torch.float16)
    st._write_lat(0, all_lat[0:10])
    assert st.gpu_start == 0
    st._write_lat(10, all_lat[10:20])
    print(f"After [10:20]: gpu_start={st.gpu_start}, gpu_range=[{st.gpu_start}, {st.gpu_start + st.gpu_keep})")
    st._write_lat(20, all_lat[20:40])
    print(f"After [20:40] (T=20>keep=16): gpu_start={st.gpu_start}, gpu_range=[{st.gpu_start}, {st.gpu_start + st.gpu_keep})")
    st._write_lat(40, all_lat[40:45])
    print(f"After [40:45]: gpu_start={st.gpu_start}, gpu_range=[{st.gpu_start}, {st.gpu_start + st.gpu_keep})")

    # Verify _bank returns exact rows for all slice patterns
    checks = [(0, 10), (0, 45), (25, 45), (28, 35), (29, 45), (30, 45)]
    for c0, c1 in checks:
        got = st._bank(c0, c1)
        diff = (got.float() - all_lat[c0:c1].float()).abs().max().item()
        print(f"  _bank({c0:2d}, {c1:2d}): shape={tuple(got.shape)}, max|diff|={diff:.6e}")

    # Cold overwrite: overwrite [2:5] while gpu_start=29
    patch = torch.randn(3, LATENT, dtype=torch.float16)
    st._write_lat(2, patch)
    diff_cold = (st._bank(2, 5).float() - patch.float()).abs().max().item()
    print(f"  Cold overwrite [2:5] while gpu_start={st.gpu_start}: max|diff|={diff_cold:.6e}")

    # Edge case: _bank(c0, c1) with c0 >= gpu_start and c1 > gpu_start + gpu_keep?
    # Normally impossible because n_seen <= gpu_start + gpu_keep after _write_lat.
    # Test non-monotonic pos0=0 write of length 1 when gpu_start=29 (no crash, RAM updated)
    diff_hot = (st._bank(29, 45).float() - all_lat[29:45].float()).abs().max().item()
    print(f"  Hot tail [29:45] intact after cold overwrite: max|diff|={diff_hot:.6e}")


def test_4_xray_and_ablate_heads_and_session_load():
    heading("4. answer(want_xray=True), _run_local(ablate_heads), session_load, local_hide")
    m = GlassNetCtx(128, "1M").eval()
    st = GlassNetStream(m, capacity=256, device="cpu", gpu_keep=256)
    ids = torch.randint(5, 120, (12,)).tolist()
    with torch.no_grad():
        gen, xrs, _ = st.answer(ids, max_new=1, want_xray=True)
    # Recompute exact xray of block 1 on the true input h_in to block 1
    with torch.no_grad():
        st_ref = GlassNetStream(m, capacity=256, device="cpu", gpu_keep=256)
        h_in = m.emb(torch.tensor([ids]))
        for li in range(m.n_local):
            h_in = h_in + st_ref._run_local(li, h_in, 0, len(ids))
        lat_new = m.w_lat(m.w_lat_norm(h_in))[0].to(torch.float16)
        st_ref._write_lat(0, lat_new)
        li_g = m.n_local
        h_out_ref, xr_ref = m.blocks[li_g](h_in, 0, None, base=BASE, want_xray=True, bank_get=st_ref._bank)
        _, xr_double = m.blocks[li_g](h_out_ref, 0, None, base=BASE, want_xray=True, bank_get=st_ref._bank)
    d_true = abs(xrs[li_g]["delta_attn_norm"] - xr_ref["delta_attn_norm"])
    d_dbl = abs(xrs[li_g]["delta_attn_norm"] - xr_double["delta_attn_norm"])
    print(f"[want_xray] layer {li_g} delta_attn_norm: answer()={xrs[li_g]['delta_attn_norm']:.6f}, true={xr_ref['delta_attn_norm']:.6f} (diff={d_true:.6e}), double-applied={xr_double['delta_attn_norm']:.6f} (diff={d_dbl:.6e})")

    # _run_local with ablate_heads={5: [0]} (only head 0) vs CtxBlock.forward(ablate_heads={5: [0]})
    with torch.no_grad():
        st_a = GlassNetStream(m, capacity=256, device="cpu", gpu_keep=256)
        h0 = m.emb(torch.tensor([ids]))
        d_st = st_a._run_local(0, h0, 0, len(ids), ablate_heads={5: [0]})
        h_ref_full, _ = m.blocks[0](h0, 0, ablate_heads={5: [0]})
        d_ref = h_ref_full - h0
    print(f"[ablate_heads={{5:[0]}}] _run_local vs CtxBlock.forward max|diff| at tok 5 = {(d_st[0, 5] - d_ref[0, 5]).abs().max().item():.6e}, any_nan={torch.isnan(d_st).any().item()}")

    # session_load TypeError & zero hot bank
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sess")
        GC.session_save(st, p, "hi")
        try:
            GC.session_load(m, p)
            print("[session_load] succeeded unexpectedly")
        except Exception as e:
            print(f"[session_load] FAILED with {type(e).__name__}: {e}")

    # stream_train_step local_hide self-attention logit overwritten to 0.0
    print("[local_hide] Checked line 589 of glassnet_ctx.py: sc[:, :, hide_t, hide_t] = 0.0 overwrites true q_t.k_t/sqrt(hd)")


def test_5_real_100m_cpu():
    heading("5. Real 100M checkpoint on CPU (roll-ANSCOVK2048-100M/best.pt, GLASSNET_TOPK=2048)")
    tok = BPETokenizer.load(os.path.join(REPO, "data", "chat", "tokenizer.json"))
    t0 = time.time()
    ck = torch.load(os.path.join(REPO, "lens", "runs", "roll-ANSCOVK2048-100M", "best.pt"),
                    map_location="cpu", weights_only=False)
    os.environ["GLASSNET_TOPK"] = "2048"
    m = GlassNetCtx(5656, "100M")
    os.environ.pop("GLASSNET_TOPK", None)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    del ck
    print(f"Loaded 100M checkpoint on CPU in {time.time() - t0:.1f}s")

    q1 = "What is 2 + 2?"
    q2 = "What is the capital of Japan?"
    q3 = "What do bees make?"
    p1 = "<user> " + q1 + "\n<assistant>"
    ids1 = tok.encode(p1, add_bos=False)
    print(f"Turn 1 prompt tokens ({len(ids1)}): {ids1}")

    with torch.no_grad():
        # Reference 1: forward_train
        ft1 = m.forward_train(torch.tensor([ids1]))[0][0, -1].float()
        # Reference 2: BatchCached (fp16 ring)
        bc = BatchCached(m, 1)
        bc1 = bc.prefill(ids1)[0].float()
        # Stream: GlassNetStream.answer internals for prefill
        st = GlassNetStream(m, capacity=10000, device="cpu", gpu_keep=10000)
        h = m.emb(torch.tensor([ids1]))
        for li in range(m.n_local):
            h = h + st._run_local(li, h, 0, len(ids1))
        lat_new = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
        st._write_lat(0, lat_new)
        for li in range(m.n_local, m.n_layers):
            h = m.blocks[li](h, 0, None, base=st.ntk_base, bank_get=st._bank)[0]
        st1 = m.head(m.final_norm(h))[0, -1].float()

    print(f"Turn 1 prefill max|dlogit|: stream vs forward_train = {(st1 - ft1).abs().max().item():.6e}")
    print(f"Turn 1 prefill max|dlogit|: BatchCached vs forward_train = {(bc1 - ft1).abs().max().item():.6e}")
    print(f"Turn 1 top1: ft={tok.decode([int(ft1.argmax())])!r}, bc={tok.decode([int(bc1.argmax())])!r}, stream={tok.decode([int(st1.argmax())])!r}")

    # Full greedy generation turn 1 & turn 2 & turn 3 on ONE shared stream vs teacher-forced forward_train
    s_mt = GlassNetStream(m, capacity=10000, device="cpu", gpu_keep=10000)
    transcript_ids = []
    for i, q in enumerate([q1, q2, q3]):
        pre = "\n" if i else ""
        pids = tok.encode(pre + "<user> " + q + "\n<assistant>", add_bos=False)
        gen, _, _ = s_mt.answer(pids, max_new=24, temperature=0.0)
        # Check exact next-token logit at the START of turn i+1 (before generating gen) against forward_train
        ctx_before_gen = transcript_ids + pids
        with torch.no_grad():
            ft_t = m.forward_train(torch.tensor([ctx_before_gen]))[0][0, -1].float()
        # Verify stream.n matches full transcript including <eos>
        transcript_ids = ctx_before_gen + gen
        print(f"Turn {i+1}: prompt_head={pids[:4]} | gen_ids={gen} | text={tok.decode(gen).strip()!r} | stream.n={s_mt.n} | len(transcript)={len(transcript_ids)}")
        if i == 0:
            # Verify step 1 (after first generated token) stream vs forward_train
            ctx_step1 = ctx_before_gen + [gen[0]]
            with torch.no_grad():
                bc_s = BatchCached(m, 1)
                _ = bc_s.prefill(ctx_before_gen)
                bc_step1 = bc_s.step(torch.tensor([gen[0]]))[0].float()
                ft_step1 = m.forward_train(torch.tensor([ctx_step1]))[0][0, -1].float()
            print(f"  Turn 1 step 1 BatchCached(fp16) vs forward_train max|dlogit| = {(bc_step1 - ft_step1).abs().max().item():.6e}")

    # Check turn 2 & 3 prefill logits directly: stream (after turn 1) vs forward_train on full history
    s_chk = GlassNetStream(m, capacity=10000, device="cpu", gpu_keep=10000)
    pids1 = tok.encode("<user> " + q1 + "\n<assistant>", add_bos=False)
    gen1, _, _ = s_chk.answer(pids1, max_new=24, temperature=0.0)
    pids2 = tok.encode("\n<user> " + q2 + "\n<assistant>", add_bos=False)
    full2 = pids1 + gen1 + pids2
    with torch.no_grad():
        ft2 = m.forward_train(torch.tensor([full2]))[0][0, -1].float()
        pos0 = s_chk.n
        h = m.emb(torch.tensor([pids2]))
        for li in range(m.n_local):
            h = h + s_chk._run_local(li, h, pos0, len(pids2))
        lat_new = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
        s_chk._write_lat(pos0, lat_new)
        for li in range(m.n_local, m.n_layers):
            h = m.blocks[li](h, pos0, None, base=s_chk.ntk_base, bank_get=s_chk._bank)[0]
        st2 = m.head(m.final_norm(h))[0, -1].float()
    print(f"Turn 2 prefill (pos0={pos0}, T={len(pids2)}, total={len(full2)}): stream vs forward_train max|dlogit| = {(st2 - ft2).abs().max().item():.6e}")
    print(f"Turn 2 top1: ft={tok.decode([int(ft2.argmax())])!r}, stream={tok.decode([int(st2.argmax())])!r}")
    print(f"Turn 2 top5 ft: {[(tok.decode([int(k)]), round(float(v), 2)) for v, k in zip(*ft2.topk(5))]}")

    # Fresh turn 2 (just q2 alone)
    s_fresh = GlassNetStream(m, capacity=10000, device="cpu", gpu_keep=10000)
    gen2_fresh, _, _ = s_fresh.answer(tok.encode("<user> " + q2 + "\n<assistant>", add_bos=False), max_new=24, temperature=0.0)
    print(f"Turn 2 FRESH stream: {tok.decode(gen2_fresh).strip()!r} (gen_ids={gen2_fresh})")
    s_fresh3 = GlassNetStream(m, capacity=10000, device="cpu", gpu_keep=10000)
    gen3_fresh, _, _ = s_fresh3.answer(tok.encode("<user> " + q3 + "\n<assistant>", add_bos=False), max_new=24, temperature=0.0)
    print(f"Turn 3 FRESH stream: {tok.decode(gen3_fresh).strip()!r} (gen_ids={gen3_fresh})")


if __name__ == "__main__":
    test_1_local_block_equiv_and_stream_train_step()
    test_2_run_local_ring_wrap_and_double_count()
    test_3_write_lat_and_bank()
    test_4_xray_and_ablate_heads_and_session_load()
    test_5_real_100m_cpu()
    print("\nDONE")
