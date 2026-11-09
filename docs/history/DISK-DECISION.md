# Disk: the exact numbers behind the pending cleanup decision

Measured 2026-11-09 08:30 IST. Nothing deleted. This file exists so the decision is one yes/no with a number attached, not a
fishing expedition.

    filesystem          466 G total   416 G used   51 G free   (90%)
    lens/runs/chat      115.2 GiB      6,127 .npz        163 *_best.npz = 3.05 GiB
    data/                38 G
    lens/runs/ (rest)    13 G

## What is actually big

The bulk is not this week's ladder - it is **192-epoch checkpoint series from the attention experiments**:

    tag                     files  checkpoints   GiB
    t12_attn_d512             192        192      5.99
    t7_v24k                   192        192      5.41
    t12_clean_d512            192        192      5.24
    t12_splitfix_d512         192        192      5.22
    t12_d512_full             192        192      5.22
    ------------------------------------------------
    top 5                              27.1 GiB
    fs_F2_splitfix_d512_192   144        144      3.91
    bg_d3072_mix_24            24         24      3.69
    t6_w64                    192        192      3.14
    t9_attn                   192        192      3.02
    sb_B1_d512_attn            96         96      2.99

93 arm tags appear in published docs, together 57.4 GiB.

## Options, in order of risk

**A. Hardlink the 163 `_best.npz` to their byte-identical epoch twins.** Saves **at most 3.05 GiB**, deletes nothing (both names
keep the same data). Needs a full sha256 check first - a 40-file sample was byte-identical previously, the full set has not been
checked. Low value, low risk. I would only do this as side-effect cleanup.

**B. Thin the 192-checkpoint series to a coarse grid** (e.g. keep ep1, every 8th, `_best`, and the final). The top five arms are
27.1 GiB; keeping ~25 of 192 checkpoints each keeps the curve's shape and frees roughly **23 GiB**. This is the only option that
moves the needle, and it is fully reversible in the sense that the kept checkpoints still answer "what did the curve look like",
while the discarded mid-epochs are gone.

**C. Move whole completed arms to external storage.** Frees the most (up to 57 GiB of published arms), needs a destination disk
and a manifest with sha256 per arm.

## What I will not do

Delete or thin checkpoints without his word. `lens/runs/chat` is explicitly his call, and 51 G free is enough for the running
6-epoch arm (each 3.8M-parameter checkpoint measures **14.6 MiB** on disk (`datascale_4m_nogate_s0_ep1.npz`, measured), so six epochs is
under 0.1 G - the running arm is not the disk problem, and the 192-checkpoint d512 series are **31.9 MiB each** (measured across
all 192 files of `t12_attn_d512`), which is why they dominate).

## Why this is written down rather than acted on

The single most expensive failure mode in this project so far has been a claim that outran its evidence. Deleting the only copy
of a published arm's intermediate state is the same mistake in storage form: cheap now, unrecoverable later, and it would
invalidate the checkpoint-level provenance checks (`lens/scripts/verify_wall_ab_ckpt.py`) that every published number relies on.
