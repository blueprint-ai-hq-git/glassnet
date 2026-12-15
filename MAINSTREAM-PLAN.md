# Mainstream Scale-Up — Concrete Plan (staged 2026-12-15, awaiting approval before any download/launch)

## Step 1 result (already executed): DST GATE on 10M
See lens/runs/DST-GATE.json + the dump in chat. Verdict recorded there.

## Step 2 — glassnet_moe_v2 (verified numbers from the code, not estimates)
| preset | total params | active/token | offload fp16 RAM | expected peak VRAM |
|--------|-------------|--------------|------------------|--------------------|
| b08    | 809.1M      | 242.4M       | 1.41 GiB         | ~2.6-3.3 GiB       |
| b15    | 2,076.1M    | 423.7M       | 3.69 GiB         | ~3.3-3.8 GiB (checkpointed) |

b08 hits the "0.8B total / 150-250M active" target exactly; b15 overshoots to 2.1B total
(would trim n_layers to 9 for a true 1.5B). Recommendation: start with b08.

Memory plan (b08, fp32 active, fp16 offload, NO bfloat16):
  - Shared weights fp32: ~0.34 GiB GPU; experts offloaded fp16 1.41 GiB pinned RAM
  - Active top-2 experts gathered per microbatch (hard 3.8 GiB assert in the gather)
  - Optimizer: no-momentum SGD (v1 b1 law) to avoid 2x state
  - Activations/autograd: gradient checkpointing on blocks (v1's 19,681-token chapter trick)
  - System RAM: student offload 1.41 GiB + teacher cache + corpus (System-RAM streaming)

## Teacher (Part D) — ZERO DOWNLOADS NEEDED
Qwen2.5-0.5B-Instruct — LOCAL at /run/media/yahya/Hermes/models/qwen2.5-0.5b-instruct-original
(954 MB safetensors, Apache-2.0, transformers 5.14.1 installed). Verified live today:
loads fp16 at ~1.0 GiB VRAM alongside the student smoke (total 1.27 GiB), throughput
1,069 tok/s measured on the 1660 SUPER.
  Distill ETA (honest): 43,154-example corpus ~ 30M student-visible tokens; teacher-side
  forward at ~1.1K tok/s ~ 7.5 h per pass; run in 2 h sessions with rolling checkpoints,
  or distill on a 15M-token subset (~2.5-3 h) for the first pass.

## Part R (rollout-aware) and Part C (bank recall + counterfactual ORPO)
Code staged in train_mainstream_moe.py; reuses train_balanced's anti-cheat hiding and
orpo_ctx's pair machinery at v2 scale. Acceptance: free-running Necessity > 0 (read-only
xray), no_hallucination stays 100%, swap_grounded > 0.5.

## Step 3 — glassnet_chat.py (staged, boots live today)
Verified: starts on 10M-ORPO, /stats reports the exact 1,024 B/token law, /save /load
session save/restore of the whole bank (lat_ram + n), /img /audio adapters routed through
the PROJECTOR_REGISTRY into GlassNetStream.ingest_latents (same bank, no text round-trip).
Encoders needed (approval required): any Apache-2.0 vision encoder (e.g. SigLIP-B/16,
~0.4 GB) + audio encoder (e.g. Whisper-tiny encoder ~0.15 GB). Nothing downloaded yet.

## Approval checklist (what I need a YES on before the big run)
1. b08 preset start (809M/242M active) — YES/NO
2. Teacher = local Qwen2.5-0.5B-Instruct (Apache-2.0, no download) — YES/NO
3. Vision/audio encoders: approve the two downloads above, or name local alternatives — YES/NO
4. First launch = b08 10-step memory smoke, then Part D distillation in <=2 h sessions — YES/NO
