#!/bin/bash
# chat_chain.sh - 2026-12-23: EOS push round on CHAT-ONLY data.
# Why: POOL3 (200M-mix style) reached CE 2.2607 but stop_by_eos only 1/5 - EOS targets are
# ~1% of the loss when chat is 40% of the pool. Chat-only rows are assistant turns with
# <eos>, so the stop signal is a real share of the loss.
# Val is ALWAYS data/pool10M chat rows (POOL_VAL_FROM) so CE stays comparable (baseline 2.2607).
set -uo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
PY=/home/yahya/hermes-env/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export POOL_PATH=data/pool200M/chat.jsonl
export POOL_VAL_FROM=data/pool10M/pool.jsonl

if [ ! -s data/pool200M/chat.jsonl ]; then
  $PY - <<'EOF'
import json
n = 0
with open("data/pool200M/pool.jsonl") as f, open("data/pool200M/chat.jsonl", "w") as w:
    for line in f:
        o = json.loads(line)
        if o["kind"] == "generalize" and o["src"] in ("smol-magpie-ultra", "oasst2"):
            w.write(line)
            n += 1
print("[chat pool] rows", n)
EOF
fi

if [ ! -f "lens/runs/roll-CLEAN-CHAT-100M/final.pt" ]; then
  echo "=== stage A: chat-only SFT 6000 lr 5e-5 ==="
  POOL_SIZE=100M POOL_STEPS=6000 POOL_LR=5e-5 \
  POOL_SRC=lens/runs/roll-CLEAN-POOL3-100M/best.pt POOL_OUT=lens/runs/roll-CLEAN-CHAT-100M \
    $PY -u train_pool.py > lens/runs/chat_sft.log 2>&1
  echo "stageA rc=$?"
  $PY -u eval_speech.py lens/runs/roll-CLEAN-CHAT-100M/final.pt > lens/runs/chat_gate.txt 2>&1
fi
if [ -f "lens/runs/roll-CLEAN-CHAT-100M/final.pt" ] && \
   [ ! -f "lens/runs/roll-CLEAN-CHAT2-100M/final.pt" ]; then
  echo "=== stage B: chat-only SFT 6000 lr 3e-5 ==="
  POOL_SIZE=100M POOL_STEPS=6000 POOL_LR=3e-5 \
  POOL_SRC=lens/runs/roll-CLEAN-CHAT-100M/final.pt POOL_OUT=lens/runs/roll-CLEAN-CHAT2-100M \
    $PY -u train_pool.py > lens/runs/chat2_sft.log 2>&1
  echo "stageB rc=$?"
  $PY -u eval_speech.py lens/runs/roll-CLEAN-CHAT2-100M/final.pt > lens/runs/chat2_gate.txt 2>&1
fi
echo "[chat chain] done"
