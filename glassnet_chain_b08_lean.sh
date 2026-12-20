#!/usr/bin/env bash
# glassnet_chain_b08_lean.sh - b08 MoE distillation chain, LEAN RAM mode (co-run with RL3)
# Same v3 protocol (wait for VRAM, session, resume from latest.pt, PAUSE file honored)
# but always GLASSNET_CHAT_KEEP=8000 so total system RAM stays near the 11 GiB law.
set -uo pipefail
unset PYTHONPATH PYTHONHOME
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
LOG="lens/runs/distill-chain.log"
PY=/home/yahya/hermes-env/bin/python
gpu_free_mib() { /usr/bin/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
echo "$(date '+%F %T') | chain LEAN started (co-run with RL3)" >> "$LOG"
while true; do
  if [ -f "lens/runs/.15M_DONE" ]; then
    echo "$(date '+%F %T') | 15M-token target DONE - chain exiting" >> "$LOG"
    break
  fi
  # 4200 MiB (was 2400): b08 boot peaks ~3.43 GiB and RL3 holds ~2.2 -> co-run OOMed
  # by 20 MiB. Wait for RL3 to finish first (bash re-reads this file, so live too).
  until [ "$(gpu_free_mib)" -ge 4200 ]; do
    echo "$(date '+%F %T') | waiting for VRAM | free=$(gpu_free_mib) MiB" >> "$LOG"
    sleep 120
  done
  echo "$(date '+%F %T') | launching LEAN session | chat_keep=8000 freeVRAM=$(gpu_free_mib) MiB" >> "$LOG"
  env -u PYTHONPATH -u PYTHONHOME OMP_NUM_THREADS=2 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      GLASSNET_EXPERT_VRAM_CAP_GIB=3.0 \
      GLASSNET_CHAT_KEEP=8000 \
      taskset -c 6,7 nice -n 10 \
      "$PY" -u distill_b08_session_v2.py >> "$LOG" 2>&1
  echo "$(date '+%F %T') | session ended rc=$?" >> "$LOG"
  sleep 15
done
