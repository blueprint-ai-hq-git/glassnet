#!/bin/bash
# Night shutdown for 2026-11-10. Puts the project to sleep without losing work.
#
# What this does, in order:
#   1. STOP-NIGHT marker, so the wake timer, the chain and the resident guards all refuse to start anything new
#   2. stop and disable the timers (wake + pii audit)
#   3. stop the resident keeper units (they re-launch a trainer every 15 min, so they must go before the trainer)
#   4. stop the trainer gracefully with SIGTERM; it saves a checkpoint every epoch, so at most the current epoch's
#      partial progress is lost, and that is recorded as INCOMPLETE rather than silently dropped
#   5. stop the live view
#   6. print what is left running, so the claim "everything is stopped" is checked and not assumed
#
# Nothing is deleted. No checkpoints or logs are touched.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1

echo "=== 1. STOP marker ==="
printf 'shutdown 2026-11-10 21:09 IST - requested by Yahya\n' > lens/runs/STOP-NIGHT
ls -la lens/runs/STOP-NIGHT

echo "=== 2. timers ==="
systemctl --user stop glassnet-wake.timer 2>&1 | tail -1
systemctl --user disable glassnet-wake.timer 2>&1 | tail -1
systemctl --user stop glassnet-pii-audit.timer 2>&1 | tail -1

echo "=== 3. resident keepers (must stop before the trainer, or they relaunch it) ==="
for u in $(systemctl --user list-units 'glassnet-res-*' --no-legend --plain 2>/dev/null | awk '{print $1}'); do
  echo "  stopping $u"
  systemctl --user stop "$u" 2>&1 | tail -1
done

echo "=== 4. trainer: SIGTERM so it can flush, then confirm ==="
TRAINER=$(pgrep -f "python3 -u lens/scripts/train_chat.py" | head -1)
if [ -n "$TRAINER" ]; then
  echo "  trainer pid $TRAINER -> SIGTERM"
  kill -TERM "$TRAINER" 2>/dev/null
  for i in $(seq 1 20); do
    pgrep -f "python3 -u lens/scripts/train_chat.py" > /dev/null 2>&1 || break
    sleep 2
  done
  if pgrep -f "python3 -u lens/scripts/train_chat.py" > /dev/null 2>&1; then
    echo "  still alive after 40 s; leaving it (never SIGKILL a trainer mid-checkpoint)"
  else
    echo "  trainer stopped"
  fi
else
  echo "  no trainer running"
fi

echo "=== 5. live view ==="
systemctl --user stop glassnet-liveview.service 2>&1 | tail -1

echo "=== 6. what is left (checked, not assumed) ==="
echo "--- trainers/chains/liveview ---"
pgrep -af 'train_chat.py|glassnet_chain.sh|liveview.py' | grep -v pgrep || echo "  none"
echo "--- active glassnet units ---"
systemctl --user list-units 'glassnet*' --no-legend --plain 2>/dev/null | awk '{print "  " $1, $3, $4}'
echo "--- GPU ---"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "=== done $(date '+%F %T') ==="
