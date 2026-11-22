#!/bin/bash
# freeze-watch.sh - one line every ~14 s, so a freeze leaves a trail that survives it.
#
# WHY THIS EXISTS AGAIN (2026-11-21 19:06): on 2026-11-21 at 15:04:31 the GPU fell off the bus (36 nvidia-modeset "Error while waiting
# for GPU progress" lines, NVRM rpcSendMessage 0x0000000f, then "No devices were found"). The watchdog that was supposed to be recording
# that moment was NOT RUNNING and its script was gone, so the event has no watchdog telemetry - only journalctl, which dies with the
# reboot. This file is re-created so the next one is on the record.
#
# It logs to an ext4 path, not the damaged NTFS project disk, because the point is to survive a freeze.
OUT=/home/yahya/freeze-watch.log
while true; do
  TS=$(date '+%F %T')
  MEM=$(awk '/MemAvailable/{a=$2}/^Cached/{c=$2}/^Dirty/{d=$2}/SwapFree/{s=$2}END{printf "avail=%dMB cached=%dMB swapfree=%dMB dirty=%dMB", a/1024, c/1024, s/1024, d/1024}' /proc/meminfo)
  LOAD=$(cut -d' ' -f1-3 /proc/loadavg)
  GPU=$(timeout 5 nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -1)
  case "$GPU" in *"No devices"*|*"Unknown Error"*|*"failed"*) GPU="GPU_LOST($GPU)";; esac
  # BUG FIXED (2026-11-21 20:55): grep -c prints 0 and exits 1 when there are no matches, so `|| echo 0` appended a SECOND 0 and every
  # log line was split across two lines, putting a stray "0" in the file. Now the count is taken without the fallback.
  NVRM=$(dmesg 2>/dev/null | grep -c 'NVRM\|nvidia-modeset: ERROR')
  NVRM=${NVRM:-0}
  echo "$TS | $MEM | load $LOAD | $GPU | nvrm_err=$NVRM" >> "$OUT"
  sleep 14
done
