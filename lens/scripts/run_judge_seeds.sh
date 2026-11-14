#!/bin/bash
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p runs/judge logs/judge
for S in 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/loop_judge.py --windows 20000 --seed $S \
      > logs/judge/seed${S}.log 2>&1 &
done
wait
echo "JUDGE SEEDS DONE"
