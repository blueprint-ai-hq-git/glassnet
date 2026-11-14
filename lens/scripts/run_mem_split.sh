#!/bin/bash
# The split test proper: 3 seeds per arm, memory first to convergence, then language-only training.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p runs/mem logs/mem
for A in joint split; do
  for S in 0 1 2; do
    nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/mem_split.py --arm $A --keys 128 --hidden 24 \
        --lr 0.12 --warm 3000 --steps 1500 --seed $S > logs/mem/${A}_s${S}.log 2>&1 &
  done
done
wait
echo "MEM SPLIT DONE"
