#!/bin/bash
# v3: SFT warm start + RL with group advantage and a HINGE entropy floor (not a constant bonus).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p runs/rl logs/rl
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --sft_steps 400 --steps 400 --lr 0.02 \
      --entropy_beta 0.5 --seed $S > logs/rl/v3_b05_s${S}.log 2>&1 &
done
for S in 0 1 2; do
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --sft_steps 400 --steps 400 --lr 0.02 \
      --entropy_beta 2.0 --seed $S > logs/rl/v3_b20_s${S}.log 2>&1 &
done
wait
echo "V3 ARMS FINISHED"
