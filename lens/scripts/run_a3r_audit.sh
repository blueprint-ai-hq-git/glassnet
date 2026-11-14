#!/bin/bash
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/a3r_audit.py > lens/runs/A3R-AUDIT.txt 2>&1
echo "DONE rc=$?" >> lens/runs/A3R-AUDIT.txt
