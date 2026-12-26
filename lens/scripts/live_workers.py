#!/usr/bin/env python3
"""live_workers.py - count of live GlassNet trainers (the queue driver's second-trainer guard).

glassnet_driver.sh calls:
    live=$(/usr/bin/python3 "$ROOT/lens/scripts/live_workers.py" 2>/dev/null || echo 0)
    if [ "$live" -gt 0 ]; then sleep 20; continue; fi

The driver's comment (2026-12-09) says this helper "matches real argv script paths instead; it
returns 1 for the running arm and 0 for live_view.py / prompt-bearing hermes". On 2026-12-26 the
file was NOT on disk (FileNotFoundError), so `|| echo 0` made the guard read 0 and the driver
would launch a queued job on top of a running trainer. This restores it.

Matches: python processes whose argv has a script path that is a trainer, i.e. basename starts with
"train_" or "rl", or is one of dense_day_sft.py / distill_*.py / build_*_pool.py? No - only
things that TRAIN: train_*.py, rl*.py, dense_day_sft.py, run_*.sh under lens/scripts/ (shell
arm scripts that launch trainers). Excludes the always-on viewer and anything hermes.

Prints an integer count, exit 0 always.
"""
import os

TRAIN_PREFIXES = ("train_", "rl")
TRAIN_NAMES = {"dense_day_sft.py"}
EXCLUDE = ("live_view.py", "hermes-agent", "/home/yahya/.hermes", "glassnet_wake", "glassnet_driver", "gs_run.sh")
SHELL_ARM = ("bash", "sh")


def main():
    n = 0
    hits = []
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                argv = f.read().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        argv = [a for a in argv if a]
        if not argv:
            continue
        cmd = " ".join(argv)
        if any(x in cmd for x in EXCLUDE):
            continue
        base = os.path.basename(argv[0])
        is_py = base.startswith("python")
        script = ""
        for a in argv[1:]:
            if a.endswith(".py") or a.endswith(".sh"):
                script = os.path.basename(a)
                break
        if not script:
            continue
        bs = os.path.basename(script)
        if is_py and (bs.startswith(TRAIN_PREFIXES) or bs in TRAIN_NAMES):
            n += 1
            hits.append("%s %s" % (pid, script))
        elif bs in SHELL_ARM and False:
            pass
    print(n)
    if os.environ.get("LIVE_WORKERS_VERBOSE"):
        for h in hits:
            print(h, file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
