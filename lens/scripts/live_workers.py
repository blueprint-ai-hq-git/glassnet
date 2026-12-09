#!/usr/bin/env python3
"""Count live GlassNet worker processes - the driver's "is a job already running" guard.

WHY THIS EXISTS (2026-12-09 17:35). glassnet_driver.sh:37 used
    pgrep -cf '^[^ ]*python3 -u (lens|tools)/'
and that pattern can NEVER match this project:
  1. the repo lives at "/run/media/yahya/HARD DISK 4/GlassNet", whose path CONTAINS SPACES,
     so `^[^ ]*python3` (no space allowed) cannot reach the word "python3";
  2. the trainer is launched as `.venv-gpu/bin/python3 lens/runs/_tmp/train_....py` - no `-u`.
Measured while the S1 density arm was using 249 % CPU (pid 2566529):
    old pattern -> 0 live,  truth -> 1 live
So with a non-empty queue the driver would have started a SECOND trainer on a machine
where the owner was already playing Roblox. It did not, only because the queue happened
to be empty.
A looser pgrep is not the fix either: 5 processes matched `python3( -u)? [^ ]*(lens|tools)/`
at the same moment (lens/live_view.py twice, plus two hermes processes whose PROMPT TEXT
mentions lens/). Counting live_view.py would block the queue for ever.

This script therefore matches arguments, not the joined command line:
  * the process runs a python binary (by /proc/<pid>/exe, so prompt text cannot fake it);
  * one of its ARGV entries is a path that ENDS IN .py and EXISTS as a file under
    <root>/lens or <root>/tools (prompt text lives inside one giant arg that is not a file);
  * that script is not in the known-not-a-job ignore list.

Usage:
  live_workers.py          -> print the integer count (what the driver consumes)
  live_workers.py --list   -> print "pid<TAB>script" for each counted process
"""
import sys
import os

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"

# Scripts that run for hours but are not training/eval work: counting them would
# keep the driver permanently "busy" and stall the queue.
IGNORE = {
    "live_view.py",
    "gn_mail.py",
    "queue_driver.py",
    "live_view_static.py",
}


def cmdline(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            raw = f.read()
    except OSError:
        return []
    if not raw:
        return []
    return [a for a in raw.split(b"\0") if a][:64]


def exe_name(pid):
    try:
        return os.path.basename(os.readlink("/proc/%d/exe" % pid))
    except OSError:
        return ""


def script_of(pid):
    """Return the worker script path this process runs, or None."""
    argv = [a.decode("utf-8", "replace") for a in cmdline(pid)]
    if not argv:
        return None
    if not exe_name(pid).startswith("python"):
        return None
    for arg in argv:
        if not arg.endswith(".py"):
            continue
        if os.path.basename(arg) in IGNORE:
            continue
        for cand in (arg, os.path.join(ROOT, arg)):
            real = os.path.realpath(cand)
            if not os.path.isfile(real):
                continue
            for sub in ("/lens/", "/tools/"):
                if (real + "/").find(ROOT + sub) == 0:
                    return real
    return None


def main():
    show = "--list" in sys.argv[1:]
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue
        s = script_of(pid)
        if s:
            found.append((pid, s))
    found.sort()
    if show:
        for pid, s in found:
            print("%d\t%s" % (pid, s))
        return 0
    print(len(found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
