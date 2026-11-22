# Automation: the parts that keep the machine working without a human

Copied here from `~/.local/bin/` so they are versioned, backed up and reviewable.

| file | what it does | why it exists |
|---|---|---|
| `glassnet_driver.sh` | queue driver: launches the first PENDING queue item through the chain, one at a time, never re-runs a finished one, honours `STOP`, rewrites `lens/runs/QUEUE-STATUS.txt` every loop | without it the machine idled whenever a turn ended without a launch |
| `glassnet_chain.sh` | runs one work script, then wakes the agent, then sends a completion notice | the original design: one job, then a wake |
| `glassnet_notify.sh` | one short Telegram message on EVERY job end: label, pass/fail, one result line, next pending item | the chain only messaged on FAILURE, so successful jobs were silent unless the agent remembered to speak - several went silent and the system looked dead |
| `freeze-watch.sh` | memory, load, GPU temperature and NVIDIA error counts every ~14 s | it is what identified the NVIDIA driver as the freeze cause |

## Services (systemd --user, boot-enabled, Linger=yes)

```
glassnet-driver.service        Restart=always, Nice=19
glassnet-freeze-watch.service  Restart=always
```

Verified after the forced shutdown on 2026-11-22 19:11: the driver restarted by itself at 19:11:52 and relaunched the pending job with
no human action.

## The queue

`lens/runs/QUEUE-MACHINE.txt`, one line per item: `work_script|label|done_marker`.

**Keep it stocked.** When it empties the driver heartbeats by design and `lens/runs/QUEUE-STATUS.txt` reads `IDLE - queue empty`. That is
correct behaviour, but it is also what made the system look dead on 2026-11-22 afternoon: the queue held one item, it finished, and
nothing said so anywhere a person would look.
