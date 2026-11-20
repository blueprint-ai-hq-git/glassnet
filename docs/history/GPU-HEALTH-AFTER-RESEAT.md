# GPU HEALTH AFTER THE RESEAT — 2026-11-20 11:10

Yahya powered off, pulled the GTX 1660 SUPER, blew the dust out, reseated it, and rebooted. This file records
what the machine actually measured afterwards. **The card is healthy under load.** Every number below comes
from a command run on this machine at the timestamps shown; nothing here is estimated.

## Before the reseat (10:56, same morning)

```
nvidia-smi: Unable to determine the device handle for GPU0: 0000:01:00.0: Unknown Error
            No devices were found
kernel:     NVRM: _issueRpcAndWait: rpcSendMessage failed with status 0x0000000f for fn 76
            NVRM: nvAssertFailedNoLog: Assertion failed: 0 @ rpc.c:2090
```

The card was still enumerated on the PCI bus, but the driver's firmware channel was dead. That state is what
freezes the entire desktop, mouse included, while a game is running: the compositor is waiting on a GPU that
will never answer. It was not RAM (5.5 GB free) and not swap (668 KB of 4 GB used).

## After the reseat (11:08 — cold boot)

```
driver          595.99.02  (NVIDIA open kernel module, CUDA 13.2)
vbios           90.16.4F.40.69
card            GeForce GTX 1660 SUPER, 6144 MiB
idle            33 C, 25% fan, 13 W, P8, 263 MiB used
PCIe at idle    gen 1 x16   (correct: the link downclocks when idle to save power)
kernel log      clean — no Xid, no NVRM, no AER this boot
/dev nodes      nvidia0, nvidiactl, nvidia-modeset, nvidia-uvm, nvidia-uvm-tools all present
```

## Load test — `tools/gpu_load_test.py`, 76.5 s of continuous float32 matmul, ~2.5 GB resident

```
matmuls          264  ->  1600.4 GFLOPS sustained
temperature      peak 55 C
power            peak 120 W of a 125 W cap
SM clock         peak 1980 MHz (1950-1980 sustained)
utilisation      97-100% for the whole run
PCIe under load  gen 3 x16   <- trains up to full speed, so the slot contact is good
kernel log       clean — no Xid, no NVRM, no AER during the load
after the load   51 C, 49 W, P2, memory released
```

## Verdict

**The reseat fixed the fault.** At idle and under a full-load burn the card behaves exactly as a healthy
1660 SUPER should, and the PCIe link trains to **gen 3 x16** under load rather than sagging to a narrower
link — which is precisely how a marginal slot contact presents.

## What is still not proven, stated plainly

1. **76 seconds is not a two-hour gaming session.** A repeat freeze would move the suspicion to power
   delivery: the card pulls **120 W of a 125 W cap**, on a Gigabyte B550M DS3H in a Fujitsu ESPRIMO chassis,
   so the age and rating of the PSU matter. A failing PSU looks exactly like this — perfect at idle, wedged
   under sustained load.
2. **The driver is very new** (595.99.02 open module, CUDA 13.2) while this project's cupy is built against
   CUDA 12.9. cupy imported and ran correctly in the load test, so no action is needed — but it is worth
   remembering if an intermittent fault appears.
3. **This does not say the card is new.** It says it is currently healthy at idle and under a short burn.

## If it freezes again, capture this before force-shutting-down

```
journalctl -k -b | grep -iE 'xid|nvrm' | tail -20
```

The Xid number identifies the failure:

| Xid | meaning |
|-----|---------|
| 13 / 31 | illegal memory access / corrupted push buffer |
| 43 | GPU stopped processing (often driver or PSU) |
| 62 | internal micro-controller halt |
| 79 | GPU fell off the bus — contact or power |
| 48 | double-bit ECC error |

## Project context: what this does and does not unblock

The GPU was never used by the current training line — `untied6k` is a NumPy run pinned to two CPU cores — so
no experiment was blocked by the fault itself. What it blocked was the machine being usable. `untied6k`
resumed from `untied6k_K8_ep3250.npz` at 11:12:01 with 4,735,970 model parameters and a 163,840-parameter
window bank, verified by its own `RESUME:` line.
