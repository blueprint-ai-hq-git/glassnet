# FREEZE INVESTIGATION - CORRECTED 2026-11-20 11:22

## Yahya's objection, which was correct

> "you don't freeze if the GPU actually disconnects... it just happens while I am playing games... Roblox
> doesn't even demand any power, it just freezes so it is something else"

He was right, and the first conclusion ("the GPU wedged, that is the cause") was premature. Two corrections:

1. **My load test measured the wrong path.** cupy exercises CUDA compute; Roblox runs through the display path
   (Vulkan/OpenGL via Sober's Wine stack). A card can pass a compute burn and still hang the compositor. So that
   test proved the card is not dead — it did not prove the GPU is innocent.

2. **My own watchdog mislabelled the CPU fields, and I repeated the error.** v2 printed field 4 of a
   `/proc/stat` sample as `iowait` when field 4 is `idle`, so a normal 70%-idle gaming load read as
   **"iowait=69%"**. I briefly concluded a disk was choking the machine. What exposed it: **the disks were idle
   in the very same samples** (sda 4 writes in 5 s, sdc 0, sdb 0). Fixed and relabelled `IDLE`.

## What is actually true while he plays Roblox (measured 11:19-11:21)

```
CPU        user 23%  sys 7%  IDLE 70%
GPU        45 C, 44-50 W of 125 W, 798 MiB, 31-39% utilisation
disks      sda 4 writes/5s, sdc 0 writes, sdb 0 writes   <- idle
memory     9.9 GB available, swap 4095 MB free, dirty 4-6 MB
load       4.8-5.5 with 70% idle
```

**Nothing is saturated.** So the freeze is not CPU exhaustion, not RAM exhaustion, not swap thrash, not disk
thrash, and not GPU load. That eliminates the whole "too much work" family of explanations.

## What the boot records show

```
boot -2 (Nov 19)  ended 21:22:43  CLEAN shutdown sequence, Roblox had exited clean_exit_success
boot -4 (Nov 18)  ended 21:08:30  CLEAN
boot -6 (Nov 17)  ended 20:48:20  CLEAN
boot -7 (Nov 16)  ended 22:01:05  CLEAN
boot -1 (Nov 20)  ended 10:58:29  *** ABRUPT - journal stops, no shutdown sequence ***
boot -3 (Nov 19)  ended 17:32:24  *** ABRUPT ***
boot -5 (Nov 18)  ended 16:28:40  *** ABRUPT ***
```

Across **every stored boot** there is not one `soft lockup`, `hard LOCKUP`, `Kernel panic` or `hung task`. The
only OOM kills on record are from **2026-11-09** (containerd, a watcher, chrome) — a week old and unrelated.

**An abrupt end with no kernel log at all is the signature of a hang below the OS's ability to log**: the kernel
had no chance to write anything. That points at hardware — power delivery, memory stability, or a device that
takes the bus down — rather than at a software bug, because every software hang of that kind leaves at least a
partial trace.

## What the NTFS damage is, and is not

The project disk `/dev/sdc5` (HARD DISK 4, `ntfs3`, **89% full, 53 GB free of 466 GB**) logs repeating
`ntfs3(sdc5): MFT: r=92f49, expect seq=2 instead of 1`:

```
boot 0     9 errors      boot -1   58 errors
boot -2   19 errors      boot -3  117 errors      boot -5  113 errors
```

That is real filesystem damage and needs repairing (`ntfsfix` with his password, or `chkdsk` from Windows). But
**the disks were idle during the gaming samples**, so it is not currently the freeze mechanism. It is a separate
liability, and it is on the disk this project writes every checkpoint to.

## Instrument now in place

`/home/yahya/bin/freeze_watchdog.sh` runs as `glassnet-freeze-watch.service`, writing every ~14 s to
`/home/yahya/freeze-watch.log` **on ext4 `/dev/sda2`, a different physical disk from the project**, fsync'd:

```
time | memory+swap+dirty | load | user/sys/IDLE | per-disk writes+io_ms | ntfs_err nvrm | GPU temp/power/mem/util | top processes
```

If it hangs again, the last line is the state seconds before, including whether `nvidia-smi` had already stopped
answering (`GPU-NOT-RESPONDING`). That single field separates "the GPU died first" from "the GPU died because
the whole machine died".

## Next diagnostic steps, in the order I would do them

1. **Wait for the watchdog to catch a real freeze.** No guessing past that point; the log will name the suspect.
2. **Repair the NTFS volume** (`sudo ntfsfix /dev/sdc5`, or `chkdsk /f` from Windows). It is damaged, and it is
   the disk the project lives on. This needs his password.
3. **Test the display path properly**, since compute already passed: a 10-minute Vulkan/OpenGL burn (e.g. a
   heavy GL demo or `vkmark`) with the watchdog running.
4. If a freeze happens with nothing saturated and no GPU wedge recorded first, the remaining suspects are
   **PSU under transient load** and **RAM stability** (a memtest pass, and check whether XMP/DOCP is enabled —
   the Ryzen 5 4650G platform is sensitive to memory settings at rated speed).
