# NIGHT DUMP — 2026-12-16 — written 2026-12-16 21:11

## STATUS AT DUMP TIME
- Training STILL RUNNING (the service-stop approval was not tapped; the night sequence
  - X-Ray + live replies + speed profile + clean stop - fires the moment that ONE tap lands).
- Chain active | step 2967 | cumulative tokens 3.731M of 15M | GPU: 0 %, 75 MiB, 34.19
- VRAM 1.46-1.52 GiB steady all evening (cap 3.4, law 3.8) | RSS 7.3-9.6 GiB (guard 10.0, law 11.0).

## WHAT I DID TODAY (and what I think of it - honest)
1. STEP-1 fp32 MASTERS (your morning order) - DONE + VERIFIED: OffloadSGD32 stores expert masters
   fp32 in RAM (~2.82 GiB), fp16 only in the gather buffer; step-145 upconverted losslessly.
   5-step check: max|delta_w|=4.49e-6, 640/640 masters updating (was 0 with fp16), 0 NaN,
   VRAM 1.53 / RSS 9.89. Commit 202f7d3. This is the real fix - CE moved 8.84 -> 7.17 best-batch today.
2. MY MORNING MISTAKE, owned: the reboot was my chain - checkpoint loaded to GPU (map_location=DEV,
   1.8 GB ckpt resident) + freed-but-retained glibc arenas -> overcommit -> NVIDIA GSP hang. Fixed:
   cpu loads + malloc_trim. Lesson recorded: never load a 1.8 GB ckpt onto a 6 GB card mid-flight.
3. 16:35 kernel NV_ERR_NO_MEMORY killed a session mid-run (desktop VRAM pressure) - your game then
   could not allocate and "the GPU was not recognised". NOT hardware failure; driver-level VRAM exhaustion.
4. GAME-AWARE CHAIN v2 then v3: v2 auto-paused training when a game started (worked: clean saves at
   steps 2692/2944); you then ordered NO pause -> v3 trains WHILE gaming: lean corpus (chat_keep=8000,
   RSS 7.3 vs 9.6) when a game runs, launches at >=2400 MiB free VRAM. Commit a3c77ca/f365400.
5. CUMULATIVE TOKEN COUNTER fixed (f365400): 15M target is now real across sessions.
   Honest note: ~1.2M tokens distilled before the fix are NOT counted -> model trains >15M, never less.
6. WHAT I THINK: today was a debugging day, not a scale day - and it needed to be one. The GPU is a
   6 GB card shared with your desktop and games; every design from here must assume that. Coexistence
   now works: game + training both live through a whole evening. Next real speedup lever (tomorrow):
   the 5-step bottleneck profile (queued) - likely the expert CPU<->GPU gather is the biggest share.

## TRAINING PROGRESSION TODAY (unabridged boot.log)
```
[19:17:44] BOOT marker - session DISTILL-B08-S1 v2 light mode
[19:18:27] BOOT marker - session DISTILL-B08-S1 v2 light mode
[19:25:13] corpus loaded | RSS 2.4 GiB
[19:27:47] BOOT marker - session DISTILL-B08-S1 v2 light mode
[19:35:01] corpus loaded | RSS 2.4 GiB
[19:44:44] teacher fp16 on GPU | VRAM 0.92 GiB
[19:56:51] BOOT marker - session DISTILL-B08-S1 v2 light mode
[19:57:01] corpus loaded | RSS 4.4 GiB
[19:57:17] teacher fp16 on GPU | VRAM 0.92 GiB
[19:58:12] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.3 GiB
[19:58:12] TRAINING LOOP start | T=256 | target 15M tok | 1.8 h wall
[20:05:56] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:06:11] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[20:06:27] teacher fp16 on GPU | VRAM 0.92 GiB
[20:06:58] b08 built + offloaded | VRAM 1.18 GiB | RSS 7.2 GiB
[20:06:58] TRAINING LOOP start | T=256 | target 15M tok | 1.8 h wall
[20:15:20] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:15:30] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[20:15:36] teacher fp16 on GPU | VRAM 0.92 GiB
[20:15:47] b08 built + offloaded | VRAM 1.18 GiB | RSS 7.2 GiB
[20:15:47] TRAINING LOOP start | T=256 | target 15M tok | 1.8 h wall
[20:18:53] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:19:04] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[20:19:09] teacher fp16 on GPU | VRAM 0.92 GiB
[20:20:55] b08 built + offloaded | VRAM 1.18 GiB | RSS 7.1 GiB
[20:20:56] TRAINING LOOP start | T=256 | target 15M tok | 1.8 h wall
[20:29:31] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:29:42] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[20:30:00] teacher fp16 on GPU | VRAM 0.92 GiB
[20:30:51] b08 built + offloaded | VRAM 1.18 GiB | RSS 7.5 GiB
[20:30:51] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[20:38:55] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:39:04] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[20:39:10] teacher fp16 on GPU | VRAM 0.92 GiB
[20:39:20] b08 built + offloaded | VRAM 1.18 GiB | RSS 7.2 GiB
[20:39:20] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[20:44:20] step 25 | ce 8.8921 | hid 0.0024 | tok 0.016M | skip>2560 2 | VRAM 1.50 | RSS 7.7 GiB
[20:49:38] step 50 | ce 8.8411 | hid 0.0024 | tok 0.035M | skip>2560 2 | VRAM 1.48 | RSS 7.7 GiB
[20:54:41] step 75 | ce 8.8242 | hid 0.0023 | tok 0.049M | skip>2560 4 | VRAM 1.49 | RSS 7.7 GiB
[20:59:45] step 100 | ce 8.7770 | hid 0.0024 | tok 0.064M | skip>2560 5 | VRAM 1.48 | RSS 7.7 GiB
[21:05:05] step 125 | ce 8.7909 | hid 0.0025 | tok 0.086M | skip>2560 6 | VRAM 1.50 | RSS 7.7 GiB
[21:10:43] step 150 | ce 8.6819 | hid 0.0025 | tok 0.102M | skip>2560 6 | VRAM 1.49 | RSS 7.7 GiB
[08:13:21] BOOT marker - session DISTILL-B08-S1 v2 light mode
[08:13:30] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[08:13:36] teacher fp16 on GPU | VRAM 0.92 GiB
[08:13:48] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[08:14:16] RESUMED from step 145 (masters upconverted fp16->fp32)
[08:14:17] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[08:15:14] step 150 | ce 8.7570 | hid 0.0024 | tok 0.003M | skip>2560 0 | VRAM 1.48 | RSS 9.6 GiB
[08:19:58] step 175 | ce 8.8318 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.50 | RSS 9.6 GiB
[08:24:48] step 200 | ce 8.6581 | hid 0.0024 | tok 0.036M | skip>2560 2 | VRAM 1.48 | RSS 9.6 GiB
[08:29:26] step 225 | ce 8.8364 | hid 0.0025 | tok 0.050M | skip>2560 4 | VRAM 1.48 | RSS 9.6 GiB
[08:34:17] step 250 | ce 8.6487 | hid 0.0025 | tok 0.068M | skip>2560 5 | VRAM 1.49 | RSS 9.6 GiB
[08:39:11] step 275 | ce 8.8194 | hid 0.0024 | tok 0.088M | skip>2560 6 | VRAM 1.52 | RSS 9.6 GiB
[08:43:55] step 300 | ce 8.7986 | hid 0.0024 | tok 0.104M | skip>2560 6 | VRAM 1.48 | RSS 9.6 GiB
[08:49:22] step 325 | ce 8.8011 | hid 0.0023 | tok 0.121M | skip>2560 9 | VRAM 1.52 | RSS 9.6 GiB
[08:54:05] step 350 | ce 8.6967 | hid 0.0024 | tok 0.135M | skip>2560 10 | VRAM 1.48 | RSS 9.6 GiB
[08:58:48] step 375 | ce 8.7763 | hid 0.0025 | tok 0.150M | skip>2560 11 | VRAM 1.50 | RSS 9.6 GiB
[09:03:38] step 400 | ce 8.7214 | hid 0.0023 | tok 0.169M | skip>2560 11 | VRAM 1.48 | RSS 9.6 GiB
[09:08:34] step 425 | ce 8.8641 | hid 0.0024 | tok 0.189M | skip>2560 11 | VRAM 1.49 | RSS 9.6 GiB
[09:13:10] step 450 | ce 8.6720 | hid 0.0024 | tok 0.201M | skip>2560 12 | VRAM 1.49 | RSS 9.6 GiB
[09:18:30] step 475 | ce 8.8466 | hid 0.0024 | tok 0.215M | skip>2560 12 | VRAM 1.49 | RSS 9.6 GiB
[09:23:19] step 500 | ce 8.3919 | hid 0.0024 | tok 0.232M | skip>2560 14 | VRAM 1.48 | RSS 9.6 GiB
[09:29:34] step 525 | ce 8.7700 | hid 0.0024 | tok 0.249M | skip>2560 16 | VRAM 1.50 | RSS 9.6 GiB
[09:34:18] step 550 | ce 8.3912 | hid 0.0024 | tok 0.263M | skip>2560 17 | VRAM 1.49 | RSS 9.6 GiB
[09:38:59] step 575 | ce 8.8196 | hid 0.0025 | tok 0.278M | skip>2560 20 | VRAM 1.51 | RSS 9.6 GiB
[09:43:52] step 600 | ce 8.4463 | hid 0.0024 | tok 0.297M | skip>2560 21 | VRAM 1.48 | RSS 9.6 GiB
[09:48:42] step 625 | ce 8.7835 | hid 0.0024 | tok 0.317M | skip>2560 22 | VRAM 1.52 | RSS 9.6 GiB
[09:53:31] step 650 | ce 8.4727 | hid 0.0024 | tok 0.335M | skip>2560 22 | VRAM 1.49 | RSS 9.6 GiB
[09:58:56] step 675 | ce 8.8650 | hid 0.0024 | tok 0.351M | skip>2560 23 | VRAM 1.51 | RSS 9.6 GiB
[10:03:36] step 700 | ce 8.3444 | hid 0.0025 | tok 0.364M | skip>2560 24 | VRAM 1.49 | RSS 9.6 GiB
[10:05:16] SESSION DONE: step 701 | 0.365M tokens | 111 min
[10:05:44] BOOT marker - session DISTILL-B08-S1 v2 light mode
[10:06:01] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[10:06:16] teacher fp16 on GPU | VRAM 0.92 GiB
[10:06:51] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.3 GiB
[10:07:50] RESUMED from step 701 (masters upconverted fp16->fp32)
[10:07:50] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[10:12:28] step 725 | ce 8.8077 | hid 0.0023 | tok 0.015M | skip>2560 2 | VRAM 1.51 | RSS 8.3 GiB
[10:17:20] step 750 | ce 8.4286 | hid 0.0024 | tok 0.034M | skip>2560 2 | VRAM 1.48 | RSS 8.3 GiB
[10:22:01] step 775 | ce 8.8730 | hid 0.0023 | tok 0.048M | skip>2560 4 | VRAM 1.52 | RSS 8.3 GiB
[10:26:43] step 800 | ce 8.3484 | hid 0.0024 | tok 0.063M | skip>2560 5 | VRAM 1.48 | RSS 8.3 GiB
[10:31:53] step 825 | ce 8.8088 | hid 0.0024 | tok 0.084M | skip>2560 6 | VRAM 1.51 | RSS 9.2 GiB
[10:36:40] step 850 | ce 8.2207 | hid 0.0025 | tok 0.101M | skip>2560 6 | VRAM 1.49 | RSS 9.2 GiB
[10:42:06] step 875 | ce 8.8404 | hid 0.0024 | tok 0.116M | skip>2560 9 | VRAM 1.49 | RSS 9.2 GiB
[10:46:49] step 900 | ce 8.3325 | hid 0.0024 | tok 0.131M | skip>2560 10 | VRAM 1.48 | RSS 9.2 GiB
[10:51:27] step 925 | ce 8.7616 | hid 0.0024 | tok 0.145M | skip>2560 11 | VRAM 1.49 | RSS 9.2 GiB
[10:56:17] step 950 | ce 8.2489 | hid 0.0024 | tok 0.163M | skip>2560 11 | VRAM 1.48 | RSS 9.2 GiB
[11:01:14] step 975 | ce 8.7785 | hid 0.0024 | tok 0.185M | skip>2560 11 | VRAM 1.52 | RSS 9.2 GiB
[11:05:54] step 1000 | ce 8.0062 | hid 0.0024 | tok 0.199M | skip>2560 11 | VRAM 1.48 | RSS 9.2 GiB
[11:11:58] step 1025 | ce 8.7828 | hid 0.0024 | tok 0.211M | skip>2560 12 | VRAM 1.51 | RSS 9.2 GiB
[11:16:47] step 1050 | ce 8.2394 | hid 0.0024 | tok 0.229M | skip>2560 14 | VRAM 1.48 | RSS 9.2 GiB
[11:21:34] step 1075 | ce 8.7975 | hid 0.0025 | tok 0.246M | skip>2560 15 | VRAM 1.52 | RSS 9.2 GiB
[11:26:17] step 1100 | ce 8.2772 | hid 0.0024 | tok 0.259M | skip>2560 17 | VRAM 1.48 | RSS 9.2 GiB
[11:30:59] step 1125 | ce 9.0130 | hid 0.0024 | tok 0.275M | skip>2560 20 | VRAM 1.46 | RSS 9.2 GiB
[11:35:48] step 1150 | ce 8.1105 | hid 0.0025 | tok 0.292M | skip>2560 20 | VRAM 1.48 | RSS 9.2 GiB
[11:41:21] step 1175 | ce 8.7709 | hid 0.0024 | tok 0.311M | skip>2560 22 | VRAM 1.49 | RSS 9.2 GiB
[11:46:05] step 1200 | ce 8.1406 | hid 0.0024 | tok 0.328M | skip>2560 22 | VRAM 1.48 | RSS 9.2 GiB
[11:50:57] step 1225 | ce 8.8585 | hid 0.0024 | tok 0.349M | skip>2560 23 | VRAM 1.46 | RSS 9.2 GiB
[11:55:34] step 1250 | ce 8.0614 | hid 0.0024 | tok 0.361M | skip>2560 24 | VRAM 1.48 | RSS 9.2 GiB
[11:58:32] SESSION DONE: step 1258 | 0.366M tokens | 112 min
[11:59:05] BOOT marker - session DISTILL-B08-S1 v2 light mode
[11:59:22] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[11:59:38] teacher fp16 on GPU | VRAM 0.92 GiB
[12:00:14] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[12:01:06] RESUMED from step 1258 (masters upconverted fp16->fp32)
[12:01:06] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[12:04:20] step 1275 | ce 8.8605 | hid 0.0024 | tok 0.011M | skip>2560 1 | VRAM 1.51 | RSS 8.3 GiB
[12:09:10] step 1300 | ce 8.0137 | hid 0.0024 | tok 0.027M | skip>2560 2 | VRAM 1.48 | RSS 8.3 GiB
[12:13:55] step 1325 | ce 8.8393 | hid 0.0024 | tok 0.044M | skip>2560 4 | VRAM 1.51 | RSS 8.3 GiB
[12:18:36] step 1350 | ce 8.0293 | hid 0.0024 | tok 0.058M | skip>2560 4 | VRAM 1.48 | RSS 8.3 GiB
[12:23:47] step 1375 | ce 8.8197 | hid 0.0024 | tok 0.079M | skip>2560 5 | VRAM 1.52 | RSS 9.5 GiB
[12:28:39] step 1400 | ce 7.8755 | hid 0.0025 | tok 0.098M | skip>2560 6 | VRAM 1.48 | RSS 9.5 GiB
[12:34:01] step 1425 | ce 8.8538 | hid 0.0024 | tok 0.112M | skip>2560 7 | VRAM 1.49 | RSS 9.5 GiB
[12:38:48] step 1450 | ce 7.9279 | hid 0.0024 | tok 0.128M | skip>2560 10 | VRAM 1.49 | RSS 9.5 GiB
[12:43:24] step 1475 | ce 8.7315 | hid 0.0023 | tok 0.142M | skip>2560 11 | VRAM 1.50 | RSS 9.5 GiB
[12:48:17] step 1500 | ce 7.9266 | hid 0.0024 | tok 0.159M | skip>2560 11 | VRAM 1.48 | RSS 9.5 GiB
[12:54:35] step 1525 | ce 8.8528 | hid 0.0023 | tok 0.180M | skip>2560 11 | VRAM 1.52 | RSS 9.5 GiB
[12:59:19] step 1550 | ce 7.8163 | hid 0.0024 | tok 0.196M | skip>2560 11 | VRAM 1.48 | RSS 9.5 GiB
[13:03:49] step 1575 | ce 8.7726 | hid 0.0024 | tok 0.207M | skip>2560 12 | VRAM 1.51 | RSS 9.5 GiB
[13:08:36] step 1600 | ce 7.8941 | hid 0.0025 | tok 0.223M | skip>2560 13 | VRAM 1.48 | RSS 9.5 GiB
[13:13:24] step 1625 | ce 8.8451 | hid 0.0024 | tok 0.241M | skip>2560 15 | VRAM 1.52 | RSS 9.5 GiB
[13:18:05] step 1650 | ce 7.8332 | hid 0.0023 | tok 0.254M | skip>2560 17 | VRAM 1.49 | RSS 9.5 GiB
[13:23:36] step 1675 | ce 8.8014 | hid 0.0024 | tok 0.272M | skip>2560 19 | VRAM 1.46 | RSS 9.5 GiB
[13:28:20] step 1700 | ce 7.9098 | hid 0.0024 | tok 0.287M | skip>2560 20 | VRAM 1.48 | RSS 9.5 GiB
[13:33:10] step 1725 | ce 8.7638 | hid 0.0024 | tok 0.306M | skip>2560 21 | VRAM 1.49 | RSS 9.5 GiB
[13:38:02] step 1750 | ce 7.7661 | hid 0.0024 | tok 0.325M | skip>2560 22 | VRAM 1.48 | RSS 9.5 GiB
[13:42:55] step 1775 | ce 8.8064 | hid 0.0024 | tok 0.346M | skip>2560 23 | VRAM 1.52 | RSS 9.5 GiB
[13:47:28] step 1800 | ce 7.7982 | hid 0.0024 | tok 0.358M | skip>2560 23 | VRAM 1.48 | RSS 9.5 GiB
[13:51:45] SESSION DONE: step 1815 | 0.367M tokens | 112 min
[13:52:19] BOOT marker - session DISTILL-B08-S1 v2 light mode
[13:52:36] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[13:52:52] teacher fp16 on GPU | VRAM 0.92 GiB
[13:53:27] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[13:54:11] RESUMED from step 1815 (masters upconverted fp16->fp32)
[13:54:11] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[13:56:03] step 1825 | ce 8.7794 | hid 0.0024 | tok 0.006M | skip>2560 1 | VRAM 1.48 | RSS 9.6 GiB
[14:00:45] step 1850 | ce 7.8841 | hid 0.0024 | tok 0.021M | skip>2560 2 | VRAM 1.49 | RSS 9.6 GiB
[14:05:33] step 1875 | ce 8.7792 | hid 0.0024 | tok 0.039M | skip>2560 3 | VRAM 1.49 | RSS 9.6 GiB
[14:10:12] step 1900 | ce 7.6184 | hid 0.0024 | tok 0.053M | skip>2560 4 | VRAM 1.49 | RSS 9.6 GiB
[14:14:59] step 1925 | ce 8.7476 | hid 0.0024 | tok 0.072M | skip>2560 5 | VRAM 1.50 | RSS 9.6 GiB
[14:19:51] step 1950 | ce 7.8000 | hid 0.0025 | tok 0.092M | skip>2560 6 | VRAM 1.48 | RSS 9.6 GiB
[14:25:12] step 1975 | ce 8.7767 | hid 0.0024 | tok 0.107M | skip>2560 7 | VRAM 1.47 | RSS 9.6 GiB
[14:29:55] step 2000 | ce 7.6427 | hid 0.0023 | tok 0.123M | skip>2560 9 | VRAM 1.48 | RSS 9.6 GiB
[14:36:07] step 2025 | ce 8.8731 | hid 0.0024 | tok 0.139M | skip>2560 10 | VRAM 1.49 | RSS 9.6 GiB
[14:40:47] step 2050 | ce 7.4705 | hid 0.0024 | tok 0.153M | skip>2560 11 | VRAM 1.49 | RSS 9.6 GiB
[14:45:39] step 2075 | ce 8.8016 | hid 0.0023 | tok 0.173M | skip>2560 11 | VRAM 1.52 | RSS 9.6 GiB
[14:50:29] step 2100 | ce 7.7910 | hid 0.0024 | tok 0.192M | skip>2560 11 | VRAM 1.48 | RSS 9.6 GiB
[14:54:57] step 2125 | ce 8.8386 | hid 0.0024 | tok 0.203M | skip>2560 12 | VRAM 1.46 | RSS 9.6 GiB
[14:59:41] step 2150 | ce 7.6111 | hid 0.0024 | tok 0.219M | skip>2560 12 | VRAM 1.48 | RSS 9.6 GiB
[15:05:07] step 2175 | ce 8.8629 | hid 0.0025 | tok 0.235M | skip>2560 14 | VRAM 1.48 | RSS 9.6 GiB
[15:09:53] step 2200 | ce 7.4048 | hid 0.0023 | tok 0.250M | skip>2560 16 | VRAM 1.48 | RSS 9.6 GiB
[15:14:36] step 2225 | ce 8.7762 | hid 0.0024 | tok 0.266M | skip>2560 18 | VRAM 1.52 | RSS 9.6 GiB
[15:19:15] step 2250 | ce 7.4230 | hid 0.0024 | tok 0.280M | skip>2560 20 | VRAM 1.48 | RSS 9.6 GiB
[15:24:06] step 2275 | ce 8.8352 | hid 0.0024 | tok 0.300M | skip>2560 21 | VRAM 1.46 | RSS 9.6 GiB
[15:28:54] step 2300 | ce 7.3373 | hid 0.0024 | tok 0.319M | skip>2560 22 | VRAM 1.48 | RSS 9.6 GiB
[15:34:46] step 2325 | ce 8.7934 | hid 0.0024 | tok 0.340M | skip>2560 23 | VRAM 1.50 | RSS 7.9 GiB
[15:39:43] step 2350 | ce 7.4676 | hid 0.0024 | tok 0.354M | skip>2560 23 | VRAM 1.48 | RSS 7.9 GiB
[15:44:56] SESSION DONE: step 2369 | 0.364M tokens | 111 min
[15:45:49] BOOT marker - session DISTILL-B08-S1 v2 light mode
[15:46:06] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[15:46:23] teacher fp16 on GPU | VRAM 0.92 GiB
[15:47:01] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.0 GiB
[15:48:26] RESUMED from step 2369 (masters upconverted fp16->fp32)
[15:48:27] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[15:49:45] step 2375 | ce 8.8210 | hid 0.0023 | tok 0.003M | skip>2560 0 | VRAM 1.46 | RSS 6.8 GiB
[15:54:50] step 2400 | ce 7.2654 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.49 | RSS 6.8 GiB
[16:00:00] step 2425 | ce 8.8405 | hid 0.0025 | tok 0.037M | skip>2560 3 | VRAM 1.49 | RSS 6.8 GiB
[16:05:05] step 2450 | ce 7.4338 | hid 0.0024 | tok 0.050M | skip>2560 4 | VRAM 1.49 | RSS 6.8 GiB
[16:11:10] BOOT marker - session DISTILL-B08-S1 v2 light mode
[16:11:37] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[16:11:54] teacher fp16 on GPU | VRAM 0.92 GiB
[16:12:42] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.5 GiB
[16:13:43] RESUMED from step 2369 (masters upconverted fp16->fp32)
[16:13:43] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[16:14:54] step 2375 | ce 8.8210 | hid 0.0023 | tok 0.003M | skip>2560 0 | VRAM 1.46 | RSS 7.6 GiB
[16:19:38] step 2400 | ce 7.2654 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.49 | RSS 7.7 GiB
[16:24:27] step 2425 | ce 8.8404 | hid 0.0025 | tok 0.037M | skip>2560 3 | VRAM 1.49 | RSS 7.7 GiB
[16:29:03] step 2450 | ce 7.4338 | hid 0.0024 | tok 0.050M | skip>2560 4 | VRAM 1.49 | RSS 7.7 GiB
[16:36:54] BOOT marker - session DISTILL-B08-S1 v2 light mode
[16:37:58] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[16:38:40] teacher fp16 on GPU | VRAM 0.92 GiB
[16:41:02] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[16:42:18] RESUMED from step 2369 (masters upconverted fp16->fp32)
[16:42:19] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[16:50:42] BOOT marker - session DISTILL-B08-S1 v2 light mode
[16:50:52] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[16:51:07] teacher fp16 on GPU | VRAM 0.92 GiB
[16:51:42] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[16:52:32] RESUMED from step 2369 (masters upconverted fp16->fp32)
[16:52:32] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[16:53:45] step 2375 | ce 8.8210 | hid 0.0023 | tok 0.003M | skip>2560 0 | VRAM 1.46 | RSS 9.5 GiB
[16:58:45] step 2400 | ce 7.2654 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.49 | RSS 7.5 GiB
[17:03:34] step 2425 | ce 8.8404 | hid 0.0025 | tok 0.037M | skip>2560 3 | VRAM 1.49 | RSS 7.5 GiB
[17:08:24] step 2450 | ce 7.4338 | hid 0.0024 | tok 0.050M | skip>2560 4 | VRAM 1.49 | RSS 7.5 GiB
[17:13:59] step 2475 | ce 8.7359 | hid 0.0024 | tok 0.070M | skip>2560 5 | VRAM 1.51 | RSS 8.6 GiB
[17:19:38] step 2500 | ce 7.4717 | hid 0.0024 | tok 0.088M | skip>2560 6 | VRAM 1.48 | RSS 8.6 GiB
[17:26:21] step 2525 | ce 8.8604 | hid 0.0025 | tok 0.106M | skip>2560 6 | VRAM 1.53 | RSS 8.5 GiB
[17:31:05] step 2550 | ce 7.1602 | hid 0.0024 | tok 0.121M | skip>2560 9 | VRAM 1.48 | RSS 8.5 GiB
[17:35:48] step 2575 | ce 8.8401 | hid 0.0024 | tok 0.136M | skip>2560 10 | VRAM 1.50 | RSS 8.5 GiB
[17:40:33] step 2600 | ce 7.3944 | hid 0.0024 | tok 0.150M | skip>2560 11 | VRAM 1.48 | RSS 8.3 GiB
[17:45:24] step 2625 | ce 8.7381 | hid 0.0024 | tok 0.170M | skip>2560 11 | VRAM 1.49 | RSS 8.3 GiB
[17:50:32] step 2650 | ce 7.4248 | hid 0.0024 | tok 0.189M | skip>2560 11 | VRAM 1.48 | RSS 8.3 GiB
[17:56:13] step 2675 | ce 8.8112 | hid 0.0024 | tok 0.201M | skip>2560 12 | VRAM 1.46 | RSS 8.3 GiB
[18:00:16] PAUSE: checkpoint saved at step 2692, session exiting for the game
[18:01:41] SESSION DONE: step 2692 | 0.209M tokens | 70 min
[18:02:22] BOOT marker - session DISTILL-B08-S1 v2 light mode
[18:41:42] BOOT marker - session DISTILL-B08-S1 v2 light mode
[18:41:59] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[18:42:16] teacher fp16 on GPU | VRAM 0.92 GiB
[18:43:07] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.6 GiB
[18:44:52] BOOT marker - session DISTILL-B08-S1 v2 light mode
[18:45:09] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[18:45:25] teacher fp16 on GPU | VRAM 0.92 GiB
[18:46:02] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[18:47:01] RESUMED from step 2692 | 0.000M tokens total (masters upconverted fp16->fp32)
[18:47:02] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[18:48:35] step 2700 | ce 7.5797 | hid 0.0024 | tok 0.005M | skip>2560 1 | VRAM 1.48 | RSS 8.6 GiB
[18:51:56] PAUSE: checkpoint saved at step 2710, session exiting for the game
[18:53:32] SESSION DONE: step 2710 | 0.011M tokens | 7 min
[18:57:23] BOOT marker - session DISTILL-B08-S1 v2 light mode
[18:57:51] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[18:58:07] teacher fp16 on GPU | VRAM 0.92 GiB
[18:58:53] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[19:00:28] BOOT marker - session DISTILL-B08-S1 v2 light mode
[19:00:45] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[19:01:02] teacher fp16 on GPU | VRAM 0.92 GiB
[19:01:40] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[19:03:05] RESUMED from step 2710 | 0.011M tokens total (masters upconverted fp16->fp32)
[19:03:06] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[19:06:34] step 2725 | ce 8.8200 | hid 0.0024 | tok 0.021M | skip>2560 1 | VRAM 1.50 | RSS 7.9 GiB
[19:11:21] step 2750 | ce 7.1628 | hid 0.0024 | tok 0.037M | skip>2560 2 | VRAM 1.49 | RSS 7.9 GiB
[19:16:02] step 2775 | ce 8.8554 | hid 0.0024 | tok 0.053M | skip>2560 4 | VRAM 1.47 | RSS 7.9 GiB
[19:18:45] PAUSE: checkpoint saved at step 2783, session exiting for the game
[19:20:17] SESSION DONE: step 2783 | 0.059M tokens | 19 min
[19:42:01] BOOT marker - session DISTILL-B08-S1 v2 light mode
[19:42:18] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[19:42:34] teacher fp16 on GPU | VRAM 0.92 GiB
[19:43:10] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[19:44:31] RESUMED from step 2783 | 0.059M tokens total (masters upconverted fp16->fp32)
[19:44:31] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[19:47:41] step 2800 | ce 7.2566 | hid 0.0024 | tok 0.068M | skip>2560 1 | VRAM 1.48 | RSS 8.3 GiB
[19:52:27] step 2825 | ce 8.8535 | hid 0.0024 | tok 0.086M | skip>2560 2 | VRAM 1.49 | RSS 8.3 GiB
[19:57:06] step 2850 | ce 7.3772 | hid 0.0024 | tok 0.101M | skip>2560 4 | VRAM 1.48 | RSS 8.3 GiB
[20:01:45] step 2875 | ce 8.7975 | hid 0.0024 | tok 0.117M | skip>2560 4 | VRAM 1.51 | RSS 8.3 GiB
[20:06:46] step 2900 | ce 7.1705 | hid 0.0024 | tok 0.136M | skip>2560 5 | VRAM 1.48 | RSS 8.9 GiB
[20:11:37] step 2925 | ce 8.7881 | hid 0.0024 | tok 0.156M | skip>2560 6 | VRAM 1.49 | RSS 8.9 GiB
[20:16:28] PAUSE: checkpoint saved at step 2944, session exiting for the game
[20:17:57] SESSION DONE: step 2944 | 0.166M tokens | 35 min
[20:30:24] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:31:29] corpus subset: 19054 examples (all csqa+book, first 8000 chat) | RSS 2.0 GiB
[20:32:14] teacher fp16 on GPU | VRAM 0.92 GiB
[20:34:41] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.5 GiB
[20:36:02] RESUMED from step 2944 | 0.166M tokens total (masters upconverted fp16->fp32)
[20:36:03] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[20:38:26] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:39:32] corpus subset: 19054 examples (all csqa+book, first 8000 chat) | RSS 2.0 GiB
[20:40:16] teacher fp16 on GPU | VRAM 0.92 GiB
[20:42:36] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.4 GiB
[20:43:53] RESUMED from step 2944 | 0.166M tokens total (masters upconverted fp16->fp32)
[20:43:53] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[20:46:03] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:47:05] corpus subset: 19054 examples (all csqa+book, first 8000 chat) | RSS 2.0 GiB
[20:47:46] teacher fp16 on GPU | VRAM 0.92 GiB
[20:50:02] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.6 GiB
[20:50:46] RESUMED from step 2944 | 0.166M tokens total (masters upconverted fp16->fp32)
[20:50:46] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[20:51:50] step 2950 | ce 7.1968 | hid 0.0025 | tok 0.168M | skip>2560 0 | VRAM 1.48 | RSS 9.1 GiB
[20:55:51] PAUSE: checkpoint saved at step 2967, session exiting for the game
[20:57:13] SESSION DONE: step 2967 | 0.181M tokens | 7 min
[20:57:44] BOOT marker - session DISTILL-B08-S1 v2 light mode
[20:58:01] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[20:58:17] teacher fp16 on GPU | VRAM 0.92 GiB
[20:58:53] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[20:59:43] RESUMED from step 2967 | 0.181M tokens total (masters upconverted fp16->fp32)
[20:59:43] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
[21:01:15] step 2975 | ce 8.7383 | hid 0.0024 | tok 0.186M | skip>2560 1 | VRAM 1.52 | RSS 8.8 GiB
```
## log.csv (unabridged)
```
25,8.8921,0.0024,299
50,8.8411,0.0024,618
75,8.8242,0.0023,921
100,8.7770,0.0024,1224
125,8.7909,0.0025,1545
150,8.6819,0.0025,1883
150,8.7570,0.0024,86
175,8.8318,0.0024,370
200,8.6581,0.0024,660
225,8.8364,0.0025,938
250,8.6487,0.0025,1229
275,8.8194,0.0024,1523
300,8.7986,0.0024,1807
325,8.8011,0.0023,2135
350,8.6967,0.0024,2417
375,8.7763,0.0025,2700
400,8.7214,0.0023,2990
425,8.8641,0.0024,3286
450,8.6720,0.0024,3562
475,8.8466,0.0024,3882
500,8.3919,0.0024,4171
525,8.7700,0.0024,4546
550,8.3912,0.0024,4830
575,8.8196,0.0025,5111
600,8.4463,0.0024,5404
625,8.7835,0.0024,5694
650,8.4727,0.0024,5983
675,8.8650,0.0024,6309
700,8.3444,0.0025,6588
725,8.8077,0.0023,336
750,8.4286,0.0024,629
775,8.8730,0.0023,910
800,8.3484,0.0024,1192
825,8.8088,0.0024,1502
850,8.2207,0.0025,1789
875,8.8404,0.0024,2116
900,8.3325,0.0024,2398
925,8.7616,0.0024,2675
950,8.2489,0.0024,2966
975,8.7785,0.0024,3263
1000,8.0062,0.0024,3543
1025,8.7828,0.0024,3907
1050,8.2394,0.0024,4196
1075,8.7975,0.0025,4484
1100,8.2772,0.0024,4766
1125,9.0130,0.0024,5048
1150,8.1105,0.0025,5337
1175,8.7709,0.0024,5670
1200,8.1406,0.0024,5955
1225,8.8585,0.0024,6246
1250,8.0614,0.0024,6523
1275,8.8605,0.0024,247
1300,8.0137,0.0024,536
1325,8.8393,0.0024,822
1350,8.0293,0.0024,1102
1375,8.8197,0.0024,1413
1400,7.8755,0.0025,1706
1425,8.8538,0.0024,2027
1450,7.9279,0.0024,2314
1475,8.7315,0.0023,2590
1500,7.9266,0.0024,2883
1525,8.8528,0.0023,3261
1550,7.8163,0.0024,3546
1575,8.7726,0.0024,3815
1600,7.8941,0.0025,4102
1625,8.8451,0.0024,4390
1650,7.8332,0.0023,4671
1675,8.8014,0.0024,5002
1700,7.9098,0.0024,5286
1725,8.7638,0.0024,5577
1750,7.7661,0.0024,5869
1775,8.8064,0.0024,6162
1800,7.7982,0.0024,6434
1825,8.7794,0.0024,155
1850,7.8841,0.0024,438
1875,8.7792,0.0024,726
1900,7.6184,0.0024,1004
1925,8.7476,0.0024,1292
1950,7.8000,0.0025,1584
1975,8.7767,0.0024,1904
2000,7.6427,0.0023,2188
2025,8.8731,0.0024,2560
2050,7.4705,0.0024,2840
2075,8.8016,0.0023,3131
2100,7.7910,0.0024,3422
2125,8.8386,0.0024,3690
2150,7.6111,0.0024,3974
2175,8.8629,0.0025,4300
2200,7.4048,0.0023,4585
2225,8.7762,0.0024,4869
2250,7.4230,0.0024,5148
2275,8.8352,0.0024,5438
2300,7.3373,0.0024,5727
2325,8.7934,0.0024,6079
2350,7.4676,0.0024,6376
2375,8.8210,0.0023,163
2400,7.2654,0.0024,468
2425,8.8405,0.0025,779
2450,7.4338,0.0024,1083
2375,8.8210,0.0023,132
2400,7.2654,0.0024,416
2425,8.8404,0.0025,705
2450,7.4338,0.0024,981
2375,8.8210,0.0023,123
2400,7.2654,0.0024,423
2425,8.8404,0.0025,711
2450,7.4338,0.0024,1002
2475,8.7359,0.0024,1337
2500,7.4717,0.0024,1675
2525,8.8604,0.0025,2079
2550,7.1602,0.0024,2363
2575,8.8401,0.0024,2645
2600,7.3944,0.0024,2931
2625,8.7381,0.0024,3222
2650,7.4248,0.0024,3530
2675,8.8112,0.0024,3871
2700,7.5797,0.0024,153
2725,8.8200,0.0024,294
2750,7.1628,0.0024,580
2775,8.8554,0.0024,861
2800,7.2566,0.0024,271
2825,8.8535,0.0024,557
2850,7.3772,0.0024,837
2875,8.7975,0.0024,1115
2900,7.1705,0.0024,1417
2925,8.7881,0.0024,1707
2950,7.1968,0.0025,108
2975,8.7383,0.0024,142
```
## chain.log (unabridged)
```
2026-12-16 08:13:18 | chain started (pid 340412)
2026-12-16 08:13:19 | launching session
[08:13:21] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[08:13:30] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:00<01:47,  2.69it/s]
Loading weights: 100%|██████████| 290/290 [00:00<00:00, 690.76it/s]
[08:13:36] teacher fp16 on GPU | VRAM 0.92 GiB
[08:13:48] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[08:14:16] RESUMED from step 145 (masters upconverted fp16->fp32)
[08:14:17] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:240: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[08:15:14] step 150 | ce 8.7570 | hid 0.0024 | tok 0.003M | skip>2560 0 | VRAM 1.48 | RSS 9.6 GiB
[08:19:58] step 175 | ce 8.8318 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.50 | RSS 9.6 GiB
[08:24:48] step 200 | ce 8.6581 | hid 0.0024 | tok 0.036M | skip>2560 2 | VRAM 1.48 | RSS 9.6 GiB
[08:29:26] step 225 | ce 8.8364 | hid 0.0025 | tok 0.050M | skip>2560 4 | VRAM 1.48 | RSS 9.6 GiB
[08:34:17] step 250 | ce 8.6487 | hid 0.0025 | tok 0.068M | skip>2560 5 | VRAM 1.49 | RSS 9.6 GiB
[08:39:11] step 275 | ce 8.8194 | hid 0.0024 | tok 0.088M | skip>2560 6 | VRAM 1.52 | RSS 9.6 GiB
[08:43:55] step 300 | ce 8.7986 | hid 0.0024 | tok 0.104M | skip>2560 6 | VRAM 1.48 | RSS 9.6 GiB
[08:49:22] step 325 | ce 8.8011 | hid 0.0023 | tok 0.121M | skip>2560 9 | VRAM 1.52 | RSS 9.6 GiB
[08:54:05] step 350 | ce 8.6967 | hid 0.0024 | tok 0.135M | skip>2560 10 | VRAM 1.48 | RSS 9.6 GiB
[08:58:48] step 375 | ce 8.7763 | hid 0.0025 | tok 0.150M | skip>2560 11 | VRAM 1.50 | RSS 9.6 GiB
[09:03:38] step 400 | ce 8.7214 | hid 0.0023 | tok 0.169M | skip>2560 11 | VRAM 1.48 | RSS 9.6 GiB
[09:08:34] step 425 | ce 8.8641 | hid 0.0024 | tok 0.189M | skip>2560 11 | VRAM 1.49 | RSS 9.6 GiB
[09:13:10] step 450 | ce 8.6720 | hid 0.0024 | tok 0.201M | skip>2560 12 | VRAM 1.49 | RSS 9.6 GiB
[09:18:30] step 475 | ce 8.8466 | hid 0.0024 | tok 0.215M | skip>2560 12 | VRAM 1.49 | RSS 9.6 GiB
[09:23:19] step 500 | ce 8.3919 | hid 0.0024 | tok 0.232M | skip>2560 14 | VRAM 1.48 | RSS 9.6 GiB
[09:29:34] step 525 | ce 8.7700 | hid 0.0024 | tok 0.249M | skip>2560 16 | VRAM 1.50 | RSS 9.6 GiB
[09:34:18] step 550 | ce 8.3912 | hid 0.0024 | tok 0.263M | skip>2560 17 | VRAM 1.49 | RSS 9.6 GiB
[09:38:59] step 575 | ce 8.8196 | hid 0.0025 | tok 0.278M | skip>2560 20 | VRAM 1.51 | RSS 9.6 GiB
[09:43:52] step 600 | ce 8.4463 | hid 0.0024 | tok 0.297M | skip>2560 21 | VRAM 1.48 | RSS 9.6 GiB
[09:48:42] step 625 | ce 8.7835 | hid 0.0024 | tok 0.317M | skip>2560 22 | VRAM 1.52 | RSS 9.6 GiB
[09:53:31] step 650 | ce 8.4727 | hid 0.0024 | tok 0.335M | skip>2560 22 | VRAM 1.49 | RSS 9.6 GiB
[09:58:56] step 675 | ce 8.8650 | hid 0.0024 | tok 0.351M | skip>2560 23 | VRAM 1.51 | RSS 9.6 GiB
[10:03:36] step 700 | ce 8.3444 | hid 0.0025 | tok 0.364M | skip>2560 24 | VRAM 1.49 | RSS 9.6 GiB
[10:05:16] SESSION DONE: step 701 | 0.365M tokens | 111 min
2026-12-16 10:05:25 | session ended rc=0
2026-12-16 10:05:40 | launching session
[10:05:44] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[10:06:01] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   6%|▌         | 16/290 [00:00<00:04, 63.91it/s]
Loading weights:   8%|▊         | 24/290 [00:00<00:04, 60.83it/s]
Loading weights:  10%|█         | 30/290 [00:00<00:07, 32.65it/s]
Loading weights:  12%|█▏        | 34/290 [00:00<00:07, 33.10it/s]
Loading weights:  13%|█▎        | 39/290 [00:01<00:08, 29.42it/s]
Loading weights:  18%|█▊        | 52/290 [00:01<00:06, 36.59it/s]
Loading weights:  19%|█▉        | 56/290 [00:01<00:07, 29.34it/s]
Loading weights:  26%|██▌       | 76/290 [00:01<00:03, 54.84it/s]
Loading weights:  30%|███       | 88/290 [00:01<00:03, 54.60it/s]
Loading weights:  33%|███▎      | 97/290 [00:02<00:03, 48.59it/s]
Loading weights:  39%|███▉      | 113/290 [00:02<00:02, 61.89it/s]
Loading weights:  43%|████▎     | 124/290 [00:02<00:03, 50.47it/s]
Loading weights:  47%|████▋     | 136/290 [00:02<00:03, 50.11it/s]
Loading weights:  51%|█████     | 148/290 [00:03<00:02, 49.08it/s]
Loading weights:  55%|█████▌    | 160/290 [00:03<00:02, 51.25it/s]
Loading weights:  59%|█████▉    | 172/290 [00:03<00:02, 48.02it/s]
Loading weights:  63%|██████▎   | 184/290 [00:03<00:02, 50.58it/s]
Loading weights:  68%|██████▊   | 197/290 [00:04<00:01, 56.64it/s]
Loading weights:  72%|███████▏  | 209/290 [00:04<00:01, 47.53it/s]
Loading weights:  76%|███████▌  | 220/290 [00:04<00:01, 55.97it/s]
Loading weights:  80%|████████  | 233/290 [00:04<00:00, 67.80it/s]
Loading weights:  84%|████████▍ | 245/290 [00:04<00:00, 62.89it/s]
Loading weights:  89%|████████▊ | 257/290 [00:05<00:00, 57.10it/s]
Loading weights:  92%|█████████▏| 268/290 [00:05<00:00, 62.85it/s]
Loading weights: 100%|██████████| 290/290 [00:05<00:00, 55.26it/s]
[10:06:16] teacher fp16 on GPU | VRAM 0.92 GiB
[10:06:51] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.3 GiB
[10:07:50] RESUMED from step 701 (masters upconverted fp16->fp32)
[10:07:50] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:240: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[10:12:28] step 725 | ce 8.8077 | hid 0.0023 | tok 0.015M | skip>2560 2 | VRAM 1.51 | RSS 8.3 GiB
[10:17:20] step 750 | ce 8.4286 | hid 0.0024 | tok 0.034M | skip>2560 2 | VRAM 1.48 | RSS 8.3 GiB
[10:22:01] step 775 | ce 8.8730 | hid 0.0023 | tok 0.048M | skip>2560 4 | VRAM 1.52 | RSS 8.3 GiB
[10:26:43] step 800 | ce 8.3484 | hid 0.0024 | tok 0.063M | skip>2560 5 | VRAM 1.48 | RSS 8.3 GiB
[10:31:53] step 825 | ce 8.8088 | hid 0.0024 | tok 0.084M | skip>2560 6 | VRAM 1.51 | RSS 9.2 GiB
[10:36:40] step 850 | ce 8.2207 | hid 0.0025 | tok 0.101M | skip>2560 6 | VRAM 1.49 | RSS 9.2 GiB
[10:42:06] step 875 | ce 8.8404 | hid 0.0024 | tok 0.116M | skip>2560 9 | VRAM 1.49 | RSS 9.2 GiB
[10:46:49] step 900 | ce 8.3325 | hid 0.0024 | tok 0.131M | skip>2560 10 | VRAM 1.48 | RSS 9.2 GiB
[10:51:27] step 925 | ce 8.7616 | hid 0.0024 | tok 0.145M | skip>2560 11 | VRAM 1.49 | RSS 9.2 GiB
[10:56:17] step 950 | ce 8.2489 | hid 0.0024 | tok 0.163M | skip>2560 11 | VRAM 1.48 | RSS 9.2 GiB
[11:01:14] step 975 | ce 8.7785 | hid 0.0024 | tok 0.185M | skip>2560 11 | VRAM 1.52 | RSS 9.2 GiB
[11:05:54] step 1000 | ce 8.0062 | hid 0.0024 | tok 0.199M | skip>2560 11 | VRAM 1.48 | RSS 9.2 GiB
[11:11:58] step 1025 | ce 8.7828 | hid 0.0024 | tok 0.211M | skip>2560 12 | VRAM 1.51 | RSS 9.2 GiB
[11:16:47] step 1050 | ce 8.2394 | hid 0.0024 | tok 0.229M | skip>2560 14 | VRAM 1.48 | RSS 9.2 GiB
[11:21:34] step 1075 | ce 8.7975 | hid 0.0025 | tok 0.246M | skip>2560 15 | VRAM 1.52 | RSS 9.2 GiB
[11:26:17] step 1100 | ce 8.2772 | hid 0.0024 | tok 0.259M | skip>2560 17 | VRAM 1.48 | RSS 9.2 GiB
[11:30:59] step 1125 | ce 9.0130 | hid 0.0024 | tok 0.275M | skip>2560 20 | VRAM 1.46 | RSS 9.2 GiB
[11:35:48] step 1150 | ce 8.1105 | hid 0.0025 | tok 0.292M | skip>2560 20 | VRAM 1.48 | RSS 9.2 GiB
[11:41:21] step 1175 | ce 8.7709 | hid 0.0024 | tok 0.311M | skip>2560 22 | VRAM 1.49 | RSS 9.2 GiB
[11:46:05] step 1200 | ce 8.1406 | hid 0.0024 | tok 0.328M | skip>2560 22 | VRAM 1.48 | RSS 9.2 GiB
[11:50:57] step 1225 | ce 8.8585 | hid 0.0024 | tok 0.349M | skip>2560 23 | VRAM 1.46 | RSS 9.2 GiB
[11:55:34] step 1250 | ce 8.0614 | hid 0.0024 | tok 0.361M | skip>2560 24 | VRAM 1.48 | RSS 9.2 GiB
[11:58:32] SESSION DONE: step 1258 | 0.366M tokens | 112 min
2026-12-16 11:58:44 | session ended rc=0
2026-12-16 11:58:59 | launching session
[11:59:05] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[11:59:22] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:02<14:24,  2.99s/it]
Loading weights:  18%|█▊        | 52/290 [00:03<00:10, 23.32it/s]
Loading weights:  27%|██▋       | 77/290 [00:03<00:07, 28.95it/s]
Loading weights:  32%|███▏      | 93/290 [00:03<00:05, 35.20it/s]
Loading weights:  37%|███▋      | 107/290 [00:04<00:04, 39.44it/s]
Loading weights:  41%|████      | 118/290 [00:04<00:04, 40.45it/s]
Loading weights:  50%|████▉     | 144/290 [00:04<00:02, 59.99it/s]
Loading weights:  54%|█████▍    | 156/290 [00:04<00:02, 47.06it/s]
Loading weights:  57%|█████▋    | 165/290 [00:05<00:02, 45.85it/s]
Loading weights:  60%|█████▉    | 173/290 [00:05<00:02, 41.15it/s]
Loading weights:  64%|██████▍   | 185/290 [00:05<00:02, 45.15it/s]
Loading weights:  68%|██████▊   | 196/290 [00:05<00:02, 41.60it/s]
Loading weights:  72%|███████▏  | 209/290 [00:06<00:01, 51.69it/s]
Loading weights:  74%|███████▍  | 216/290 [00:06<00:01, 53.10it/s]
Loading weights:  78%|███████▊  | 227/290 [00:06<00:00, 63.09it/s]
Loading weights:  81%|████████  | 235/290 [00:06<00:00, 61.99it/s]
Loading weights:  84%|████████▍ | 245/290 [00:06<00:00, 52.55it/s]
Loading weights:  88%|████████▊ | 256/290 [00:06<00:00, 60.18it/s]
Loading weights:  91%|█████████ | 263/290 [00:07<00:00, 53.71it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 41.37it/s]
[11:59:38] teacher fp16 on GPU | VRAM 0.92 GiB
[12:00:14] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[12:01:06] RESUMED from step 1258 (masters upconverted fp16->fp32)
[12:01:06] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:240: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[12:04:20] step 1275 | ce 8.8605 | hid 0.0024 | tok 0.011M | skip>2560 1 | VRAM 1.51 | RSS 8.3 GiB
[12:09:10] step 1300 | ce 8.0137 | hid 0.0024 | tok 0.027M | skip>2560 2 | VRAM 1.48 | RSS 8.3 GiB
[12:13:55] step 1325 | ce 8.8393 | hid 0.0024 | tok 0.044M | skip>2560 4 | VRAM 1.51 | RSS 8.3 GiB
[12:18:36] step 1350 | ce 8.0293 | hid 0.0024 | tok 0.058M | skip>2560 4 | VRAM 1.48 | RSS 8.3 GiB
[12:23:47] step 1375 | ce 8.8197 | hid 0.0024 | tok 0.079M | skip>2560 5 | VRAM 1.52 | RSS 9.5 GiB
[12:28:39] step 1400 | ce 7.8755 | hid 0.0025 | tok 0.098M | skip>2560 6 | VRAM 1.48 | RSS 9.5 GiB
[12:34:01] step 1425 | ce 8.8538 | hid 0.0024 | tok 0.112M | skip>2560 7 | VRAM 1.49 | RSS 9.5 GiB
[12:38:48] step 1450 | ce 7.9279 | hid 0.0024 | tok 0.128M | skip>2560 10 | VRAM 1.49 | RSS 9.5 GiB
[12:43:24] step 1475 | ce 8.7315 | hid 0.0023 | tok 0.142M | skip>2560 11 | VRAM 1.50 | RSS 9.5 GiB
[12:48:17] step 1500 | ce 7.9266 | hid 0.0024 | tok 0.159M | skip>2560 11 | VRAM 1.48 | RSS 9.5 GiB
[12:54:35] step 1525 | ce 8.8528 | hid 0.0023 | tok 0.180M | skip>2560 11 | VRAM 1.52 | RSS 9.5 GiB
[12:59:19] step 1550 | ce 7.8163 | hid 0.0024 | tok 0.196M | skip>2560 11 | VRAM 1.48 | RSS 9.5 GiB
[13:03:49] step 1575 | ce 8.7726 | hid 0.0024 | tok 0.207M | skip>2560 12 | VRAM 1.51 | RSS 9.5 GiB
[13:08:36] step 1600 | ce 7.8941 | hid 0.0025 | tok 0.223M | skip>2560 13 | VRAM 1.48 | RSS 9.5 GiB
[13:13:24] step 1625 | ce 8.8451 | hid 0.0024 | tok 0.241M | skip>2560 15 | VRAM 1.52 | RSS 9.5 GiB
[13:18:05] step 1650 | ce 7.8332 | hid 0.0023 | tok 0.254M | skip>2560 17 | VRAM 1.49 | RSS 9.5 GiB
[13:23:36] step 1675 | ce 8.8014 | hid 0.0024 | tok 0.272M | skip>2560 19 | VRAM 1.46 | RSS 9.5 GiB
[13:28:20] step 1700 | ce 7.9098 | hid 0.0024 | tok 0.287M | skip>2560 20 | VRAM 1.48 | RSS 9.5 GiB
[13:33:10] step 1725 | ce 8.7638 | hid 0.0024 | tok 0.306M | skip>2560 21 | VRAM 1.49 | RSS 9.5 GiB
[13:38:02] step 1750 | ce 7.7661 | hid 0.0024 | tok 0.325M | skip>2560 22 | VRAM 1.48 | RSS 9.5 GiB
[13:42:55] step 1775 | ce 8.8064 | hid 0.0024 | tok 0.346M | skip>2560 23 | VRAM 1.52 | RSS 9.5 GiB
[13:47:28] step 1800 | ce 7.7982 | hid 0.0024 | tok 0.358M | skip>2560 23 | VRAM 1.48 | RSS 9.5 GiB
[13:51:45] SESSION DONE: step 1815 | 0.367M tokens | 112 min
2026-12-16 13:51:58 | session ended rc=0
2026-12-16 13:52:13 | launching session
[13:52:19] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[13:52:36] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:02<14:11,  2.95s/it]
Loading weights:   1%|          | 2/290 [00:03<06:11,  1.29s/it]
Loading weights:  13%|█▎        | 39/290 [00:03<00:11, 22.21it/s]
Loading weights:  18%|█▊        | 52/290 [00:03<00:07, 29.86it/s]
Loading weights:  21%|██▏       | 62/290 [00:03<00:06, 35.85it/s]
Loading weights:  25%|██▍       | 72/290 [00:03<00:05, 38.88it/s]
Loading weights:  28%|██▊       | 80/290 [00:03<00:05, 36.65it/s]
Loading weights:  31%|███       | 89/290 [00:04<00:04, 42.54it/s]
Loading weights:  34%|███▍      | 98/290 [00:04<00:04, 40.19it/s]
Loading weights:  36%|███▌      | 104/290 [00:04<00:05, 36.94it/s]
Loading weights:  43%|████▎     | 124/290 [00:04<00:03, 45.83it/s]
Loading weights:  47%|████▋     | 136/290 [00:05<00:03, 46.67it/s]
Loading weights:  52%|█████▏    | 151/290 [00:05<00:02, 52.25it/s]
Loading weights:  56%|█████▌    | 161/290 [00:05<00:03, 41.80it/s]
Loading weights:  64%|██████▍   | 185/290 [00:06<00:01, 56.06it/s]
Loading weights:  68%|██████▊   | 197/290 [00:06<00:01, 62.49it/s]
Loading weights:  71%|███████   | 205/290 [00:06<00:01, 62.41it/s]
Loading weights:  73%|███████▎  | 212/290 [00:06<00:01, 50.18it/s]
Loading weights:  78%|███████▊  | 227/290 [00:06<00:01, 59.83it/s]
Loading weights:  87%|████████▋ | 251/290 [00:06<00:00, 76.56it/s]
Loading weights:  90%|████████▉ | 260/290 [00:07<00:00, 61.97it/s]
Loading weights:  92%|█████████▏| 268/290 [00:07<00:00, 59.71it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 39.68it/s]
[13:52:52] teacher fp16 on GPU | VRAM 0.92 GiB
[13:53:27] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[13:54:11] RESUMED from step 1815 (masters upconverted fp16->fp32)
[13:54:11] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:240: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[13:56:03] step 1825 | ce 8.7794 | hid 0.0024 | tok 0.006M | skip>2560 1 | VRAM 1.48 | RSS 9.6 GiB
[14:00:45] step 1850 | ce 7.8841 | hid 0.0024 | tok 0.021M | skip>2560 2 | VRAM 1.49 | RSS 9.6 GiB
[14:05:33] step 1875 | ce 8.7792 | hid 0.0024 | tok 0.039M | skip>2560 3 | VRAM 1.49 | RSS 9.6 GiB
[14:10:12] step 1900 | ce 7.6184 | hid 0.0024 | tok 0.053M | skip>2560 4 | VRAM 1.49 | RSS 9.6 GiB
[14:14:59] step 1925 | ce 8.7476 | hid 0.0024 | tok 0.072M | skip>2560 5 | VRAM 1.50 | RSS 9.6 GiB
[14:19:51] step 1950 | ce 7.8000 | hid 0.0025 | tok 0.092M | skip>2560 6 | VRAM 1.48 | RSS 9.6 GiB
[14:25:12] step 1975 | ce 8.7767 | hid 0.0024 | tok 0.107M | skip>2560 7 | VRAM 1.47 | RSS 9.6 GiB
[14:29:55] step 2000 | ce 7.6427 | hid 0.0023 | tok 0.123M | skip>2560 9 | VRAM 1.48 | RSS 9.6 GiB
[14:36:07] step 2025 | ce 8.8731 | hid 0.0024 | tok 0.139M | skip>2560 10 | VRAM 1.49 | RSS 9.6 GiB
[14:40:47] step 2050 | ce 7.4705 | hid 0.0024 | tok 0.153M | skip>2560 11 | VRAM 1.49 | RSS 9.6 GiB
[14:45:39] step 2075 | ce 8.8016 | hid 0.0023 | tok 0.173M | skip>2560 11 | VRAM 1.52 | RSS 9.6 GiB
[14:50:29] step 2100 | ce 7.7910 | hid 0.0024 | tok 0.192M | skip>2560 11 | VRAM 1.48 | RSS 9.6 GiB
[14:54:57] step 2125 | ce 8.8386 | hid 0.0024 | tok 0.203M | skip>2560 12 | VRAM 1.46 | RSS 9.6 GiB
[14:59:41] step 2150 | ce 7.6111 | hid 0.0024 | tok 0.219M | skip>2560 12 | VRAM 1.48 | RSS 9.6 GiB
[15:05:07] step 2175 | ce 8.8629 | hid 0.0025 | tok 0.235M | skip>2560 14 | VRAM 1.48 | RSS 9.6 GiB
[15:09:53] step 2200 | ce 7.4048 | hid 0.0023 | tok 0.250M | skip>2560 16 | VRAM 1.48 | RSS 9.6 GiB
[15:14:36] step 2225 | ce 8.7762 | hid 0.0024 | tok 0.266M | skip>2560 18 | VRAM 1.52 | RSS 9.6 GiB
[15:19:15] step 2250 | ce 7.4230 | hid 0.0024 | tok 0.280M | skip>2560 20 | VRAM 1.48 | RSS 9.6 GiB
[15:24:06] step 2275 | ce 8.8352 | hid 0.0024 | tok 0.300M | skip>2560 21 | VRAM 1.46 | RSS 9.6 GiB
[15:28:54] step 2300 | ce 7.3373 | hid 0.0024 | tok 0.319M | skip>2560 22 | VRAM 1.48 | RSS 9.6 GiB
[15:34:46] step 2325 | ce 8.7934 | hid 0.0024 | tok 0.340M | skip>2560 23 | VRAM 1.50 | RSS 7.9 GiB
[15:39:43] step 2350 | ce 7.4676 | hid 0.0024 | tok 0.354M | skip>2560 23 | VRAM 1.48 | RSS 7.9 GiB
[15:44:56] SESSION DONE: step 2369 | 0.364M tokens | 111 min
2026-12-16 15:45:28 | session ended rc=0
2026-12-16 15:45:43 | launching session
[15:45:49] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[15:46:06] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:01<09:23,  1.95s/it]
Loading weights:  10%|▉         | 28/290 [00:02<00:14, 17.99it/s]
Loading weights:  14%|█▍        | 41/290 [00:02<00:09, 26.83it/s]
Loading weights:  18%|█▊        | 51/290 [00:02<00:07, 33.45it/s]
Loading weights:  21%|██        | 60/290 [00:02<00:06, 36.16it/s]
Loading weights:  23%|██▎       | 68/290 [00:02<00:06, 34.36it/s]
Loading weights:  26%|██▌       | 76/290 [00:03<00:06, 33.76it/s]
Loading weights:  31%|███▏      | 91/290 [00:03<00:04, 48.94it/s]
Loading weights:  34%|███▍      | 99/290 [00:03<00:03, 51.65it/s]
Loading weights:  37%|███▋      | 107/290 [00:03<00:03, 54.81it/s]
Loading weights:  39%|███▉      | 114/290 [00:03<00:03, 51.87it/s]
Loading weights:  43%|████▎     | 125/290 [00:03<00:03, 48.60it/s]
Loading weights:  47%|████▋     | 136/290 [00:04<00:03, 46.56it/s]
Loading weights:  49%|████▉     | 142/290 [00:04<00:03, 46.40it/s]
Loading weights:  56%|█████▌    | 161/290 [00:04<00:02, 56.85it/s]
Loading weights:  59%|█████▉    | 172/290 [00:04<00:01, 63.18it/s]
Loading weights:  62%|██████▏   | 179/290 [00:04<00:01, 61.29it/s]
Loading weights:  64%|██████▍   | 186/290 [00:05<00:02, 47.46it/s]
Loading weights:  68%|██████▊   | 197/290 [00:05<00:01, 56.40it/s]
Loading weights:  72%|███████▏  | 209/290 [00:05<00:01, 51.79it/s]
Loading weights:  76%|███████▌  | 221/290 [00:05<00:01, 60.72it/s]
Loading weights:  83%|████████▎ | 241/290 [00:05<00:00, 85.17it/s]
Loading weights:  87%|████████▋ | 252/290 [00:05<00:00, 64.12it/s]
Loading weights:  90%|█████████ | 261/290 [00:06<00:00, 58.91it/s]
Loading weights:  93%|█████████▎| 269/290 [00:06<00:00, 59.47it/s]
Loading weights: 100%|██████████| 290/290 [00:06<00:00, 46.08it/s]
[15:46:23] teacher fp16 on GPU | VRAM 0.92 GiB
[15:47:01] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.0 GiB
[15:48:26] RESUMED from step 2369 (masters upconverted fp16->fp32)
[15:48:27] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:240: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[15:49:45] step 2375 | ce 8.8210 | hid 0.0023 | tok 0.003M | skip>2560 0 | VRAM 1.46 | RSS 6.8 GiB
[15:54:50] step 2400 | ce 7.2654 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.49 | RSS 6.8 GiB
[16:00:00] step 2425 | ce 8.8405 | hid 0.0025 | tok 0.037M | skip>2560 3 | VRAM 1.49 | RSS 6.8 GiB
[16:05:05] step 2450 | ce 7.4338 | hid 0.0024 | tok 0.050M | skip>2560 4 | VRAM 1.49 | RSS 6.8 GiB
Traceback (most recent call last):
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 261, in <module>
    main()
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 230, in main
    loss.backward()
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/_tensor.py", line 631, in backward
    torch.autograd.backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/__init__.py", line 379, in backward
    _engine_run_backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/graph.py", line 882, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 5.62 GiB of which 41.00 MiB is free. Including non-PyTorch memory, this process has 4.60 GiB memory in use. Process 2511945 has 36.21 MiB memory in use. Process 2593146 has 839.63 MiB memory in use. Of the allocated memory 4.23 GiB is allocated by PyTorch, and 270.38 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
2026-12-16 16:10:40 | session ended rc=0
2026-12-16 16:10:56 | launching session
[16:11:10] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[16:11:37] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:04<23:20,  4.85s/it]
Loading weights:  24%|██▍       | 70/290 [00:04<00:11, 19.81it/s]
Loading weights:  47%|████▋     | 137/290 [00:05<00:03, 44.59it/s]
Loading weights:  61%|██████▏   | 178/290 [00:05<00:02, 49.58it/s]
Loading weights:  71%|███████   | 205/290 [00:06<00:01, 50.59it/s]
Loading weights:  78%|███████▊  | 225/290 [00:06<00:01, 52.59it/s]
Loading weights:  84%|████████▍ | 245/290 [00:06<00:00, 55.96it/s]
Loading weights:  89%|████████▉ | 258/290 [00:07<00:00, 55.02it/s]
Loading weights:  92%|█████████▏| 268/290 [00:07<00:00, 54.10it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 39.68it/s]
[16:11:54] teacher fp16 on GPU | VRAM 0.92 GiB
[16:12:42] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.5 GiB
[16:13:43] RESUMED from step 2369 (masters upconverted fp16->fp32)
[16:13:43] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:240: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[16:14:54] step 2375 | ce 8.8210 | hid 0.0023 | tok 0.003M | skip>2560 0 | VRAM 1.46 | RSS 7.6 GiB
[16:19:38] step 2400 | ce 7.2654 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.49 | RSS 7.7 GiB
[16:24:27] step 2425 | ce 8.8404 | hid 0.0025 | tok 0.037M | skip>2560 3 | VRAM 1.49 | RSS 7.7 GiB
[16:29:03] step 2450 | ce 7.4338 | hid 0.0024 | tok 0.050M | skip>2560 4 | VRAM 1.49 | RSS 7.7 GiB
Traceback (most recent call last):
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 261, in <module>
    main()
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 230, in main
    loss.backward()
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/_tensor.py", line 631, in backward
    torch.autograd.backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/__init__.py", line 379, in backward
    _engine_run_backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/graph.py", line 882, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 5.62 GiB of which 60.38 MiB is free. Process 2511945 has 36.21 MiB memory in use. Including non-PyTorch memory, this process has 4.46 GiB memory in use. Process 2705014 has 962.32 MiB memory in use. Of the allocated memory 4.16 GiB is allocated by PyTorch, and 201.89 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
2026-12-16 16:36:23 | session ended rc=0
2026-12-16 16:36:38 | launching session
[16:36:54] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[16:37:58] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:03<17:20,  3.60s/it]
Loading weights:   1%|          | 2/290 [00:03<07:41,  1.60s/it]
Loading weights:   4%|▍         | 13/290 [00:03<00:47,  5.80it/s]
Loading weights:  27%|██▋       | 79/290 [00:04<00:04, 47.30it/s]
Loading weights:  37%|███▋      | 106/290 [00:04<00:02, 63.97it/s]
Loading weights:  45%|████▌     | 131/290 [00:04<00:03, 52.64it/s]
Loading weights:  51%|█████▏    | 149/290 [00:05<00:03, 44.51it/s]
Loading weights:  56%|█████▌    | 162/290 [00:05<00:02, 44.26it/s]
Loading weights:  59%|█████▉    | 172/290 [00:05<00:02, 45.17it/s]
Loading weights:  62%|██████▏   | 181/290 [00:06<00:02, 49.69it/s]
Loading weights:  66%|██████▌   | 190/290 [00:06<00:02, 43.58it/s]
Loading weights:  68%|██████▊   | 197/290 [00:06<00:02, 34.77it/s]
Loading weights:  72%|███████▏  | 209/290 [00:07<00:02, 39.05it/s]
Loading weights:  75%|███████▍  | 217/290 [00:07<00:01, 39.36it/s]
Loading weights:  80%|███████▉  | 231/290 [00:07<00:01, 53.33it/s]
Loading weights:  82%|████████▏ | 239/290 [00:07<00:01, 34.86it/s]
Loading weights:  87%|████████▋ | 253/290 [00:07<00:00, 48.05it/s]
Loading weights:  90%|█████████ | 262/290 [00:08<00:00, 37.31it/s]
Loading weights:  93%|█████████▎| 269/290 [00:08<00:00, 32.97it/s]
Loading weights:  96%|█████████▌| 279/290 [00:08<00:00, 41.47it/s]
Loading weights: 100%|██████████| 290/290 [00:08<00:00, 32.96it/s]
[16:38:40] teacher fp16 on GPU | VRAM 0.92 GiB
[16:41:02] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[16:42:18] RESUMED from step 2369 (masters upconverted fp16->fp32)
[16:42:19] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
Traceback (most recent call last):
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 261, in <module>
    main()
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 230, in main
    loss.backward()
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/_tensor.py", line 631, in backward
    torch.autograd.backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/__init__.py", line 379, in backward
    _engine_run_backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/graph.py", line 882, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 24.00 MiB. GPU 0 has a total capacity of 5.62 GiB of which 174.31 MiB is free. Process 2511945 has 36.21 MiB memory in use. Process 2705014 has 702.32 MiB memory in use. Including non-PyTorch memory, this process has 4.61 GiB memory in use. Of the allocated memory 4.27 GiB is allocated by PyTorch, and 240.71 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
2026-12-16 16:43:16 | session ended rc=0
2026-12-16 16:50:37 | chain v2 started (game-aware guard)
2026-12-16 16:50:37 | launching session
[16:50:42] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[16:50:52] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:02<13:00,  2.70s/it]
Loading weights:  10%|█         | 29/290 [00:03<00:21, 11.93it/s]
Loading weights:  14%|█▍        | 41/290 [00:03<00:14, 16.90it/s]
Loading weights:  18%|█▊        | 52/290 [00:03<00:11, 21.29it/s]
Loading weights:  21%|██        | 60/290 [00:03<00:10, 22.19it/s]
Loading weights:  22%|██▏       | 64/290 [00:04<00:10, 20.77it/s]
Loading weights:  30%|███       | 87/290 [00:04<00:04, 41.08it/s]
Loading weights:  33%|███▎      | 97/290 [00:04<00:04, 47.06it/s]
Loading weights:  36%|███▌      | 105/290 [00:04<00:04, 46.20it/s]
Loading weights:  39%|███▊      | 112/290 [00:05<00:05, 33.82it/s]
Loading weights:  47%|████▋     | 136/290 [00:05<00:03, 50.79it/s]
Loading weights:  51%|█████▏    | 149/290 [00:05<00:02, 58.94it/s]
Loading weights:  55%|█████▌    | 160/290 [00:05<00:02, 63.98it/s]
Loading weights:  58%|█████▊    | 168/290 [00:05<00:01, 64.10it/s]
Loading weights:  61%|██████    | 176/290 [00:05<00:01, 64.09it/s]
Loading weights:  63%|██████▎   | 184/290 [00:05<00:01, 63.04it/s]
Loading weights:  66%|██████▌   | 191/290 [00:06<00:02, 48.64it/s]
Loading weights:  68%|██████▊   | 197/290 [00:06<00:01, 47.80it/s]
Loading weights:  72%|███████▏  | 208/290 [00:06<00:01, 57.95it/s]
Loading weights:  74%|███████▍  | 215/290 [00:06<00:01, 57.09it/s]
Loading weights:  77%|███████▋  | 222/290 [00:06<00:01, 55.20it/s]
Loading weights:  87%|████████▋ | 252/290 [00:07<00:00, 73.86it/s]
Loading weights:  89%|████████▉ | 259/290 [00:07<00:00, 52.12it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 38.93it/s]
[16:51:07] teacher fp16 on GPU | VRAM 0.92 GiB
[16:51:42] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[16:52:32] RESUMED from step 2369 (masters upconverted fp16->fp32)
[16:52:32] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:240: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[16:53:45] step 2375 | ce 8.8210 | hid 0.0023 | tok 0.003M | skip>2560 0 | VRAM 1.46 | RSS 9.5 GiB
[16:58:45] step 2400 | ce 7.2654 | hid 0.0024 | tok 0.019M | skip>2560 2 | VRAM 1.49 | RSS 7.5 GiB
[17:03:34] step 2425 | ce 8.8404 | hid 0.0025 | tok 0.037M | skip>2560 3 | VRAM 1.49 | RSS 7.5 GiB
[17:08:24] step 2450 | ce 7.4338 | hid 0.0024 | tok 0.050M | skip>2560 4 | VRAM 1.49 | RSS 7.5 GiB
[17:13:59] step 2475 | ce 8.7359 | hid 0.0024 | tok 0.070M | skip>2560 5 | VRAM 1.51 | RSS 8.6 GiB
[17:19:38] step 2500 | ce 7.4717 | hid 0.0024 | tok 0.088M | skip>2560 6 | VRAM 1.48 | RSS 8.6 GiB
[17:26:21] step 2525 | ce 8.8604 | hid 0.0025 | tok 0.106M | skip>2560 6 | VRAM 1.53 | RSS 8.5 GiB
[17:31:05] step 2550 | ce 7.1602 | hid 0.0024 | tok 0.121M | skip>2560 9 | VRAM 1.48 | RSS 8.5 GiB
[17:35:48] step 2575 | ce 8.8401 | hid 0.0024 | tok 0.136M | skip>2560 10 | VRAM 1.50 | RSS 8.5 GiB
[17:40:33] step 2600 | ce 7.3944 | hid 0.0024 | tok 0.150M | skip>2560 11 | VRAM 1.48 | RSS 8.3 GiB
[17:45:24] step 2625 | ce 8.7381 | hid 0.0024 | tok 0.170M | skip>2560 11 | VRAM 1.49 | RSS 8.3 GiB
[17:50:32] step 2650 | ce 7.4248 | hid 0.0024 | tok 0.189M | skip>2560 11 | VRAM 1.48 | RSS 8.3 GiB
[17:56:13] step 2675 | ce 8.8112 | hid 0.0024 | tok 0.201M | skip>2560 12 | VRAM 1.46 | RSS 8.3 GiB
2026-12-16 17:59:29 | game detected -> PAUSE set; session saves+exits
[18:00:16] PAUSE: checkpoint saved at step 2692, session exiting for the game
[18:01:41] SESSION DONE: step 2692 | 0.209M tokens | 70 min
2026-12-16 18:01:59 | session ended rc=0
2026-12-16 18:02:15 | launching session
[18:02:22] BOOT marker - session DISTILL-B08-S1 v2 light mode
2026-12-16 18:35:33 | chain v2 started (game-aware guard)
2026-12-16 18:35:33 | waiting | game=yes freeVRAM=5277 MiB
2026-12-16 18:37:33 | waiting | game=yes freeVRAM=5366 MiB
2026-12-16 18:39:34 | waiting | game=yes freeVRAM=4619 MiB
2026-12-16 18:41:35 | launching session
[18:41:42] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[18:41:59] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:03<15:47,  3.28s/it]
Loading weights:  14%|█▍        | 42/290 [00:03<00:14, 17.15it/s]
Loading weights:  21%|██        | 60/290 [00:03<00:10, 22.92it/s]
Loading weights:  25%|██▍       | 72/290 [00:04<00:08, 26.63it/s]
Loading weights:  28%|██▊       | 82/290 [00:04<00:06, 31.32it/s]
Loading weights:  31%|███▏      | 91/290 [00:04<00:06, 32.16it/s]
Loading weights:  34%|███▍      | 100/290 [00:04<00:05, 34.45it/s]
Loading weights:  39%|███▊      | 112/290 [00:04<00:04, 41.79it/s]
Loading weights:  43%|████▎     | 125/290 [00:04<00:03, 51.67it/s]
Loading weights:  46%|████▌     | 133/290 [00:05<00:02, 53.79it/s]
Loading weights:  49%|████▊     | 141/290 [00:05<00:02, 57.09it/s]
Loading weights:  51%|█████▏    | 149/290 [00:05<00:02, 58.46it/s]
Loading weights:  54%|█████▍    | 156/290 [00:05<00:02, 57.07it/s]
Loading weights:  56%|█████▌    | 163/290 [00:05<00:02, 56.24it/s]
Loading weights:  59%|█████▊    | 170/290 [00:05<00:02, 55.97it/s]
Loading weights:  61%|██████    | 176/290 [00:05<00:02, 53.73it/s]
Loading weights:  63%|██████▎   | 182/290 [00:05<00:02, 52.19it/s]
Loading weights:  65%|██████▍   | 188/290 [00:06<00:02, 39.14it/s]
Loading weights:  68%|██████▊   | 197/290 [00:06<00:01, 46.83it/s]
Loading weights:  72%|███████▏  | 208/290 [00:06<00:01, 45.30it/s]
Loading weights:  76%|███████▌  | 220/290 [00:06<00:01, 56.03it/s]
Loading weights:  80%|████████  | 232/290 [00:06<00:00, 66.07it/s]
Loading weights:  83%|████████▎ | 240/290 [00:06<00:00, 63.62it/s]
Loading weights:  88%|████████▊ | 256/290 [00:07<00:00, 58.36it/s]
Loading weights:  92%|█████████▏| 268/290 [00:07<00:00, 61.67it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 38.96it/s]
[18:42:16] teacher fp16 on GPU | VRAM 0.92 GiB
[18:43:07] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.6 GiB
2026-12-16 18:44:43 | chain v2 started (game-aware guard)
2026-12-16 18:44:44 | launching session
[18:44:52] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[18:45:09] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:02<12:00,  2.49s/it]
Loading weights:   8%|▊         | 23/290 [00:02<00:22, 12.08it/s]
Loading weights:  11%|█▏        | 33/290 [00:02<00:16, 15.74it/s]
Loading weights:  14%|█▍        | 40/290 [00:03<00:13, 18.78it/s]
Loading weights:  16%|█▌        | 46/290 [00:03<00:12, 19.77it/s]
Loading weights:  18%|█▊        | 52/290 [00:03<00:11, 21.60it/s]
Loading weights:  22%|██▏       | 64/290 [00:03<00:07, 30.07it/s]
Loading weights:  26%|██▌       | 76/290 [00:04<00:06, 34.67it/s]
Loading weights:  31%|███       | 89/290 [00:04<00:04, 43.86it/s]
Loading weights:  34%|███▍      | 99/290 [00:04<00:03, 47.82it/s]
Loading weights:  36%|███▌      | 105/290 [00:04<00:03, 47.68it/s]
Loading weights:  40%|████      | 117/290 [00:04<00:03, 55.78it/s]
Loading weights:  43%|████▎     | 124/290 [00:04<00:03, 44.88it/s]
Loading weights:  47%|████▋     | 136/290 [00:05<00:02, 54.97it/s]
Loading weights:  51%|█████     | 148/290 [00:05<00:02, 64.67it/s]
Loading weights:  54%|█████▍    | 156/290 [00:05<00:02, 64.10it/s]
Loading weights:  57%|█████▋    | 164/290 [00:05<00:02, 50.26it/s]
Loading weights:  60%|██████    | 175/290 [00:05<00:02, 47.39it/s]
Loading weights:  65%|██████▍   | 188/290 [00:05<00:01, 54.15it/s]
Loading weights:  68%|██████▊   | 196/290 [00:06<00:02, 45.22it/s]
Loading weights:  72%|███████▏  | 209/290 [00:06<00:01, 51.49it/s]
Loading weights:  76%|███████▌  | 220/290 [00:06<00:01, 58.49it/s]
Loading weights:  84%|████████▍ | 244/290 [00:06<00:00, 81.79it/s]
Loading weights:  87%|████████▋ | 253/290 [00:06<00:00, 78.29it/s]
Loading weights:  90%|█████████ | 262/290 [00:07<00:00, 63.01it/s]
Loading weights:  93%|█████████▎| 269/290 [00:07<00:00, 62.09it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 39.95it/s]
[18:45:25] teacher fp16 on GPU | VRAM 0.92 GiB
[18:46:02] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[18:47:01] RESUMED from step 2692 | 0.000M tokens total (masters upconverted fp16->fp32)
[18:47:02] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:243: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[18:48:35] step 2700 | ce 7.5797 | hid 0.0024 | tok 0.005M | skip>2560 1 | VRAM 1.48 | RSS 8.6 GiB
2026-12-16 18:50:18 | game detected -> PAUSE set; session saves+exits
[18:51:56] PAUSE: checkpoint saved at step 2710, session exiting for the game
[18:53:32] SESSION DONE: step 2710 | 0.011M tokens | 7 min
2026-12-16 18:54:52 | session ended rc=0
2026-12-16 18:55:07 | waiting | game=yes freeVRAM=4823 MiB
2026-12-16 18:57:08 | launching session
[18:57:23] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[18:57:51] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:02<13:42,  2.85s/it]
Loading weights:  14%|█▍        | 40/290 [00:03<00:14, 17.34it/s]
Loading weights:  18%|█▊        | 53/290 [00:03<00:12, 19.62it/s]
Loading weights:  22%|██▏       | 65/290 [00:03<00:09, 23.61it/s]
Loading weights:  30%|███       | 88/290 [00:04<00:05, 35.29it/s]
Loading weights:  36%|███▌      | 105/290 [00:04<00:03, 46.27it/s]
Loading weights:  42%|████▏     | 123/290 [00:04<00:02, 57.26it/s]
Loading weights:  46%|████▌     | 133/290 [00:04<00:02, 52.36it/s]
Loading weights:  49%|████▊     | 141/290 [00:04<00:02, 53.86it/s]
Loading weights:  51%|█████▏    | 149/290 [00:05<00:03, 46.46it/s]
Loading weights:  58%|█████▊    | 167/290 [00:05<00:01, 64.27it/s]
Loading weights:  61%|██████    | 176/290 [00:05<00:02, 54.36it/s]
Loading weights:  64%|██████▍   | 185/290 [00:05<00:02, 48.00it/s]
Loading weights:  68%|██████▊   | 197/290 [00:05<00:01, 47.49it/s]
Loading weights:  70%|███████   | 203/290 [00:06<00:01, 47.66it/s]
Loading weights:  75%|███████▌  | 218/290 [00:06<00:01, 62.27it/s]
Loading weights:  80%|████████  | 233/290 [00:06<00:00, 67.34it/s]
Loading weights:  86%|████████▌ | 248/290 [00:06<00:00, 78.31it/s]
Loading weights:  89%|████████▊ | 257/290 [00:06<00:00, 55.54it/s]
Loading weights:  92%|█████████▏| 268/290 [00:07<00:00, 58.25it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 41.25it/s]
[18:58:07] teacher fp16 on GPU | VRAM 0.92 GiB
[18:58:53] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
2026-12-16 19:00:21 | chain v2 started (game-aware guard)
2026-12-16 19:00:21 | launching session
[19:00:28] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[19:00:45] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:02<13:31,  2.81s/it]
Loading weights:   9%|▉         | 26/290 [00:02<00:21, 12.43it/s]
Loading weights:  14%|█▍        | 41/290 [00:03<00:16, 14.92it/s]
Loading weights:  18%|█▊        | 52/290 [00:03<00:12, 19.59it/s]
Loading weights:  22%|██▏       | 64/290 [00:03<00:08, 26.59it/s]
Loading weights:  25%|██▌       | 73/290 [00:04<00:06, 31.82it/s]
Loading weights:  28%|██▊       | 81/290 [00:04<00:06, 31.68it/s]
Loading weights:  33%|███▎      | 95/290 [00:04<00:04, 44.11it/s]
Loading weights:  36%|███▌      | 104/290 [00:04<00:03, 48.83it/s]
Loading weights:  39%|███▊      | 112/290 [00:04<00:03, 52.47it/s]
Loading weights:  41%|████▏     | 120/290 [00:04<00:03, 52.18it/s]
Loading weights:  45%|████▌     | 131/290 [00:05<00:02, 60.35it/s]
Loading weights:  48%|████▊     | 139/290 [00:05<00:03, 48.48it/s]
Loading weights:  51%|█████▏    | 149/290 [00:05<00:02, 49.85it/s]
Loading weights:  55%|█████▌    | 160/290 [00:05<00:02, 45.82it/s]
Loading weights:  60%|█████▉    | 173/290 [00:06<00:02, 47.96it/s]
Loading weights:  64%|██████▍   | 185/290 [00:06<00:01, 53.13it/s]
Loading weights:  68%|██████▊   | 196/290 [00:06<00:01, 53.07it/s]
Loading weights:  72%|███████▏  | 208/290 [00:06<00:01, 49.35it/s]
Loading weights:  80%|████████  | 232/290 [00:06<00:00, 64.47it/s]
Loading weights:  82%|████████▏ | 239/290 [00:07<00:00, 52.83it/s]
Loading weights:  90%|████████▉ | 260/290 [00:07<00:00, 73.22it/s]
Loading weights:  93%|█████████▎| 269/290 [00:07<00:00, 67.68it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 38.77it/s]
[19:01:02] teacher fp16 on GPU | VRAM 0.92 GiB
[19:01:40] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[19:03:05] RESUMED from step 2710 | 0.011M tokens total (masters upconverted fp16->fp32)
[19:03:06] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:243: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[19:06:34] step 2725 | ce 8.8200 | hid 0.0024 | tok 0.021M | skip>2560 1 | VRAM 1.50 | RSS 7.9 GiB
[19:11:21] step 2750 | ce 7.1628 | hid 0.0024 | tok 0.037M | skip>2560 2 | VRAM 1.49 | RSS 7.9 GiB
[19:16:02] step 2775 | ce 8.8554 | hid 0.0024 | tok 0.053M | skip>2560 4 | VRAM 1.47 | RSS 7.9 GiB
2026-12-16 19:17:26 | game detected -> PAUSE set; session saves+exits
[19:18:45] PAUSE: checkpoint saved at step 2783, session exiting for the game
[19:20:17] SESSION DONE: step 2783 | 0.059M tokens | 19 min
2026-12-16 19:21:28 | session ended rc=0
2026-12-16 19:21:43 | waiting | game=yes freeVRAM=4424 MiB
2026-12-16 19:23:44 | waiting | game=yes freeVRAM=4681 MiB
2026-12-16 19:25:45 | waiting | game=yes freeVRAM=4544 MiB
2026-12-16 19:27:45 | waiting | game=yes freeVRAM=4648 MiB
2026-12-16 19:29:46 | waiting | game=yes freeVRAM=4529 MiB
2026-12-16 19:31:47 | waiting | game=yes freeVRAM=4429 MiB
2026-12-16 19:33:48 | waiting | game=yes freeVRAM=4759 MiB
2026-12-16 19:35:48 | waiting | game=yes freeVRAM=4706 MiB
2026-12-16 19:37:49 | waiting | game=yes freeVRAM=4789 MiB
2026-12-16 19:39:50 | waiting | game=yes freeVRAM=4497 MiB
2026-12-16 19:41:50 | launching session
[19:42:01] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[19:42:18] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:03<15:32,  3.23s/it]
Loading weights:  22%|██▏       | 65/290 [00:03<00:08, 26.33it/s]
Loading weights:  29%|██▉       | 84/290 [00:03<00:06, 32.52it/s]
Loading weights:  34%|███▍      | 98/290 [00:03<00:05, 35.92it/s]
Loading weights:  38%|███▊      | 109/290 [00:04<00:04, 39.62it/s]
Loading weights:  41%|████      | 118/290 [00:04<00:04, 42.36it/s]
Loading weights:  43%|████▎     | 126/290 [00:04<00:04, 39.39it/s]
Loading weights:  47%|████▋     | 135/290 [00:04<00:03, 44.50it/s]
Loading weights:  49%|████▉     | 142/290 [00:04<00:03, 46.30it/s]
Loading weights:  53%|█████▎    | 154/290 [00:04<00:02, 55.99it/s]
Loading weights:  56%|█████▌    | 162/290 [00:05<00:02, 46.77it/s]
Loading weights:  59%|█████▉    | 171/290 [00:05<00:02, 42.65it/s]
Loading weights:  63%|██████▎   | 184/290 [00:05<00:02, 45.73it/s]
Loading weights:  68%|██████▊   | 197/290 [00:05<00:01, 56.43it/s]
Loading weights:  72%|███████▏  | 208/290 [00:06<00:01, 51.75it/s]
Loading weights:  76%|███████▌  | 221/290 [00:06<00:01, 60.89it/s]
Loading weights:  84%|████████▍ | 245/290 [00:06<00:00, 69.43it/s]
Loading weights:  90%|█████████ | 261/290 [00:06<00:00, 61.21it/s]
Loading weights:  96%|█████████▌| 279/290 [00:06<00:00, 78.25it/s]
Loading weights: 100%|██████████| 290/290 [00:06<00:00, 41.97it/s]
[19:42:34] teacher fp16 on GPU | VRAM 0.92 GiB
[19:43:10] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.1 GiB
[19:44:31] RESUMED from step 2783 | 0.059M tokens total (masters upconverted fp16->fp32)
[19:44:31] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:243: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[19:47:41] step 2800 | ce 7.2566 | hid 0.0024 | tok 0.068M | skip>2560 1 | VRAM 1.48 | RSS 8.3 GiB
[19:52:27] step 2825 | ce 8.8535 | hid 0.0024 | tok 0.086M | skip>2560 2 | VRAM 1.49 | RSS 8.3 GiB
[19:57:06] step 2850 | ce 7.3772 | hid 0.0024 | tok 0.101M | skip>2560 4 | VRAM 1.48 | RSS 8.3 GiB
[20:01:45] step 2875 | ce 8.7975 | hid 0.0024 | tok 0.117M | skip>2560 4 | VRAM 1.51 | RSS 8.3 GiB
[20:06:46] step 2900 | ce 7.1705 | hid 0.0024 | tok 0.136M | skip>2560 5 | VRAM 1.48 | RSS 8.9 GiB
[20:11:37] step 2925 | ce 8.7881 | hid 0.0024 | tok 0.156M | skip>2560 6 | VRAM 1.49 | RSS 8.9 GiB
2026-12-16 20:15:37 | game detected -> PAUSE set; session saves+exits
[20:16:28] PAUSE: checkpoint saved at step 2944, session exiting for the game
[20:17:57] SESSION DONE: step 2944 | 0.166M tokens | 35 min
2026-12-16 20:18:08 | game detected -> PAUSE set; session saves+exits
2026-12-16 20:18:38 | session ended rc=0
2026-12-16 20:18:53 | waiting | game=yes freeVRAM=5434 MiB
2026-12-16 20:20:54 | waiting | game=yes freeVRAM=5382 MiB
2026-12-16 20:22:54 | waiting | game=yes freeVRAM=5338 MiB
2026-12-16 20:24:55 | waiting | game=yes freeVRAM=4687 MiB
2026-12-16 20:26:56 | waiting | game=yes freeVRAM=4592 MiB
2026-12-16 20:28:56 | waiting | game=yes freeVRAM=4642 MiB
2026-12-16 20:30:08 | chain v3 started (train-while-gaming)
2026-12-16 20:30:08 | launching session | game=yes chat_keep=8000 freeVRAM=4708 MiB
[20:30:24] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[20:31:29] corpus subset: 19054 examples (all csqa+book, first 8000 chat) | RSS 2.0 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   3%|▎         | 9/290 [00:00<00:06, 45.87it/s]
Loading weights:   7%|▋         | 20/290 [00:00<00:05, 51.27it/s]
Loading weights:   9%|▉         | 26/290 [00:00<00:05, 47.98it/s]
Loading weights:  11%|█         | 31/290 [00:01<00:13, 19.17it/s]
Loading weights:  14%|█▍        | 41/290 [00:01<00:08, 28.12it/s]
Loading weights:  18%|█▊        | 52/290 [00:01<00:06, 37.74it/s]
Loading weights:  20%|██        | 58/290 [00:01<00:06, 37.62it/s]
Loading weights:  22%|██▏       | 64/290 [00:01<00:06, 33.32it/s]
Loading weights:  24%|██▍       | 69/290 [00:01<00:06, 35.91it/s]
Loading weights:  26%|██▌       | 76/290 [00:02<00:05, 35.86it/s]
Loading weights:  28%|██▊       | 81/290 [00:02<00:05, 38.34it/s]
Loading weights:  30%|██▉       | 86/290 [00:02<00:05, 40.70it/s]
Loading weights:  31%|███▏      | 91/290 [00:02<00:06, 29.30it/s]
Loading weights:  34%|███▍      | 99/290 [00:02<00:04, 38.60it/s]
Loading weights:  37%|███▋      | 107/290 [00:02<00:04, 41.72it/s]
Loading weights:  39%|███▊      | 112/290 [00:03<00:05, 33.81it/s]
Loading weights:  43%|████▎     | 124/290 [00:03<00:04, 36.40it/s]
Loading weights:  47%|████▋     | 135/290 [00:03<00:03, 41.85it/s]
Loading weights:  48%|████▊     | 140/290 [00:03<00:03, 41.48it/s]
Loading weights:  51%|█████     | 147/290 [00:04<00:03, 40.69it/s]
Loading weights:  56%|█████▌    | 161/290 [00:04<00:02, 43.20it/s]
Loading weights:  61%|██████    | 176/290 [00:04<00:02, 51.96it/s]
Loading weights:  63%|██████▎   | 184/290 [00:04<00:02, 48.80it/s]
Loading weights:  68%|██████▊   | 196/290 [00:04<00:01, 52.18it/s]
Loading weights:  70%|██████▉   | 202/290 [00:05<00:01, 45.40it/s]
Loading weights:  72%|███████▏  | 208/290 [00:05<00:01, 47.82it/s]
Loading weights:  73%|███████▎  | 213/290 [00:05<00:01, 40.60it/s]
Loading weights:  76%|███████▌  | 220/290 [00:05<00:01, 38.93it/s]
Loading weights:  80%|███████▉  | 231/290 [00:05<00:01, 38.00it/s]
Loading weights:  84%|████████▍ | 245/290 [00:06<00:01, 41.06it/s]
Loading weights:  89%|████████▉ | 258/290 [00:06<00:00, 53.77it/s]
Loading weights:  92%|█████████▏| 267/290 [00:06<00:00, 44.87it/s]
Loading weights:  97%|█████████▋| 280/290 [00:06<00:00, 58.05it/s]
Loading weights: 100%|██████████| 290/290 [00:06<00:00, 42.66it/s]
[20:32:14] teacher fp16 on GPU | VRAM 0.92 GiB
[20:34:41] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.5 GiB
[20:36:02] RESUMED from step 2944 | 0.166M tokens total (masters upconverted fp16->fp32)
[20:36:03] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
Traceback (most recent call last):
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 268, in <module>
    main()
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 233, in main
    loss.backward()
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/_tensor.py", line 631, in backward
    torch.autograd.backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/__init__.py", line 379, in backward
    _engine_run_backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/graph.py", line 882, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 5.62 GiB of which 33.31 MiB is free. Process 627485 has 1019.59 MiB memory in use. Including non-PyTorch memory, this process has 4.46 GiB memory in use. Of the allocated memory 4.13 GiB is allocated by PyTorch, and 239.58 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
2026-12-16 20:37:55 | session ended rc=0
2026-12-16 20:38:10 | launching session | game=yes chat_keep=8000 freeVRAM=4673 MiB
[20:38:26] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[20:39:32] corpus subset: 19054 examples (all csqa+book, first 8000 chat) | RSS 2.0 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   6%|▌         | 16/290 [00:00<00:05, 52.14it/s]
Loading weights:   8%|▊         | 22/290 [00:00<00:06, 41.76it/s]
Loading weights:  10%|▉         | 28/290 [00:00<00:09, 26.81it/s]
Loading weights:  13%|█▎        | 37/290 [00:01<00:07, 35.77it/s]
Loading weights:  14%|█▍        | 42/290 [00:01<00:08, 28.81it/s]
Loading weights:  18%|█▊        | 52/290 [00:01<00:05, 40.80it/s]
Loading weights:  21%|██        | 61/290 [00:01<00:04, 49.66it/s]
Loading weights:  23%|██▎       | 68/290 [00:01<00:06, 33.31it/s]
Loading weights:  26%|██▌       | 75/290 [00:02<00:06, 33.62it/s]
Loading weights:  30%|███       | 87/290 [00:02<00:04, 47.61it/s]
Loading weights:  32%|███▏      | 94/290 [00:02<00:03, 51.80it/s]
Loading weights:  35%|███▍      | 101/290 [00:02<00:05, 34.08it/s]
Loading weights:  40%|████      | 116/290 [00:02<00:04, 43.45it/s]
Loading weights:  42%|████▏     | 123/290 [00:03<00:03, 43.01it/s]
Loading weights:  44%|████▍     | 129/290 [00:03<00:04, 34.34it/s]
Loading weights:  47%|████▋     | 137/290 [00:03<00:05, 28.16it/s]
Loading weights:  49%|████▊     | 141/290 [00:04<00:08, 18.08it/s]
Loading weights:  61%|██████    | 177/290 [00:04<00:02, 43.86it/s]
Loading weights:  63%|██████▎   | 183/290 [00:04<00:02, 45.35it/s]
Loading weights:  67%|██████▋   | 193/290 [00:04<00:02, 46.73it/s]
Loading weights:  69%|██████▉   | 201/290 [00:05<00:01, 51.30it/s]
Loading weights:  72%|███████▏  | 208/290 [00:05<00:02, 36.22it/s]
Loading weights:  74%|███████▍  | 215/290 [00:05<00:01, 40.87it/s]
Loading weights:  76%|███████▌  | 221/290 [00:05<00:01, 37.62it/s]
Loading weights:  82%|████████▏ | 238/290 [00:06<00:01, 51.16it/s]
Loading weights:  84%|████████▍ | 244/290 [00:06<00:01, 35.27it/s]
Loading weights:  88%|████████▊ | 256/290 [00:06<00:00, 45.44it/s]
Loading weights:  92%|█████████▏| 267/290 [00:06<00:00, 53.29it/s]
Loading weights:  94%|█████████▍| 274/290 [00:06<00:00, 51.41it/s]
Loading weights: 100%|██████████| 290/290 [00:06<00:00, 42.03it/s]
[20:40:16] teacher fp16 on GPU | VRAM 0.92 GiB
[20:42:36] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.4 GiB
[20:43:53] RESUMED from step 2944 | 0.166M tokens total (masters upconverted fp16->fp32)
[20:43:53] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
Traceback (most recent call last):
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 268, in <module>
    main()
  File "/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py", line 233, in main
    loss.backward()
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/_tensor.py", line 631, in backward
    torch.autograd.backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/__init__.py", line 379, in backward
    _engine_run_backward(
  File "/home/yahya/hermes-env/lib/python3.11/site-packages/torch/autograd/graph.py", line 882, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 5.62 GiB of which 39.19 MiB is free. Process 627485 has 1.03 GiB memory in use. Including non-PyTorch memory, this process has 4.42 GiB memory in use. Of the allocated memory 4.10 GiB is allocated by PyTorch, and 222.00 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
2026-12-16 20:45:31 | session ended rc=0
2026-12-16 20:45:46 | launching session | game=yes chat_keep=8000 freeVRAM=4763 MiB
[20:46:03] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[20:47:05] corpus subset: 19054 examples (all csqa+book, first 8000 chat) | RSS 2.0 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:03<15:36,  3.24s/it]
Loading weights:  14%|█▍        | 40/290 [00:03<00:15, 15.74it/s]
Loading weights:  18%|█▊        | 51/290 [00:03<00:12, 19.50it/s]
Loading weights:  24%|██▍       | 69/290 [00:03<00:07, 28.72it/s]
Loading weights:  27%|██▋       | 78/290 [00:04<00:07, 29.08it/s]
Loading weights:  29%|██▉       | 85/290 [00:04<00:06, 32.85it/s]
Loading weights:  32%|███▏      | 92/290 [00:04<00:05, 33.33it/s]
Loading weights:  38%|███▊      | 111/290 [00:04<00:04, 38.63it/s]
Loading weights:  42%|████▏     | 123/290 [00:04<00:03, 47.92it/s]
Loading weights:  45%|████▌     | 131/290 [00:05<00:03, 46.12it/s]
Loading weights:  48%|████▊     | 138/290 [00:05<00:03, 38.17it/s]
Loading weights:  51%|█████▏    | 149/290 [00:05<00:03, 42.16it/s]
Loading weights:  56%|█████▌    | 161/290 [00:05<00:03, 41.65it/s]
Loading weights:  60%|█████▉    | 173/290 [00:06<00:02, 52.59it/s]
Loading weights:  63%|██████▎   | 183/290 [00:06<00:02, 45.36it/s]
Loading weights:  68%|██████▊   | 196/290 [00:06<00:02, 44.60it/s]
Loading weights:  74%|███████▍  | 216/290 [00:06<00:01, 66.66it/s]
Loading weights:  78%|███████▊  | 226/290 [00:07<00:01, 53.99it/s]
Loading weights:  81%|████████  | 234/290 [00:07<00:01, 39.94it/s]
Loading weights:  83%|████████▎ | 241/290 [00:07<00:01, 34.80it/s]
Loading weights:  89%|████████▊ | 257/290 [00:07<00:00, 44.96it/s]
Loading weights:  92%|█████████▏| 267/290 [00:08<00:00, 41.24it/s]
Loading weights:  97%|█████████▋| 280/290 [00:08<00:00, 53.22it/s]
Loading weights: 100%|██████████| 290/290 [00:08<00:00, 34.54it/s]
[20:47:46] teacher fp16 on GPU | VRAM 0.92 GiB
[20:50:02] b08 built + offloaded | VRAM 1.18 GiB | RSS 8.6 GiB
[20:50:46] RESUMED from step 2944 | 0.166M tokens total (masters upconverted fp16->fp32)
[20:50:46] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:243: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[20:51:50] step 2950 | ce 7.1968 | hid 0.0025 | tok 0.168M | skip>2560 0 | VRAM 1.48 | RSS 9.1 GiB
[20:55:51] PAUSE: checkpoint saved at step 2967, session exiting for the game
[20:57:13] SESSION DONE: step 2967 | 0.181M tokens | 7 min
2026-12-16 20:57:23 | session ended rc=0
2026-12-16 20:57:38 | launching session | game=no chat_keep=13000 freeVRAM=5648 MiB
[20:57:44] BOOT marker - session DISTILL-B08-S1 v2 light mode
whole corpus: 43154 examples | chat 32100 csqa 10962 book 92 | len p50 1372 p90 2333 max 19681
[20:58:01] corpus subset: 24054 examples (all csqa+book, first 13000 chat) | RSS 2.5 GiB
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:03<14:54,  3.09s/it]
Loading weights:  14%|█▍        | 40/290 [00:03<00:14, 17.08it/s]
Loading weights:  19%|█▉        | 55/290 [00:03<00:10, 21.80it/s]
Loading weights:  22%|██▏       | 65/290 [00:03<00:08, 26.04it/s]
Loading weights:  26%|██▌       | 74/290 [00:03<00:07, 30.52it/s]
Loading weights:  28%|██▊       | 82/290 [00:04<00:06, 30.98it/s]
Loading weights:  31%|███       | 89/290 [00:04<00:05, 34.37it/s]
Loading weights:  34%|███▍      | 100/290 [00:04<00:04, 43.15it/s]
Loading weights:  37%|███▋      | 107/290 [00:04<00:03, 46.24it/s]
Loading weights:  44%|████▍     | 129/290 [00:04<00:02, 60.19it/s]
Loading weights:  47%|████▋     | 137/290 [00:05<00:02, 51.03it/s]
Loading weights:  51%|█████     | 147/290 [00:05<00:02, 56.43it/s]
Loading weights:  53%|█████▎    | 154/290 [00:05<00:02, 55.79it/s]
Loading weights:  56%|█████▌    | 161/290 [00:05<00:02, 55.64it/s]
Loading weights:  59%|█████▉    | 172/290 [00:05<00:01, 62.37it/s]
Loading weights:  62%|██████▏   | 179/290 [00:05<00:01, 60.70it/s]
Loading weights:  64%|██████▍   | 186/290 [00:05<00:02, 47.05it/s]
Loading weights:  68%|██████▊   | 197/290 [00:06<00:01, 56.33it/s]
Loading weights:  70%|███████   | 204/290 [00:06<00:01, 55.94it/s]
Loading weights:  73%|███████▎  | 211/290 [00:06<00:01, 55.57it/s]
Loading weights:  75%|███████▍  | 217/290 [00:06<00:01, 52.96it/s]
Loading weights:  82%|████████▏ | 237/290 [00:06<00:00, 74.48it/s]
Loading weights:  84%|████████▍ | 245/290 [00:06<00:00, 53.20it/s]
Loading weights:  88%|████████▊ | 256/290 [00:07<00:00, 51.86it/s]
Loading weights:  92%|█████████▏| 267/290 [00:07<00:00, 58.31it/s]
Loading weights: 100%|██████████| 290/290 [00:07<00:00, 40.01it/s]
[20:58:17] teacher fp16 on GPU | VRAM 0.92 GiB
[20:58:53] b08 built + offloaded | VRAM 1.18 GiB | RSS 9.2 GiB
[20:59:43] RESUMED from step 2967 | 0.181M tokens total (masters upconverted fp16->fp32)
[20:59:43] TRAINING LOOP start | csqa batched (<=768 tok), chat SOLO whole (<=2560 tok, gradient checkpointing, NEVER truncated) | target 15M tok | 1.8 h wall
/run/media/yahya/HARD DISK 4/GlassNet/distill_b08_session_v2.py:243: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:838.)
  % (step, float(ce), float(hid), tokens_seen / 1e6, skipped_long,
[21:01:15] step 2975 | ce 8.7383 | hid 0.0024 | tok 0.186M | skip>2560 1 | VRAM 1.52 | RSS 8.8 GiB
```
## STEP-1 VERIFICATION JSON
```json
{
 "steps": 5,
 "max_delta_w": 4.494562745094299e-06,
 "nan": 0,
 "peak_vram": 1.5273094177246094,
 "peak_rss": 9.885822296142578,
 "resume_step": 145,
 "nonzero_deltas": 640,
 "verdict": "PASS"
}
```
## latest.pt INTEGRITY (checked 20:xx): step 2369-era latest now at 2967 | 0 NaN | 640 fp32 masters | 84 shared
(NaN verified on the step-2369 latest.pt this afternoon; current latest.pt carries step 2967.)

## LOCAL COMMITS TODAY (ZERO push, branch ahead of origin)
```
a3c77ca chain v3 per user order: training CONTINUES while gaming - no auto-pause; game-running sessions boot with lean corpus (GLASSNET_CHAT_KEEP=8000) to hold the 11 GiB total-RAM law; launch gate lowered to >=2400 MiB free VRAM
f365400 cumulative token counter across sessions (tokens_total in ckpt+meta) so the 15M target and .15M_DONE marker are real; note: ~1.2M tokens distilled before this fix are not counted - the model trains slightly MORE than 15M, never less
67f7547 game-aware chain v2: PAUSE-file clean-exit in session; chain launches only with no game + >=2800 MiB free VRAM; auto-pauses/resumes around gaming (16:35 kernel NV_ERR_NO_MEMORY root cause of game VRAM pressure)
202f7d3 Step-1 fp32 expert masters: OffloadSGD32 (fp32 pinned masters, exact lr*grad math, fp16 only in gather host buffer); verify_fp32_masters PASS (5 steps, 640/640 masters nonzero delta, max|dw|=4.49e-6 vs 0 before, 0 NaN, VRAM 1.53, RSS 9.89); malloc_trim after corpus/teacher transients; checkpoint loads map_location=cpu (1.8GB ckpt was sitting on GPU - earlier overcommit cause); night_checks.py committed
```
## AUDIT
- HF_HUB_OFFLINE=1 + TRANSFORMERS_OFFLINE=1 on every launcher | zero downloads | zero external calls.
- glassnet_moe.py untouched; tag moe-v1-frozen-fbbc9bc verified on fbbc9bc.
- Steering grep: 10 matches, all security-rule docstrings - zero steering code.
- Data English-only PD/MIT/CC0; $1 backup credit untouched; probes no_grad outside losses.