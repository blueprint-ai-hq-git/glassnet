#!/usr/bin/env python3
"""fetch_real_video.py - pull a small, licence-clean real-video set for the video benchmark.

LICENCE DISCIPLINE, because this is the part that cannot be fixed later. Only datasets whose stated licence is on the
project's allowed list (MIT / Apache 2.0 / CC0 / CC BY 4.0) are fetched, every one is recorded in DATA_LICENSES.md with its
source URL and the date checked, and the upstream provenance is written down honestly even when it is uncomfortable:

  Lozumi/FineGym-skeleton   CC BY 4.0 (dataset card)  39,092 RGB subaction clips of gymnastic routines.
                            Provenance note: FineGym was assembled from YouTube gymnastics footage; the release is published
                            under CC BY 4.0 by its maintainers, which is what this project relies on. Recorded as such.
  WhissleAI/egocentric-activity-sample   CC BY 4.0     19 first-person household clips, 540p, ~2.4 MB each.
                            Provenance note: derived from two other HF datasets; the card states CC-BY-4.0 and points at its
                            sources. Used here only as a second-domain TEST set.

WHAT IS DELIBERATELY NOT FETCHED, and why - because "it is popular" is not a licence:
  UCF101            no licence stated; clips are third-party YouTube videos        -> skipped
  Kinetics-400/700  YouTube content, licence not granted by the mirrors            -> skipped
  Something-Something v2  Qualcomm research-only licence, not on the allowed list   -> skipped
  Charades          non-commercial, no redistribution                              -> skipped
  MultiSensor-Home1 CC BY 4.0 but only as a 3.5 GB zip                             -> skipped on size, not licence

Nothing is scraped: these are direct file downloads from the dataset host, no browser, no crawling.
"""
import json
import os
import urllib.request

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEST = os.path.join(PROJ, "data", "video_real")
HF = "https://huggingface.co/datasets/"
UA = {"User-Agent": "glassnet-dataset-fetch (licence-checked)"}

FINE_GYM = [
    "FineGym-RGB-subactions/part1/0LtLS9wROrk_E_000147_000152_A_0000_0005.mp4",
    "FineGym-RGB-subactions/part1/0LtLS9wROrk_E_000176_000204_A_0003_0006.mp4",
    "FineGym-RGB-subactions/part1/0LtLS9wROrk_E_000176_000204_A_0006_0008.mp4",
    "FineGym-RGB-subactions/part1/0LtLS9wROrk_E_000176_000204_A_0009_0010.mp4",
]
EGOCENTRIC = [
    "videos/ego_bimanual_place_01.mp4",
    "videos/ego_bimanual_place_02.mp4",
    "videos/ego_organizing_bathroom_01.mp4",
]


def list_files(ds):
    req = urllib.request.Request("https://huggingface.co/api/datasets/" + ds, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as f:
        d = json.loads(f.read())
    return [(d.get("cardData") or {}).get("license"), [s["rfilename"] for s in d.get("siblings", [])]]


def fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 50_000:
        return os.path.getsize(path)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r, open(path + ".part", "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    sz = os.path.getsize(path + ".part")
    if sz < 50_000:
        os.unlink(path + ".part")
        raise RuntimeError("too small: %d bytes" % sz)
    os.replace(path + ".part", path)
    return sz


def main():
    os.makedirs(DEST, exist_ok=True)
    plan = {"finegym": ("Lozumi/FineGym-skeleton", FINE_GYM),
            "egocentric": ("WhissleAI/egocentric-activity-sample", EGOCENTRIC)}
    manifest = {}
    for tag, (ds, seeded) in plan.items():
        lic, files = list_files(ds)
        clips = [f for f in files if f.lower().endswith((".mp4", ".webm"))]
        picks = list(seeded)
        # top the set up to 12 training clips for the primary set, by taking more from the same host, deterministically
        if tag == "finegym":
            # 12 clips proved to be 24.5 s of footage in total = 74 training windows, which cannot train anything honest.
            # The licence allows the whole shard, so take a size that supports a real benchmark: 200 train + 40 held-out
            # clips, still under 50 MB, and the held-out block is the LAST 40 in listing order so the split is reproducible.
            n_total = int(os.environ.get("REAL_N_CLIPS", "240"))
            picks = clips[:n_total]
        else:
            picks = picks[:6]
        print("== %s (%s, licence %s, %d clips available; taking %d)" % (tag, ds, lic, len(clips), len(picks)))
        got = []
        for i, rel in enumerate(picks):
            name = "%s_%02d_%s" % (tag, i, os.path.basename(rel))
            path = os.path.join(DEST, name)
            try:
                sz = fetch(HF + ds + "/resolve/main/" + rel, path)
                got.append({"file": name, "source": rel, "bytes": sz, "dataset": ds, "license": lic})
                print("   ok %-52s %6.1f MB" % (name, sz / 1048576))
            except Exception as ex:
                print("   FAILED %-50s %s %s" % (name, type(ex).__name__, str(ex)[:80]))
        manifest[tag] = {"dataset": ds, "license": lic, "clips": got}
    path = os.path.join(DEST, "MANIFEST.json")
    json.dump(manifest, open(path, "w"), indent=1)
    total = sum(c["bytes"] for t in manifest.values() for c in t["clips"])
    print("\n%d clips, %.1f MB total -> %s" % (sum(len(t["clips"]) for t in manifest.values()), total / 1048576, DEST))
    print("manifest:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
