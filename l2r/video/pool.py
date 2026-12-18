"""A training pool for the frame tree: clips that are in no benchmark, cut into the same segments and frames as the benchmark videos.

    python -m l2r.video.pool --zip /path/OpenVidHD_part_10.zip --n 4000 [--name openvid] [--workers 8]
        -> <work>/video/<name>/frames/<clip>/..., <work>/video/<name>/items.json   (only frames are kept, never the clips)
    python -m l2r.video.pool --selftest

Containment: a clip is dropped when its name starts with the id of a video of any benchmark (the clips of OpenVid that come from
YouTube are named `<youtube id>_<n>_<a>to<b>.mp4`). The number dropped is logged.
"""
from __future__ import annotations

import argparse
import os
import random
import tempfile
import zipfile
from pathlib import Path

from l2r.common import save_json, setup_run, work
from l2r.video import benchmarks, frames


def benchmark_ids() -> set[str]:
    ids = set()
    for b in benchmarks.BENCHMARKS:
        try:
            for it in benchmarks.load(b):
                ids.add(str(it.get("video_id") or "")); ids.add(Path(it["video"]).stem.replace("_video", ""))
        except Exception:                                         # noqa: BLE001  (a benchmark that is not on disk)
            pass
    return {i for i in ids if len(i) >= 6}


def contained(name: str, ids: set[str]) -> bool:
    stem = Path(name).stem
    return stem[:11] in ids or any(stem.startswith(i) for i in ids)


def one(job) -> tuple[str, str]:
    zpath, member, out, s, tmp = job
    f = Path(tmp) / Path(member).name
    try:
        with zipfile.ZipFile(zpath) as z, z.open(member) as src, open(f, "wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
        return frames.extract((str(f), out, s))
    except Exception as e:                                        # noqa: BLE001
        return member, repr(e)[:200]
    finally:
        f.unlink(missing_ok=True)


def run(zpath: str, n: int, name: str, workers: int, log, seed: int = 0):
    from multiprocessing import Pool
    with zipfile.ZipFile(zpath) as z:
        members = sorted(m for m in z.namelist() if m.lower().endswith(".mp4"))
    ids = benchmark_ids(); keep = [m for m in members if not contained(m, ids)]
    log.info("%s: %d clips, %d dropped as videos of a benchmark (%d benchmark ids)", Path(zpath).name, len(members), len(members) - len(keep), len(ids))
    random.Random(seed).shuffle(keep); keep = keep[:n]; s = frames.settings(); tmp = os.environ.get("SLURM_TMPDIR") or tempfile.mkdtemp()
    todo = [m for m in keep if frames.manifest(name, f"pool/{Path(m).name}") is None]
    jobs = [(zpath, m, str(frames.frames_dir(name, f"pool/{Path(m).name}")), s, tmp) for m in todo]
    log.info("%d clips chosen, %d to decode, settings %s", len(keep), len(jobs), s); bad = 0
    with Pool(workers) as pool:
        for k, (p, err) in enumerate(pool.imap_unordered(one, jobs)):
            bad += bool(err)
            if k % 200 == 0:
                log.info("  %d/%d  failed %d  %s", k + 1, len(jobs), bad, err)
    items = [{"id": Path(m).stem, "video": f"pool/{Path(m).name}", "group": "pool", "category": "", "question": "", "source": Path(zpath).name}
             for m in keep if frames.manifest(name, f"pool/{Path(m).name}")]
    ms = [frames.manifest(name, it["video"]) for it in items]
    save_json(items, work("video", name, "items.json"), indent=None)
    log.info("pool %s: %d clips with frames (%d failed), %d segments, mean duration %.1f s", name, len(items), bad, sum(len(m["segments"]) for m in ms),
             sum(m["duration"] for m in ms) / max(1, len(ms)))


def selftest():
    ids = {"abcdefghijk", "do_0001x"}
    assert contained("abcdefghijk_3_0to120.mp4", ids) and contained("do_0001x_video.mp4", ids) and not contained("celebv_zzzzzzzzzzz_1.mp4", ids)
    print("pool self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip"); ap.add_argument("--n", type=int, default=4000); ap.add_argument("--name", default="openvid", choices=benchmarks.POOLS)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    _, log = setup_run(f"video_pool_{a.name}")
    run(a.zip, a.n, a.name, a.workers, log)


if __name__ == "__main__":
    main()
