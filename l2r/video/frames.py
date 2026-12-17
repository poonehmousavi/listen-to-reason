"""Frames of a video, in segments: the visual counterpart of the audio chunk grid.

    python -m l2r.video.frames --benchmark videomme [--groups short] [--limit 20] [--workers 8]
        -> <work>/video/<benchmark>/frames/<video stem>/<segment>_<k>.jpg and manifest.json

A video is cut into segments of `segment_sec` seconds; each segment keeps `frames_per_segment` frames, evenly spaced.
A video with more than `max_segments` segments keeps that many, evenly spread over its length (the others are not
seen by anything downstream). Frames are resized so that their longer side is `frame_side` pixels.

    manifest.json   {"duration": seconds, "n_segments": all segments, "segments": [{"i", "t0", "t1", "frames": [paths]}]}
"""
from __future__ import annotations

import os

import argparse
from pathlib import Path

from l2r.common import data, load_json, save_json, setup_run, work
from l2r.dataset.schema import load_schema

SCHEMA = os.environ.get("L2R_VIDEO_SCHEMA", "configs/tree_schema_video.yaml")      # another grid: its own schema file and work folder


def settings() -> dict:
    s = load_schema(SCHEMA)
    return {k: s[k] for k in ("segment_sec", "frames_per_segment", "max_segments", "frame_side")}


def frames_dir(benchmark: str, video: str) -> Path:
    return work("video", benchmark, "frames", Path(video).stem, "manifest.json").parent


def manifest(benchmark: str, video: str) -> dict | None:
    f = frames_dir(benchmark, video) / "manifest.json"
    return load_json(f) if f.exists() else None


def grid(duration: float, seg: float, k: int, max_segments: int) -> tuple[int, list[dict]]:
    """-> (number of segments of the video, the kept segments with the times of their frames)."""
    n = max(1, int(duration // seg) + (duration % seg >= seg / 2))
    keep = range(n) if n <= max_segments else sorted({round(j * (n - 1) / (max_segments - 1)) for j in range(max_segments)})
    out = []
    for i in keep:
        t0, t1 = i * seg, min(duration, (i + 1) * seg) if i < n - 1 else max(duration, i * seg + 1e-3)
        out.append({"i": i, "t0": round(t0, 2), "t1": round(t1, 2), "times": [round(t0 + (t1 - t0) * (j + 0.5) / k, 2) for j in range(k)]})
    return n, out


def extract(job) -> tuple[str, str]:
    """Decode the frames of one video (PyAV: seek to the key frame before each time, decode forward to it)."""
    path, out, s = job
    import av
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    try:
        with av.open(str(path)) as c:
            st = c.streams.video[0]; st.thread_type = "AUTO"
            dur = float(c.duration / 1e6) if c.duration else float(st.duration * st.time_base)
            n, segs = grid(dur, s["segment_sec"], s["frames_per_segment"], s["max_segments"])
            for g in segs:
                g["frames"] = []
                for j, t in enumerate(g.pop("times")):
                    f = out / f"{g['i']:04d}_{j}.jpg"
                    if not f.exists():
                        c.seek(int(max(0.0, t) / st.time_base), stream=st, backward=True, any_frame=False)
                        img = None
                        for fr in c.decode(st):
                            img = fr
                            if fr.time is not None and fr.time >= t - 1e-3:
                                break
                        if img is None:
                            continue
                        im = img.to_image(); im.thumbnail((s["frame_side"], s["frame_side"])); im.convert("RGB").save(f, quality=90)
                    g["frames"].append(str(f))
            segs = [g for g in segs if g["frames"]]
        save_json({"duration": round(dur, 2), "n_segments": n, "segments": segs}, out / "manifest.json")
        return str(path), ""
    except Exception as e:                                        # noqa: BLE001
        return str(path), repr(e)[:200]


def selftest():
    n, g = grid(25.0, 10.0, 4, 48)
    assert n == 3 and [(x["t0"], x["t1"]) for x in g] == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)] and g[0]["times"] == [1.25, 3.75, 6.25, 8.75], (n, g)
    n, g = grid(3600.0, 10.0, 4, 48)
    assert n == 360 and len(g) == 48 and g[0]["i"] == 0 and g[-1]["i"] == 359
    assert grid(4.0, 10.0, 2, 48)[0] == 1 and grid(14.0, 10.0, 2, 48)[0] == 1 and grid(16.0, 10.0, 2, 48)[0] == 2


def main():
    from multiprocessing import Pool
    from l2r.video import benchmarks
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS); ap.add_argument("--groups", default="")
    ap.add_argument("--limit", type=int, default=0, help="the first N videos"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    _, log = setup_run(f"video_frames_{a.benchmark}")
    vids = list(dict.fromkeys(it["video"] for it in benchmarks.load(a.benchmark, a.groups.split(",") if a.groups else None)))[: a.limit or None]
    s = settings(); jobs = [(str(data(v)), str(frames_dir(a.benchmark, v)), s) for v in vids if manifest(a.benchmark, v) is None]
    log.info("%s: %d videos, %d to decode, settings %s", a.benchmark, len(vids), len(jobs), s)
    bad = 0
    with Pool(a.workers) as pool:
        for k, (p, err) in enumerate(pool.imap_unordered(extract, jobs)):
            bad += bool(err)
            if err:
                log.warning("failed %s: %s", p, err)
            if k % 50 == 0:
                log.info("  %d/%d", k + 1, len(jobs))
    ms = [manifest(a.benchmark, v) for v in vids]; ms = [m for m in ms if m]
    log.info("done: %d videos with frames (%d failed); segments kept per video: mean %.1f, max %d; mean duration %.0f s", len(ms), bad,
             sum(len(m["segments"]) for m in ms) / max(1, len(ms)), max([len(m["segments"]) for m in ms] or [0]), sum(m["duration"] for m in ms) / max(1, len(ms)))


if __name__ == "__main__":
    main()
