"""Video benchmarks, in the item shape of l2r/benchmarks.py with `video` in place of `audio`.

    videomme   Video-MME, 2,700 multiple-choice items on 900 videos (short, medium, long)     data/Video-MME/
               hub/videomme/test-*.parquet (lmms-lab/Video-MME), videos/<videoID>.mp4, subtitles/<videoID>.srt
    dailyomni  Daily-Omni, 1,197 multiple-choice items on 684 videos of 30 or 60 s; the questions need sound and picture     data/Daily-Omni/
               hub/qa.json (liarliar/Daily-Omni), videos/Videos/<video_id>/<video_id>_video.mp4

    python -m l2r.video.benchmarks videomme           # load, report, and write the development ids if they are missing
"""
from __future__ import annotations

import random
import re
from collections import Counter

from l2r.benchmarks import LETTERS, _item, _norm
from l2r.common import data, load_json, resolve, save_json

BENCHMARKS = ("videomme", "dailyomni", "worldsense")
POOLS = ("openvid",)                  # training pools of the frame tree (l2r.video.pool): clips without questions, never a benchmark
DEV_VIDEOS = 100                       # per duration group
_OPT = re.compile(r"^\s*([A-H])[\.\)]\s*(.*)$", re.S)


def split_options(options) -> dict:
    """["A. Apples.", "B. Candles."] -> {a: "Apples.", b: "Candles."} ({} when a letter is missing or out of order)."""
    m = [_OPT.match(str(o)) for o in options]
    if not all(m) or "".join(x.group(1) for x in m) != LETTERS[:len(m)].upper():
        return {}
    return {x.group(1).lower(): x.group(2).strip() for x in m}


def load_videomme(groups=None) -> list[dict]:
    """The items whose video file is on disk. `group` is the duration (short, medium, long)."""
    import pandas as pd
    df = pd.read_parquet(sorted(data("Video-MME", "hub", "videomme").glob("*.parquet"))[0])
    have = {p.stem: p.name for p in data("Video-MME", "videos").glob("*.*")}
    items = []
    for r in df.itertuples(index=False):
        opts = split_options(list(r.options)); gold = str(r.answer).strip().lower()
        if r.videoID not in have or gold not in opts or (groups and r.duration not in groups):
            continue
        items.append(_item(r.question_id, "", r.duration, r.question, opts, gold, _norm, r.task_type, r.domain,
                           video=f"Video-MME/videos/{have[r.videoID]}", video_id=r.videoID))
    return items


def load_dailyomni(groups=None) -> list[dict]:
    """The items whose video file is on disk. `group` is the length of the video (30s, 60s); `category` is the question type."""
    items = []
    for k, r in enumerate(load_json(data("Daily-Omni", "hub", "qa.json"))):
        vid = r["video_id"]; rel = f"Daily-Omni/videos/Videos/{vid}/{vid}_video.mp4"
        opts = split_options(r["Choice"]); gold = str(r["Answer"]).strip().lower()
        if gold not in opts or (groups and r["video_duration"] not in groups) or not data(rel).exists():
            continue
        items.append(_item(f"do_{k:04d}", "", r["video_duration"], r["Question"], opts, gold, _norm, r["Type"], r.get("content_parent_category", ""),
                           video=rel, video_id=vid))
    return items


def load_worldsense(groups=None) -> list[dict]:
    """WorldSense (honglyhly/WorldSense): 3,172 items on 1,662 videos with sound; data/WorldSense/hub/worldsense_qa.json,
    videos/<video_id>.mp4, subtitles/<video_id>.srt. `group` is the length (<1min, 1-2min, ...); `category` is the task type."""
    items = []
    for vid, v in load_json(data("WorldSense", "hub", "worldsense_qa.json")).items():
        rel = f"WorldSense/videos/{vid}.mp4"
        if (groups and v["duration"] not in groups) or not data(rel).exists():
            continue
        for k in sorted(t for t in v if t.startswith("task")):
            t = v[k]; opts = split_options(t["candidates"]); gold = str(t["answer"]).strip().lower()
            if gold in opts:
                items.append(_item(f"{vid}_{k}", "", v["duration"], t["question"], opts, gold, _norm, t["task_type"], t.get("task_domain", ""),
                                   video=rel, video_id=vid, audio_class=v.get("audio_class", [])))
    return items


def load_pool(name: str) -> list[dict]:
    from l2r.common import work
    return load_json(work("video", name, "items.json"))


def load(name: str, groups=None) -> list[dict]:
    if name in POOLS:
        return load_pool(name)
    assert name in BENCHMARKS, f"unknown benchmark {name!r} (known: {BENCHMARKS})"
    items = {"videomme": load_videomme, "dailyomni": load_dailyomni, "worldsense": load_worldsense}[name](groups)
    assert items, f"no item of {name} found under {data()}"
    return items


def dev_ids(name: str, items: list[dict], seed: int = 0) -> list[str]:
    """The development items (assets/dev_items/<name>.json): every item of 100 videos per duration, drawn once."""
    if name in POOLS:
        return []
    f = resolve(f"assets/dev_items/{name}.json")
    if not f.exists():
        ids = []
        for g in sorted({it["group"] for it in items}):
            vids = sorted({it["video"] for it in items if it["group"] == g}); random.Random(f"{seed}:{g}").shuffle(vids)
            keep = set(vids[:DEV_VIDEOS]); ids += [it["id"] for it in items if it["video"] in keep]
        save_json(sorted(ids), f, indent=None)
    return load_json(f)


def selftest():
    assert split_options(["A. Apples.", "B. 3.5 m", "C. (x)"]) == {"a": "Apples.", "b": "3.5 m", "c": "(x)"}
    assert split_options(["A. x", "C. y"]) == {} and split_options(["x", "y"]) == {}


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or BENCHMARKS:
        its = load(name); dev = dev_ids(name, its)
        print(f"{name}: {len(its)} items, {len({i['video'] for i in its})} videos, {len(dev)} development items, groups {dict(Counter(i['group'] for i in its))}, "
              f"gold {dict(Counter(i['gold'] for i in its))}, options {dict(Counter(len(i['choices']) for i in its))}")
        print("example:", {k: its[0][k] for k in ("id", "video", "question", "choices_str", "gold", "category", "sub_category")})
