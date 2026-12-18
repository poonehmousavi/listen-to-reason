"""Detected objects with positions for every frame of a video: the part of the frame tree that comes from an image
encoder with a detection head (Florence-2), not from a language model.

    python -m l2r.video.detect --benchmark dailyomni [--shard k/n] [--dev-only]
        -> <work>/video/<benchmark>/detect[.kofn].jsonl   {"image": "<video>@<segment>@<k>", "t": seconds, "od": [...], "regions": [...]}
    python -m l2r.video.detect --selftest

Per frame the encoder gives (a) object labels with boxes and (b) short region phrases with boxes. A box becomes nodes:
side (left / centre / right), height (top / middle / bottom) and size (small / medium / large), as seen by the viewer.
`lines(benchmark, video)` renders them over time for the reader; consecutive frames with the same text are one line.
"""
from __future__ import annotations

import argparse
from collections import Counter

from l2r.common import read_jsonl, setup_run
from l2r.video import benchmarks, frames
from l2r.vision import annotator as A

MODEL = "florence-community/Florence-2-large"
PART = "video"
TASKS = (("od", "<OD>"), ("regions", "<DENSE_REGION_CAPTION>"), ("ocr", "<OCR>"))     # the last one: the text written in the frame
MAX_REGIONS = 6
NUM = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def position(box, w: float, h: float) -> dict:
    """A box (x0, y0, x1, y1) in pixels -> side, height, size of the picture it fills."""
    x0, y0, x1, y1 = box; cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h; area = max(0.0, x1 - x0) * max(0.0, y1 - y0) / (w * h)
    return {"side": "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre", "height": "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle",
            "size": "small" if area < 0.05 else "medium" if area < 0.25 else "large", "cx": round(cx, 3), "cy": round(cy, 3), "area": round(area, 3)}


def frame_units(benchmark: str, videos: list[str]) -> dict[str, dict]:
    """{"video@segment@k": {"path", "t"}}: every frame of the tree, with its time in the video."""
    out = {}
    for v in videos:
        m = frames.manifest(benchmark, v)
        for g in (m or {}).get("segments", []):
            n = len(g["frames"])
            for k, f in enumerate(g["frames"]):
                out[f"{v}@{g['i']}@{k}"] = {"path": f, "t": round(g["t0"] + (k + 0.5) * (g["t1"] - g["t0"]) / n, 2)}
    return out


def count_word(n: int) -> str:
    return NUM[n] if n < len(NUM) else "more than ten"


def frame_text(r: dict) -> str:
    """`detected: person x2, car; regions: man in black jacket [centre, middle; large]; white car [left, bottom; medium]`."""
    c = Counter(o["label"].lower() for o in r.get("od", []))
    det = ", ".join(f"{k} ({count_word(n)})" for k, n in c.most_common(8))
    seen, reg = set(), []
    for o in sorted(r.get("regions", []), key=lambda o: -o["area"]):
        name = " ".join(o["label"].lower().split())[:60]
        if name and (name, o["side"], o["height"]) not in seen:
            seen.add((name, o["side"], o["height"])); reg.append(f"{name} [{o['side']}, {o['height']}; {o['size']}]")
    return "; ".join(x for x in (f"counts: {det}" if det else "", "; ".join(reg[:MAX_REGIONS])) if x)


def lines(rows: list[dict]) -> list[str]:
    """The frames of one video in time order -> `[0:02] text`, runs of the same text as `[0:02-0:07] text`."""
    from l2r.video.context import stamp
    runs = []
    for r in sorted(rows, key=lambda r: r["t"]):
        t = frame_text(r)
        if runs and runs[-1][2] == t:
            runs[-1][1] = r["t"]
        elif t:
            runs.append([r["t"], r["t"], t])
    return [f"[{stamp(a)}] {t}" if a == b else f"[{stamp(a)}-{stamp(b)}] {t}" for a, b, t in runs]


def by_video(benchmark: str) -> dict[str, list[dict]]:
    out = {}
    for r in A.by_image(benchmark, "detect", PART).values():
        out.setdefault(r["image"].rsplit("@", 2)[0], []).append(r)
    return out


def complete(benchmark: str, video: str, rows: list[dict]) -> bool:
    return len(rows) >= len(frame_units(benchmark, [video]))


class Detector:
    def __init__(self, log):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        self.torch = torch; self.proc = AutoProcessor.from_pretrained(MODEL)
        self.m = Florence2ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
        log.info("detector: %s on %s", MODEL, torch.cuda.get_device_name(0))

    def __call__(self, paths: list[str]) -> list[dict]:
        from PIL import Image
        imgs = [Image.open(p).convert("RGB") for p in paths]; out = [{} for _ in imgs]
        for key, task in TASKS:
            x = self.proc(text=[task] * len(imgs), images=imgs, return_tensors="pt", padding=True).to("cuda", self.torch.float16)
            with self.torch.no_grad():
                ids = self.m.generate(**x, max_new_tokens=384, num_beams=3, do_sample=False)
            for o, raw, im in zip(out, self.proc.batch_decode(ids, skip_special_tokens=False), imgs):
                d = self.proc.post_process_generation(raw, task=task, image_size=im.size)[task]
                if key == "ocr":
                    o[key] = " ".join(str(d).split())[:300]
                    continue
                o[key] = [{"label": str(l), "box": [round(float(v), 1) for v in b], **position(b, *im.size)} for l, b in zip(d.get("labels", []), d.get("bboxes", [])) if str(l).strip()]
        return out


def run(benchmark: str, log, groups=None, shard: str = "", dev_only: bool = False, batch: int = 16):
    import json
    import time
    items = benchmarks.load(benchmark, groups); dev = set(benchmarks.dev_ids(benchmark, benchmarks.load(benchmark)))
    videos = A.take(A.dev_first(list(dict.fromkeys(it["video"] for it in items)), items, dev, "video"), shard)
    if dev_only:
        videos = [v for v in videos if v in {it["video"] for it in items if it["id"] in dev}]
    units = frame_units(benchmark, videos); done = set(A.by_image(benchmark, "detect", PART)); todo = [k for k in units if k not in done]
    log.info("%s: %d videos, %d frames, %d to do", benchmark, len(videos), len(units), len(todo))
    if not todo:
        return
    det = Detector(log); out = A.path(benchmark, "detect", PART, shard); t0 = time.time()
    with open(out, "a") as fh:
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            try:
                res = det([str(units[k]["path"]) for k in part])
            except Exception as e:                                # one bad frame: the batch one by one
                log.info("batch failed (%s); one by one", repr(e)[:120]); res = []
                for k in part:
                    try:
                        res += det([str(units[k]["path"])])
                    except Exception:
                        res.append({"od": [], "regions": []})
            for k, r in zip(part, res):
                fh.write(json.dumps({"image": k, "t": units[k]["t"], **r}) + "\n")
            fh.flush()
            if (i // batch) % 25 == 0:
                log.info("  %d / %d frames  %.2f s per frame  %s", i + len(part), len(todo), (time.time() - t0) / (i + len(part)), frame_text({"t": 0, **res[0]})[:160])
    log.info("detect done -> %s", out)


def selftest():
    p = position([0, 0, 100, 100], 400, 300); assert (p["side"], p["height"], p["size"]) == ("left", "top", "medium"), p
    p = position([150, 100, 250, 200], 400, 300); assert (p["side"], p["height"]) == ("centre", "middle")
    p = position([390, 290, 400, 300], 400, 300); assert (p["side"], p["height"], p["size"]) == ("right", "bottom", "small")
    r = {"t": 2.0, "od": [{"label": "person"}, {"label": "Person"}, {"label": "car"}],
         "regions": [{"label": "man in red", "side": "left", "height": "middle", "size": "large", "area": 0.4}, {"label": "white car", "side": "right", "height": "bottom", "size": "small", "area": 0.02}]}
    assert frame_text(r) == "counts: person (two), car (one); man in red [left, middle; large]; white car [right, bottom; small]", frame_text(r)
    assert lines([r, {**r, "t": 4.5}, {"t": 7.0, "od": [], "regions": []}]) == ["[0:02-0:04] " + frame_text(r)], lines([r, {**r, "t": 4.5}])
    print("detect self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--benchmark", choices=benchmarks.BENCHMARKS); ap.add_argument("--groups", default="")
    ap.add_argument("--shard", default=""); ap.add_argument("--dev-only", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    _, log = setup_run(f"detect_{a.benchmark}")
    run(a.benchmark, log, a.groups.split(",") if a.groups else None, a.shard, a.dev_only)


if __name__ == "__main__":
    main()
