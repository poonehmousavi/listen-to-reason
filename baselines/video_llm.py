"""Video-LLM baseline on silent video: an omni model sees frames of the video and answers the same question.

    python -m baselines.video_llm --benchmark videomme [--groups short]            # Qwen2.5-Omni-7B, 32 frames
    python -m baselines.video_llm --benchmark videomme --sound                     # the same frames and the sound track
    -> <work>/results/vision_llm_<tag>[-sound]_<benchmark>.json

`--sound` needs python -m l2r.av.audio first; a video without a sound track is given frames only.

The model gets `--frames` frames spread evenly over the frames that l2r.video.frames kept (the frames the template
was filled from), in order, and no sound. Only the items of annotated videos are run, so every row has the same items.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from baselines.audio_llm import ASK, AudioLLM, extract_letter, score
from l2r.common import save_json, setup_run, work
from l2r.video import annotator as VA, benchmarks, frames
from l2r.video.reason import SYSTEM
from l2r.vision import annotator


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS); ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    ap.add_argument("--groups", default=""); ap.add_argument("--frames", type=int, default=32); ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--sound", action="store_true", help="also give the sound track (the first --max-sec seconds)"); ap.add_argument("--max-sec", type=float, default=180.0)
    ap.add_argument("--all", action="store_true", help="every item with frames, not only those of annotated videos")
    a = ap.parse_args()
    tag = Path(a.model).name.lower() + ("-sound" if a.sound else "")
    _, log = setup_run(f"video_llm_{tag}_{a.benchmark}")
    done = set(VA.oracle(a.benchmark)) if not a.all else None
    items = [it for it in benchmarks.load(a.benchmark, a.groups.split(",") if a.groups else None)
             if frames.manifest(a.benchmark, it["video"]) and (done is None or it["video"] in done)]
    dev = set(benchmarks.dev_ids(a.benchmark, items))
    log.info("%d items of %d videos", len(items), len({it["video"] for it in items}))
    llm = AudioLLM(a.model, max_sec=a.max_sec); n_sound = 0; llm.proc.tokenizer.padding_side = "left"; preds, raws = [], []
    for i in range(0, len(items), a.batch):
        part = items[i:i + a.batch]
        fr = [VA.spread([f for g in frames.manifest(a.benchmark, it["video"])["segments"] for f in g["frames"]], a.frames) for it in part]
        text = "These are frames of a video, in order.\n{}\n{}\n\n" + ASK
        convs = [annotator.conversation(f, text.format(it["question"], it["choices_str"]), SYSTEM, VA.MAX_PIXELS) for f, it in zip(fr, part)]
        if a.sound:
            from l2r.av.audio import wav_path
            text = "These are frames of a video, in order, and its sound.\n{}\n{}\n\n" + ASK
            convs = [annotator.conversation(f, text.format(it["question"], it["choices_str"]), SYSTEM, VA.MAX_PIXELS) for f, it in zip(fr, part)]
            for c, it in zip(convs, part):
                w = wav_path(a.benchmark, it["video"])
                if w.exists():
                    c[1]["content"].insert(len(c[1]["content"]) - 1, {"type": "audio", "audio": llm._clip(str(w))}); n_sound += 1
        raw = annotator.generate(llm.proc, llm.m, convs, 32, return_audio=False)
        raws += raw; preds += [extract_letter(r, it["options_norm"]) for r, it in zip(raw, part)]
        if (i // a.batch) % 50 == 0:
            log.info("  %d / %d  %r", i + len(part), len(items), raw[0][:60])
    res = score(items, preds)
    test = [p == it["gold"] for p, it in zip(preds, items) if it["id"] not in dev]
    res.update(test=round(float(np.mean(test)), 4) if test else None, n_test=len(test))
    save_json({"model": a.model, "benchmark": a.benchmark, "sees": f"video ({a.frames} frames, " + (f"sound for {n_sound} of {len(items)} items)" if a.sound else "no sound)"), **res,
               "predictions": [{"id": it["id"], "pred": p, "gold": it["gold"], "raw": r} for it, p, r in zip(items, preds, raws)]},
              work("results", f"vision_llm_{tag}_{a.benchmark}.json"))
    log.info("%s on %s: accuracy %.3f, TEST %s (n=%d, parsed %.3f)", tag, a.benchmark, res["accuracy"], res["test"], res["n"], res["parsed"])


if __name__ == "__main__":
    main()
