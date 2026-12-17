"""Vision-LLM baseline: an omni model sees the image and answers the same question with the same options and scoring.

    python -m baselines.vision_llm --benchmark mmstar                      # Qwen2.5-Omni-7B
    -> <work>/results/vision_llm_<tag>_<benchmark>.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from baselines.audio_llm import ASK, AudioLLM, extract_letter, score
from l2r.common import data, save_json, setup_run, work
from l2r.vision import annotator, benchmarks
from l2r.vision.reason import SYSTEM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS); ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--all", action="store_true", help="every item, not only those of annotated images")
    a = ap.parse_args()
    tag = Path(a.model).name.lower()
    _, log = setup_run(f"vision_llm_{tag}_{a.benchmark}")
    items = benchmarks.load(a.benchmark)                         # the items of annotated images, so that every row has the same items
    dev = set(benchmarks.dev_ids(a.benchmark, items))
    done = None if a.all else set(annotator.oracle(a.benchmark)) & set(annotator.captions(a.benchmark))
    items = [it for it in items if done is None or it["image"] in done]
    llm = AudioLLM(a.model); preds, raws = [], []
    for i in range(0, len(items), a.batch):
        part = items[i:i + a.batch]
        convs = [annotator.conversation(str(data(it["image"])), f"{it['question']}\n{it['choices_str']}\n\n{ASK}", SYSTEM) for it in part]
        raw = annotator.generate(llm.proc, llm.m, convs, 32, return_audio=False)
        raws += raw; preds += [extract_letter(r, it["options_norm"]) for r, it in zip(raw, part)]
        if (i // a.batch) % 25 == 0:
            log.info("  %d / %d", i + len(part), len(items))
    res = score(items, preds)
    test = [p == it["gold"] for p, it in zip(preds, items) if it["id"] not in dev]
    res.update(test=round(float(np.mean(test)), 4) if test else None, n_test=len(test))
    save_json({"model": a.model, "benchmark": a.benchmark, **res,
               "predictions": [{"id": it["id"], "pred": p, "gold": it["gold"], "raw": r} for it, p, r in zip(items, preds, raws)]},
              work("results", f"vision_llm_{tag}_{a.benchmark}.json"))
    log.info("%s on %s: accuracy %.3f, TEST %s (n=%d, parsed %.3f)", tag, a.benchmark, res["accuracy"], res["test"], res["n"], res["parsed"])


if __name__ == "__main__":
    main()
