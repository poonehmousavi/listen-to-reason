"""The learned question router of the frame tree: the question (never its options) picks nodes, frozen encoders fill them.

    python -m l2r.video.qroute --benchmark dailyomni [--groups short]
        -> <work>/video/<benchmark>/routed.jsonl, the file of l2r.video.routed, so the contexts and the reader run unchanged
    python -m l2r.video.qroute --selftest

No LLM looks at the frames. For one question:
    regions    the detector's region phrases of the video (l2r.video.detect) closest to the question in the text space of the frozen
               encoder: where in the picture and when they are seen
    tree       the leaves and event details of the learned tree (l2r.video.heads) that are close to the question AND to the frames:
               the node with the segment where it is seen best
    counts     the largest number of a thing in one frame, for the detector's labels that the question names
    text       the text read in the frames, when the question is close to it
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import numpy as np

from l2r.common import load_config, setup_run
from l2r.vision import annotator as A
from l2r.video import annotator as VA, benchmarks, frames, heads
from l2r.video.routed import KIND, render, stamp

MAX_REGION, MAX_TREE, MAX_COUNT = 3, 2, 1
WORD = re.compile(r"[a-z]+")


def third(t: float, dur: float) -> str:
    return "beginning" if t < dur / 3 else "end" if t > 2 * dur / 3 else "middle"


def span(ts: list[float]) -> str:
    a, b = min(ts), max(ts)
    return stamp(a) if b - a < 1 else f"{stamp(a)}-{stamp(b)}"


def clean_text(s: str) -> str:
    return " ".join(str(s or "").replace("<pad>", " ").split())


def regions(rows: list[dict]) -> dict[str, dict]:
    """The detector's frames of one video -> {phrase: {"t": [times], "side", "height"}} (the place of its largest box)."""
    out = {}
    for r in rows:
        for o in r.get("regions", []):
            p = " ".join(o["label"].lower().split())[:70]
            if len(p) > 3:
                e = out.setdefault(p, {"t": [], "side": o["side"], "height": o["height"], "area": o["area"]}); e["t"].append(r["t"])
                if o["area"] > e["area"]:
                    e.update(side=o["side"], height=o["height"], area=o["area"])
    return out


def counts(rows: list[dict], question: str) -> list[tuple[str, int]]:
    """(label, largest count in one frame) for the detector's labels that the question names (singular or plural)."""
    words = set(WORD.findall(question.lower())); words |= {w[:-1] for w in words if w.endswith("s")}; best = defaultdict(int)
    for r in rows:
        c = defaultdict(int)
        for o in r.get("od", []):
            c[o["label"].lower()] += 1
        for lab, n in c.items():
            if set(lab.split()) & words:
                best[lab] = max(best[lab], n)
    return sorted(best.items(), key=lambda x: -x[1])


def nodes(q: np.ndarray, question: str, rows: list[dict], R: dict, segs: list[tuple[float, np.ndarray]], dur: float, T: dict, tree: dict, O: dict) -> list[dict]:
    """q: the question in the encoder's text space; R/T/O: text vectors of the region phrases, the tree's texts, the texts read."""
    out = []
    reg = regions(rows); cand = [p for p in reg if p in R]
    if cand:
        s = np.stack([R[p] for p in cand]) @ q
        for j in np.argsort(-s)[:MAX_REGION]:
            e = reg[cand[j]]
            out.append({"about": cand[j], "attribute": "position in the picture", "when": third(float(np.mean(e["t"])), dur),
                        "value": f"{e['side']}, {e['height']} of the picture; seen at {span(e['t'])}"})
    if segs:
        S = np.stack([x for _, x in segs]); picks = []
        for attr, texts in tree.items():
            texts = [t for t in texts if t in T]
            if texts:
                M = np.stack([T[t].astype(np.float32) for t in texts]); rel = M @ q; top = np.argsort(-rel)[:20]; sup = (M[top] @ S.T)
                k = int(np.argmax(sup.max(1) + 0.5 * rel[top])); picks.append((float(sup[k].max() + 0.5 * rel[top][k]), attr, texts[top[k]], segs[int(sup[k].argmax())][0]))
        for _, attr, text, t in sorted(picks, reverse=True)[:MAX_TREE]:
            out.append({"about": "the video", "attribute": attr, "when": third(t, dur), "value": f"{text} (around {stamp(t)})"})
    for lab, n in counts(rows, question)[:MAX_COUNT]:
        from l2r.video.detect import count_word
        out.append({"about": lab, "attribute": "count", "when": "whole video", "value": f"at most {count_word(n)} in one frame"})
    read = {clean_text(r.get("ocr")): r["t"] for r in rows if len(clean_text(r.get("ocr"))) > 3}; cand = [t for t in read if t in O]
    if cand:
        s = np.stack([O[t] for t in cand]) @ q; j = int(np.argmax(s))
        out.append({"about": "text in the frames", "attribute": "on-screen text", "when": third(read[cand[j]], dur), "value": cand[j][:78]})
    return out[:6]


def run(benchmark: str, log, groups=None):
    import torch
    from l2r.video import detect
    ck = torch.load(heads.model_path(), weights_only=False); voc = ck["voc"]; F = heads.features(benchmark, log, groups); det = detect.by_video(benchmark)
    items = benchmarks.load(benchmark, groups); enc = heads.Encoder(log)
    tree = {"action": sorted({x for v in voc["detail"].values() for x in v}),
            "setting or place": sorted({x for k, v in voc["leaves"].items() if k.startswith("setting|") for x in v}),
            "other": sorted({x for k, v in voc["leaves"].items() if not k.startswith("setting|") for x in v})}
    T = {k: v.astype(np.float32) for k, v in ck["text"].items()}
    qs = sorted({it["question"] for it in items}); Q = dict(zip(qs, enc.texts(qs)))
    phrases = sorted({p for rows in det.values() for p in regions(rows)}); R = dict(zip(phrases, enc.texts(phrases)))
    texts = sorted({clean_text(r.get("ocr")) for rows in det.values() for r in rows} - {""}); O = dict(zip(texts, enc.texts(texts)))
    log.info("%s: %d items, %d questions, %d region phrases, %d texts read, tree texts %s", benchmark, len(items), len(qs), len(phrases), len(texts),
             {k: len(v) for k, v in tree.items()})
    n = 0
    with open(A.path(benchmark, KIND, VA.PART), "w") as fh:
        for it in items:
            m = frames.manifest(benchmark, it["video"])
            if not m or not m["segments"]:
                continue
            segs = [((g["t0"] + g["t1"]) / 2, F[f"{it['video']}@{g['i']}"].mean(0)) for g in m["segments"] if f"{it['video']}@{g['i']}" in F]
            ns = nodes(Q[it["question"]], it["question"], det.get(it["video"], []), R, segs, m["duration"], T, tree, O)
            if ns:
                fh.write(json.dumps({"image": str(it["id"]), "raw": json.dumps({"nodes": ns})}, ensure_ascii=False) + "\n"); n += 1
                if n <= 3:
                    log.info("Q: %s\n   -> %s", it["question"][:200], render(ns))
    log.info("%s: routed nodes for %d of %d items", benchmark, n, len(items))


def selftest():
    rows = [{"t": 1.0, "od": [{"label": "dog"}, {"label": "dog"}, {"label": "person"}], "ocr": "SALE 50%<pad>",
             "regions": [{"label": "Brown dog", "side": "left", "height": "bottom", "area": 0.2}]},
            {"t": 8.0, "od": [{"label": "dog"}], "ocr": "", "regions": [{"label": "brown dog", "side": "right", "height": "middle", "area": 0.4}]}]
    reg = regions(rows); assert list(reg) == ["brown dog"] and reg["brown dog"]["side"] == "right" and reg["brown dog"]["t"] == [1.0, 8.0]
    assert counts(rows, "How many dogs are there?") == [("dog", 2)] and counts(rows, "What colour is the car?") == []
    assert third(1, 30) == "beginning" and third(15, 30) == "middle" and third(29, 30) == "end" and span([1.0, 8.0]) == "0:01-0:08"
    e = lambda *v: np.array(v, np.float32)
    ns = nodes(e(1, 0), "How many dogs are there?", rows, {"brown dog": e(1, 0)}, [(2.5, e(0, 1)), (7.5, e(1, 0))], 10.0,
               {"runs on grass": e(1, 0), "kitchen": e(0, 1)}, {"action": ["runs on grass"], "setting or place": ["kitchen"]}, {"SALE 50%": e(0.5, 0)})
    assert [n["attribute"] for n in ns] == ["position in the picture", "action", "setting or place", "count", "on-screen text"], ns
    assert ns[1]["value"] == "runs on grass (around 0:07)" and ns[3]["value"] == "at most two in one frame" and ns[4]["value"] == "SALE 50%"
    print("question router self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", choices=benchmarks.BENCHMARKS); ap.add_argument("--groups", default=""); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    cfg = load_config(); _, log = setup_run(f"video_qroute_{a.benchmark}", cfg)
    run(a.benchmark, log, a.groups.split(",") if a.groups else None)


if __name__ == "__main__":
    main()
