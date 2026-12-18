"""Question-routed traversal of the frame tree: the question (never its options or the answer) picks the nodes, the vision
model fills only those from the frames of the video.

    python -m l2r.video.routed --benchmark dailyomni [--shard 1/2] [--dev-only]
        -> <work>/video/<benchmark>/routed[.<k>of<n>].jsonl   {"image": item id, "raw": the model's answer}
    python -m l2r.video.routed --selftest

A node is {"about": who or what, "attribute": one of the schema's list, "when": part of the video, "value": what the frames show}.
The frame tree made without the question stays as it is; these nodes are added after it in the context (`render`).
"""
from __future__ import annotations

import argparse
import json
import os
import time

from l2r.common import load_config, read_jsonl, setup_run
from l2r.vision import annotator as A, schema as V
from l2r.video import annotator as VA, benchmarks, frames

TAG = os.environ.get("L2R_ROUTED_TAG", "")                                   # another setting of the traversal: its own files and context names
KIND = "routed" + TAG
TIMED = os.environ.get("L2R_ROUTED_STYLE", "") == "timed"                   # frames carry their time; nodes carry a time range; a complete-list node
LIST = "complete list of what is shown"
MAX_NEW = 420


def prompt_timed(schema: dict, question: str) -> str:
    r = schema["routed"]
    return ("These are frames from one video, in order, spread over its whole length; before each frame is its time in the video. Someone "
            f'will be asked this question about the video: "{" ".join(question.split())}"\nDo NOT answer the question. Instead, look at the '
            f'frames and fill the facts the question depends on. Answer with one JSON object only, no other text, with one field "nodes": a list of '
            f'at most {r["max"]} entries, the most relevant first: {{"about": "the person, thing or moment the fact is about, 1-5 plain words", '
            f'"attribute": one of {" | ".join(r["attributes"] + [LIST])}, "when": "the time or time range the fact holds, like 0:05 or 0:10-0:25, '
            'or whole video", "value": "what the frames show, 1-8 plain words"}. When the question asks which thing is NOT shown, how many '
            f'different things appear, or in what order things happen, first add one "{LIST}" node whose value lists every such activity, '
            'object or event that appears, in order of time, separated by commas (up to 30 words). Copy the listed attribute values verbatim. '
            'Describe only what is visible in the frames; when the frames do not show it, write the value "not visible". ' + V.ONE_LINE)


def prompt(schema: dict, question: str) -> str:
    if TIMED:
        return prompt_timed(schema, question)
    r = schema["routed"]
    return ("These are frames from one video, in order, spread over its whole length. Someone will be asked this question about the video: "
            f'"{" ".join(question.split())}"\nDo NOT answer the question. Instead, look at the frames and fill the facts the question '
            f'depends on. Answer with one JSON object only, no other text, with one field "nodes": a list of at most {r["max"]} entries, the '
            'most relevant first: {"about": "the person, thing or moment the fact is about, 1-5 plain words", "attribute": one of '
            f'{" | ".join(r["attributes"])}, "when": one of {" | ".join(r["when"])}, "value": "what the frames show, 1-8 plain words"}}. '
            'Copy the listed values verbatim. Describe only what is visible in the frames; when the frames do not show it, write the value '
            '"not visible". ' + V.ONE_LINE)


def validate(schema: dict, d: dict | None) -> list[dict] | None:
    if not isinstance(d, dict) or not isinstance(d.get("nodes"), list):
        return None
    r = schema["routed"]; attrs = {x.lower() for x in r["attributes"]} | ({LIST} if TIMED else set()); whens = {x.lower() for x in r["when"]}; out = []
    for e in d["nodes"][: r["max"] + TIMED]:
        if isinstance(e, dict) and VA._words(e.get("about"), 50) and VA._words(e.get("value"), 80):
            a, w = str(e.get("attribute") or "").strip().lower(), str(e.get("when") or "").strip().lower()
            ok_when = w in whens or (TIMED and len(w) <= 12 and any(c.isdigit() for c in w))
            out.append({"about": VA._words(e["about"], 50).lower(), "attribute": a if a in attrs else "other", "when": w if ok_when else "whole video",
                        "value": VA._words(e["value"], 220 if a == LIST else 80)})
    return out


def parse(schema: dict, raw: str):
    return validate(schema, V.parse_json(raw))


def stamp(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def timed_conversation(frames: list[str], text: str, times: list[float]) -> list[dict]:
    """The frames in order, each after its time `[m:ss]`, then the prompt."""
    content = []
    for f, t in zip(frames, times):
        content += [{"type": "text", "text": f"[{stamp(t)}]"}, {"type": "image", "image": f, "max_pixels": VA.MAX_PIXELS}]
    return [{"role": "system", "content": [{"type": "text", "text": A.SYSTEM}]}, {"role": "user", "content": content + [{"type": "text", "text": text}]}]


def render(nodes: list[dict]) -> str:
    """`man in red -> action (middle): slicing onions; ...`"""
    return "; ".join(f"{n['about']} -> {n['attribute']}" + ("" if n["when"] == "whole video" else f" ({n['when']})") + f": {n['value']}" for n in nodes or [])


def by_item(benchmark: str) -> dict[str, list[dict]]:
    schema = VA.load_schema(); out = {}
    for k, r in A.by_image(benchmark, KIND, VA.PART).items():
        n = parse(schema, r["raw"])
        if n is not None:
            out[str(k)] = n
    return out


def run(benchmark: str, cfg, log, groups=None, shard="", dev_only=False, batch=2):
    schema = VA.load_schema(); items = benchmarks.load(benchmark, groups); dev = set(benchmarks.dev_ids(benchmark, benchmarks.load(benchmark)))
    items = sorted(items, key=lambda it: it["id"] not in dev)
    if dev_only:
        items = [it for it in items if it["id"] in dev]
    items = A.take(items, shard); n = int(os.environ.get("L2R_ROUTED_FRAMES", 0)) or schema["routed"]["frames"]; units = {}
    for it in items:
        m = frames.manifest(benchmark, it["video"])
        if m and m["segments"]:
            fr = [(f, g["t0"] + (k + 0.5) * (g["t1"] - g["t0"]) / len(g["frames"])) for g in m["segments"] for k, f in enumerate(g["frames"])]
            fr = VA.spread(fr, n)
            units[str(it["id"])] = ([f for f, _ in fr], prompt(schema, it["question"]), [t for _, t in fr])
    out = A.path(benchmark, KIND, VA.PART, shard); done = set(A.by_image(benchmark, KIND, VA.PART)); todo = [k for k in units if k not in done]
    log.info("%s: %d items, %d with frames, %d to do", benchmark, len(items), len(units), len(todo))
    if not todo:
        return
    model = A.VisionAnnotator(cfg, log); bad = failed = 0; t0 = time.time()

    def ask(keys):
        if not TIMED:
            return model.ask([units[i][0] for i in keys], [units[i][1] for i in keys], max_new=MAX_NEW, max_pixels=VA.MAX_PIXELS)
        convs = [timed_conversation(*units[i]) for i in keys]
        return A.generate(model.proc, model.m, convs, MAX_NEW, return_audio=False)
    with open(out, "a") as fh:
        for k in range(0, len(todo), batch):
            part = todo[k:k + batch]
            try:
                raws = ask(part)
            except Exception as e:                                # noqa: BLE001
                log.warning("batch failed (%s); one by one", str(e)[:160]); raws = []
                for i in part:
                    try:
                        raws.append(ask([i])[0])
                    except Exception:                             # noqa: BLE001
                        raws.append(None); failed += 1
            for i, raw in zip(part, raws):
                if raw is not None:
                    bad += parse(schema, raw) is None
                    fh.write(json.dumps({"image": i, "raw": raw}, ensure_ascii=False) + "\n")
            fh.flush()
            if (k // batch) % 20 == 0:
                log.info("  %d/%d  %.1f s/item  unusable %d  failed %d  | %s", k + len(part), len(todo), (time.time() - t0) / (k + len(part)), bad, failed,
                         str(raws[0])[:300].replace("\n", " "))
    log.info("routed done: unusable %d, failed %d -> %s", bad, failed, out)


def selftest():
    s = VA.load_schema(); p = prompt(s, "What colour is\nthe car?")
    assert '"What colour is the car?"' in p and "Do NOT answer" in p and "position in the picture" in p
    n = parse(s, '{"nodes": [{"about": "The Car", "attribute": "colour", "when": "beginning", "value": "red."}, {"about": "man", "attribute": "x", "value": "waves"}, {"about": "", "value": "y"}]}')
    assert n == [{"about": "the car", "attribute": "colour", "when": "beginning", "value": "red"}, {"about": "man", "attribute": "other", "when": "whole video", "value": "waves"}], n
    assert render(n) == "the car -> colour (beginning): red; man -> other: waves" and parse(s, "nope") is None and render([]) == ""
    c = timed_conversation(["a.jpg", "b.jpg"], "P", [2.5, 65.0])[1]["content"]
    assert [x.get("text") for x in c] == ["[0:02]", None, "[1:05]", None, "P"] and "complete list" in prompt_timed(s, "Which is not shown?")
    print("routed self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", choices=benchmarks.BENCHMARKS); ap.add_argument("--groups", default="")
    ap.add_argument("--shard", default=""); ap.add_argument("--dev-only", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    cfg = load_config(); _, log = setup_run(f"video_routed_{a.benchmark}{'_' + a.shard.replace('/', 'of') if a.shard else ''}", cfg)
    run(a.benchmark, cfg, log, a.groups.split(",") if a.groups else None, a.shard, a.dev_only)


if __name__ == "__main__":
    main()
