"""Question-routed traversal of the audio tree: the question (never its options or the answer) picks the nodes, the audio
model fills only those from the sound track of the video (no frames).

    python -m l2r.av.routed --benchmark dailyomni [--shard 1/2] [--dev-only]
        -> <work>/av/<benchmark>/routed_audio[.<k>of<n>].jsonl   {"image": item id, "raw": the model's answer}
    python -m l2r.av.routed --selftest
"""
from __future__ import annotations

import argparse
import json
import time

from l2r.common import load_config, setup_run
from l2r.vision import annotator as A, schema as V
from l2r.video import annotator as VA, benchmarks

KIND, PART, MAX_NEW, MAX_SEC = "routed_audio", "av", 420, 180


def prompt(schema: dict, question: str) -> str:
    r = schema["routed_audio"]
    return ("Listen to this recording; it is the sound track of a video. Someone will be asked this question about the video: "
            f'"{" ".join(question.split())}"\nDo NOT answer the question. Instead, fill the facts about the SOUND that the question '
            f'depends on. Answer with one JSON object only, no other text, with one field "nodes": a list of at most {r["max"]} entries, the '
            'most relevant first: {"about": "the sound, voice, speaker or moment the fact is about, 1-5 plain words", "attribute": one of '
            f'{" | ".join(r["attributes"])}, "when": one of {" | ".join(r["when"])}, "value": "what can be heard, 1-8 plain words"}}. '
            'Copy the listed values verbatim. Describe only what can be heard; when it cannot be heard, write the value "not audible". ' + V.ONE_LINE)


def validate(schema: dict, d) -> list[dict] | None:
    if not isinstance(d, dict) or not isinstance(d.get("nodes"), list):
        return None
    r = schema["routed_audio"]; attrs = {x.lower() for x in r["attributes"]}; whens = {x.lower() for x in r["when"]}; out = []
    for e in d["nodes"][: r["max"]]:
        if isinstance(e, dict) and VA._words(e.get("about"), 50) and VA._words(e.get("value"), 80):
            a, w = str(e.get("attribute") or "").strip().lower(), str(e.get("when") or "").strip().lower()
            out.append({"about": VA._words(e["about"], 50).lower(), "attribute": a if a in attrs else "other", "when": w if w in whens else "whole recording",
                        "value": VA._words(e["value"], 80)})
    return out


def parse(schema: dict, raw: str):
    return validate(schema, V.parse_json(raw))


def render(nodes: list[dict]) -> str:
    return "; ".join(f"{n['about']} -> {n['attribute']}" + ("" if n["when"] == "whole recording" else f" ({n['when']})") + f": {n['value']}" for n in nodes or [])


def by_item(benchmark: str) -> dict[str, list[dict]]:
    schema = VA.load_schema(); out = {}
    for k, r in A.by_image(benchmark, KIND, PART).items():
        n = parse(schema, r["raw"])
        if n is not None:
            out[str(k)] = n
    return out


def run(benchmark: str, cfg, log, shard="", dev_only=False, batch=2):
    import librosa
    from l2r.av.benchmarks import load_audio
    from l2r.dataset.annotator import Annotator
    schema = VA.load_schema(); items = load_audio(benchmark); dev = set(benchmarks.dev_ids(benchmark, benchmarks.load(benchmark)))
    items = sorted(items, key=lambda it: it["id"] not in dev)
    if dev_only:
        items = [it for it in items if it["id"] in dev]
    items = A.take(items, shard); units = {str(it["id"]): (it["audio"], prompt(schema, it["question"])) for it in items}
    out = A.path(benchmark, KIND, PART, shard); done = set(A.by_image(benchmark, KIND, PART)); todo = [k for k in units if k not in done]
    log.info("%s: %d items with a sound track, %d to do", benchmark, len(units), len(todo))
    if not todo:
        return
    model = Annotator(cfg, log, max_new=MAX_NEW); bad = failed = 0; t0 = time.time(); wav = lambda p: librosa.load(p, sr=16000, mono=True, duration=MAX_SEC)[0]
    with open(out, "a") as fh:
        for k in range(0, len(todo), batch):
            part = todo[k:k + batch]
            try:
                raws = model.ask([wav(units[i][0]) for i in part], [units[i][1] for i in part])
            except Exception as e:                                # noqa: BLE001
                log.warning("batch failed (%s); one by one", str(e)[:160]); raws = []
                for i in part:
                    try:
                        raws.append(model.ask([wav(units[i][0])], [units[i][1]])[0])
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
    log.info("routed audio done: unusable %d, failed %d -> %s", bad, failed, out)


def selftest():
    s = VA.load_schema(); p = prompt(s, "Who speaks first?")
    assert '"Who speaks first?"' in p and "Do NOT answer" in p and "order of sounds" in p and "not audible" in p
    n = parse(s, '{"nodes": [{"about": "First Speaker", "attribute": "speaker voice (gender or age)", "when": "beginning", "value": "adult woman"}, {"about": "dog", "attribute": "x", "value": "barks twice"}]}')
    assert n == [{"about": "first speaker", "attribute": "speaker voice (gender or age)", "when": "beginning", "value": "adult woman"},
                 {"about": "dog", "attribute": "other", "when": "whole recording", "value": "barks twice"}], n
    assert render(n) == "first speaker -> speaker voice (gender or age) (beginning): adult woman; dog -> other: barks twice" and parse(s, "x") is None
    print("routed audio self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", choices=benchmarks.BENCHMARKS); ap.add_argument("--shard", default="")
    ap.add_argument("--dev-only", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    cfg = load_config(); _, log = setup_run(f"av_routed_{a.benchmark}{'_' + a.shard.replace('/', 'of') if a.shard else ''}", cfg)
    run(a.benchmark, cfg, log, a.shard, a.dev_only)


if __name__ == "__main__":
    main()
