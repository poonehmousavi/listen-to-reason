"""The vision LLM fills the video template (Qwen3-Omni on frames; it never gets the question or the sound track).

    python -m l2r.video.annotator --benchmark videomme [--groups short] [--limit 20]
        -> <work>/video/<benchmark>/raw_<form>.jsonl     the raw answers, resumable
           video     once per video, on 8 frames spread over its length: the `video` region
           segment   per segment, on its frames: the `segment` region
           objects   per segment: the things in it
           text      per segment: the text on screen
           caption   per segment: one or two free sentences (the caption row)

    python -m l2r.video.annotator --benchmark videomme --forms cast,events     the second version of the tree
           cast      once per video, on 16 frames: who and what appears, each counted once over the whole video
           events    per segment: what happens, in order

`oracle()` reads them back as validated forms per video.
"""
from __future__ import annotations

import argparse

from l2r.common import load_config, setup_run
from l2r.dataset import schema as S
from l2r.vision import annotator as A, schema as V
from l2r.video import benchmarks, frames

PART = "video"
CLIP_FRAMES = 8
MAX_PIXELS = 448 * 448
FORMS = ("video", "segment", "objects", "text", "caption")
EXTRA = ("cast", "events", "layout")                                        # the second version of the tree; optional in oracle()
MAX_NEW = {"video": 200, "segment": 280, "objects": 320, "text": 120, "caption": 100, "cast": 520, "events": 260, "layout": 420}
LOOK_VIDEO = "These are frames from one video, in order, spread over its whole length. Look at them"
LOOK_SEGMENT = "These are consecutive frames from a few seconds of a video, in order. Look at them"
TEXT_PROMPT = ("These are consecutive frames from a few seconds of a video. Copy the text that is written on screen in them: words, numbers, "
               "captions and labels, verbatim, separated by \" | \". At most 40 words; never repeat a pattern. If there is no text, answer "
               "with the single word: none.")
CAPTION = ("These are consecutive frames from a few seconds of a video, in order. Describe in one or two sentences what is shown and what "
           "happens. Describe only what is visible.")


def load_schema() -> dict:
    return S.load_schema(frames.SCHEMA)


def objects_prompt(schema: dict) -> str:
    o = schema["objects"]
    props = "".join(f', "{k}": one of {" | ".join(v)}' for k, v in o["properties"].items())
    return ("These are consecutive frames from a few seconds of a video. List what is in them. Answer with one JSON object only, no other "
            f'text, with one field "objects": a list of at most {o["max"]} entries, the most important things first, one entry per kind of '
            f'thing: {{"name": "1-3 plain words, e.g. brown dog", "is": one of {" | ".join(o["categories"])}{props}}}. Copy the listed values '
            'verbatim; use "unsure" for a property you cannot tell. Describe only what is visible. ' + V.ONE_LINE)


def cast_prompt(schema: dict) -> str:
    c, o = schema["cast"], schema["objects"]
    return ("These are frames from one video, in order, spread over its whole length. List the people, animals and things that matter in "
            "the VIDEO AS A WHOLE. Answer with one JSON object only, no other text, with one field \"cast\": a list of at most "
            f'{c["max"]} entries, the most important first, one entry per kind of person or thing: {{"name": "1-3 plain words, e.g. '
            f'climber, red flag", "is": one of {" | ".join(o["categories"])}, "count": how many DIFFERENT ones appear over the whole video '
            f'(count each individual once, even when it is in several frames), one of {" | ".join(c["count"])}, "look": "how it looks in '
            '2-6 plain words (clothing, colour, shape), or \"\"", "does": "what it mainly does in 1-4 plain words, or \"\""}. '
            'Copy the listed values verbatim; use "unsure" for a count you cannot tell. Describe only what is visible. ' + V.ONE_LINE)


def events_prompt(schema: dict) -> str:
    e = schema["events"]
    return ("These are consecutive frames from a few seconds of a video, in order. List what happens in them, in the order it happens. "
            f'Answer with one JSON object only, no other text, with one field "events": a list of at most {e["max"]} entries '
            '{"who": "who or what acts, 1-4 plain words, e.g. man in blue shirt", "action": one of ' + " | ".join(e["actions"]) +
            ', "detail": "the specific action in 1-5 plain words, e.g. hands over a phone", "to": "the person or thing acted on in 1-3 '
            'plain words, or \"\""}. Copy the listed action verbatim. Only what is visible; an empty list if nothing happens. ' + V.ONE_LINE)


def layout_prompt(schema: dict) -> str:
    y = schema["layout"]
    return ("These are consecutive frames from a few seconds of a video, in order. Detect the people, animals and things in them and say "
            f'where each is in the picture. Answer with one JSON object only, no other text, with one field "layout": a list of at most {y["max"]} entries '
            '{"name": "1-3 plain words with its colour or look, e.g. man in red shirt, white car", "count": how many of it are visible at the same time, one of '
            + " | ".join(y["count"]) + ', "side": one of ' + " | ".join(y["horizontal"]) + ', "height": one of ' + " | ".join(y["vertical"]) +
            ', "size": how much of the picture it fills, one of ' + " | ".join(y["size"]) + ', "depth": one of ' + " | ".join(y["depth"]) +
            ', "next_to": "the listed thing it touches, holds or is closest to, with the relation, in 2-5 plain words, e.g. left of the white car, holding a cup, or \"\""}. '
            "Give the position in the first frame where it is clearly visible; left and right are as seen by the viewer. Count individuals exactly. "
            "The most important things first. Copy the listed values verbatim. Describe only what is visible. " + V.ONE_LINE)


def validate_layout(schema: dict, d: dict) -> dict | None:
    """-> {"layout": [{"name", "count", "side", "height", "size", "depth", "next_to"}]}; values outside the lists are dropped."""
    if not isinstance(d.get("layout"), list):
        return None
    y = schema["layout"]; out = []
    ok = lambda v, key: (lambda t: t if t in {x.lower() for x in y[key]} else "")(str(v or "").strip().lower())
    for e in d["layout"][: y["max"]]:
        if isinstance(e, dict) and _words(e.get("name"), 40):
            out.append({"name": _words(e["name"], 40).lower(), "count": ok(e.get("count"), "count"), "side": ok(e.get("side"), "horizontal"),
                        "height": ok(e.get("height"), "vertical"), "size": ok(e.get("size"), "size"), "depth": ok(e.get("depth"), "depth"), "next_to": _words(e.get("next_to"), 50).lower()})
    return {"layout": out}


def _words(x, n: int = 60) -> str:
    t = " ".join(str(x or "").replace("_", " ").split()).strip(" .")
    return "" if t.lower() in ("none", "unsure", "n/a") else t[:n]


def validate_cast(schema: dict, d: dict) -> dict | None:
    """-> {"cast": [{"name", "is", "count", "look", "does"}]}; values outside the lists are dropped."""
    if not isinstance(d.get("cast"), list):
        return None
    c = schema["cast"]; cats = {x.lower() for x in schema["objects"]["categories"]}; counts = {x.lower() for x in c["count"]}; out = []
    for e in d["cast"][: c["max"]]:
        if isinstance(e, dict) and _words(e.get("name"), 40):
            cat, n = str(e.get("is") or "").strip().lower(), str(e.get("count") or "").strip().lower()
            out.append({"name": _words(e["name"], 40).lower(), "is": cat if cat in cats else "", "count": n if n in counts else "",
                        "look": _words(e.get("look")), "does": _words(e.get("does"))})
    return {"cast": out}


def validate_events(schema: dict, d: dict) -> dict | None:
    """-> {"events": [{"who", "action", "detail", "to"}]} in order; an action outside the list is kept as "other action"."""
    if not isinstance(d.get("events"), list):
        return None
    e0 = schema["events"]; acts = {x.lower() for x in e0["actions"]}; out = []
    for e in d["events"][: e0["max"]]:
        if isinstance(e, dict) and _words(e.get("who"), 40):
            a = str(e.get("action") or "").strip().lower()
            out.append({"who": _words(e["who"], 40).lower(), "action": a if a in acts else "other action", "detail": _words(e.get("detail")), "to": _words(e.get("to"), 40).lower()})
    return {"events": out}


def prompt(schema: dict, form: str) -> str:
    return {"cast": lambda: cast_prompt(schema), "events": lambda: events_prompt(schema), "layout": lambda: layout_prompt(schema),
            "video": lambda: V.form_prompt(schema, "video", "the VIDEO as a whole", LOOK_VIDEO),
            "segment": lambda: V.form_prompt(schema, "segment", "this SEGMENT of the video", LOOK_SEGMENT),
            "objects": lambda: objects_prompt(schema), "text": lambda: TEXT_PROMPT, "caption": lambda: CAPTION}[form]()


def parse(schema: dict, form: str, raw: str):
    if form in ("text", "caption"):
        return V.clean_text(raw) if form == "text" else " ".join(raw.split())
    d = V.parse_json(raw)
    if form in EXTRA:
        return None if d is None else {"cast": validate_cast, "events": validate_events, "layout": validate_layout}[form](schema, d)
    return None if d is None else V.validate_objects(schema, d) if form == "objects" else S.validate(schema, form, d)


def spread(xs: list, n: int) -> list:
    return xs if len(xs) <= n else [xs[round(j * (len(xs) - 1) / (n - 1))] for j in range(n)]


def units(benchmark: str, videos: list[str], n_clip: int = CLIP_FRAMES) -> tuple[dict, dict]:
    """-> ({video: its frames spread over the whole video}, {"video@segment": the frames of the segment})."""
    clip, seg = {}, {}
    for v in videos:
        m = frames.manifest(benchmark, v)
        if m and m["segments"]:
            clip[v] = spread([f for g in m["segments"] for f in g["frames"]], n_clip)
            seg.update({f"{v}@{g['i']}": g["frames"] for g in m["segments"]})
    return clip, seg


def oracle(benchmark: str) -> dict[str, dict]:
    """{video: {"duration", "n_segments", "video": form, "segments": [{"i", "t0", "t1", "segment": form, "objects": form,
    "text": str, "caption": str}]}} for the videos with every answer present. A video whose second-version answers are all
    there also has "cast": form and "events": form per segment."""
    schema = load_schema(); raw = {f: A.by_image(benchmark, f"raw_{f}", PART) for f in FORMS + EXTRA}; out = {}
    for v in raw["video"]:
        m = frames.manifest(benchmark, v)
        keys = [f"{v}@{g['i']}" for g in m["segments"]] if m else []
        if not keys or not all(k in raw[f] for k in keys for f in FORMS[1:] if f != "caption"):     # the free sentence is optional
            continue
        segs = [{**{q: g[q] for q in ("i", "t0", "t1")}, **{f: parse(schema, f, raw[f][k]["raw"]) if k in raw[f] else "" for f in FORMS[1:]}}
                for g, k in zip(m["segments"], keys)]
        out[v] = {"duration": m["duration"], "n_segments": m["n_segments"], "video": parse(schema, "video", raw["video"][v]["raw"]), "segments": segs}
        if v in raw["cast"]:
            out[v]["cast"] = parse(schema, "cast", raw["cast"][v]["raw"])
        if all(k in raw["events"] for k in keys) and (v in raw["cast"] or benchmark in benchmarks.POOLS):     # a pool needs no cast
            for g, k in zip(segs, keys):
                g["events"] = parse(schema, "events", raw["events"][k]["raw"])
        if all(k in raw["layout"] for k in keys):
            for g, k in zip(segs, keys):
                g["layout"] = parse(schema, "layout", raw["layout"][k]["raw"])
    return out


def run(benchmark: str, cfg, log, groups=None, limit=0, batch=8, shard="", dev_only=False, forms=FORMS):
    schema = load_schema(); items = benchmarks.load(benchmark, groups)
    videos = list(dict.fromkeys(it["video"] for it in items))[: limit or None]
    dev = set(benchmarks.dev_ids(benchmark, benchmarks.load(benchmark)))
    videos = A.take(A.dev_first(videos, items, dev, "video"), shard)
    if dev_only:
        videos = [v for v in videos if v in {it["video"] for it in items if it["id"] in dev}]
    clip, seg = units(benchmark, videos); cast, _ = units(benchmark, videos, schema["cast"]["frames"])
    log.info("%s: %d videos, %d with frames, %d segments", benchmark, len(videos), len(clip), len(seg))
    model = []

    def annotator():
        if not model:
            model.append(A.VisionAnnotator(cfg, log))
        return model[0]
    for form in forms:
        A.fill(annotator, clip if form == "video" else cast if form == "cast" else seg, prompt(schema, form), MAX_NEW[form], A.path(benchmark, f"raw_{form}", PART, shard), log, form,
               batch=4 if form == "video" else 2 if form == "cast" else batch, check=lambda raw, f=form: parse(schema, f, raw), max_pixels=MAX_PIXELS,
               done=A.by_image(benchmark, f"raw_{form}", PART), **A.GEN.get(form, {}))


def selftest():
    s = load_schema()
    for f in FORMS:
        assert prompt(s, f)
    assert "this SEGMENT of the video" in prompt(s, "segment") and '"people_action" [a LIST' in prompt(s, "segment") and "position" not in objects_prompt(s)
    v = parse(s, "segment", '{"setting": {"is": "indoor", "detail": "kitchen"}, "activity": {"is": "eating or cooking", "detail": "man slicing onions"}, '
                            '"people_count": "one person", "shot": "close-up", "change": "nope"}')
    assert v["values"] == {"setting": "indoor", "activity": "eating or cooking", "people_count": "one person", "shot": "close-up"}, v
    assert v["leaves"]["activity"] == [["eating or cooking", "man slicing onions"]] and parse(s, "objects", "x") is None
    assert parse(s, "objects", '{"objects": [{"name": "knife", "is": "tool or utensil", "count": "one", "position": "centre"}]}')["objects"] == [
        {"name": "knife", "is": "tool or utensil", "count": "one"}]
    assert "count each individual once" in prompt(s, "cast") and "in the order it happens" in prompt(s, "events")
    c = parse(s, "cast", '{"cast": [{"name": "Climber", "is": "person", "count": "five", "look": "red jackets", "does": "climbing"}, {"name": "", "is": "x"}, {"name": "flag", "is": "nope", "count": "12"}]}')
    assert c == {"cast": [{"name": "climber", "is": "person", "count": "five", "look": "red jackets", "does": "climbing"}, {"name": "flag", "is": "", "count": "", "look": "", "does": ""}]}, c
    e = parse(s, "events", '{"events": [{"who": "man in suit", "action": "puts down or gives", "detail": "hands over a phone", "to": "man at desk"}, {"who": "dog", "action": "barks"}]}')
    assert e["events"][0]["to"] == "man at desk" and e["events"][1] == {"who": "dog", "action": "other action", "detail": "", "to": ""} and parse(s, "cast", '{"x": 1}') is None
    assert "left and right are as seen by the viewer" in prompt(s, "layout")
    y = parse(s, "layout", '{"layout": [{"name": "Man in red shirt", "count": "two", "side": "left", "height": "middle", "size": "huge", "depth": "foreground", "next_to": "left of the white car"}, {"name": ""}]}')
    assert y == {"layout": [{"name": "man in red shirt", "count": "two", "side": "left", "height": "middle", "size": "", "depth": "foreground", "next_to": "left of the white car"}]}, y
    assert spread(list(range(32)), 8) == [0, 4, 9, 13, 18, 22, 27, 31] and spread([1, 2], 8) == [1, 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS + benchmarks.POOLS); ap.add_argument("--groups", default="")
    ap.add_argument("--limit", type=int, default=0, help="the first N videos")
    ap.add_argument("--shard", default="", help="k/n: this job takes every n-th video from the k-th and writes its own files")
    ap.add_argument("--dev-only", action="store_true", help="only the videos of the development items")
    ap.add_argument("--forms", default=",".join(FORMS), help="the questions to ask; cast,events for the second version of the tree")
    a = ap.parse_args()
    cfg = load_config(); _, log = setup_run(f"video_annotator_{a.benchmark}{'_' + a.shard.replace('/', 'of') if a.shard else ''}", cfg)
    run(a.benchmark, cfg, log, a.groups.split(",") if a.groups else None, a.limit, shard=a.shard, dev_only=a.dev_only, forms=tuple(a.forms.split(",")))


if __name__ == "__main__":
    main()
