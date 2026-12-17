"""The reader's context for a silent video: the nodes of the video tree, once per video and over time.

    python -m l2r.video.context --benchmark videomme
        -> <work>/contexts/<benchmark>_<variant>.json for the variants
           blind         no context (the reader's text prior)
           oracle        the template as the vision LLM filled it
           oracle_swap   the oracle context of another item of the same duration group (control: must fall to blind)
           caption       the vision LLM's free sentences per segment
           oracle_caption  the nodes and the sentence of each segment together
           oracle2       the second version of the tree: the cast of the video and the events of each segment as well
                         (oracle_cast and oracle_events add one of the two); only for the videos that have them
           subs, oracle_subs, caption_subs, oracle_caption_subs
                         the same with the benchmark's subtitles after the context (a preview of the speech channel;
                         the audio-visual part uses our own transcript and audio tree)

    Video analysis (the video itself is not shown). Length of the video: 1 min 20 s.
    Video tree nodes: video genre: documentary (wildlife documentary); video subject area: nature and animals (lions).
    Visual tree nodes over time:
    [0:00-0:20] setting: outdoor natural (savanna); activity: nature scene (lion chasing zebra); people count: no people. Objects: lion [animal; two; brown]. Text: "KENYA"
    [0:20-0:30] ...

Consecutive segments with the same nodes are written as one line. Only the items whose video is annotated are written.
"""
from __future__ import annotations

import argparse
import random
import re

from l2r.common import data, save_json, setup_run
from l2r.retrieve.context import context_path, nodes_line
from l2r.video import annotator, benchmarks
from l2r.vision.context import form_nodes, objects_text

VARIANTS = ("blind", "oracle", "oracle_swap", "caption")
MAX_CHARS = 60000


def stamp(t: float) -> str:
    t = int(round(t)); h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def length(sec: float) -> str:
    t = int(round(sec)); h, m, s = t // 3600, t % 3600 // 60, t % 60
    return " ".join(x for x in (f"{h} h" if h else "", f"{m} min" if m else "", f"{s} s" if s or not (h or m) else "") if x)


def head(v: dict) -> str:
    part = "" if len(v["segments"]) >= v["n_segments"] else f" {len(v['segments'])} of its {v['n_segments']} ten-second segments are described."
    return f"Video analysis (the video itself is not shown). Length of the video: {length(v['duration'])}.{part}"


def segment_text(g: dict) -> str:
    s = nodes_line([{"nodes": form_nodes("segment", g.get("segment"))}]).replace("segment ", "")
    parts = [s + "." if s else ""]
    o = objects_text(g.get("objects"), ("count", "colour"))
    parts += ["Objects: " + o + "." if o else "", f'Text: "{g["text"]}"' if g.get("text") else ""]
    return " ".join(x for x in parts if x)


def timeline(segs: list[dict], body) -> list[str]:
    """One line per run of segments with the same text: `[0:00-0:20] text`."""
    runs = []
    for g in segs:
        t = body(g)
        if runs and runs[-1][2] == t and abs(runs[-1][1] - g["t0"]) < 1e-3:
            runs[-1][1] = g["t1"]
        else:
            runs.append([g["t0"], g["t1"], t])
    return [f"[{stamp(a)}-{stamp(b)}] {t}" for a, b, t in runs if t]


def cast_text(c: dict | None) -> str:
    """`climber [person; five; red jackets; climbing]; flag [two]`."""
    return "; ".join(e["name"] + (f" [{'; '.join(x for x in (e['is'], e['count'], e['look'], e['does']) if x)}]" if any(e[k] for k in ("is", "count", "look", "does")) else "")
                     for e in (c or {}).get("cast", []))


def events_text(e: dict | None) -> str:
    """`man in suit: puts down or gives (hands over a phone) to man at desk; dog: other action`, in order."""
    return "; then ".join(f"{x['who']}: {x['action']}" + (f" ({x['detail']})" if x["detail"] else "") + (f" to {x['to']}" if x["to"] else "") for x in (e or {}).get("events", []))


def render(v: dict, cast: bool = False, events: bool = False) -> str:
    lines = [head(v)]
    s = nodes_line([{"nodes": form_nodes("video", v.get("video"))}])
    if s:
        lines.append(f"Video tree nodes: {s}.")
    if cast and cast_text(v.get("cast")):
        lines.append("Who and what appears in the whole video (each counted once): " + cast_text(v["cast"]) + ".")

    def body(g):
        t, ev = segment_text(g), events_text(g.get("events")) if events else ""
        return " ".join(x for x in (t, f"Events: {ev}." if ev else "") if x)
    tl = timeline(v["segments"], body)
    if tl:
        lines += ["Visual tree nodes over time:"] + tl
    return ("\n".join(lines))[:MAX_CHARS] + "\n\n"


def layout_text(y: dict | None) -> str:
    """`man in red shirt [two; left, middle; large; foreground; left of the white car]; ...`."""
    out = []
    for e in (y or {}).get("layout", []):
        pos = ", ".join(x for x in (e["side"], e["height"]) if x)
        d = "; ".join(x for x in (e["count"], pos, e["size"], e["depth"], e["next_to"]) if x)
        out.append(e["name"] + (f" [{d}]" if d else ""))
    return "; ".join(out)


def render_l2r(v: dict, layout: bool = False, detected=()) -> str:
    """The visual tree in the form of the audio context of L2R: one line of matched nodes for the whole video, the nodes
    over time, and the on-screen text with times (the counterpart of the transcript)."""
    g = nodes_line([{"nodes": form_nodes("video", v.get("video"))}])
    c = cast_text(v.get("cast"))
    whole = "; ".join(x for x in (f"video length: {length(v['duration'])}", g, f"video cast: {c}" if c else "") if x)
    lines = [f"Video graph nodes matched to these frames: {whole}."]

    def body(seg):
        s = nodes_line([{"nodes": form_nodes("segment", seg.get("segment"))}]).replace("segment ", "")
        o = objects_text(seg.get("objects"), ("count", "colour")); ev = events_text(seg.get("events"))
        lay = layout_text(seg.get("layout")) if layout else ""
        o = f"detected objects [count; position in the picture; size; depth; relation]: {lay}" if lay else f"objects: {o}" if o else ""
        return "; ".join(x for x in (s, o, f"events: {ev}" if ev else "") if x)
    tl = timeline(v["segments"], body)
    if tl:
        lines.append("Visual events over time (video tree nodes): " + " ".join(tl))
    if detected:
        lines.append("Detected objects over time (image detector; count, then each region with its position in the picture as seen by the viewer and its size): " + " ".join(detected))
    text = " ".join(f"[{stamp(seg['t0'])}] {seg['text']}" for seg in v["segments"] if seg.get("text"))
    if text:
        lines.append(f'On-screen text: "{text}"')
    return ("\n".join(lines))[:MAX_CHARS]


def render_caption(v: dict) -> str:
    return ("\n".join([head(v), "Description of the video over time:"] + timeline(v["segments"], lambda g: g.get("caption") or "")))[:MAX_CHARS] + "\n\n"


def render_both(v: dict) -> str:
    def body(g):
        a, c = segment_text(g), g.get("caption") or ""
        return " ".join(x for x in (a, f"Description: {c}" if c else "") if x)
    lines = [head(v)]
    s = nodes_line([{"nodes": form_nodes("video", v.get("video"))}])
    if s:
        lines.append(f"Video tree nodes: {s}.")
    return ("\n".join(lines + ["Visual tree nodes and description over time:"] + timeline(v["segments"], body)))[:MAX_CHARS] + "\n\n"


_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.]\d+\s*-->")


def subtitles(video_id: str, max_chars: int = 20000) -> str:
    """The .srt of a video as `[m:ss] words` lines; "" when the video has none."""
    p = next((q for q in (data(b, "subtitles") / f"{video_id}.srt" for b in ("Video-MME", "WorldSense")) if q.exists()), None)
    if p is None:
        return ""
    out = []
    for block in re.split(r"\n\s*\n(?=\d+\s*\n)", p.read_text(errors="ignore")):
        m = _TIME.search(block)
        if not m:
            continue
        words = " ".join(re.sub(r"<[^>]+>", " ", block[m.end():].split("\n", 1)[-1]).split())
        if words:
            h, mi, sec = map(int, m.groups())
            out.append(f"[{stamp(h * 3600 + mi * 60 + sec)}] {words}")
    return "\n".join(out)[:max_chars]


def with_subs(c: str, subs: str) -> str:
    return c if not subs else (c.rstrip("\n") + "\n" if c else "") + "Subtitles (what is said in the video):\n" + subs + "\n\n"


def build(benchmark: str, log=None) -> dict[str, list[dict]]:
    oracle = annotator.oracle(benchmark)
    items = [it for it in benchmarks.load(benchmark) if it["video"] in oracle]
    ctx = {"blind": ["" for _ in items], "oracle": [render(oracle[it["video"]]) for it in items], "caption": [render_caption(oracle[it["video"]]) for it in items]}
    rng = random.Random(0); by_group = {}
    for i, it in enumerate(items):
        by_group.setdefault(it["group"], []).append(i)
    swap = {}
    for g, idx in by_group.items():                               # another video of the same duration group
        for i in idx:
            other = [j for j in idx if items[j]["video"] != items[i]["video"]]
            swap[i] = rng.choice(other) if other else i
    ctx["oracle_swap"] = [ctx["oracle"][swap[i]] for i in range(len(items))]
    two = [i for i, it in enumerate(items) if "cast" in oracle[it["video"]]]          # the second version of the tree
    extra = {}
    if two:
        for name, kw in (("oracle2", dict(cast=True, events=True)), ("oracle_cast", dict(cast=True)), ("oracle_events", dict(events=True))):
            extra[name] = [render(oracle[items[i]["video"]], **kw) for i in two]
    ctx["oracle_caption"] = [render_both(oracle[it["video"]]) for it in items]
    subs = {}
    for it in items:
        if it["video"] not in subs:
            subs[it["video"]] = subtitles(it["video_id"])
    for v in ("blind", "oracle", "caption", "oracle_caption"):
        ctx["subs" if v == "blind" else v + "_subs"] = [with_subs(c, subs[it["video"]]) for it, c in zip(items, ctx[v])]
    keys = ("id", "question", "choices_str", "options_norm", "gold", "group", "category", "sub_category", "video")
    out = {v: [{**{k: it.get(k) for k in keys}, "ctx": {"ours": c}} for it, c in zip(items, ctx[v])] for v in ctx}
    if two:
        extra["oracle2_subs"] = [with_subs(c, subs[items[i]["video"]]) for i, c in zip(two, extra["oracle2"])]
        for name, cs in extra.items():
            out[name] = [{**{k: items[i].get(k) for k in keys}, "ctx": {"ours": c}} for i, c in zip(two, cs)]
            save_json(out[name], context_path(benchmark, name), indent=None)
        if log:
            log.info("second version of the tree: %d items of %d videos; mean context length %d chars\n--- item %s\n%s", len(two),
                     len({items[i]["video"] for i in two}), sum(map(len, extra["oracle2"])) // len(two), items[two[0]]["id"], extra["oracle2"][0])
    for v in ctx:
        save_json(out[v], context_path(benchmark, v), indent=None)
    if log:
        n = max(1, len(items))
        log.info("subtitles: %d of %d videos", sum(bool(x) for x in subs.values()), len(subs))
        log.info("%s: %d items of %d videos; mean context length: oracle %d chars, caption %d chars; longest oracle %d", benchmark, len(items),
                 len({it["video"] for it in items}), sum(map(len, ctx["oracle"])) // n, sum(map(len, ctx["caption"])) // n, max(map(len, ctx["oracle"]), default=0))
        for i in range(min(2, len(items))):
            log.info("--- item %s\n%s%s\n%s\ngold %s\n--- caption context\n%s", items[i]["id"], ctx["oracle"][i], items[i]["question"], items[i]["choices_str"],
                     items[i]["gold"], ctx["caption"][i])
    return out


def selftest():
    _v = {"duration": 9, "video": None, "segments": [{"t0": 0, "t1": 9, "segment": None, "objects": None, "text": "NICH | ROL", "events": {"events": [{"who": "man", "action": "talks or gestures", "detail": "", "to": ""}]}}]}
    assert render_l2r(_v) == 'Video graph nodes matched to these frames: video length: 9 s.\nVisual events over time (video tree nodes): [0:00-0:09] events: man: talks or gestures\nOn-screen text: "[0:00] NICH | ROL"', render_l2r(_v)
    seg = {"values": {"setting": "indoor", "people_action": ["sitting"]}, "leaves": {"setting": [["indoor", "kitchen"]]}}
    obj = {"objects": [{"name": "knife", "is": "tool or utensil", "count": "one"}], "relations": [], "off": 0}
    v = {"duration": 30.0, "n_segments": 3, "video": {"values": {"genre": "cooking"}, "leaves": {}},
         "segments": [{"i": 0, "t0": 0.0, "t1": 10.0, "segment": seg, "objects": obj, "text": "", "caption": "A man cooks."},
                      {"i": 1, "t0": 10.0, "t1": 20.0, "segment": seg, "objects": obj, "text": "", "caption": "A man cooks."},
                      {"i": 2, "t0": 20.0, "t1": 30.0, "segment": None, "objects": None, "text": "END", "caption": "The end."}]}
    t = render(v)
    assert t == ("Video analysis (the video itself is not shown). Length of the video: 30 s.\nVideo tree nodes: video genre: cooking.\n"
                 "Visual tree nodes over time:\n[0:00-0:20] setting: indoor (kitchen); people action: sitting. Objects: knife [tool or utensil; one].\n"
                 '[0:20-0:30] Text: "END"\n\n'), t
    v2 = {**v, "cast": {"cast": [{"name": "cook", "is": "person", "count": "two", "look": "white aprons", "does": ""}, {"name": "pan", "is": "", "count": "", "look": "", "does": ""}]},
          "segments": [{**v["segments"][0], "events": {"events": [{"who": "cook", "action": "makes or prepares", "detail": "slices onions", "to": ""},
                                                                  {"who": "cook", "action": "puts down or gives", "detail": "", "to": "pan"}]}}]}
    t2 = render(v2, cast=True, events=True)
    assert "Who and what appears in the whole video (each counted once): cook [person; two; white aprons]; pan." in t2, t2
    assert "Events: cook: makes or prepares (slices onions); then cook: puts down or gives to pan." in t2 and render(v2) == render({**v, "segments": v["segments"][:1]}), t2
    assert render_caption(v).endswith("Description of the video over time:\n[0:00-0:20] A man cooks.\n[0:20-0:30] The end.\n\n")
    assert length(3725) == "1 h 2 min 5 s" and stamp(3725) == "1:02:05" and "2 of its 9" in head({**v, "n_segments": 9, "segments": v["segments"][:2]})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS)
    a = ap.parse_args()
    _, log = setup_run(f"video_context_{a.benchmark}")
    build(a.benchmark, log)


if __name__ == "__main__":
    main()
