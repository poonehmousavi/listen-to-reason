"""The reader's context for a video with sound: the audio tree and the visual tree together.

    python -m l2r.av.context --benchmark videomme
        -> <work>/contexts/<benchmark>_<variant>.json for the variants
           audio          the audio context alone: audio tree nodes, event timeline, transcript (l2r.retrieve, unchanged)
           audio_tree     the same without the transcript
           av             the visual tree (first version) and the audio context
           av_tree        the visual tree and the audio tree, no transcript
           av2, av2_tree  the same with the second version of the visual tree (cast and events), for the videos that have it
           avl            both trees in the form of the L2R audio context, under "Audio info:" and "Video info:" (second visual tree)
           avl_swap       the avl context of another video of the same group (control)
           av_swap        the av context of another video of the same duration group (control: must fall to blind)

Needs the audio context (python -m l2r.retrieve.context --benchmark <b> --run) and the visual contexts (l2r.video.context).
The two parts are written one after the other; each keeps its own head line, so a node can be traced to its modality.
"""
from __future__ import annotations

import argparse
import random
import re

from l2r.common import load_json, save_json, setup_run
from l2r.retrieve.context import context_path

HEAD = "Sound analysis of the same video (the sound itself is not played):"
_TRANSCRIPT = re.compile(r"\n*Transcript:.*", re.S)
VARIANTS = ("audio", "audio_tree", "av", "av_tree", "av_swap", "av2", "av2_tree", "avl", "avl_swap", "avp", "avp_tree", "avd", "avd_tree", "avd_swap",
            "abl_t", "abl_a", "abl_at", "abl_v", "abl_vt", "abl_va", "avc", "avc_v", "avc_swap", "avq", "avq_v", "avq_vt", "avq_r", "avq_swap", "avqa", "avq2", "avq2_vt", "avq2_r", "avq2_swap", "avqt", "avqt_vt", "avqt_r", "avqt_swap")
_AUDIO_HEAD = re.compile(r"^\s*Audio analysis of the recording:\s*\n")


def join(visual: str, audio: str) -> str:
    """The visual part, then the audio part under its own head line."""
    a = audio.strip()
    return visual if not a else (visual.rstrip("\n") + "\n" if visual else "") + HEAD + "\n" + a + "\n\n"


def join_l2r(audio: str, video: str) -> str:
    """`Audio info:` then `Video info:`, each a block in the form of the L2R context (matched nodes, events over time, words)."""
    a = _AUDIO_HEAD.sub("", audio).strip()
    parts = ([f"Audio info:\n{a}"] if a else []) + ([f"Video info:\n{video.strip()}"] if video.strip() else [])
    return "\n\n".join(parts) + "\n\n" if parts else ""


def no_transcript(audio: str) -> str:
    return _TRANSCRIPT.sub("", audio).rstrip()


def only_transcript(audio: str) -> str:
    m = _TRANSCRIPT.search(audio)
    return m.group(0).strip() if m else ""


def build(benchmark: str, log=None) -> dict[str, list[dict]]:
    audio = {str(x["id"]): x["ctx"]["ours"] for x in load_json(context_path(benchmark))}
    out = {}

    def with_audio(name: str, visual_variant: str, tree_only: bool = False):
        f = context_path(benchmark, visual_variant)
        if not f.exists():
            return
        rows = [x for x in load_json(f) if str(x["id"]) in audio]
        out[name] = [{**x, "ctx": {"ours": join(x["ctx"]["ours"], no_transcript(audio[str(x["id"])]) if tree_only else audio[str(x["id"])])}} for x in rows]
    with_audio("audio", "blind"); with_audio("audio_tree", "blind", True)
    with_audio("av", "oracle"); with_audio("av_tree", "oracle", True)
    with_audio("av2", "oracle2"); with_audio("av2_tree", "oracle2", True)
    f = context_path(benchmark, "oracle2")
    if f.exists():
        from l2r.video import annotator
        from l2r.video.context import render_l2r
        oracle = annotator.oracle(benchmark)
        out["avl"] = [{**x, "ctx": {"ours": join_l2r(audio[str(x["id"])], render_l2r(oracle[x["video"]]))}} for x in load_json(f) if str(x["id"]) in audio]
        rows = out["avl"]                                         # ablation: every subset of transcript, audio nodes, frame tree
        A = {str(x["id"]): audio[str(x["id"])] for x in rows}; Vd = {x["video"]: render_l2r(oracle[x["video"]]) for x in rows}
        parts = {"abl_t": lambda i, v: join_l2r(only_transcript(A[i]), ""), "abl_a": lambda i, v: join_l2r(no_transcript(A[i]), ""),
                 "abl_at": lambda i, v: join_l2r(A[i], ""), "abl_v": lambda i, v: join_l2r("", Vd[v]),
                 "abl_vt": lambda i, v: join_l2r(only_transcript(A[i]), Vd[v]), "abl_va": lambda i, v: join_l2r(no_transcript(A[i]), Vd[v])}
        for name, f_ in parts.items():
            out[name] = [{**x, "ctx": {"ours": f_(str(x["id"]), x["video"])}} for x in rows]
        from l2r.video.context import timeline                   # the frame tree with the free sentences of each segment after it
        def described(v):
            c = timeline(oracle[v]["segments"], lambda g: g.get("caption") or "")
            return Vd[v].rstrip() + ("\nDescription of the frames over time: " + " ".join(c) if c else "")
        Vc = {v: described(v) for v in Vd}
        out["avc"] = [{**x, "ctx": {"ours": join_l2r(A[str(x["id"])], Vc[x["video"]])}} for x in rows]
        out["avc_v"] = [{**x, "ctx": {"ours": join_l2r("", Vc[x["video"]])}} for x in rows]
        from l2r.video import routed                             # the nodes the question routes to, after the frame tree
        rn = routed.by_item(benchmark); qrows = [x for x in rows if rn.get(str(x["id"]))]
        if qrows:
            Q = {str(x["id"]): "Nodes of the video tree that this question routes to (filled from the frames): " + routed.render(rn[str(x["id"])]) for x in qrows}
            mk = lambda f_: [{**x, "ctx": {"ours": f_(str(x["id"]), x["video"])}} for x in qrows]
            out["avq"] = mk(lambda i, v: join_l2r(A[i], Vd[v].rstrip() + "\n" + Q[i]))
            out["avq_v"] = mk(lambda i, v: join_l2r("", Vd[v].rstrip() + "\n" + Q[i]))
            out["avq_vt"] = mk(lambda i, v: join_l2r(only_transcript(A[i]), Vd[v].rstrip() + "\n" + Q[i]))
            out["avq_r"] = mk(lambda i, v: join_l2r(A[i], Q[i]))
        from l2r.av import routed as routed_audio                # the same on the audio side, after the audio block
        ra = {} if os.environ.get("L2R_ROUTED_AUDIO") == "0" else routed_audio.by_item(benchmark); arows       # "0": frame-side routed nodes only = [x for x in rows if ra.get(str(x["id"]))]
        if arows:
            QA = {str(x["id"]): "Nodes of the audio tree that this question routes to (filled from the sound): " + routed_audio.render(ra[str(x["id"])]) for x in arows}
            aud = lambda i, base: (_AUDIO_HEAD.sub("", base).strip() + "\n" + QA[i]).strip()
            out["avqa"] = [{**x, "ctx": {"ours": join_l2r(aud(str(x["id"]), A[str(x["id"])]), Vd[x["video"]])}} for x in arows]
            both = [x for x in arows if rn.get(str(x["id"]))]
            if both:
                mk2 = lambda f_: [{**x, "ctx": {"ours": f_(str(x["id"]), x["video"])}} for x in both]
                out["avq2"] = mk2(lambda i, v: join_l2r(aud(i, A[i]), Vd[v].rstrip() + "\n" + Q[i]))
                out["avq2_vt"] = mk2(lambda i, v: join_l2r(aud(i, only_transcript(A[i])), Vd[v].rstrip() + "\n" + Q[i]))
                out["avq2_r"] = mk2(lambda i, v: join_l2r(aud(i, only_transcript(A[i])), Q[i]))
        if qrows:                                                # the routed nodes as their own last block, named as the ones to rely on
            def last(i):
                parts = ["From the frames: " + routed.render(rn[i]) + "."] + (["From the sound: " + routed_audio.render(ra[i]) + "."] if ra.get(i) else [])
                return ("Nodes selected for this question (the branches of the trees that the question asks about; when they disagree with the "
                        "general nodes above, rely on these):\n" + "\n".join(parts) + "\n\n")
            mk3 = lambda f_: [{**x, "ctx": {"ours": f_(str(x["id"]), x["video"]) + last(str(x["id"]))}} for x in qrows]
            out["avqt"] = mk3(lambda i, v: join_l2r(A[i], Vd[v]))
            out["avqt_vt"] = mk3(lambda i, v: join_l2r(only_transcript(A[i]), Vd[v]))
            out["avqt_r"] = mk3(lambda i, v: join_l2r(only_transcript(A[i]), ""))
        pos = [x for x in load_json(f) if str(x["id"]) in audio and all("layout" in g for g in oracle[x["video"]]["segments"])]
        if pos:                                                   # the third frame tree: detected objects with positions
            out["avp"] = [{**x, "ctx": {"ours": join_l2r(audio[str(x["id"])], render_l2r(oracle[x["video"]], layout=True))}} for x in pos]
            out["avp_tree"] = [{**x, "ctx": {"ours": join_l2r(no_transcript(audio[str(x["id"])]), render_l2r(oracle[x["video"]], layout=True))}} for x in pos]
        from l2r.video import detect
        det = {v: r for v, r in detect.by_video(benchmark).items() if detect.complete(benchmark, v, r)}
        rows = [x for x in load_json(f) if str(x["id"]) in audio and x["video"] in det]
        if rows:                                                  # the frame tree with the image detector's objects and positions
            vis = {v: render_l2r(oracle[v], detected=detect.lines(det[v])) for v in {x["video"] for x in rows}}
            out["avd"] = [{**x, "ctx": {"ours": join_l2r(audio[str(x["id"])], vis[x["video"]])}} for x in rows]
            out["avd_tree"] = [{**x, "ctx": {"ours": join_l2r(no_transcript(audio[str(x["id"])]), vis[x["video"]])}} for x in rows]
    for name in ("av", "avl", "avd", "avc", "avq", "avq2", "avqt"):
        if name not in out:
            continue
        rows = out[name]; rng = random.Random(0); by = {}
        for i, x in enumerate(rows):
            by.setdefault(x["group"], []).append(i)
        swap = {}
        for idx in by.values():
            for i in idx:
                other = [j for j in idx if rows[j]["video"] != rows[i]["video"]]
                swap[i] = rng.choice(other) if other else i
        out[name + "_swap"] = [{**x, "ctx": rows[swap[i]]["ctx"]} for i, x in enumerate(rows)]
    import os
    tag = os.environ.get("L2R_ROUTED_TAG", "")
    if tag:                                                       # another setting of the routed traversal: only its contexts, under their own names
        out = {f"{v}_{tag}": rows for v, rows in out.items() if v.startswith("avq")}
    for v, rows in out.items():
        save_json(rows, context_path(benchmark, v), indent=None)
    if log:
        for v, rows in out.items():
            log.info("%-10s %d items of %d videos, mean length %d chars, with a transcript %d", v, len(rows), len({x["video"] for x in rows}),
                     sum(len(x["ctx"]["ours"]) for x in rows) // max(1, len(rows)), sum("Transcript:" in x["ctx"]["ours"] for x in rows))
        for v in ("av", "av2", "avl", "avp", "avd"):
            if out.get(v):
                log.info("--- %s, item %s\n%s%s\n%s\ngold %s", v, out[v][0]["id"], out[v][0]["ctx"]["ours"], out[v][0]["question"], out[v][0]["choices_str"], out[v][0]["gold"])
    return out


def selftest():
    a = "Audio tree nodes: sound: dog bark.\nTranscript: hello there"
    assert join("Video analysis.\nline\n\n", a) == "Video analysis.\nline\n" + HEAD + "\n" + a + "\n\n"
    assert join("", a).startswith(HEAD) and join("V\n\n", "") == "V\n\n" and no_transcript(a) == "Audio tree nodes: sound: dog bark."
    assert join_l2r("Audio analysis of the recording:\nAudio graph nodes matched to this recording: speech present.\nTranscript: \"hi\"\n\n", "Video graph nodes matched to these frames: x.") == (
        'Audio info:\nAudio graph nodes matched to this recording: speech present.\nTranscript: "hi"\n\nVideo info:\nVideo graph nodes matched to these frames: x.\n\n')
    assert join_l2r("", "V") == "Video info:\nV\n\n" and join_l2r("", "") == ""
    print("av context self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", choices=("videomme", "dailyomni", "worldsense")); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    _, log = setup_run(f"av_context_{a.benchmark}")
    build(a.benchmark, log)


if __name__ == "__main__":
    main()
