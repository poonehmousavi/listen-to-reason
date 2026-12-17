"""A video benchmark as an audio benchmark: the same items, with the sound track of the video as the `audio`.

`l2r.benchmarks.load("videomme")` returns these, so the audio pipeline (python -m l2r.retrieve.context --benchmark
videomme --run) runs on them unchanged. Only the videos whose sound was extracted (python -m l2r.av.audio) are kept.
"""
from __future__ import annotations

from l2r.av.audio import wav_path


def load_audio(name: str) -> list[dict]:
    from l2r.video import benchmarks
    out = []
    for it in benchmarks.load(name):
        w = wav_path(name, it["video"])
        if w.exists():
            out.append({**it, "audio": str(w)})
    assert out, f"no sound track of {name} found; run python -m l2r.av.audio --benchmark {name}"
    return out
