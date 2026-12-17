"""The sound of a benchmark's videos as 16 kHz mono wav files, the input of the audio side.

    python -m l2r.av.audio --benchmark videomme [--groups short] [--dev-only]
        -> <work>/av/<benchmark>/audio/<video stem>.wav   (no file for a video without a sound track)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from l2r.common import data, setup_run, work

SR = 16000


def wav_path(benchmark: str, video: str) -> Path:
    return work("av", benchmark, "audio", f"{Path(video).stem}.wav")


def extract(video: str, out: Path, sr: int = SR) -> float:
    """Write the first sound track of `video` to `out`; its length in seconds, 0.0 when there is none."""
    import av
    import soundfile as sf
    with av.open(str(video)) as c:
        if not c.streams.audio:
            return 0.0
        rs = av.AudioResampler(format="s16", layout="mono", rate=sr); parts = []
        for frame in c.decode(c.streams.audio[0]):
            parts += [f.to_ndarray().reshape(-1) for f in rs.resample(frame)]
        parts += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    if not parts:
        return 0.0
    x = np.concatenate(parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), x, sr, subtype="PCM_16")
    return len(x) / sr


def run(benchmark: str, videos: list[str], log=None) -> dict[str, float]:
    out = {}
    for i, v in enumerate(videos):
        p = wav_path(benchmark, v)
        if p.exists():
            continue
        try:
            out[v] = extract(data(v), p)
        except Exception as e:                                    # a broken track: the video stays without sound
            out[v] = 0.0
            if log:
                log.info("no sound for %s: %s", v, e)
        if log and i % 50 == 0:
            log.info("  %d / %d  %s  %.0f s", i + 1, len(videos), Path(v).name, out[v])
    return out


def selftest():
    import tempfile
    import av
    d = Path(tempfile.mkdtemp()); src = d / "tone.mp4"
    with av.open(str(src), "w") as c:
        s = c.add_stream("aac", rate=44100)
        t = np.arange(44100 * 2) / 44100
        x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        for k in range(0, len(x), 1024):
            f = av.AudioFrame.from_ndarray(x[None, k:k + 1024], format="fltp", layout="mono"); f.sample_rate = 44100; f.pts = k
            for pkt in s.encode(f):
                c.mux(pkt)
        for pkt in s.encode(None):
            c.mux(pkt)
    sec = extract(str(src), d / "tone.wav")
    assert 1.8 < sec < 2.2, sec
    print("av audio self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=("videomme", "dailyomni", "worldsense")); ap.add_argument("--groups", default=""); ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    from l2r.video import benchmarks
    _, log = setup_run(f"av_audio_{a.benchmark}")
    items = benchmarks.load(a.benchmark, a.groups.split(",") if a.groups else None)
    if a.dev_only:
        dev = set(benchmarks.dev_ids(a.benchmark, items)); items = [it for it in items if it["id"] in dev]
    videos = sorted({it["video"] for it in items})
    got = run(a.benchmark, videos, log)
    have = sum(wav_path(a.benchmark, v).exists() for v in videos)
    log.info("done: %d videos, %d with a wav (%d written now, %d without sound)", len(videos), have, sum(s > 0 for s in got.values()), len(videos) - have)


if __name__ == "__main__":
    main()
