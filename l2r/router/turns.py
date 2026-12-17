"""Speaker turns with times: who speaks when, from which the tree reads how many people speak, how many of them are
men and women, how many turns there are and who speaks first.

The tree's speaker-count node was one class per clip with no times. This head works on a fine grid (1.5 s windows
every 0.5 s) of frozen speaker embeddings (ECAPA-TDNN; WavLM x-vectors as the alternative) and has two small trained parts:

    same-speaker scorer   a pair of windows -> same voice or not (an MLP on the pair's embeddings)
    gender head           one window -> male or female voice

Windows are grouped by the scorer (average-link clustering, threshold tuned on held-out clips), runs of windows of
one group are turns, and the counts follow from the turns:

    Speaker turns: [0.0-4.5 s] speaker 1 (male); [4.5-9.0 s] speaker 2 (female); [9.0-12.5 s] speaker 1 (male).
    In total 2 speakers (1 male, 1 female), 3 turns.

Training clips are synthetic conversations with KNOWN turns, made from training speech only (LibriSpeech dev,
RAVDESS, IEMOCAP utterances; no benchmark audio): 1-6 speakers, turns of 1.5-6 s, gaps, some overlap, some
background noise (ESC-50). Speakers are split train / held out.

    python -m l2r.router.turns train [--clips 3000]     # -> <ckpt>/turns/head_<encoder>.pt, held-out report <work>/results/turns_heldout_<encoder>.md
    python -m l2r.router.turns apply --benchmark mmau --base <contexts>/mmau.json
        -> <work>/turns/mmau.json (the turns of every clip with speech) and the contexts <work>/contexts/mmau_base.json (a copy)
           and mmau_turns.json (the same with the turns line before the transcript), for l2r.reason.reader
    python -m l2r.router.turns selftest
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import random
import re

import numpy as np

from l2r.common import ckpt, setup_run, work

SR = 16000
WIN, HOP = 1.5, 0.5
DS = os.environ.get("L2R_DATASET_DIR", "dataset")                        # the folder with the speech corpora
IEMOCAP = os.environ.get("L2R_IEMOCAP_DIR", "data/IEMOCAP_full_release")
LIBRI_TRAIN = "/network/datasets/librispeech.var/librispeech_extract/extract/LibriSpeech"   # train-clean-100: 251 more speakers with known gender
AMI = "/network/datasets/ami/amicorpus"          # real meetings, 3 to 5 people, speaker segments by hand
MIN_TURN = 1.0                                 # a run of windows shorter than this is not a turn


# ------------------------------------------------------------------------------------- training speech: speakers and gender
def speakers() -> tuple[dict[str, list[str]], dict[str, str]]:
    """-> ({speaker id: utterance paths}, {speaker id: "male" | "female"}) over the training speech with known gender."""
    utt, sex = {}, {}
    libri = {}
    for f in (f"{DS}/LibriSpeech_dev/LibriSpeech/SPEAKERS.TXT", f"{LIBRI_TRAIN}/SPEAKERS.TXT"):
        if os.path.exists(f):
            for line in open(f, errors="ignore"):
                m = re.match(r"\s*(\d+)\s*\|\s*([MF])\s*\|", line)
                if m:
                    libri[m.group(1)] = "male" if m.group(2) == "M" else "female"
    for p in glob.glob(f"{DS}/LibriSpeech_dev/LibriSpeech/dev-*/*/*/*.flac") + glob.glob(f"{LIBRI_TRAIN}/train-clean-100/*/*/*.flac"):
        s = p.split("/")[-3]
        if s in libri:
            utt.setdefault("libri:" + s, []).append(p); sex["libri:" + s] = libri[s]
    for p in glob.glob(f"{DS}/RAVDESS/Actor_*/*.wav"):
        a = p.split("/")[-2]; k = "ravdess:" + a
        utt.setdefault(k, []).append(p); sex[k] = "male" if int(a.split("_")[1]) % 2 else "female"
    for p in glob.glob(f"{IEMOCAP}/Session*/sentences/wav/*/*.wav"):
        m = re.match(r"(Ses\d+)[FM]_.*_([FM])\d+\.wav$", os.path.basename(p))
        if m:
            k = f"iemocap:{m.group(1)}{m.group(2)}"
            utt.setdefault(k, []).append(p); sex[k] = "male" if m.group(2) == "M" else "female"
    utt = {k: sorted(v) for k, v in utt.items() if len(v) >= 2}
    return utt, {k: sex[k] for k in utt}


def split_of(spk: str) -> str:
    return "val" if int(hashlib.md5(spk.encode()).hexdigest()[:6], 16) % 5 == 0 else "train"


def _load(path: str, cache: dict) -> np.ndarray:
    if path not in cache:
        import librosa
        y = librosa.load(path, sr=SR, mono=True)[0]
        y, _ = librosa.effects.trim(y, top_db=30)
        cache[path] = y.astype(np.float32)
        if len(cache) > 4000:
            cache.pop(next(iter(cache)))
    return cache[path]


def conversation(rng: random.Random, n: int, utt: dict, ids: list[str], cache: dict, noise: list[str]):
    """A clip in which exactly `n` speakers talk -> (waveform, turns [(t0, t1, speaker id)])."""
    who = rng.sample(ids, n)
    gains = {s: 10 ** (rng.uniform(-6, 3) / 20) for s in who}
    order = list(who); rng.shuffle(order)
    for _ in range(rng.randint(0, max(0, 2 * n))):
        s = rng.choice(who)
        if s != order[-1]:
            order.append(s)
    target = rng.uniform(6, 30); out = np.zeros(0, np.float32); turns = []
    for k, s in enumerate(order):
        y = _load(rng.choice(utt[s]), cache)
        for _ in range(5):
            if len(y) >= 1.5 * SR:
                break
            y = _load(rng.choice(utt[s]), cache)
        if len(y) < 0.5 * SR:
            y = np.resize(y, int(1.5 * SR)) if len(y) else np.zeros(int(1.5 * SR), np.float32)
        d = int(rng.uniform(1.5, 6.0) * SR); a = rng.randint(0, max(0, len(y) - d)); seg = y[a:a + d] * gains[s]
        if k and rng.random() < 0.15:                                     # an overlap with the previous turn
            o = min(len(out), len(seg), int(rng.uniform(0.3, 1.0) * SR)); t0 = (len(out) - o) / SR
            out[len(out) - o:] += seg[:o]; seg = seg[o:]
        else:
            out = np.concatenate([out, np.zeros(int(rng.uniform(0.05, 0.6) * SR), np.float32)]); t0 = len(out) / SR
        out = np.concatenate([out, seg]); turns.append((t0, len(out) / SR, s))
        if len(out) > target * SR and k >= n - 1:
            break
    if noise and rng.random() < 0.3:
        z = _load(rng.choice(noise), cache); z = np.resize(z, len(out))
        snr = rng.uniform(5, 20); p_s = float(np.mean(out ** 2)) + 1e-9; p_n = float(np.mean(z ** 2)) + 1e-9
        out = out + z * np.sqrt(p_s / (p_n * 10 ** (snr / 10)))
    return out / (float(np.abs(out).max()) or 1.0) * 0.9, turns


# ------------------------------------------------------------------------------------- the grid
def grid(dur: float) -> list[tuple[float, float]]:
    """The windows of a clip: 1.5 s every 0.5 s; a clip shorter than one window is one window."""
    out, t = [], 0.0
    while t + WIN <= dur + 1e-6:
        out.append((t, t + WIN)); t += HOP
    return out or [(0.0, max(dur, 0.1))]


def window_labels(turns: list[tuple], wins: list[tuple]) -> list:
    """The speaker of each window: the one who talks for at least 70% of it and nobody else for more than 20%; else None."""
    out = []
    for a, b in wins:
        tot = {}
        for t0, t1, s in turns:
            o = max(0.0, min(b, t1) - max(a, t0))
            if o > 0:
                tot[s] = tot.get(s, 0.0) + o
        top = max(tot, key=tot.get) if tot else None
        ok = top is not None and tot[top] >= 0.7 * (b - a) and all(v <= 0.2 * (b - a) for k, v in tot.items() if k != top)
        out.append(top if ok else None)
    return out


def voiced(y: np.ndarray, wins: list[tuple]) -> np.ndarray:
    """Windows with sound: RMS at least 15% of the clip's loud level (the tree's speech node gates real clips)."""
    r = np.array([float(np.sqrt(np.mean(y[int(a * SR): int(b * SR)] ** 2) + 1e-12)) for a, b in wins])
    return r >= 0.15 * np.percentile(r, 90)


class XVector:
    def __init__(self):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.torch = torch; self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        mid = "microsoft/wavlm-base-plus-sv"
        self.fe = AutoFeatureExtractor.from_pretrained(mid); self.m = WavLMForXVector.from_pretrained(mid).to(self.dev).eval()

    def __call__(self, y: np.ndarray, wins: list[tuple], bs: int = 64) -> np.ndarray:
        segs = [y[int(a * SR): int(b * SR)] for a, b in wins]; out = []
        for i in range(0, len(segs), bs):
            inp = self.fe(segs[i:i + bs], sampling_rate=SR, return_tensors="pt", padding=True).to(self.dev)
            with self.torch.no_grad():
                out.append(self.m(**inp).embeddings.float().cpu().numpy())
        X = np.vstack(out)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


class Ecapa:
    """Frozen ECAPA-TDNN (VoxCeleb) embeddings of the windows, from SpeechBrain."""

    def __init__(self):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.torch = torch; self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": self.dev},
                                                savedir=str(work("pretrained", "spkrec-ecapa-voxceleb")))

    def __call__(self, y: np.ndarray, wins: list[tuple], bs: int = 64) -> np.ndarray:
        segs = [y[int(a * SR): int(b * SR)] for a, b in wins]; out = []
        for i in range(0, len(segs), bs):
            part = segs[i:i + bs]; L = max(len(x) for x in part)
            x = self.torch.tensor(np.stack([np.pad(x, (0, L - len(x))) for x in part]), dtype=self.torch.float32, device=self.dev)
            rel = self.torch.tensor([len(x) / L for x in part], device=self.dev)
            with self.torch.no_grad():
                out.append(self.m.encode_batch(x, rel).squeeze(1).float().cpu().numpy())
        X = np.vstack(out)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


ENCODERS = {"wavlm_sv": XVector, "ecapa": Ecapa}


# ------------------------------------------------------------------------------------- the two heads
def pair_features(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Symmetric features of window pairs: |a - b|, a * b, cosine."""
    return np.concatenate([np.abs(a - b), a * b, (a * b).sum(-1, keepdims=True)], -1).astype(np.float32)


def make_heads(d: int):
    import torch.nn as nn
    same = nn.Sequential(nn.Linear(2 * d + 1, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
    gender = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
    return same, gender


def distances(E: np.ndarray, same) -> np.ndarray:
    """[n, n] distance = 1 - p(same voice) from the scorer."""
    import torch
    n = len(E); i, j = np.triu_indices(n, 1); D = np.zeros((n, n), np.float32)
    if len(i):
        with torch.no_grad():
            p = torch.sigmoid(same(torch.tensor(pair_features(E[i], E[j])))).squeeze(-1).numpy()
        D[i, j] = D[j, i] = 1.0 - p
    return D


def cluster(D: np.ndarray, tau: float, min_windows: int = 1) -> np.ndarray:
    """Average-link groups of the windows; two groups merge while their mean distance is below `tau`. A group with
    fewer than `min_windows` windows is not a speaker: its windows join the nearest large group."""
    n = len(D)
    if n == 1:
        return np.zeros(1, int)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    lab = fcluster(linkage(squareform(D, checks=False), "average"), tau, "distance") - 1
    size = np.bincount(lab); big = [g for g in range(len(size)) if size[g] >= min_windows]
    if not big:
        big = [int(size.argmax())]
    for k in range(n):
        if lab[k] not in big:
            lab[k] = min(big, key=lambda g: float(D[k, lab == g].mean()))
    return lab


def decode(wins: list[tuple], lab: np.ndarray, is_male: np.ndarray, keep: np.ndarray) -> dict:
    """Window groups -> {"turns": [{"t0", "t1", "speaker", "gender"}], "speakers", "male", "female"}. Speakers are numbered
    in order of first appearance; a run shorter than MIN_TURN joins nothing and is dropped; a speaker needs one turn."""
    runs = []
    for k, (a, b) in enumerate(wins):
        if not keep[k]:
            continue
        mid = (a + b) / 2
        if runs and runs[-1]["lab"] == lab[k] and mid - runs[-1]["last"] <= HOP + 1e-6:
            runs[-1]["t1"] = mid + HOP / 2; runs[-1]["last"] = mid; runs[-1]["idx"].append(k)
        else:
            runs.append({"lab": lab[k], "t0": max(0.0, mid - HOP / 2), "t1": mid + HOP / 2, "last": mid, "idx": [k]})
    if runs:                                                       # the first and last run reach the ends of their windows
        runs[0]["t0"] = wins[runs[0]["idx"][0]][0]; runs[-1]["t1"] = wins[runs[-1]["idx"][-1]][1]
    runs = [r for r in runs if r["t1"] - r["t0"] >= MIN_TURN]
    merged = []
    for r in runs:                                                 # runs of one group next to each other after the drop
        if merged and merged[-1]["lab"] == r["lab"] and r["t0"] - merged[-1]["t1"] <= 1.0:
            merged[-1]["t1"] = r["t1"]; merged[-1]["idx"] += r["idx"]
        else:
            merged.append(dict(r))
    order, turns = {}, []
    for r in merged:
        order.setdefault(r["lab"], len(order) + 1)
    male = {g: float(np.mean([is_male[k] for r in merged if r["lab"] == g for k in r["idx"]])) >= 0.5 for g in order}
    for r in merged:
        turns.append({"t0": round(r["t0"], 1), "t1": round(r["t1"], 1), "speaker": order[r["lab"]], "gender": "male" if male[r["lab"]] else "female"})
    return {"turns": turns, "speakers": len(order), "male": sum(male.values()), "female": len(order) - sum(male.values())}


def line(d: dict, max_turns: int = 40) -> str:
    """The node text of a clip's turns."""
    if not d["turns"]:
        return ""
    t = "; ".join(f"[{x['t0']:.1f}-{x['t1']:.1f} s] speaker {x['speaker']} ({x['gender']})" for x in d["turns"][:max_turns])
    more = f"; and {len(d['turns']) - max_turns} more turns" if len(d["turns"]) > max_turns else ""
    s = "speaker" if d["speakers"] == 1 else "speakers"
    return (f"Speaker turns: {t}{more}.\nIn total {d['speakers']} {s} ({d['male']} male, {d['female']} female), "
            f"{len(d['turns'])} turn{'s' if len(d['turns']) != 1 else ''}.")


# ------------------------------------------------------------------------------------- training and the held-out report
def ami_meetings() -> dict[str, dict]:
    """meeting -> {"wav", "segs": [(t0, t1, speaker)], "sex": {speaker: male / female}}; the speaker is the corpus-wide name."""
    import zipfile
    z = zipfile.ZipFile(f"{AMI}/ami_public_manual_1.6.2.zip"); names = set(z.namelist()); out = {}
    for m in re.finditer(r'<meeting [^>]*observation="(\w+)"[^>]*>(.*?)</meeting>', z.read("corpusResources/meetings.xml").decode("latin-1"), re.S):
        obs, wav = m.group(1), f"{AMI}/{m.group(1)}/audio/{m.group(1)}.Mix-Headset.wav"
        if not os.path.exists(wav) or os.path.getsize(wav) < 1e6:
            continue
        segs, sex = [], {}
        for sp in re.finditer(r"<speaker [^>]*>", m.group(2)):
            agent, name = re.search(r'nxt_agent="(\w)"', sp.group(0)), re.search(r'global_name="(\w+)"', sp.group(0))
            f = f"segments/{obs}.{agent.group(1)}.segments.xml" if agent and name else ""
            if f not in names or name.group(1)[0] not in "MF":
                continue
            who = "ami" + name.group(1); sex[who] = "male" if name.group(1)[0] == "M" else "female"
            segs += [(float(a), float(b), who) for a, b in re.findall(r'transcriber_start="([\d.]+)" transcriber_end="([\d.]+)"', z.read(f).decode("utf-8", "ignore")) if float(b) > float(a)]
        if segs:
            out[obs] = {"wav": wav, "segs": sorted(segs), "sex": sex}
    return out


def ami_split(obs: str) -> str:
    """By meeting series (ES2002a-d share their four people), so no speaker is on both sides: train / tune / test."""
    h = int(hashlib.md5(obs[:6].encode()).hexdigest()[:6], 16) % 10
    return "test" if h < 2 else "tune" if h < 4 else "train"


def ami_turns(segs: list[tuple], t0: float, t1: float, min_talk: float = 1.0) -> list[tuple]:
    """The segments of a cut of a meeting, on the cut's clock; a speaker with less than `min_talk` seconds is not counted."""
    cut = [(max(a, t0) - t0, min(b, t1) - t0, s) for a, b, s in segs if b > t0 and a < t1]
    tot = {}
    for a, b, s in cut:
        tot[s] = tot.get(s, 0.0) + b - a
    return [(a, b, s) for a, b, s in cut if tot[s] >= min_talk]


def ami_clips(rng, n_clips: int, meetings: dict, split: str, xv, log) -> list[dict]:
    """Cuts of 8 to 40 s from the meetings of one split, in the form of make_clips."""
    import soundfile as sf
    obs = sorted(o for o in meetings if ami_split(o) == split); out = []
    while obs and len(out) < n_clips:
        m = meetings[rng.choice(obs)]; dur = rng.uniform(8, 40); end = max(s[1] for s in m["segs"])
        t0 = rng.uniform(0, max(1.0, end - dur)); turns = ami_turns(m["segs"], t0, t0 + dur)
        if not turns:
            continue
        y = sf.read(m["wav"], start=int(t0 * SR), frames=int(dur * SR), dtype="float32", always_2d=True)[0].mean(1)
        if len(y) < SR * 4:
            continue
        wins = grid(len(y) / SR)
        out.append({"n": len({s for _, _, s in turns}), "turns": turns, "wins": wins, "E": xv(y, wins), "lab": window_labels(turns, wins), "voiced": voiced(y, wins), "dur": len(y) / SR})
        if len(out) % 500 == 0:
            log.info("  meeting clips (%s): %d / %d", split, len(out), n_clips)
    return out


def make_clips(rng, n_clips: int, utt, ids, noise, xv, log, name: str) -> list[dict]:
    cache, out = {}, []
    for i in range(n_clips):
        n = 1 + i % 6 if len(ids) >= 6 else 1 + i % max(1, len(ids))
        y, turns = conversation(rng, n, utt, ids, cache, noise)
        wins = grid(len(y) / SR)
        out.append({"n": n, "turns": turns, "wins": wins, "E": xv(y, wins), "lab": window_labels(turns, wins), "voiced": voiced(y, wins), "dur": len(y) / SR})
        if i % 500 == 0:
            log.info("  %s clips: %d / %d", name, i, n_clips)
    return out


def score_clip(c: dict, d: dict, sex: dict) -> dict:
    """One held-out clip against its true turns."""
    spk = list(dict.fromkeys(s for _, _, s in c["turns"])); true_m = sum(sex[s] == "male" for s in spk)
    tt = [c["turns"][0]]                                           # true turns: consecutive turns of one speaker are one
    for t in c["turns"][1:]:
        tt[-1] = (tt[-1][0], t[1], t[2]) if t[2] == tt[-1][2] else tt[-1]
        if t[2] != tt[-1][2]:
            tt.append(t)
    first_true = sex[c["turns"][0][2]]
    return {"n": len(spk), "count": d["speakers"] == len(spk), "within1": abs(d["speakers"] - len(spk)) <= 1,
            "male": d["male"] == true_m, "female": d["female"] == len(spk) - true_m,
            "turns": len(d["turns"]) == len(tt), "turns1": abs(len(d["turns"]) - len(tt)) <= 1,
            "first": bool(d["turns"]) and d["turns"][0]["gender"] == first_true}


def train(log, n_clips: int = 3000, seed: int = 0, encoder: str = "ecapa"):
    import torch
    import torch.nn.functional as F
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    utt, sex = speakers(); noise = sorted(glob.glob(f"{DS}/ESC-50/audio/*.wav"))
    ids = {s: sorted(k for k in utt if split_of(k) == s) for s in ("train", "val")}
    log.info("speakers with known gender: %d train, %d held out (%s); male %d, female %d", len(ids["train"]), len(ids["val"]),
             {src: sum(k.startswith(src) for k in utt) for src in ("libri", "ravdess", "iemocap")}, sum(v == "male" for v in sex.values()), sum(v == "female" for v in sex.values()))
    xv = ENCODERS[encoder](); log.info("frozen speaker encoder: %s", encoder)
    tr = make_clips(rng, n_clips, utt, ids["train"], noise, xv, log, "train")
    va = make_clips(rng, max(300, n_clips // 5), utt, ids["val"], noise, xv, log, "held-out")
    tune, test = va[: len(va) // 2], va[len(va) // 2:]
    meet = ami_meetings(); real = {}
    for m in meet.values():
        sex.update(m["sex"])
    for sp, k in (("train", n_clips // 2), ("tune", 300), ("test", 400)):
        real[sp] = ami_clips(rng, k, meet, sp, xv, log)
    log.info("real meetings: %d (%s); clips %s; speakers per test clip %s", len(meet), {sp: sum(ami_split(o) == sp for o in meet) for sp in real},
             {sp: len(v) for sp, v in real.items()}, dict(sorted({n: sum(c["n"] == n for c in real["test"]) for n in range(1, 7)}.items())))
    tr = tr + real["train"]

    def pairs(clips, per_clip: int = 60):
        A, B, Y = [], [], []
        for c in clips:
            ok = [k for k, s in enumerate(c["lab"]) if s is not None]
            if len(ok) < 2:
                continue
            i = nrng.choice(ok, per_clip); j = nrng.choice(ok, per_clip); m = i != j
            A.append(c["E"][i[m]]); B.append(c["E"][j[m]]); Y.append(np.array([c["lab"][a] == c["lab"][b] for a, b in zip(i[m], j[m])], np.float32))
        return pair_features(np.vstack(A), np.vstack(B)), np.concatenate(Y)

    def singles(clips):
        X = np.vstack([c["E"][[k for k, s in enumerate(c["lab"]) if s is not None]] for c in clips if any(s is not None for s in c["lab"])])
        y = np.array([sex[s] == "male" for c in clips for s in c["lab"] if s is not None], np.float32)
        return X, y
    d = tr[0]["E"].shape[1]; same, gender = make_heads(d)
    for name, head, (X, y), (Xv, yv) in (("same-speaker scorer", same, pairs(tr), pairs(tune + real["tune"])), ("gender head", gender, singles(tr), singles(tune + real["tune"]))):
        X, y, Xv, yv = map(torch.tensor, (X, y, Xv, yv)); opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
        pw = (1 - y.mean()) / y.mean().clamp_min(1e-3)
        for ep in range(15):
            head.train(); perm = torch.randperm(len(X))
            for b in range(0, len(perm), 512):
                ix = perm[b:b + 512]; loss = F.binary_cross_entropy_with_logits(head(X[ix]).squeeze(-1), y[ix], pos_weight=pw)
                opt.zero_grad(); loss.backward(); opt.step()
            head.eval()
            with torch.no_grad():
                pv = (head(Xv).squeeze(-1) > 0).float()
            if ep % 5 == 4:
                log.info("%s: epoch %d, %d training examples (positive %.2f), held-out accuracy %.3f (positives %.3f, negatives %.3f)", name, ep + 1, len(X),
                         float(y.mean()), float((pv == yv).float().mean()), float((pv[yv == 1] == 1).float().mean()), float((pv[yv == 0] == 0).float().mean()))
        head.eval()

    def run(c, tau, mw=1):
        with torch.no_grad():
            is_male = (torch.sigmoid(gender(torch.tensor(c["E"]))).squeeze(-1).numpy() >= 0.5)
        keep = c["voiced"]; idx = np.where(keep)[0]; lab = np.full(len(c["wins"]), -1)
        if len(idx):
            if "D" not in c:
                c["D"] = distances(c["E"][idx], same)
            lab[idx] = cluster(c["D"], tau, mw)
        return decode(c["wins"], lab, is_male, keep)
    best = None
    for mw in (1, 2, 3, 4, 6):                                       # the settings, on the tuning half of the held-out clips
        for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            syn = float(np.mean([score_clip(c, run(c, tau, mw), sex)["count"] for c in tune]))
            rl = float(np.mean([score_clip(c, run(c, tau, mw), sex)["count"] for c in real["tune"]])) if real["tune"] else syn
            acc = (syn + rl) / 2
            log.info("min windows %d, tau %.1f: exact speaker count on the tuning clips: synthetic %.3f, meetings %.3f, mean %.3f", mw, tau, syn, rl, acc)
            best = (acc, tau, mw) if best is None or acc > best[0] else best
    tau, mw = best[1], best[2]
    keys = ("count", "within1", "male", "female", "turns", "turns1", "first")
    names = {"count": "speaker count exact", "within1": "speaker count within one", "male": "number of male speakers exact", "female": "number of female speakers exact",
             "turns": "number of turns exact", "turns1": "number of turns within one", "first": "gender of the first speaker"}
    md = [f"# Speaker turns head: held-out report\n\nFrozen encoder {encoder}; grouping threshold {tau} and at least {mw} windows per speaker, tuned on {len(tune)} synthetic and "
          f"{len(real['tune'])} meeting clips of other speakers. In a meeting cut a speaker counts with at least 1 s of speech; people talk over each other, so the turn rows are loose there.\n"]
    for title, clips in ((f"{len(test)} synthetic conversations of {len(ids['val'])} speakers never used in training", test), (f"{len(real['test'])} cuts (8-40 s) of real meetings (AMI) never used in training", real["test"])):
        rows = [score_clip(c, run(c, tau, mw), sex) for c in clips]
        err = [run(c, tau, mw)["speakers"] - c["n"] for c in clips]
        md += [f"## {title}\n", "| measure | all | " + " | ".join(f"{n} spk" for n in range(1, 7)) + " |", "|---|---|" + "---|" * 6]
        for k in keys:
            md.append(f"| {names[k]} | {100 * np.mean([r[k] for r in rows]):.1f} | " + " | ".join(
                f"{100 * np.mean([r[k] for r in rows if r['n'] == n]):.0f}" if any(r["n"] == n for r in rows) else "-" for n in range(1, 7)) + " |")
        md += ["", f"Count error (head minus true): mean {np.mean(err):+.2f}; too many on {100 * np.mean([e > 0 for e in err]):.0f}% of the clips, too few on {100 * np.mean([e < 0 for e in err]):.0f}%.", ""]
    ex = test[1]; md += ["", "Example (true turns, then the head's line):", "```", "; ".join(f"[{a:.1f}-{b:.1f}] {s} ({sex[s]})" for a, b, s in ex["turns"]), line(run(ex, tau, mw)), "```"]
    out = work("results", f"turns_heldout_{encoder}.md"); out.write_text("\n".join(md) + "\n"); log.info("\n%s", "\n".join(md))
    p = ckpt("turns", f"head_{encoder}.pt"); p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"same": same.state_dict(), "gender": gender.state_dict(), "d": d, "tau": tau, "min_windows": mw, "encoder": encoder, "win": WIN, "hop": HOP}, p)
    log.info("-> %s and %s", p, out)


class Turns:
    """The trained head on one clip: waveform -> turns."""

    def __init__(self, encoder: str = "ecapa"):
        import torch
        ck = torch.load(ckpt("turns", f"head_{encoder}.pt"), map_location="cpu")
        self.same, self.gender = make_heads(ck["d"]); self.same.load_state_dict(ck["same"]); self.gender.load_state_dict(ck["gender"])
        self.same.eval(); self.gender.eval(); self.tau, self.mw = ck["tau"], ck.get("min_windows", 1); self.xv = ENCODERS[encoder](); self.torch = torch

    def __call__(self, y: np.ndarray) -> dict:
        wins = grid(len(y) / SR); E = self.xv(y, wins); keep = voiced(y, wins); idx = np.where(keep)[0]; lab = np.full(len(wins), -1)
        with self.torch.no_grad():
            is_male = self.torch.sigmoid(self.gender(self.torch.tensor(E))).squeeze(-1).numpy() >= 0.5
        if len(idx):
            lab[idx] = cluster(distances(E[idx], self.same), self.tau, self.mw)
        return decode(wins, lab, is_male, keep)


def with_turns(ctx: str, text: str) -> str:
    """The turns line before the transcript (or at the end of a context without one)."""
    if not text:
        return ctx
    k = ctx.find("Transcript:")
    return ctx.rstrip("\n") + "\n" + text + "\n\n" if k < 0 else ctx[:k].rstrip("\n") + "\n" + text + "\n" + ctx[k:]


SPEAKER_Q = re.compile(r"\b(speakers?|voices?|people|persons?|individuals?|participants?|male|female|man|woman|men|women|gender|who|whom|whose|talks?|speaks?|says?|said|"
                       r"turns?|interrupts?|conversation|dialogue|first|second|third|last|before|after|when|how long|how many|number of|order|sequence)\b", re.I)


def asks_about_speakers(question: str) -> bool:
    """The question side of the node: serve the turns line only when the question is about who speaks, how many, or when."""
    return bool(SPEAKER_Q.search(question or ""))


def apply(benchmark: str, base: str, log, encoder: str = "ecapa", max_sec: float = 600.0):
    """Turns for every clip whose base context has a transcript (the clip has speech), and the two reader contexts."""
    import librosa
    from l2r import benchmarks
    from l2r.common import data, load_json, save_json
    from l2r.retrieve.context import context_path
    rows = load_json(base); audio = {str(it["id"]): it["audio"] for it in benchmarks.load(benchmark)}
    out_f = work("turns", f"{benchmark}.json"); done = load_json(out_f) if out_f.exists() else {}
    head = None; n_speech = 0
    for i, x in enumerate(rows):
        a = audio.get(str(x["id"]))
        if a is None or "Transcript:" not in x["ctx"]["ours"]:
            continue
        n_speech += 1
        if a not in done:
            head = head or Turns(encoder)
            y = librosa.load(str(data(a)), sr=SR, mono=True, duration=max_sec)[0]
            done[a] = head(y.astype(np.float32)) if len(y) >= SR // 2 else {"turns": [], "speakers": 0, "male": 0, "female": 0}
            if len(done) % 100 == 0:
                log.info("  %d clips  %s", len(done), line(done[a]).replace("\n", " | ")[:200]); save_json(done, out_f, indent=None)
    save_json(done, out_f, indent=None)
    new = [{**x, "ctx": {**x["ctx"], "ours": with_turns(x["ctx"]["ours"], line(done[audio[str(x["id"])]]) if audio.get(str(x["id"])) in done and "Transcript:" in x["ctx"]["ours"] else "")}} for x in rows]
    gated = [n if asks_about_speakers(x.get("question", "")) else x for x, n in zip(rows, new)]
    save_json(rows, context_path(benchmark, "base"), indent=None); save_json(new, context_path(benchmark, "turns"), indent=None); save_json(gated, context_path(benchmark, "turns_gated"), indent=None)
    log.info("%s: the gated context serves the line on %d items", benchmark, sum(a["ctx"]["ours"] != b["ctx"]["ours"] for a, b in zip(rows, gated)))
    hist = {}
    for d in done.values():
        hist[d["speakers"]] = hist.get(d["speakers"], 0) + 1
    log.info("%s: %d items, %d with speech, %d contexts changed; speakers per clip %s", benchmark, len(rows), n_speech,
             sum(a["ctx"]["ours"] != b["ctx"]["ours"] for a, b in zip(rows, new)), dict(sorted(hist.items())))
    k = next((j for j, (a, b) in enumerate(zip(rows, new)) if a["ctx"]["ours"] != b["ctx"]["ours"]), None)
    if k is not None:
        log.info("--- item %s\n%s%s", new[k]["id"], new[k]["ctx"]["ours"], new[k]["question"])


def selftest():
    assert asks_about_speakers("How many speakers are there?") and asks_about_speakers("Who speaks first?") and not asks_about_speakers("What is the genre of the music?")
    assert ami_turns([(0, 5, "a"), (4, 4.5, "b"), (9, 30, "c")], 2, 12) == [(0, 3, "a"), (7, 10, "c")] and ami_split("ES2002a") == ami_split("ES2002d")
    assert with_turns("Nodes: x.\nTranscript: hi\n\n", "T.") == "Nodes: x.\nT.\nTranscript: hi\n\n" and with_turns("Nodes: x.\n\n", "T.") == "Nodes: x.\nT.\n\n" and with_turns("a", "") == "a"
    wins = grid(6.0)
    assert wins[0] == (0.0, 1.5) and abs(wins[-1][1] - 6.0) < 1e-6 and len(wins) == 10 and grid(0.8) == [(0.0, 0.8)]
    turns = [(0.0, 3.0, "a"), (3.0, 6.0, "b")]
    lab = window_labels(turns, wins)
    assert lab[0] == "a" and lab[-1] == "b" and None in lab, lab
    g = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]); male = np.array([True] * 5 + [False] * 5)
    d = decode(wins, g, male, np.ones(10, bool))
    assert d["speakers"] == 2 and d["male"] == 1 and d["female"] == 1 and len(d["turns"]) == 2, d
    assert d["turns"][0] == {"t0": 0.0, "t1": 3.0, "speaker": 1, "gender": "male"} and d["turns"][1]["t1"] == 6.0, d
    assert line(d) == "Speaker turns: [0.0-3.0 s] speaker 1 (male); [3.0-6.0 s] speaker 2 (female).\nIn total 2 speakers (1 male, 1 female), 2 turns.", line(d)
    back = decode(wins, np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0]), np.ones(10, bool), np.ones(10, bool))
    assert back["speakers"] == 2 and [t["speaker"] for t in back["turns"]] == [1, 2, 1] and back["male"] == 2, back
    a = np.eye(4, dtype=np.float32)[[0, 0, 1]]; D = np.array([[0, .1, .9], [.1, 0, .9], [.9, .9, 0]], np.float32)
    assert len(set(cluster(D, 0.5, 2))) == 1                     # one stray window is not a speaker
    assert list(cluster(D, 0.5)) in ([0, 0, 1], [1, 1, 0]) and pair_features(a[:1], a[2:]).shape == (1, 9) and line({"turns": [], "speakers": 0}) == ""
    print("turns self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("step", choices=["train", "apply", "selftest"])
    ap.add_argument("--benchmark", default="mmau"); ap.add_argument("--base", default="", help="apply: the contexts to add the turns line to")
    ap.add_argument("--clips", type=int, default=3000); ap.add_argument("--encoder", default="ecapa", choices=list(ENCODERS))
    a = ap.parse_args()
    if a.step == "selftest":
        return selftest()
    _, log = setup_run(f"turns_{a.step}")
    if a.step == "apply":
        return apply(a.benchmark, a.base, log, a.encoder)
    train(log, a.clips, encoder=a.encoder)


if __name__ == "__main__":
    main()
