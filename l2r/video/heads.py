"""The learned frame tree: small heads on a frozen image encoder fill the nodes that the vision LLM filled in the oracle rows.

    python -m l2r.video.heads features --set openvid            frozen SigLIP2 features of every frame of a pool or benchmark
    python -m l2r.video.heads train --pool openvid               tree vocabulary + heads from the teacher's answers on the pool; held-out report
    python -m l2r.video.heads route --benchmark dailyomni        the nodes of every benchmark video, written as the teacher's answer files
    python -m l2r.video.heads --selftest

Teacher (training only): the vision LLM's answers on the pool (l2r.video.annotator on a pool of l2r.video.pool). At inference no LLM
looks at the frames:
    closed classes   setting, activity, people count, people action, shot, change (segment); genre, subject, production (video);
                     event actions: heads on the mean and spread of the frame features of a segment
    leaves           the tree keeps the leaves the teacher used at least `MIN_LEAF` times under a class; the leaf of a predicted
                     class is the one whose text is closest to the frames (image-text matching of the same frozen encoder)
    objects          names of the tree (multi-label head) with the detector's count for a name it also found (l2r.video.detect);
                     colour by image-text matching
    on-screen text   the detector's text reading
`route` writes `raw_<form>.jsonl` in the form of the teacher's answers, so the contexts and the reader run unchanged.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from l2r.common import load_config, save_json, setup_run, work
from l2r.vision import annotator as A
from l2r.video import annotator as VA, benchmarks, frames

ENCODER = "google/siglip2-so400m-patch14-384"
SINGLE = ("setting", "activity", "people_count", "shot", "change")          # one class per segment
MULTI = ("people_action",)
VIDEO = ("genre", "subject_area", "production")
MIN_LEAF, MAX_LEAVES, MIN_NAME, MAX_NAMES = 2, 200, 6, 600
COUNT5 = ("one", "two", "three", "several", "many")
PERSON = ("person", "man", "woman", "boy", "girl", "child", "people", "player", "baby")


def feature_path(name: str) -> Path:
    return work("video", name, "siglip2.npz")


def model_path() -> Path:
    import os
    return Path(os.environ["L2R_FRAME_HEADS"]) if os.environ.get("L2R_FRAME_HEADS") else work("video", "frame_heads.pt")


class Encoder:
    def __init__(self, log=None):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch; self.proc = AutoProcessor.from_pretrained(ENCODER)
        self.m = AutoModel.from_pretrained(ENCODER, torch_dtype=torch.float16).cuda().eval()
        if log:
            log.info("encoder: %s", ENCODER)

    def images(self, paths: list[str], batch: int = 64) -> np.ndarray:
        from PIL import Image
        out = []
        for i in range(0, len(paths), batch):
            x = self.proc(images=[Image.open(p).convert("RGB") for p in paths[i:i + batch]], return_tensors="pt").to("cuda", self.torch.float16)
            with self.torch.no_grad():
                f = self.m.get_image_features(**x)
            out.append(self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def texts(self, texts: list[str], batch: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            x = self.proc(text=[t.lower() for t in texts[i:i + batch]], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                f = self.m.get_text_features(**x)
            out.append(self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def features(name: str, log, groups=None) -> dict:
    """{"video@segment": [frames, D]} for every segment with frames; cached in one file per set."""
    f = feature_path(name)
    have = dict(np.load(f, allow_pickle=False)) if f.exists() else {}
    vids = list(dict.fromkeys(it["video"] for it in benchmarks.load(name, groups))); units = {}
    for v in vids:
        for g in (frames.manifest(name, v) or {}).get("segments", []):
            units[f"{v}@{g['i']}"] = g["frames"]
    todo = [k for k in units if k not in have]
    log.info("%s: %d segments, %d to encode", name, len(units), len(todo))
    if todo:
        enc = Encoder(log); paths = [p for k in todo for p in units[k]]; x = enc.images(paths); i = 0
        for k in todo:
            have[k] = x[i:i + len(units[k])].astype(np.float16); i += len(units[k])
        np.savez(f, **have)
    return {k: have[k].astype(np.float32) for k in units if k in have}


def pooled(x: np.ndarray) -> np.ndarray:
    """Frames of one segment [n, D] -> mean and spread [2D]."""
    return np.concatenate([x.mean(0), x.std(0)])


def count5(n: int) -> str:
    return "" if n < 1 else COUNT5[n - 1] if n <= 3 else "several" if n <= 6 else "many"


# ---------------------------------------------------------------- the teacher's answers as training targets

def targets(pool: str) -> tuple[dict, dict]:
    """-> ({"video@segment": {"single": {attr: class}, "multi": {attr: [classes]}, "leaves": {attr: [[class, leaf]]}, "names": [...],
    "objects": [...], "events": [...]}}, {video: {"single": {...}, "leaves": {...}}})."""
    seg, vid = {}, {}
    for v, o in VA.oracle(pool).items():
        if o.get("video"):
            vid[v] = {"single": {a: o["video"]["values"][a] for a in VIDEO if isinstance(o["video"]["values"].get(a), str)}, "leaves": o["video"].get("leaves", {})}
        for g in o["segments"]:
            s = g.get("segment") or {}; vals = s.get("values", {})
            seg[f"{v}@{g['i']}"] = {"single": {a: vals[a] for a in SINGLE if isinstance(vals.get(a), str)}, "multi": {a: vals.get(a) or [] for a in MULTI},
                                    "leaves": s.get("leaves", {}), "objects": (g.get("objects") or {}).get("objects", []),
                                    "events": (g.get("events") or {}).get("events", [])}
    return seg, vid


def vocabulary(schema: dict, seg: dict, vid: dict) -> dict:
    """The tree: classes from the schema, and the leaves, object names and event phrases the teacher used often enough on the pool."""
    leaves = defaultdict(Counter); names, cat, who, detail = Counter(), defaultdict(Counter), Counter(), defaultdict(Counter)
    for t in list(seg.values()) + list(vid.values()):
        for a, pairs in t["leaves"].items():
            for c, leaf in pairs:
                leaves[f"{a}|{c}"][leaf.lower()] += 1
    for t in seg.values():
        for o in t["objects"]:
            names[o["name"]] += 1; cat[o["name"]][o.get("is") or ""] += 1
        for e in t["events"]:
            who[e["who"]] += 1
            if e.get("detail"):
                detail[e["action"]][e["detail"].lower()] += 1
    reg = lambda r: {a: [v.lower() for v in f["values"]] for a, f in schema["regions"][r]["attributes"].items()}
    return {"classes": {**reg("segment"), **reg("video"), "action": [a.lower() for a in schema["events"]["actions"]]},
            "leaves": {k: [x for x, n in c.most_common(MAX_LEAVES) if n >= MIN_LEAF] for k, c in leaves.items()},
            "names": [x for x, n in names.most_common(MAX_NAMES) if n >= MIN_NAME], "category": {x: cat[x].most_common(1)[0][0] for x in names},
            "who": [x for x, n in who.most_common(300) if n >= 3], "detail": {a: [x for x, n in c.most_common(MAX_LEAVES) if n >= MIN_LEAF] for a, c in detail.items()},
            "colours": [c.lower() for c in schema["objects"]["properties"]["colour"]]}


# ---------------------------------------------------------------- heads

def build_net(dim: int, sizes: dict):
    import torch
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Sequential(torch.nn.Linear(dim, 1024), torch.nn.GELU(), torch.nn.Dropout(0.2))
            self.heads = torch.nn.ModuleDict({k: torch.nn.Linear(1024, n) for k, n in sizes.items()})

        def forward(self, x):
            h = self.trunk(x)
            return {k: m(h) for k, m in self.heads.items()}
    return Net()


def fit(X: np.ndarray, Y: dict, kinds: dict, train: np.ndarray, log, epochs: int = 40, tag: str = ""):
    """Y[k]: class index per row (-1 = no label) for a single-choice head, a 0/1 matrix for a multi-label head."""
    import torch
    torch.manual_seed(0); net = build_net(X.shape[1], {k: (len(v) if isinstance(v, list) else v) for k, v in kinds.items()}).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01); x = torch.tensor(X, dtype=torch.float32).cuda()
    y = {k: torch.tensor(v).cuda() for k, v in Y.items()}; idx = torch.tensor(np.where(train)[0]).cuda()
    for ep in range(epochs):
        net.train(); perm = idx[torch.randperm(len(idx), device="cuda")]; tot = 0.0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]; out = net(x[b]); loss = 0.0
            for k, o in out.items():
                t = y[k][b]
                if t.dim() == 1:
                    if (t >= 0).any():
                        loss = loss + torch.nn.functional.cross_entropy(o[t >= 0], t[t >= 0])
                else:
                    loss = loss + 3.0 * torch.nn.functional.binary_cross_entropy_with_logits(o, t.float())
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        if ep % 10 == 0 or ep == epochs - 1:
            log.info("  %s epoch %d  loss %.3f", tag, ep, tot / max(1, len(perm) // 256 + 1))
    return net.eval()


def predict(net, X: np.ndarray) -> dict:
    import torch
    with torch.no_grad():
        out = net(torch.tensor(X, dtype=torch.float32).cuda())
    return {k: (torch.softmax(o, -1) if k not in MULTI_HEADS else torch.sigmoid(o)).cpu().numpy() for k, o in out.items()}


MULTI_HEADS = ("people_action", "action", "names")


def best_threshold(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best = (0.5, 0.0)
    for t in np.arange(0.1, 0.75, 0.05):
        tp = float(((p > t) & (y > 0)).sum()); f1 = 2 * tp / max(1.0, float((p > t).sum() + (y > 0).sum()))
        if f1 > best[1]:
            best = (float(t), f1)
    return best


def train(pool: str, log):
    import torch
    schema = VA.load_schema(); seg, vid = targets(pool); voc = vocabulary(schema, seg, vid); F = features(pool, log)
    keys = [k for k in seg if k in F]; clips = sorted({k.rsplit("@", 1)[0] for k in keys}); rng = np.random.RandomState(0)
    held = set(rng.choice(clips, max(1, len(clips) // 10), replace=False)); tr = np.array([k.rsplit("@", 1)[0] not in held for k in keys])
    log.info("pool %s: %d segments of %d clips (%d clips held out); tree: %d object names, %d leaves, %d event details", pool, len(keys), len(clips), len(held),
             len(voc["names"]), sum(map(len, voc["leaves"].values())), sum(map(len, voc["detail"].values())))
    X = np.stack([pooled(F[k]) for k in keys]); C = voc["classes"]; Y, kinds = {}, {}
    for a in SINGLE:
        kinds[a] = C[a]; Y[a] = np.array([C[a].index(seg[k]["single"][a]) if seg[k]["single"].get(a) in C[a] else -1 for k in keys])
    for a in MULTI:
        kinds[a] = C[a]; Y[a] = np.array([[c in seg[k]["multi"][a] for c in C[a]] for k in keys], dtype=np.float32)
    kinds["action"] = C["action"]; Y["action"] = np.array([[c in {e["action"] for e in seg[k]["events"]} for c in C["action"]] for k in keys], dtype=np.float32)
    kinds["names"] = voc["names"]; Y["names"] = np.array([[n in {o["name"] for o in seg[k]["objects"]} for n in voc["names"]] for k in keys], dtype=np.float32)
    net = fit(X, Y, kinds, tr, log, tag="segment"); P = predict(net, X[~tr]); rows, thr = [], {}
    for a in SINGLE:
        y = Y[a][~tr]; ok = y >= 0; maj = Counter(Y[a][tr][Y[a][tr] >= 0]).most_common(1)[0][0]
        rows.append((a, "accuracy", float((P[a].argmax(1)[ok] == y[ok]).mean()), float((y[ok] == maj).mean()), int(ok.sum())))
    for a in MULTI_HEADS:
        thr[a], f1 = best_threshold(P[a], Y[a][~tr]); rows.append((a, f"F1 at {thr[a]:.2f}", f1, 0.0, int((~tr).sum())))
    # the video level: one row per clip, the mean of its segments
    vkeys = [v for v in vid if any(k.rsplit("@", 1)[0] == v for k in keys)]; by = defaultdict(list)
    for k in keys:
        by[k.rsplit("@", 1)[0]].append(F[k])
    VX = np.stack([pooled(np.concatenate(by[v])) for v in vkeys]); vtr = np.array([v not in held for v in vkeys]); VY, vkinds = {}, {}
    for a in VIDEO:
        vkinds[a] = C[a]; VY[a] = np.array([C[a].index(vid[v]["single"][a]) if vid[v]["single"].get(a) in C[a] else -1 for v in vkeys])
    vnet = fit(VX, VY, vkinds, vtr, log, tag="video"); VP = predict(vnet, VX[~vtr])
    for a in VIDEO:
        y = VY[a][~vtr]; ok = y >= 0; maj = Counter(VY[a][vtr][VY[a][vtr] >= 0]).most_common(1)[0][0]
        rows.append((a, "accuracy", float((VP[a].argmax(1)[ok] == y[ok]).mean()), float((y[ok] == maj).mean()), int(ok.sum())))
    # leaves: is the teacher's leaf the closest of the tree's leaves under the same class? (held-out segments, leaves that are in the tree)
    enc = Encoder(log); texts = sorted({x for v in voc["leaves"].values() for x in v} | {x for v in voc["detail"].values() for x in v} | set(voc["who"])
                                       | {f"a {c} {n}" for n in voc["names"] for c in voc["colours"]})
    T = dict(zip(texts, enc.texts(texts))); hit = n = 0
    for k, t in zip(keys, tr):
        if not t:
            for a, pairs in seg[k]["leaves"].items():
                for c, leaf in pairs:
                    cand = voc["leaves"].get(f"{a}|{c}", [])
                    if leaf.lower() in cand and len(cand) > 1:
                        n += 1; hit += cand[int(np.argmax(np.stack([T[x] for x in cand]) @ F[k].mean(0)))] == leaf.lower()
    rows.append(("leaf (matching among the class's leaves)", "accuracy", hit / max(1, n), 0.0, n))
    torch.save({"segment": net.state_dict(), "video": vnet.state_dict(), "kinds": kinds, "vkinds": vkinds, "voc": voc, "thr": thr, "dim": X.shape[1],
                "text": {k: v.astype(np.float16) for k, v in T.items()}, "pool": pool, "encoder": ENCODER}, model_path())
    out = [f"# Frame-tree heads on {ENCODER}, pool {pool}: held-out clips ({len(held)} of {len(clips)})", "",
           "Targets are the teacher's answers (vision LLM), so this is agreement with the teacher, not accuracy against people.", "",
           "| node | measure | heads | most frequent class | n |", "|---|---|---|---|---|"]
    out += [f"| {a} | {m} | {100 * v:.1f} | {100 * b:.1f} | {n} |" for a, m, v, b, n in rows]
    out += ["", f"Tree from the pool: {len(voc['names'])} object names, {sum(map(len, voc['leaves'].values()))} leaves under {len(voc['leaves'])} classes, "
                f"{sum(map(len, voc['detail'].values()))} event details, {len(voc['who'])} event subjects."]
    Path(work("results", "frame_heads.md")).write_text("\n".join(out) + "\n"); log.info("\n".join(out)); log.info("saved %s", model_path())


# ---------------------------------------------------------------- inference: the nodes of a benchmark video

def closest(T: dict, cand: list[str], x: np.ndarray) -> str:
    cand = [c for c in cand if c in T]
    return cand[int(np.argmax(np.stack([T[c].astype(np.float32) for c in cand]) @ x))] if cand else ""


def detected(rows: list[dict]) -> tuple[Counter, list[str], str]:
    """The detector's frames of one segment -> (largest count per label, region phrases, the text read)."""
    cnt, reg, txt = Counter(), [], []
    for r in rows:
        for lab, n in Counter(o["label"].lower() for o in r.get("od", [])).items():
            cnt[lab] = max(cnt[lab], n)
        reg += [" ".join(o["label"].lower().split()) for o in sorted(r.get("regions", []), key=lambda o: -o["area"])]
        if r.get("ocr"):
            txt.append(r["ocr"])
    return cnt, list(dict.fromkeys(reg)), " | ".join(dict.fromkeys(txt))[:400]


def segment_nodes(ck: dict, P: dict, i: int, x: np.ndarray, det: list[dict]) -> dict:
    """One segment -> {"segment": form, "objects": form, "events": form, "text": str} in the teacher's answer format."""
    voc, T, thr = ck["voc"], ck["text"], ck["thr"]; C = voc["classes"]; m = x.mean(0); form = {}
    pick = lambda a, c: closest(T, voc["leaves"].get(f"{a}|{c}", []), m)
    for a in SINGLE:
        c = C[a][int(P[a][i].argmax())]
        form[a] = {"is": c, "detail": pick(a, c)} if f"{a}|{c}" in voc["leaves"] else c
    acts = [C["people_action"][j] for j in np.argsort(-P["people_action"][i])[:3] if P["people_action"][i][j] > thr["people_action"]]
    if not acts and form.get("people_count") not in ("no people", {"is": "no people"}):
        acts = [C["people_action"][int(P["people_action"][i].argmax())]]
    form["people_action"] = [] if str(form.get("people_count")) == "no people" else [{"is": c, "detail": pick("people_action", c)} for c in acts]
    cnt, reg, text = detected(det); objs = []
    for j in np.argsort(-P["names"][i])[:6]:
        if P["names"][i][j] > thr["names"]:
            n = voc["names"][j]; k = max([v for lab, v in cnt.items() if lab == n or n in lab.split()] or [0])
            col = closest(T, [f"a {c} {n}" for c in voc["colours"]], m)
            objs.append({"name": n, "is": voc["category"].get(n, ""), "count": count5(k) or "one", "colour": col.split(" ")[1] if col else ""})
    for lab, k in cnt.most_common(6):                              # things the detector found that the name head did not
        if len(objs) < 6 and not any(o["name"] == lab or o["name"] in lab.split() for o in objs):
            objs.append({"name": lab, "is": voc["category"].get(lab, "person" if lab in PERSON else "other object"), "count": count5(k), "colour": ""})
    who0 = next((r for r in reg if any(w in r.split() for w in PERSON)), "") or closest(T, voc["who"], m); ev = []
    for j in np.argsort(-P["action"][i])[:3]:
        if P["action"][i][j] > thr["action"]:
            a = C["action"][j]; ev.append({"who": who0, "action": a, "detail": closest(T, voc["detail"].get(a, []), m), "to": ""})
    return {"segment": form, "objects": {"objects": objs}, "events": {"events": ev}, "text": text or "none"}


def video_nodes(ck: dict, VP: dict, x: np.ndarray, segs: list[dict]) -> tuple[dict, dict]:
    voc, T = ck["voc"], ck["text"]; C = voc["classes"]; m = x.mean(0); form = {}
    for a in VIDEO:
        c = C[a][int(VP[a][0].argmax())]
        form[a] = {"is": c, "detail": closest(T, voc["leaves"].get(f"{a}|{c}", []), m)} if f"{a}|{c}" in voc["leaves"] else c
    best = {}
    for s in segs:                                                # the cast: every object of the segments once, with its largest count
        for o in s["objects"]["objects"]:
            b = best.setdefault(o["name"], dict(o))
            if COUNT5.index(o["count"] or "one") > COUNT5.index(b["count"] or "one"):
                b["count"] = o["count"]
    cast = [{"name": o["name"], "is": o["is"], "count": {"several": "five", "many": "more than ten"}.get(o["count"], o["count"]), "look": o.get("colour", ""), "does": ""}
            for o in list(best.values())[:10]]
    return form, {"cast": cast}


def route(benchmark: str, log, groups=None):
    import torch
    from l2r.video import detect
    ck = torch.load(model_path(), weights_only=False); F = features(benchmark, log, groups); det = detect.by_video(benchmark)
    net = build_net(ck["dim"], {k: len(v) for k, v in ck["kinds"].items()}).cuda(); net.load_state_dict(ck["segment"]); net.eval()
    vnet = build_net(ck["dim"], {k: len(v) for k, v in ck["vkinds"].items()}).cuda(); vnet.load_state_dict(ck["video"]); vnet.eval()
    vids = list(dict.fromkeys(it["video"] for it in benchmarks.load(benchmark, groups))); out = defaultdict(list); n = 0
    for v in vids:
        m = frames.manifest(benchmark, v); keys = [f"{v}@{g['i']}" for g in (m or {}).get("segments", [])]
        if not keys or not all(k in F for k in keys):
            continue
        rows = defaultdict(list)
        for r in det.get(v, []):
            rows[r["image"].rsplit("@", 1)[0]].append(r)
        P = predict(net, np.stack([pooled(F[k]) for k in keys])); segs = [segment_nodes(ck, P, i, F[k], rows.get(k, [])) for i, k in enumerate(keys)]
        allx = np.concatenate([F[k] for k in keys]); vform, cast = video_nodes(ck, predict(vnet, pooled(allx)[None]), allx, segs)
        out["video"].append({"image": v, "raw": json.dumps(vform)}); out["cast"].append({"image": v, "raw": json.dumps(cast)})
        for k, s in zip(keys, segs):
            for f in ("segment", "objects", "events"):
                out[f].append({"image": k, "raw": json.dumps(s[f])})
            out["text"].append({"image": k, "raw": s["text"]})
        n += 1
    for f, rs in out.items():
        with open(A.path(benchmark, f"raw_{f}", VA.PART), "w") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    log.info("%s: nodes of %d of %d videos written (heads of pool %s; detector rows for %d videos); example: %s", benchmark, n, len(vids), ck["pool"], len(det),
             json.dumps(segs[0])[:600] if n else "")


def selftest():
    assert count5(0) == "" and count5(2) == "two" and count5(5) == "several" and count5(9) == "many"
    assert pooled(np.ones((4, 3), np.float32)).tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    T = {"kitchen": np.array([1.0, 0.0], np.float16), "forest": np.array([0.0, 1.0], np.float16)}
    assert closest(T, ["kitchen", "forest", "missing"], np.array([0.1, 0.9], np.float32)) == "forest" and closest(T, [], np.zeros(2)) == ""
    cnt, reg, txt = detected([{"od": [{"label": "Person"}, {"label": "person"}], "regions": [{"label": "man in red", "area": 0.3}], "ocr": "EXIT"},
                              {"od": [{"label": "person"}], "regions": [], "ocr": "EXIT"}])
    assert cnt["person"] == 2 and reg == ["man in red"] and txt == "EXIT"
    t, f1 = best_threshold(np.array([[0.9, 0.2], [0.4, 0.1]]), np.array([[1, 0], [1, 0]])); assert f1 == 1.0 and t < 0.4
    print("frame heads self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", nargs="?", choices=("features", "train", "route")); ap.add_argument("--set", default=""); ap.add_argument("--pool", default="openvid")
    ap.add_argument("--benchmark", default=""); ap.add_argument("--groups", default=""); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    cfg = load_config(); _, log = setup_run(f"video_heads_{a.step}_{a.set or a.benchmark or a.pool}", cfg); g = a.groups.split(",") if a.groups else None
    if a.step == "features":
        features(a.set, log, g)
    elif a.step == "train":
        train(a.pool, log)
    else:
        route(a.benchmark, log, g)


if __name__ == "__main__":
    main()
