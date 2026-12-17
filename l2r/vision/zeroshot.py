"""Zero-shot routing of an image into the visual tree: no annotator and no trained head.

    python -m l2r.vision.zeroshot --benchmark mmstar [--limit 20]
        -> <work>/vision/<benchmark>/zeroshot.jsonl     per image: the encoders' raw scores and the text the OCR read

The scores are kept raw; `forms()` turns them into the forms of l2r.vision.annotator with the serving rules below
(RULES, or <work>/vision/<benchmark>/zeroshot_rules.json when it exists), so the rules can be set on the development
items without running the encoders again.

A frozen image-text encoder (SigLIP 2) scores every class of every attribute as a text prompt against the image:
  single-choice attribute   softmax over its classes; the top class is served at probability >= `tau`
  multiple-choice attribute the classes at probability >= `tau_multi`, at most `top_k`
  objects                   a fixed vocabulary (the 80 COCO names under the schema's categories), scored on the whole image
                            and on a 3 x 3 grid; an object is served at sigmoid probability >= `tau_object`, with the grid
                            cell where it scores highest as its position
  text                      a frozen OCR model (GOT-OCR 2)
Scene attributes are served for photographs only, the subject area for the other image types, and the people region
only when people are seen. Count, colour and relations are not served: nothing here can read them.
"""
from __future__ import annotations

import argparse
import json
import re

from l2r.common import data, load_config, load_json, setup_run
from l2r.dataset import schema as S
from l2r.vision import annotator, benchmarks, schema as V

SIGLIP = "google/siglip2-so400m-patch14-384"
OCR = "stepfun-ai/GOT-OCR-2.0-hf"
RULES = {"tau": 0.5, "tau_multi": 0.3, "top_k": 3, "tau_object": 0.2, "max_objects": 10}
PROMPT = {"image.type": "this image is a {}", "image.setting": "a picture taken {}", "image.time_of_day": "a picture taken at {}",
          "image.weather": "a picture taken in {} weather", "image.viewpoint": "a picture taken {}", "image.colour_style": "a {} image",
          "image.activity": "a picture of people {}", "image.mood": "an image with a {} mood", "image.subject_area": "an image about {}",
          "people.count": "a picture with {}", "people.who": "a picture of a {}", "people.age_group": "a picture of a {}",
          "people.expression": "a person who is {}", "people.action": "a person who is {}", "people.clothing": "a person in {}"}
PHOTO_ONLY = ("image.setting", "image.time_of_day", "image.weather", "image.viewpoint", "image.activity")
POSITIONS = ("top left", "top centre", "top right", "middle left", "centre", "middle right", "bottom left", "bottom centre", "bottom right")
OBJECTS = {
    "person": ["person"],
    "animal": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "vehicle": ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
    "furniture": ["bench", "chair", "couch", "bed", "dining table", "toilet"],
    "food or drink": ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"],
    "plant": ["potted plant", "tree", "flower"],
    "electronic device": ["tv", "laptop", "computer mouse", "remote control", "keyboard", "cell phone", "microwave", "oven", "toaster", "refrigerator",
                          "hair drier"],
    "clothing or accessory": ["backpack", "umbrella", "handbag", "tie", "suitcase"],
    "tool or utensil": ["fork", "knife", "spoon", "scissors", "toothbrush"],
    "sports equipment": ["frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket"],
    "toy": ["teddy bear"],
    "sign or text": ["traffic light", "stop sign", "parking meter", "street sign"],
    "container": ["bottle", "wine glass", "cup", "bowl", "vase", "sink"],
    "building or structure": ["building", "bridge", "fire hydrant"],
    "artwork or decoration": ["clock", "book"],
}


NAMES = [n for ns in OBJECTS.values() for n in ns]


def cells(img):
    """The 3 x 3 grid of an image, row by row (the order of POSITIONS)."""
    w, h = img.size
    return [img.crop((c * w // 3, r * h // 3, (c + 1) * w // 3, (r + 1) * h // 3)) for r in range(3) for c in range(3)]


def serve(schema: dict, logits: dict, obj_prob, rules=RULES) -> dict:
    """Scores -> the forms. `logits[attr]` is a tensor over the classes of the attribute for the whole image;
    `obj_prob` is a (10, n_objects) tensor of sigmoid probabilities: the whole image, then the nine cells."""
    forms = {r: {"values": {}, "leaves": {}} for r in V.REGIONS}; scores = {}
    for region in V.REGIONS:
        for name, a in S.fields(schema, region):
            p = logits[f"{region}.{name}"].softmax(-1); vals = [v.lower() for v in a["values"]]
            scores[f"{region}.{name}"] = [round(float(x), 3) for x in p]
            if a.get("multi"):
                top = [i for i in p.argsort(descending=True)[: rules["top_k"]].tolist() if p[i] >= rules["tau_multi"]]
                if top:
                    forms[region]["values"][name] = [vals[i] for i in top]
            elif p.max() >= rules["tau"]:
                forms[region]["values"][name] = vals[int(p.argmax())]
    photo = forms["image"]["values"].get("type") == "photograph"
    for attr in (PHOTO_ONLY if not photo else ("image.subject_area",)):
        forms["image"]["values"].pop(attr.split(".")[1], None)
    if forms["people"]["values"].get("count") in (None, "no people"):
        forms["people"]["values"] = {k: v for k, v in forms["people"]["values"].items() if k == "count"}
    names = [(c, n) for c, ns in OBJECTS.items() for n in ns]; objs = []
    for j in obj_prob[0].argsort(descending=True).tolist():
        if obj_prob[0, j] < rules["tau_object"] or len(objs) >= rules["max_objects"]:
            break
        cell = int(obj_prob[1:, j].argmax())
        e = {"name": names[j][1], "is": names[j][0], "p": round(float(obj_prob[0, j]), 3)}
        if obj_prob[1 + cell, j] >= rules["tau_object"]:
            e["position"] = POSITIONS[cell]
        objs.append(e)
    forms["objects"] = {"objects": objs, "relations": [], "off": 0}
    return {"forms": forms, "scores": scores}


def readable(text: str) -> str:
    """OCR output on an image without text is a stray letter or digit: keep it only when it holds two words or eight characters."""
    t = " ".join(str(text or "").split())
    return t[: V.MAX_TEXT] if len(re.findall(r"[^\W\d_]{3,}", t)) >= 2 or len(re.sub(r"\W", "", t)) >= 8 else ""


def rules(benchmark: str) -> dict:
    f = annotator.path(benchmark, "zeroshot_rules").with_suffix(".json")
    return {**RULES, **(load_json(f) if f.exists() else {})}


def forms(schema: dict, rec: dict, r: dict = RULES) -> dict:
    """A stored record -> the forms."""
    import torch
    f = serve(schema, {a: torch.tensor(v) for a, v in rec["logits"].items()}, torch.tensor(rec["objects"]), r)["forms"]
    f["objects"]["text"] = readable(rec.get("text"))
    return f


class Encoders:
    def __init__(self, schema: dict, log, ocr=True):
        import torch
        from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
        self.torch = torch; self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("loading %s", SIGLIP)
        self.proc = AutoProcessor.from_pretrained(SIGLIP); self.m = AutoModel.from_pretrained(SIGLIP, torch_dtype=torch.float16).to(self.dev).eval()
        self.attrs = [(f"{r}.{n}", [PROMPT[f"{r}.{n}"].format(v.lower()) for v in a["values"]]) for r in V.REGIONS for n, a in S.fields(schema, r)]
        texts = [t for _, ts in self.attrs for t in ts] + [f"a photo of a {n}" for ns in OBJECTS.values() for n in ns]
        with torch.no_grad():
            t = self.m.get_text_features(**self.proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(self.dev))
        self.text = t / t.norm(dim=-1, keepdim=True)
        self.ocr = None
        if ocr:
            log.info("loading %s", OCR)
            self.ocr_proc = AutoProcessor.from_pretrained(OCR); self.ocr = AutoModelForImageTextToText.from_pretrained(OCR, torch_dtype=torch.float16).to(self.dev).eval()

    def scores(self, img) -> tuple[dict, object]:
        torch = self.torch
        with torch.no_grad():
            x = self.proc(images=[img] + cells(img), return_tensors="pt").to(self.dev)
            e = self.m.get_image_features(pixel_values=x["pixel_values"].to(torch.float16))
            lg = ((e / e.norm(dim=-1, keepdim=True)) @ self.text.T * self.m.logit_scale.exp() + self.m.logit_bias).float().cpu()
        logits, k = {}, 0
        for attr, ts in self.attrs:
            logits[attr] = lg[0, k:k + len(ts)]; k += len(ts)
        return logits, lg[:, k:].sigmoid()

    def read(self, img) -> str:
        if self.ocr is None:
            return ""
        torch = self.torch
        with torch.no_grad():
            x = self.ocr_proc(img, return_tensors="pt").to(self.dev)
            x = {k: (v.to(torch.float16) if v.dtype.is_floating_point else v) for k, v in x.items()}
            g = self.ocr.generate(**x, do_sample=False, tokenizer=self.ocr_proc.tokenizer, stop_strings="<|im_end|>", max_new_tokens=400)
        return " ".join(self.ocr_proc.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True).split())[: V.MAX_TEXT]


def run(benchmark: str, log, limit=0, ocr=True):
    from PIL import Image
    schema = V.load_schema()
    images = list(dict.fromkeys(it["image"] for it in benchmarks.load(benchmark)))[: limit or None]
    done = annotator.by_image(benchmark, "zeroshot"); todo = [i for i in images if i not in done]
    log.info("%s: %d images, %d to route", benchmark, len(images), len(todo))
    if not todo:
        return
    E = Encoders(schema, log, ocr)
    with annotator.path(benchmark, "zeroshot").open("a") as fh:
        for k, rel in enumerate(todo):
            try:
                img = Image.open(data(rel)).convert("RGB")
                logits, obj = E.scores(img)
                rec = {"image": rel, "logits": {a: [round(float(x), 3) for x in v] for a, v in logits.items()},
                       "objects": [[round(float(x), 4) for x in row] for row in obj], "text": E.read(img)}
            except Exception as e:                                # noqa: BLE001
                log.warning("failed on %s (%s)", rel, str(e)[:200]); continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            if k % 100 == 0:
                log.info("  %d/%d  top objects %s  %s", k + 1, len(todo), sorted(((round(float(p), 3), n) for p, n in zip(obj[0], NAMES)), reverse=True)[:5],
                         json.dumps(forms(schema, rec), ensure_ascii=False)[:300])
    log.info("zero-shot routing done")


def selftest():
    import torch
    schema = V.load_schema()
    logits = {f"{r}.{n}": torch.zeros(len(a["values"])) for r in V.REGIONS for n, a in S.fields(schema, r)}
    logits["image.type"][0] = 9.0; logits["image.weather"][2] = 9.0; logits["image.subject_area"][0] = 9.0; logits["people.count"][0] = 9.0
    logits["people.who"][1] = 9.0
    n = sum(map(len, OBJECTS.values())); prob = torch.zeros(10, n); prob[0, 2] = 0.9; prob[7, 2] = 0.8; prob[0, 5] = 0.3
    f = serve(schema, logits, prob)["forms"]
    assert f["image"]["values"] == {"type": "photograph", "weather": "rainy"} and f["people"]["values"] == {"count": "no people"}, f
    assert f["objects"]["objects"] == [{"name": "cat", "is": "animal", "p": 0.9, "position": "bottom left"}, {"name": "sheep", "is": "animal", "p": 0.3}], f
    rec = {"logits": {a: v.tolist() for a, v in logits.items()}, "objects": prob.tolist(), "text": "A"}
    assert forms(schema, rec)["objects"]["objects"][0]["name"] == "cat" and forms(schema, rec)["objects"]["text"] == ""
    assert forms(schema, rec, {**RULES, "tau_object": 0.5})["objects"]["objects"] == [{"name": "cat", "is": "animal", "p": 0.9, "position": "bottom left"}]
    assert readable("a lamy stock photo") == "a lamy stock photo" and readable("888") == "" and readable("EXIT 12345") == "EXIT 12345"
    assert set(PROMPT) == set(logits) and set(OBJECTS) <= {c.lower() for c in schema["objects"]["categories"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()
    _, log = setup_run(f"vision_zeroshot_{a.benchmark}", load_config())
    run(a.benchmark, log, a.limit, not a.no_ocr)


if __name__ == "__main__":
    main()
