"""The vision LLM that fills the visual template (Qwen3-Omni, the annotator of the audio tree, on images).

    python -m l2r.vision.annotator --benchmark mmstar [--limit 20]
        -> <work>/vision/<benchmark>/raw_<form>.jsonl     the raw answer per image, for the forms image, people, objects,
                                                         text (the text written in the image) and caption (the caption row)

Every file is resumable per image; `oracle()` and `captions()` read them back as validated forms. The model sees the image and the form only: never the question, the options
or the answer of a benchmark item.
"""
from __future__ import annotations

import argparse
import collections
import json
import time

from l2r.common import data, load_config, read_jsonl, setup_run, work
from l2r.dataset import schema as S
from l2r.vision import benchmarks, schema as V

SYSTEM = "You are a careful image annotator. You describe only what can be seen, and you say unsure when you cannot tell."
CAPTION = ("Describe this image in detail in one paragraph: what kind of image it is, the setting, the people and objects with their "
           "colours, numbers and positions, what is happening, and any text written in it. Describe only what is visible.")
MAX_PIXELS = 1280 * 28 * 28


def generate(proc, model, convs: list[list[dict]], max_new: int, **gen) -> list[str]:
    """Greedy answers of a Qwen-Omni model to conversations that hold images and text."""
    import torch
    from qwen_omni_utils import process_mm_info
    texts = [proc.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
    audios, images, _ = process_mm_info(convs, use_audio_in_video=False)
    more = {"audio": audios} if audios else {}                    # sound next to the images (the audio-visual baseline)
    inp = proc(text=texts, images=images, return_tensors="pt", padding=True, **more).to(model.device)
    dtype = next(model.parameters()).dtype
    enc = {k: (v.to(dtype) if hasattr(v, "dtype") and v.dtype.is_floating_point else v) for k, v in inp.items()}
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_audio_in_video=False, **gen)
    ids = g[0] if isinstance(g, (tuple, list)) else g
    return [r.strip() for r in proc.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]


def conversation(image, prompt: str, system: str = SYSTEM, max_pixels: int = MAX_PIXELS) -> list[dict]:
    """One image (a path) or several (a list of paths, e.g. the frames of a video segment in order), then the prompt."""
    images = [image] if isinstance(image, str) else list(image)
    return [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image", "image": i, "max_pixels": max_pixels} for i in images] + [{"type": "text", "text": prompt}]}]


class VisionAnnotator:
    def __init__(self, cfg, log):
        import transformers
        model_id = cfg["models"]["annotator"]
        log.info("loading annotator %s", model_id)
        self.proc = transformers.Qwen3OmniMoeProcessor.from_pretrained(model_id)
        self.m = transformers.Qwen3OmniMoeForConditionalGeneration.from_pretrained(model_id, torch_dtype="auto", device_map="auto").eval()
        self.m.disable_talker(); self.proc.tokenizer.padding_side = "left"

    def ask(self, images: list, prompts: list[str], max_new=900, max_pixels=MAX_PIXELS, **gen) -> list[str]:
        return generate(self.proc, self.m, [conversation(i, p, max_pixels=max_pixels) for i, p in zip(images, prompts)], max_new, return_audio=False, **gen)


FORMS = ("image", "people", "objects", "text", "caption")
MAX_NEW = {"image": 300, "people": 250, "objects": 700, "text": 160, "caption": 300}
GEN = {"text": {"repetition_penalty": 1.15}}          # the text question loops on images with a repeated pattern


def path(benchmark: str, kind: str, part: str = "vision", shard: str = ""):
    """`--shard k/n` jobs write their own file `<kind>.<k>of<n>.jsonl`; readers take every file of the kind."""
    return work(part, benchmark, f"{kind}{'.' + shard.replace('/', 'of') if shard else ''}.jsonl")


def by_image(benchmark: str, kind: str, part: str = "vision") -> dict[str, dict]:
    base = path(benchmark, kind, part)
    return {r["image"]: r for f in sorted(base.parent.glob(f"{kind}.*jsonl")) for r in read_jsonl(f)}


def take(xs: list, shard: str) -> list:
    """`k/n` -> every n-th element from the k-th (1-based)."""
    if not shard:
        return xs
    k, n = map(int, shard.split("/"))
    return xs[k - 1::n]


def fill(A, units: dict, prompt: str, max_new: int, out, log, name: str, batch=8, check=None, max_pixels=MAX_PIXELS, done=(), **gen):
    """One prompt on every unit {key: image path or list of frame paths}, in batches; the raw answers are appended
    to the file `out` as {"image": key, "raw": answer} (resumable per key). `check(raw)` is None for an unusable answer."""
    done = set(done) | {r["image"] for r in read_jsonl(out)}; todo = [k for k in units if k not in done]
    log.info("%s: %d units, %d to do", name, len(units), len(todo))
    if not todo:
        return
    A = A(); bad = failed = 0; t0 = time.time()
    with open(out, "a") as fh:
        for k in range(0, len(todo), batch):
            part = todo[k:k + batch]
            try:
                raws = A.ask([units[i] for i in part], [prompt] * len(part), max_new=max_new, max_pixels=max_pixels, **gen)
            except Exception as e:                                # noqa: BLE001  (an unreadable image, out of memory): one by one
                log.warning("batch failed (%s); one by one", str(e)[:160]); raws = []
                for i in part:
                    try:
                        raws.append(A.ask([units[i]], [prompt], max_new=max_new, max_pixels=max_pixels, **gen)[0])
                    except Exception:                             # noqa: BLE001
                        raws.append(None); failed += 1
            for i, raw in zip(part, raws):
                if raw is not None:
                    bad += check is not None and check(raw) is None
                    fh.write(json.dumps({"image": i, "raw": raw}, ensure_ascii=False) + "\n")
            fh.flush()
            if (k // batch) % 5 == 0:
                log.info("  %s %d/%d  %.1f s/unit  unusable %d  failed %d  | %s", name, k + len(part), len(todo), (time.time() - t0) / (k + len(part)),
                         bad, failed, str(raws[0])[:160].replace("\n", " "))
    log.info("%s done: unusable %d, failed %d", name, bad, failed)


def prompt(schema: dict, form: str) -> str:
    return {"objects": V.objects_prompt(schema), "text": V.TEXT_PROMPT, "caption": CAPTION}.get(form) or V.form_prompt(schema, form)


def parse(schema: dict, form: str, raw: str):
    """A raw answer -> the validated form (None when it is not the JSON asked for)."""
    if form in ("text", "caption"):
        return V.clean_text(raw) if form == "text" else raw.strip()
    d = V.parse_json(raw)
    return None if d is None else V.validate_objects(schema, d) if form == "objects" else S.validate(schema, form, d)


def oracle(benchmark: str) -> dict[str, dict]:
    """{image: {"image": form, "people": form, "objects": {..., "text": str}}} for the images with every answer present."""
    raw = {f: by_image(benchmark, f"raw_{f}") for f in FORMS if f != "caption"}; schema = V.load_schema(); out = {}
    for img in set.intersection(*(set(r) for r in raw.values())):
        forms = {f: parse(schema, f, raw[f][img]["raw"]) for f in ("image", "people", "objects")}
        forms = {f: v for f, v in forms.items() if v is not None}
        forms["objects"] = {**forms.get("objects", {}), "text": parse(schema, "text", raw["text"][img]["raw"])}
        out[img] = forms
    return out


def captions(benchmark: str) -> dict[str, str]:
    return {i: r["raw"].strip() for i, r in by_image(benchmark, "raw_caption").items()}


def dev_first(keys: list[str], items: list[dict], dev: set, field: str) -> list[str]:
    """The images (or videos) of the development items first, so that the development table is ready early."""
    d = {it[field] for it in items if it["id"] in dev}
    return [k for k in keys if k in d] + [k for k in keys if k not in d]


def run(benchmark: str, cfg, log, limit=0, batch=8, shard="", dev_only=False):
    """Every form on every image, one form at a time in batches of images (resumable per form and image)."""
    schema = V.load_schema(); model = []; items = benchmarks.load(benchmark)
    images = list(dict.fromkeys(it["image"] for it in items))[: limit or None]
    dev = set(benchmarks.dev_ids(benchmark, items))
    images = take(dev_first(images, items, dev, "image"), shard)
    if dev_only:
        images = [i for i in images if i in {it["image"] for it in items if it["id"] in dev}]
    units = {i: str(data(i)) for i in images}

    def annotator():
        if not model:
            model.append(VisionAnnotator(cfg, log))
        return model[0]
    for form in FORMS:
        fill(annotator, units, prompt(schema, form), MAX_NEW[form], path(benchmark, f"raw_{form}", shard=shard), log, form, batch,
             check=lambda raw, f=form: parse(schema, f, raw), done=by_image(benchmark, f"raw_{form}"), **GEN.get(form, {}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="k/n: this job takes every n-th image from the k-th and writes its own files")
    ap.add_argument("--dev-only", action="store_true", help="only the images of the development items")
    a = ap.parse_args()
    cfg = load_config(); _, log = setup_run(f"vision_annotator_{a.benchmark}{'_' + a.shard.replace('/', 'of') if a.shard else ''}", cfg)
    run(a.benchmark, cfg, log, a.limit, shard=a.shard, dev_only=a.dev_only)


if __name__ == "__main__":
    main()
