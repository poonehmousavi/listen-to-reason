"""Visual benchmarks, in the item shape of l2r/benchmarks.py with `image` in place of `audio`.

    mmstar    MMStar, 1,500 multiple-choice items       data/MMStar/      (Lin-Chen/MMStar, downloaded on first use)

    python -m l2r.vision.benchmarks mmstar            # load, report, and write the development ids if they are missing
"""
from __future__ import annotations

import random
import re
from collections import Counter

from l2r.benchmarks import LETTERS, _item, _norm
from l2r.common import data, load_json, resolve, save_json

BENCHMARKS = ("mmstar",)
N_DEV = 300
_SPLIT = re.compile(r"(?:^|,\s*|\n\s*)([A-H]):\s*")
_CHOICES = re.compile(r"(?:Hint:[^\n]*\n)?\s*Question:\s*(.*?)\n\s*Choices:\s*\n(.*)$", re.S)
_PAREN = re.compile(r"(?:^|\n)\s*\(([A-H])\)\s*")


def split_question(text: str) -> tuple[str, dict]:
    """The two forms of MMStar, `<question>\\nOptions: A: x, B: y, ...` and `Hint: ...\\nQuestion: <question>\\nChoices:\\n(A) x\\n(B) y`
    -> (question, {a: x, b: y}); (text, {}) when the options are in neither form. Options given as `nan` are dropped."""
    m = _CHOICES.match(text.strip())
    if m:
        q = m.group(1).strip(); p = _PAREN.split(m.group(2).strip())
    else:
        parts = re.split(r"\n?\s*Options:\s*", text, maxsplit=1)
        if len(parts) != 2:
            return text.strip(), {}
        q = parts[0].strip(); p = _SPLIT.split(parts[1].strip())
    keys, vals = p[1::2], [v.strip().rstrip(",").strip() for v in p[2::2]]
    if len(keys) < 2 or "".join(keys) != LETTERS[:len(keys)].upper() or p[0].strip() or not all(vals):
        return text.strip(), {}
    return q, {k.lower(): v for k, v in zip(keys, vals) if v.lower() != "nan"}


def load_mmstar() -> list[dict]:
    """MMStar: images are written once to data/MMStar/images/, the item table to data/MMStar/items.json. An item
    whose options cannot be split keeps them inside the question text (letters a-d)."""
    meta = data("MMStar", "items.json")
    if not meta.exists():
        from datasets import load_dataset
        out = data("MMStar", "images"); out.mkdir(parents=True, exist_ok=True)
        rows = []
        for r in load_dataset("Lin-Chen/MMStar", split="val"):
            p = out / f"{r['index']}.jpg"
            if not p.exists():
                r["image"].convert("RGB").save(p, quality=95)
            rows.append({k: r[k] for k in ("index", "question", "answer", "category", "l2_category")})
        save_json(rows, meta)
    items = []
    for r in load_json(meta):
        q, opts = split_question(r["question"]); gold = str(r["answer"]).strip().lower()
        if opts and gold not in opts:
            continue
        items.append(_item(str(r["index"]), "", r["category"], q, opts or {L: "" for L in "abcd"}, gold, _norm, r["category"], r["l2_category"],
                           cstr=None if opts else "", image=f"MMStar/images/{r['index']}.jpg", split_ok=bool(opts)))
    return items


def load(name: str) -> list[dict]:
    assert name in BENCHMARKS, f"unknown benchmark {name!r} (known: {BENCHMARKS})"
    items = {"mmstar": load_mmstar}[name]()
    assert items, f"no item of {name} found under {data()}"
    return items


def dev_ids(name: str, items: list[dict], seed: int = 0) -> list[str]:
    """The development items (assets/dev_items/<name>.json): a fixed random draw, written once."""
    f = resolve(f"assets/dev_items/{name}.json")
    if not f.exists():
        ids = sorted(it["id"] for it in items); random.Random(seed).shuffle(ids)
        save_json(sorted(ids[:N_DEV]), f, indent=None)
    return load_json(f)


def selftest():
    q, o = split_question("Which one?\nOptions: A: The cat is on the mat., B: beneath, with a comma, C: x, D: y")
    assert q == "Which one?" and o == {"a": "The cat is on the mat.", "b": "beneath, with a comma", "c": "x", "d": "y"}, (q, o)
    q, o = split_question("Hint: Please answer, e.g., A, B, C, D, at the end.\nQuestion: Is it (_) past six?\nChoices:\n(A) (0, 0)\n(B) No\n(C) nan\n(D) nan")
    assert q == "Is it (_) past six?" and o == {"a": "(0, 0)", "b": "No"}, (q, o)
    assert split_question("What is shown? (A) x (B) y")[1] == {} and split_question("Q\nOptions: A: x, C: y")[1] == {}


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or BENCHMARKS:
        its = load(name); dev = dev_ids(name, its)
        print(f"{name}: {len(its)} items, {len({i['image'] for i in its})} images, {len(dev)} development items, "
              f"{sum(not i['split_ok'] for i in its)} with unsplit options, gold {dict(Counter(i['gold'] for i in its))}, "
              f"groups {dict(Counter(i['group'] for i in its))}")
        print("example:", {k: its[0][k] for k in ("id", "image", "question", "choices_str", "gold", "sub_category")})
