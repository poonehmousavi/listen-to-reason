"""The frozen text reader on the visual contexts (l2r.reason.reader with a system line for images).

    python -m l2r.vision.reason --benchmark mmstar --reader qwen2.5-7b [--variants blind,oracle,oracle_swap,caption]
        -> <work>/results/<reader>_<variant>.json, and the table <work>/results/vision_<benchmark>_<reader>.md
"""
from __future__ import annotations

import os

import argparse

import yaml

from l2r.common import load_json, resolve, work
from l2r.reason import reader as R
from l2r.vision import benchmarks, context

SYSTEM = "You are an expert at reasoning about images and the things they show."


def from_predictions(benchmark: str, name: str, variant: str):
    """The row of a variant from its saved answers (<reader>_<variant>.<benchmark>.pred.json); None when there are none."""
    f = work("results", f"{name}_{variant}.{benchmark}.pred.json")
    if not f.exists():
        return None
    from l2r.video import benchmarks as vb
    mod = vb if benchmark in vb.BENCHMARKS else benchmarks
    items = {str(it["id"]): it for it in mod.load(benchmark)}; dev = set(map(str, mod.dev_ids(benchmark, list(items.values()))))
    p = [x for x in load_json(f) if str(x["id"]) in items]
    acc = lambda rows: round(sum(x["ours"] == x["gold"] for x in rows) / len(rows), 4) if rows else None
    test = [x for x in p if str(x["id"]) not in dev]
    return {"ours": {"ALL": acc(p), "TEST": acc(test)}, "n": len(p), "n_test": len(test), "parsed": round(sum(bool(x["ours"]) for x in p) / max(1, len(p)), 4),
            "groups": {g: acc([x for x in p if items[str(x["id"])]["group"] == g]) for g in sorted({it["group"] for it in items.values()}) if any(items[str(x["id"])]["group"] == g for x in p)}}


def table(benchmark: str, name: str, variants) -> str:
    rows = [f"# {benchmark}: reader {name} on the visual contexts\n", "| context | ALL | TEST | n | n TEST | parsed | groups |", "|---|---|---|---|---|---|---|"]
    for v in variants:
        f = work("results", f"{name}_{v}.json")
        r = load_json(f)["full"].get(benchmark) if f.exists() else None
        r = r or from_predictions(benchmark, name, v)             # the summary file holds only the benchmark of the variant's last run
        if r:
            rows.append(f"| {v} | {r['ours']['ALL']} | {r['ours']['TEST']} | {r['n']} | {r['n_test']} | {r['parsed']} | "
                        + ", ".join(f"{g} {a}" for g, a in r["groups"].items()) + " |")
    base = sorted(work("results", "x").parent.glob(f"vision_llm_*_{benchmark}.json"))
    for f in base:
        r = load_json(f)
        rows.append(f"| sees the {r.get('sees', 'image')}: {r['model']} | {r['accuracy']} | {r['test']} | {r['n']} | {r['n_test']} | {r['parsed']} | "
                    + ", ".join(f"{g} {a}" for g, a in r["groups"].items()) + " |")
    return "\n".join(rows) + "\n"


def run(benchmark: str, reader: str, variants: list[str], system: str = SYSTEM, table_only: bool = False) -> str:
    if not table_only:
        spec = yaml.safe_load(resolve("configs/readers.yaml").read_text())["readers"][reader]
        R.SYSTEM = system
        for v in variants:                                       # the `ours` template: system line, context, question, options
            R.run(spec["model"], reader, context=v, benchmarks=(benchmark,), template="ours", four_bit=spec.get("four_bit", False),
                  generate=spec.get("generate", False), answer_prefix=spec.get("answer_prefix", False), bs=int(os.environ.get("L2R_READER_BS", "8")))
    t = table(benchmark, reader, variants)
    work("results", f"vision_{benchmark}_{reader}.md").write_text(t)
    print(t)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS); ap.add_argument("--reader", default="qwen2.5-7b")
    ap.add_argument("--variants", default=",".join(context.VARIANTS), help="add zeroshot after l2r.vision.zeroshot")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    run(a.benchmark, a.reader, a.variants.split(","), table_only=a.table_only)


if __name__ == "__main__":
    main()
