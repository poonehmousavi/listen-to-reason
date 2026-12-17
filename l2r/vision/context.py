"""The reader's context for an image: the nodes of the visual tree as text.

    python -m l2r.vision.context --benchmark mmstar
        -> <work>/contexts/<benchmark>_<variant>.json for the variants
           blind         no context (the reader's text prior)
           oracle        the template as the vision LLM filled it
           oracle_swap   the oracle context of another item (control: must fall to blind)
           caption       the vision LLM's free description
           oracle_caption  the template and the description together (does the template add to the description?)
           zeroshot      the template as frozen encoders filled it (l2r.vision.zeroshot), when that file exists

    Image analysis (the image itself is not shown):
    Image tree nodes: image type: photograph (street photo); image setting: outdoor urban; people count: two people.
    Objects: brown dog [animal; one; brown; bottom left]; sofa [furniture; one; centre].
    Relations: brown dog on sofa.
    Text in the image: "EXIT | Gate 4"

Only the items whose image is annotated are written (all of them after a full annotation run).
"""
from __future__ import annotations

import argparse
import random

from l2r.common import save_json, setup_run
from l2r.retrieve.context import context_path, nodes_line
from l2r.vision import annotator, benchmarks, schema as V

HEAD = "Image analysis (the image itself is not shown):"
VARIANTS = ("blind", "oracle", "oracle_swap", "caption")


def form_nodes(region: str, f: dict | None) -> list[dict]:
    """One validated form as tree nodes {"attr", "value", "leaf"}."""
    out = []; f = f or {}
    for name, val in f.get("values", {}).items():
        leaves = {}
        for v, leaf in f.get("leaves", {}).get(name, []):
            leaves.setdefault(v, []).append(leaf)
        for v in (val if isinstance(val, list) else [val]):
            out += [{"attr": f"{region}.{name}", "value": v, "leaf": leaf} for leaf in leaves.get(v, [""])]
    return out


def nodes(forms: dict) -> list[dict]:
    """The validated image and people forms as tree nodes."""
    return [n for region in V.REGIONS for n in form_nodes(region, forms.get(region))]


def objects_text(o: dict | None, props=("count", "colour", "size", "position")) -> str:
    """`brown dog [animal; one; brown; bottom left]; sofa`."""
    return "; ".join(f"{e['name']} [{'; '.join(x for x in [e['is']] + [e.get(k, '') for k in props] if x)}]"
                     if e["is"] or any(e.get(k) for k in props) else e["name"] for e in (o or {}).get("objects", []))


def render(forms: dict, props=("count", "colour", "size", "position")) -> str:
    lines = [HEAD]
    s = nodes_line([{"nodes": nodes(forms)}])
    if s:
        lines.append(f"Image tree nodes: {s}.")
    o = forms.get("objects") or {}
    if o.get("objects"):
        lines.append("Objects: " + objects_text(o, props) + ".")
    if o.get("relations"):
        lines.append("Relations: " + "; ".join(" ".join(t) for t in o["relations"]) + ".")
    if o.get("text"):
        lines.append(f'Text in the image: "{o["text"]}"')
    return "\n".join(lines) + "\n\n" if len(lines) > 1 else ""


def build(benchmark: str, log=None) -> dict[str, list[dict]]:
    oracle, caption = annotator.oracle(benchmark), annotator.captions(benchmark)
    items = [it for it in benchmarks.load(benchmark) if it["image"] in oracle and it["image"] in caption]
    ctx = {"blind": ["" for _ in items], "oracle": [render(oracle[it["image"]]) for it in items],
           "caption": [f"{HEAD}\nImage description: {caption[it['image']]}\n\n" for it in items]}
    ctx["oracle_caption"] = [(o or HEAD + "\n\n")[:-1] + f"Image description: {caption[it['image']]}\n\n" for it, o in zip(items, ctx["oracle"])]
    perm = list(range(len(items))); random.Random(0).shuffle(perm)
    ctx["oracle_swap"] = [ctx["oracle"][j] for j in perm]
    keys = ("id", "question", "choices_str", "options_norm", "gold", "group", "category", "sub_category", "image")
    zero = annotator.by_image(benchmark, "zeroshot")
    if all(it["image"] in zero for it in items):
        from l2r.vision import zeroshot
        schema, r = V.load_schema(), zeroshot.rules(benchmark)
        ctx["zeroshot"] = [render(zeroshot.forms(schema, zero[it["image"]], r)) for it in items]
    out = {v: [{**{k: it.get(k) for k in keys}, "ctx": {"ours": c}} for it, c in zip(items, ctx[v])] for v in ctx}
    for v in ctx:
        save_json(out[v], context_path(benchmark, v), indent=None)
    if log:
        n = max(1, len(items))
        log.info("variants: %s", ", ".join(ctx))
        log.info("%s: %d items; oracle context empty for %d, mean length %d chars (caption %d)", benchmark, len(items),
                 sum(not c for c in ctx["oracle"]), sum(map(len, ctx["oracle"])) // n, sum(map(len, ctx["caption"])) // n)
        for i in range(min(3, len(items))):
            log.info("--- item %s\n%s%s\n%s\ngold %s", items[i]["id"], ctx["oracle"][i], items[i]["question"], items[i]["choices_str"], items[i]["gold"])
    return out


def selftest():
    forms = {"image": {"values": {"type": "photograph", "setting": "indoor"}, "leaves": {"type": [["photograph", "street photo"]]}},
             "people": {"values": {"count": "two people", "action": ["sitting", "standing"]}, "leaves": {"action": [["sitting", "reading a book"]]}},
             "objects": {"objects": [{"name": "brown dog", "is": "animal", "count": "one", "position": "bottom left", "colour": "brown"}, {"name": "sofa", "is": ""}],
                         "relations": [["brown dog", "on", "sofa"]], "text": "EXIT"}}
    t = render(forms)
    assert t == (HEAD + "\nImage tree nodes: image type: photograph (street photo); image setting: indoor; people count: two people; "
                 "people action: sitting (reading a book), standing.\nObjects: brown dog [animal; one; brown; bottom left]; sofa.\n"
                 'Relations: brown dog on sofa.\nText in the image: "EXIT"\n\n'), t
    assert render({}) == ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS)
    a = ap.parse_args()
    _, log = setup_run(f"vision_context_{a.benchmark}")
    build(a.benchmark, log)


if __name__ == "__main__":
    main()
