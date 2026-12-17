"""The visual template: the forms a vision LLM fills for one image, and their validation.

Three forms per image (`configs/tree_schema_vision.yaml`):
  image, people   closed attributes with optional open leaves, validated by l2r.dataset.schema.validate
  objects         a list of entities (category, name, closed properties) and relations between them
and a fourth, plain question for the text written in the image.
Nothing here loads a model. The question of a benchmark item is never part of a form.
"""
from __future__ import annotations

import re

from l2r.dataset import schema as S

SCHEMA = "configs/tree_schema_vision.yaml"
REGIONS = ("image", "people")
REGION_WORD = {"image": "the IMAGE as a whole", "people": "the PEOPLE in the image"}
MAX_TEXT = 600


def load_schema(path=None) -> dict:
    return S.load_schema(path or SCHEMA)


def parse_json(raw: str) -> dict | None:
    """l2r.dataset.schema.parse_json, and one repair: the model sometimes closes the form one brace early
    (`{"is": "x", "detail": "y"}}, "next": ...`). No form nests deeper than one object, so `}},` is never right."""
    d = S.parse_json(raw)
    return d if d is not None else S.parse_json(re.sub(r"\}\s*\}(\s*,)", r"}\1", raw))


def form_prompt(schema: dict, region: str, what: str = "", look: str = "Look at the image") -> str:
    """The form of one region. `what` names the thing the form is about (default: the region's phrase for an image)."""
    lines = []
    for name, a in S.fields(schema, region):
        v = " | ".join(a["values"])
        if a.get("leaf") == "open":
            multi = " [a LIST of such objects, one per thing you see]" if a.get("multi") else ""
            hint = f' -- detail = {a["leaf_hint"]}' if a.get("leaf_hint") else ""
            lines.append(f'- "{name}"{multi}: {{"is": one of {v}, "detail": "..."}}{hint}')
        else:
            lines.append(f'- "{name}"{" [list ALL that apply]" if a.get("multi") else ""}: {v}')
    return (f"{look} and fill in this form about {what or REGION_WORD[region]}. For each field choose exactly one of the listed "
            f"values (copy it verbatim), or \"unsure\" if you cannot tell from what you see, or \"none\" if the field does not apply. Do not guess.\n"
            f"Where a field is an object, \"is\" is the listed value and \"detail\" is the SINGLE most specific term (1-3 plain words of "
            f"YOUR OWN, no \"and\") for what you see under that value. No numbers in a detail. An empty detail \"\" is the RIGHT answer "
            f"whenever you can add nothing specific.\n" + "\n".join(lines) +
            '\n- "notable": one short sentence about anything important that this form does not cover, or "" if nothing.\n'
            "Answer with one JSON object only, no other text. " + ONE_LINE)


ONE_LINE = "Write compact JSON on a single line, without a code fence."


def objects_prompt(schema: dict) -> str:
    o, r = schema["objects"], schema["relations"]
    props = "".join(f', "{k}": one of {" | ".join(v)}' for k, v in o["properties"].items())
    return (f"Look at the image and list what is in it. Answer with one JSON object only, no other text, with two fields:\n"
            f'- "objects": a list of at most {o["max"]} entries, the most important things first, one entry per kind of thing: '
            f'{{"name": "1-3 plain words, e.g. brown dog", "is": one of {" | ".join(o["categories"])}{props}}}. '
            f'Copy the listed values verbatim; use "unsure" for a property you cannot tell. "position" is where the thing is in the frame.\n'
            f'- "relations": a list of at most {r["max"]} entries {{"subject": a name from objects, "relation": one of '
            f'{" | ".join(r["values"])}, "object": a name from objects}}, only relations that are clearly visible.\n'
            "Describe only what is visible. Do not guess. " + ONE_LINE)


TEXT_PROMPT = ("Copy the text that is written in the image: words, numbers and labels, verbatim, separated by \" | \". For a chart, table or "
               "diagram give the title, the axis labels, the legend and the values that can be read. At most 80 words; never repeat a "
               "pattern. If there is no text in the image, answer with the single word: none.")


def clean_text(raw: str, max_pieces: int = 40) -> str:
    """The text answer as `piece | piece`: empty and repeated pieces are dropped (a model that loops repeats one)."""
    t = " ".join(str(raw or "").split()).strip('"')
    if t.lower().strip(" .") in ("none", "no text", ""):
        return ""
    pieces = list(dict.fromkeys(x.strip() for x in t.split("|") if x.strip() and x.strip().lower() != "none"))[:max_pieces]
    return " | ".join(pieces)[:MAX_TEXT]


def _name(x) -> str:
    return " ".join(str(x or "").lower().replace("_", " ").split())[:40]


def validate_objects(schema: dict, d: dict) -> dict:
    """-> {"objects": [{"name", "is", <property>: value}], "relations": [[subject, relation, object]], "text": str, "off": n}."""
    o, r = schema["objects"], schema["relations"]
    cats = {c.lower() for c in o["categories"]}; rels = {v.lower() for v in r["values"]}
    out = {"objects": [], "relations": [], "off": 0}
    for e in (d.get("objects") or [])[: o["max"]] if isinstance(d.get("objects"), list) else []:
        if not isinstance(e, dict) or not _name(e.get("name")):
            out["off"] += 1; continue
        cat = str(e.get("is") or "").strip().lower()
        rec = {"name": _name(e["name"]), "is": cat if cat in cats else ""}
        out["off"] += cat not in cats
        for k, vals in o["properties"].items():
            v = str(e.get(k) or "").strip().lower()
            if v in {x.lower() for x in vals}:
                rec[k] = v
            elif v and v not in ("unsure", "none"):
                out["off"] += 1
        out["objects"].append(rec)
    for e in (d.get("relations") or [])[: r["max"]] if isinstance(d.get("relations"), list) else []:
        t = (_name(e.get("subject")), str(e.get("relation") or "").strip().lower(), _name(e.get("object"))) if isinstance(e, dict) else ("", "", "")
        if t[0] and t[2] and t[1] in rels:
            out["relations"].append(list(t))
        else:
            out["off"] += 1
    return out


def selftest():
    s = load_schema()
    for region in REGIONS:
        p = form_prompt(s, region)
        assert all(f'"{n}"' in p for n, _ in S.fields(s, region)) and "Look at the image" in p
    assert '"position": one of top left' in objects_prompt(s)
    v = S.validate(s, "image", {"type": {"is": "chart or plot", "detail": "bar chart"}, "weather": "none", "mood": "joyful", "time_of_day": "unsure"})
    assert v["values"] == {"type": "chart or plot"} and v["leaves"] == {"type": [["chart or plot", "bar chart"]]} and v["off"] == {"mood": ["joyful"]}, v
    v = S.validate(s, "people", {"count": "two people", "action": [{"is": "sitting", "detail": "reading a book"}, {"is": "standing", "detail": ""}]})
    assert v["values"] == {"count": "two people", "action": ["sitting", "standing"]}, v
    o = validate_objects(s, {"objects": [{"name": "Brown Dog", "is": "animal", "count": "one", "position": "bottom left", "colour": "brown", "size": "huge"},
                                         {"name": "", "is": "animal"}, {"name": "sofa", "is": "seat"}],
                             "relations": [{"subject": "brown dog", "relation": "on", "object": "sofa"}, {"subject": "dog", "relation": "near", "object": "sofa"}],
                             })
    assert o["objects"] == [{"name": "brown dog", "is": "animal", "count": "one", "position": "bottom left", "colour": "brown"}, {"name": "sofa", "is": ""}], o
    assert o["relations"] == [["brown dog", "on", "sofa"]] and o["off"] == 4, o
    assert parse_json('{"a": {"is": "x", "detail": "y"}}, "b": "z"}') == {"a": {"is": "x", "detail": "y"}, "b": "z"} and parse_json("x") is None
    assert clean_text("a.com | none") == "a.com"
    assert clean_text(' None. ') == "" and clean_text('"EXIT |  Gate 4 | | | EXIT | |"') == "EXIT | Gate 4"
