"""The frozen text reader on the audio-visual contexts.

    python -m l2r.av.reason --benchmark videomme --reader qwen2.5-7b [--variants audio,audio_tree,av,av_tree,av_swap,av2,av2_tree]
        -> <work>/results/<reader>_<variant>.json and the table <work>/results/vision_<benchmark>_<reader>.md
"""
from __future__ import annotations

import argparse

from l2r.av import context
from l2r.vision import reason

SYSTEM = "You are an expert at reasoning about videos: what they show and what can be heard in them."


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=("videomme", "dailyomni", "worldsense")); ap.add_argument("--reader", default="qwen2.5-7b")
    ap.add_argument("--variants", default=",".join(context.VARIANTS)); ap.add_argument("--table-only", action="store_true")
    ap.add_argument("--table", default="", help="the rows of the table (default: the variants)")
    a = ap.parse_args()
    from l2r.common import work
    have = [v for v in a.variants.split(",") if context.context_path(a.benchmark, v).exists()]
    if not a.table_only:
        reason.run(a.benchmark, a.reader, have, SYSTEM)
    reason.run(a.benchmark, a.reader, (a.table or ",".join(have)).split(","), SYSTEM, table_only=True)


if __name__ == "__main__":
    main()
