"""The frozen text reader on the video contexts.

    python -m l2r.video.reason --benchmark videomme --reader qwen2.5-7b [--variants blind,oracle,oracle_swap,caption]
        -> <work>/results/<reader>_<variant>.json and the table <work>/results/vision_<benchmark>_<reader>.md
"""
from __future__ import annotations

import argparse

from l2r.video import benchmarks, context
from l2r.vision import reason

SYSTEM = "You are an expert at reasoning about videos and the things they show."


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", required=True, choices=benchmarks.BENCHMARKS); ap.add_argument("--reader", default="qwen2.5-7b")
    ap.add_argument("--variants", default=",".join(context.VARIANTS)); ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    reason.run(a.benchmark, a.reader, a.variants.split(","), SYSTEM, a.table_only)


if __name__ == "__main__":
    main()
