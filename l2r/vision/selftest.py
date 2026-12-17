"""Self-tests of the visual part that need no model, no GPU and no data.

    python -m l2r.vision.selftest
"""
from l2r.vision import benchmarks, context, schema, zeroshot


def main():
    benchmarks.selftest(); schema.selftest(); context.selftest(); zeroshot.selftest()
    print("vision self-tests passed")


if __name__ == "__main__":
    main()
