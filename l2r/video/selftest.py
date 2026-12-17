"""Self-tests of the video part that need no model, no GPU and no data.

    python -m l2r.video.selftest
"""
from l2r.video import annotator, benchmarks, context, frames


def main():
    benchmarks.selftest(); frames.selftest(); annotator.selftest(); context.selftest()
    print("video self-tests passed")


if __name__ == "__main__":
    main()
