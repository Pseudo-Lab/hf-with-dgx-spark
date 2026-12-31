"""Audit the four C32 combinations without changing the earlier state comparison."""

import argparse
from pathlib import Path

import evidence as ev
import state_vector_check as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study.options(parser)
    parser.add_argument("folder", nargs="?", type=Path, default=study.TILED)
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    summary = study.audit(
        ev.read(args.folder / "result.json"),
        study.inputs(args),
        args.git,
        combined=True,
    )
    ev.check(summary == ev.read(args.folder / "summary.json"), "Changed C32 crossover")
    print(summary)


if __name__ == "__main__":
    main()
