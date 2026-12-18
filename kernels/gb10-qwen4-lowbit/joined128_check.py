"""Audit the full-vocabulary W3 comparison using 16-way shared prefill and interleaved projections."""

import argparse
import json
from pathlib import Path

import evidence as ev
import queue128_check as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study.options(parser)
    parser.add_argument("folder", nargs="?", type=Path, default=study.JOINED)
    parser.add_argument("--git", action="store_true")
    parser.set_defaults(joined_wave=True)
    args = parser.parse_args()
    summary = study.audit(
        ev.read(args.folder / "result.json"), study.inputs(args), args.git
    )
    ev.check(
        summary == json.loads((args.folder / "summary.json").read_text()),
        "Changed 128-request joined result",
    )
    print(summary)


if __name__ == "__main__":
    main()
