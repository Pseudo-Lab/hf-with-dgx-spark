"""Repeat the frozen BF16 QSA experiment with A and B interchanged at all widths."""

import argparse
from pathlib import Path
from unittest.mock import patch

import pipelined_qsa_check as protocol
import pipelined_qsa_run as experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    protocol.args(parser)
    for name in ("root", "private", "folder"):
        parser.add_argument(name, type=Path)
    parser.set_defaults(git=True, profile="lossless-plus")
    args = parser.parse_args()
    # Only the full generation schedule changes. Keep both operators'
    # warmups, single-kernel CUDA events and original source hashes.
    reverse = protocol.ORDER.translate(str.maketrans("AB", "BA"))
    with patch.object(protocol, "ORDER", reverse):
        experiment.run(args)


if __name__ == "__main__":
    main()
