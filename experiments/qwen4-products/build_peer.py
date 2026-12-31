"""Use the existing Sparkles adapter with enough room for the prior HTML file."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import tasks

LOW = tasks.HERE.parents[1] / "kernels/gb10-qwen4-lowbit"
sys.path.insert(0, str(LOW))
import sparkles_build as peer

BASE = "3ce19b8f85c65f6f50dcfb129fbbec1214ca255cc8667a6e8c4bc10ea9007ac8"


def driver():
    raw = (LOW / "sparkles_driver.cpp").read_bytes()
    if tasks.digest(raw) != BASE:
        raise ValueError("Unexpected reference driver")
    result = raw.decode()
    for old, new in (
        ("kContext = 4096", "kContext = 32768"),
        ("limit > 512", f"limit > {tasks.LIMIT}"),
    ):
        if result.count(old) != 1:
            raise ValueError("Check the native context limits")
        result = result.replace(old, new)
    return result.encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cuda", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    with TemporaryDirectory() as tmp:
        peer.DRIVER = Path(tmp) / "product_driver.cpp"
        peer.DRIVER.write_bytes(driver())
        peer.build(a.source.resolve(), a.cuda.resolve(), a.dest.resolve())
