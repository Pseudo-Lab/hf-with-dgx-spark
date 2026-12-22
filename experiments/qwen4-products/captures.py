"""Compare original and optimized BF16 screenshots independently of model outputs.

The optional --pixels mode reads existing RGB screenshots using Pillow. It
never modifies or recompresses them. Default mode verifies all source hashes,
dimensions, the claimed equality status and the summary structure.
"""

import argparse
import json
import struct
from pathlib import Path

import audit
import tasks


def pixels(files):
    from PIL import Image, ImageChops

    with Image.open(files[0]) as a, Image.open(files[1]) as b:
        audit.check(
            a.size == b.size and a.mode == b.mode == "RGB", "Unsupported image pair"
        )
        d = ImageChops.difference(a, b)
        box = d.getbbox()
        if box is None:
            return {"changed": 0, "max": 0, "box": None}
        changed = sum(p != (0, 0, 0) for p in d.get_flattened_data())
        peak = max(x[1] for x in d.getextrema())
        return {"changed": changed, "max": peak, "box": list(box)}


def inspect(paths, view, known=None):
    seen = [audit.load(p / "assessment.json") for p in paths]
    audit.check(
        seen[0]["document"] == seen[1]["document"]
        and seen[0]["passed"] == seen[1]["passed"],
        "Different files or decisions",
    )
    files = [p / (view + ".png") for p in paths]
    dims = []
    hashes = []
    for rep, p in zip(seen, files, strict=True):
        actual = audit.sha(p)
        audit.check(actual == rep["views"][view]["sha256"], "Different capture")
        hashes.append(actual)
        with p.open("rb") as f:
            header = f.read(29)
        audit.check(
            header[:8] == b"\x89PNG\r\n\x1a\n"
            and header[24:] == bytes([8, 2, 0, 0, 0]),
            "Expected RGB PNG",
        )
        dims.append(struct.unpack(">II", header[16:24]))
    audit.check(dims[0] == dims[1], "Different dimensions")
    w, h = dims[0]
    if hashes[0] == hashes[1]:
        delta = {"changed": 0, "max": 0, "box": None}
    else:
        delta = known if known is not None else pixels(files)
    audit.check(
        set(delta) == {"changed", "max", "box"}
        and type(delta["changed"]) is int
        and type(delta["max"]) is int,
        "Bad delta",
    )
    if delta["changed"] == 0:
        audit.check(delta["max"] == 0 and delta["box"] is None, "Bad pixel identity")
    else:
        x, y, r, b = delta["box"]
        audit.check(
            0 <= x < r <= w
            and 0 <= y < b <= h
            and 0 < delta["changed"] <= (r - x) * (b - y)
            and 0 < delta["max"] <= 255,
            "Bad pixel window",
        )
    return {
        "width": w,
        "height": h,
        "native": hashes[0],
        "bf16": hashes[1],
        "delta": delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--pixels", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--handoff", action="store_true")
    a = parser.parse_args()
    if a.folder is None:
        a.folder = (
            audit.FOLDER.parent / "product-updates" if a.handoff else audit.FOLDER
        )
    if a.write and not a.pixels:
        parser.error("--write needs --pixels")
    report = a.folder / "captures.json"
    saved = {} if a.pixels else audit.load(report)
    data = {}
    for case in tasks.CASES:
        for turn in [""] if a.handoff else ["r1", "r2", "r3"]:
            paths = [
                a.folder / arm / case / turn / "browser" for arm in ("native", "bf16")
            ]
            for view in ("desktop", "mobile"):
                key = "/".join(filter(None, (case, turn, view)))
                record = saved[key]["delta"] if not a.pixels else None
                data[key] = inspect(paths, view, record)
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    if a.write and not report.exists():
        with report.open("xb") as f:
            f.write(raw)
    audit.check(raw == report.read_bytes(), "Stale screenshot comparison")
    print(
        len(data),
        "pairs,",
        sum(r["native"] != r["bf16"] for r in data.values()),
        "different PNGs,",
        sum(r["delta"]["changed"] for r in data.values()),
        "changed RGB pixels",
    )


if __name__ == "__main__":
    main()
