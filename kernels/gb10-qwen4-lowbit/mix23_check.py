"""Audit the data-free layer budget and all three original code streams."""

import argparse
import math
import re
from pathlib import Path

import budgets
import evidence as ev
import lane_model_check as lane
import summarize
import walsh_fit_check as short
import walsh_grid_check as grid

OUT = ev.OUT.parent / "mix23"
SCHEMES = ("same", "walsh", "cross128")
GEOMETRY = tuple((name, *shape) for name, shape in lane.SHAPES.items())
SOURCES = ("mix23_fit.rs", "mix23_fit.py", "mix23_check.py", "walsh_grid.py")
ROWS = 40
FIXED = lane.base.widths.FIXED
NG = budgets.ROWS


def tables(inputs, *, git):
    original = grid.references(inputs, git=git)
    a = ev.read(inputs / "walsh-fit/fit.json")
    short.audit(a, original[0], git=git)
    b = ev.read(inputs / "walsh-grid/fit.json")
    grid.audit(b, original, git=git)
    best = b["sets"]["2"]
    return {
        "same": a["sets"]["same2"]["levels"],
        "walsh": a["sets"]["walsh2"]["levels"],
        "cross128": best["trials"][best["winner"]]["levels"],
    }


def ple(bits):
    ev.check(type(bits) is int and bits in (2, 3), "Invalid embedding width")
    return NG * (16 * bits + 2) + (16 << bits) * 2


def storage(n, gram=2, *, padded=False):
    ev.check(
        type(n) is int and 0 <= n <= ROWS and type(padded) is bool, "Bad layer count"
    )
    wide = 23 if not padded else 32
    narrow = 20 if not padded else 32
    codes = 3 * budgets.UNIT * ((ROWS - n) * wide + n * narrow) // 64
    tables = 2 * ((ROWS - n) * 2048 + n * 256)
    payload = FIXED - ple(3) + ple(gram) + codes + tables
    return {
        "bytes": payload,
        "codes": codes,
        "tables": tables,
        "ple": ple(gram),
        "fixed": FIXED - ple(3),
        "bpw": 8 * payload / budgets.PARAMETERS,
    }


def count():
    return next(
        n for n in range(41) if 8 * storage(n)["bytes"] <= 3 * budgets.PARAMETERS
    )


def select(rows):
    # Each weight has the same vote within a matrix. Normalize the two
    # projections by their own energy and combine in proportion to size.
    options = []
    for i in range(ROWS):
        scores = {
            k: math.fsum(
                (2 - j) * row["candidates"][k]["loss"] / row["energy"]
                for j, row in enumerate(rows[2 * i : 2 * i + 2])
            )
            / 3
            for k in SCHEMES
        }
        name = min(SCHEMES[:2], key=lambda k: (scores[k], k))
        options.append(
            {
                "layer": i,
                "scores": scores,
                "candidate": name,
                "cost": scores[name] - scores["cross128"],
            }
        )
    chosen = sorted(
        v["layer"]
        for v in sorted(options, key=lambda v: (v["cost"], v["layer"]))[: count()]
    )
    schedule = [v["candidate"] if v["layer"] in chosen else "cross128" for v in options]

    def distortion(schedule):
        return (
            math.fsum(
                item["scores"][k] for item, k in zip(options, schedule, strict=True)
            )
            / ROWS
        )

    return {
        "layers": chosen,
        "schedule": schedule,
        "options": options,
        "score": distortion(schedule),
        "flat": {k: distortion([k] * ROWS) for k in SCHEMES},
        "storage": storage(count()),
    }


def audit(data, books, *, git):
    ev.check(
        ev.fingerprint({k: v for k, v in data.items() if k != "verified"})
        == data["verified"],
        "Edited fit",
    )
    ev.check(
        data["model"] == ev.REVISION
        and re.fullmatch("[0-9a-f]{40}", data["revision"])
        and set(data["source"]) == set(SOURCES)
        and data["books"] == ev.fingerprint(books),
        "Different fit",
    )
    for name, digest in data["source"].items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(data["revision"], ev.HERE / name) == digest,
                "Changed source",
            )
    rows = data["rows"]
    ev.check(len(rows) == 80, "Missing experts")
    seen = set()
    for i, r in enumerate(rows):
        side, m, k = GEOMETRY[i % 2]
        energy = r["energy"]
        ev.check(
            r["layer"] == i // 2
            and r["side"] == side
            and type(energy) is float
            and 0 < energy < 64 * 256 * m * k
            and r["candidates"].keys() == set(SCHEMES),
            "Bad matrix",
        )
        ev.sha(r["input"])
        seen.add(r["input"])
        for test in r["candidates"].values():
            ev.sha(test["words"])
            seen.add(test["words"])
            ev.check(
                type(test["loss"]) is float and 0 < test["loss"] < energy,
                "Bad reconstruction",
            )
    ev.check(len(seen) == 320, "Duplicate matrix or canonical stream")
    return select(rows)


def verify(inputs, *, git):
    folder = inputs / "mix23"
    data = ev.read(folder / "fit.json")
    books = tables(inputs, git=git)
    result = audit(data, books, git=git)
    ev.check(result == ev.read(folder / "plan.json"), "Unexpected layer selection")
    return data, books, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    _, _, result = verify(args.inputs, git=args.git)
    print(result["layers"], result["score"], result["storage"])
