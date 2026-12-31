"""Check the CPU fits and the fourth, disjoint set of Qwen4 expert rows."""

import argparse
import hashlib
import math
import re
import struct
from pathlib import Path

import adaptive_check as base
import evidence as ev
import summarize

OUT = ev.OUT.parent / "lane-fit"
INPUTS = [
    *base.INPUTS,
    "dc0aaf649f780ae7cab54a3f8738e7b15bb07fbe7ed11ee71017b65cf7a96f17",
]
DIGEST = "366dd0d7d827bdd6187fe8eab68d9d5a972e9bbc8aaa69fa39b434c0be0bf305"
GRIDS = {
    "2": "2d4f78d9f1297f39bd35322aed37ec3fb15b7ef994ca5a615e5d220a0c8b0915",
    "3": "d9fa3536a055848c9ee1a0e547b7b1cc7ddc4eff36b49b241a339d05a65742d2",
}
WORDS = {
    "2": "f34b1c4274fd6958d376ad158de65d9642f6a3edbd7201beec7c1110c0396015",
    "3": "198fa6770ccfa35695d40ef9a32b9b22dfadad3c818438c98432da0defe74832",
}
SOURCES = {
    **base.SOURCES,
    **{
        name: ev.HERE / name
        for name in ("fit_lanes.rs", "lane_fit.py", "lane_fit_check.py")
    },
}
STEPS = (0, 4, 12, 24, 48, 72, 96)
EXTRA = (144, 192, 256)
MODES = tuple(
    f"{order}-{bits}-{i}"
    for order in ("lane", "row")
    for bits in (2, 3)
    for i in range(5)
)


def as_float(bits):
    ev.check(type(bits) is int and 0 <= bits <= 65535, "Invalid BF16 level")
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def grid(bits, rows):
    k = 1 << int(bits)
    ev.check(
        len(rows) == 16 and all(len(row) == k for row in rows), "Expected 16 full rows"
    )
    for j in range(0, 16, 2):
        vals = [as_float(x) for x in rows[j]]
        ev.check(
            all(0 < abs(x) <= 8 for x in vals) and vals == sorted(set(vals)),
            "Invalid values or order",
        )
        ev.check(
            [x ^ 32768 for x in rows[j]] == rows[j + 1],
            "Expected exact sign reflection",
        )
    data = struct.pack(f"<{16 * k}H", *(x for row in rows for x in row))
    ev.check(hashlib.sha256(data).hexdigest() == GRIDS[bits], "Different signed grid")


def fits(trials):
    ev.check(set(trials) == set(MODES), "Incomplete screening")
    ranking = {}
    for key in MODES:
        steps = STEPS + EXTRA if key in ("lane-2-2", "lane-3-2") else STEPS
        for n, (epoch, train, screen) in zip(steps, trials[key], strict=True):
            ev.check(
                n == epoch and all(base.finite(v) and v < 1 for v in (train, screen)),
                "Bad fit record",
            )
        ranking[key] = trials[key][len(STEPS) - 1][2]
    for b in GRIDS:
        keys = [f"lane-{b}-{i}" for i in range(5)]
        key = min(keys, key=ranking.get)
        ev.check(key == keys[2], "Wrong selection for the MMA lane order")
    return ranking


def audit(d, *, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed fit",
    )
    ev.check(
        d["inputs"] == INPUTS
        and len(set(INPUTS)) == 4
        and d["model"] == ev.REVISION
        and d["cache"] == base.W3
        and ev.fingerprint(d["samples"]) == DIGEST,
        "Changed weights",
    )
    ev.check(
        re.fullmatch("[0-9a-f]{40}", d["revision"])
        and d["source"].keys() == SOURCES.keys(),
        "Missing source",
    )
    for name, path in SOURCES.items():
        ev.sha(d["source"][name])
        if git:
            ev.check(
                summarize.historical(d["revision"], path) == d["source"][name],
                "Changed source " + name,
            )
    ev.check(
        d["grids"].keys() == GRIDS.keys() and d["words"] == WORDS, "Different encodings"
    )
    for key in GRIDS:
        grid(key, d["grids"][key])
    rows = d["rows"]
    ev.check(set(rows) == {"ring", "p4", "2", "3"}, "Missing comparison")
    tables = {}
    for k in sorted(rows):
        for i, (n, x) in enumerate(zip(base.SIZES, rows[k], strict=True)):
            p, e, r, count, odd, moved = x
            ev.check(
                all(base.finite(v) for v in (p, e, r))
                and math.isclose(p, rows["ring"][i][0], rel_tol=1e-11)
                and e < p
                and r < 2 * p,
                "Inconsistent errors",
            )
            ev.check(
                all(type(v) is int for v in x[3:])
                and count == (n // 8 if k in GRIDS else 0)
                and 0 <= odd <= count
                and moved == 0,
                "Changed group geometry",
            )
        tables[k] = {
            label: base.parts(part)
            for label, part in (
                ("all", rows[k]),
                ("up", rows[k][::2]),
                ("down", rows[k][1::2]),
            )
        }
    return {
        "values": sum(base.SIZES),
        "trials": fits(d["trials"]),
        "tables": tables,
        "against_ring": {k: base.contrast(rows, "ring", k) for k in GRIDS},
        "bytes": {k: sum(base.SIZES) * (2 * int(k) + 1) // 16 for k in GRIDS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), git=a.git)
    ev.check(ev.read(a.folder / "summary.json") == result, "Stale lane fit")
    print("Adaptive lane tables", result["values"], result["against_ring"])


if __name__ == "__main__":
    main()
