"""Audit calibration-free BF16-pair books with disjoint weight panels."""

import argparse
import hashlib
import math
import re
import struct
from pathlib import Path

import evidence as ev
import lane_fit_check as scalar
import summarize

OUT = scalar.OUT.with_name("pair-fit")
SOURCES = {
    **scalar.SOURCES,
    **{p: ev.HERE / p for p in ("fit_pairs.rs", "pair_fit.py", "pair_fit_check.py")},
}
STEPS = (0, 1, 4, 12, 24, 48, 72, 96)
STARTS = ("product", "rotation", "jitter", "both", "reflect")
BITS = (2, 3)


def rank(trials):
    ev.check(trials.keys() == set(STARTS), "Incomplete seed panel")
    scores = []
    for mode, name in enumerate(STARTS):
        item = trials[name]
        rows = item["loss"]
        for step, row in zip(STEPS, rows, strict=True):
            i, fit, screen = row
            ev.check(
                type(i) is int
                and i == step
                and all(
                    type(v) is float and math.isfinite(v) and 0 < v < 1
                    for v in (fit, screen)
                ),
                "Invalid weight error",
            )
            scores.append((screen, mode, i))
        best = min(rows, key=lambda x: x[2])
        ev.check(
            type(item["step"]) is int and item["step"] == best[0],
            "Selection must use screening weights",
        )
        ev.sha(item["sha256"])
    loss, mode, step = min(scores)
    return {"seed": STARTS[mode], "step": step, "screen": loss}


def centers(bits, encoded):
    ev.check(type(bits) is int and bits in BITS, "Use 2 or 3 bits per coordinate")
    size = 1 << (bits * 2)
    ev.check(
        type(encoded) is str
        and len(encoded) == 16 * size * 8
        and re.fullmatch("[0-9a-f]+", encoded),
        "Wrong BF16 data",
    )
    raw = bytes.fromhex(encoded)
    values = struct.unpack(f"<{len(raw) // 2}H", raw)
    width = 2 * size
    for i in range(0, len(values), width * 2):
        for j in range(i, i + width):
            ev.check(
                values[j] & 32767 <= 0x4100 and values[j] ^ 32768 == values[j + width],
                "Expected bounded sign partners",
            )
    return raw


def totals(rows):
    p, e, r = map(math.fsum, zip(*rows, strict=True))
    return {"nmse": e / p, "energy": r / p}


def compare(new, old):
    ev.check(len(new) == len(old) == 80, "Expected 80 matrices")
    improved = 0
    for (p, e, r), reference in zip(new, old, strict=True):
        ev.check(
            all(
                type(v) in (int, float) and 0 < v and math.isfinite(v)
                for v in (p, e, r)
            )
            and math.isclose(p, reference[0], rel_tol=1e-11)
            and e < p
            and r < 2 * p,
            "Different weights or invalid errors",
        )
        improved += e < reference[1]
    return {
        "improved": improved,
        "fraction": 1 - totals(new)["nmse"] / scalar.base.parts(old)["nmse"],
    }


def audit(d, prior, *, git=False):
    scalar.audit(prior, git=git)
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed record",
    )
    ev.check(
        d["model"] == ev.REVISION
        and d["anchor"] == prior["verified"]
        and d["inputs"] == scalar.INPUTS
        and d["sets"].keys() == {"2", "3"}
        and d["compiler"].startswith("rustc ")
        and d["source"].keys() == SOURCES.keys()
        and re.fullmatch("[0-9a-f]{40}", d["revision"]),
        "Changed sample or source",
    )
    for name, path in SOURCES.items():
        ev.sha(d["source"][name])
        if git:
            ev.check(
                summarize.historical(d["revision"], path) == d["source"][name],
                "Different source " + name,
            )
    rows = {}
    for bits in BITS:
        key = str(bits)
        data = d["sets"][key]
        rank1 = rank(data["trials"])
        book = centers(bits, data["book_le"])
        ev.check(
            hashlib.sha256(book).hexdigest() == data["trials"][rank1["seed"]]["sha256"],
            "Wrong winner",
        )
        ev.sha(data["words"])
        new = data["rows"]
        comparison = {
            name: compare(new, prior["rows"][name]) for name in (key, "ring", "p4")
        }
        rows[key] = {
            "selected": rank1,
            "all": totals(new),
            "up": totals(new[::2]),
            "down": totals(new[1::2]),
            "comparisons": comparison,
            "book_bytes": len(book),
            "packed_bytes": sum(scalar.base.SIZES) * (bits * 2 + 1) // 16,
        }
    ev.check(d["sets"]["2"]["words"] != d["sets"]["3"]["words"], "Duplicate encodings")
    return {"elements": sum(scalar.base.SIZES), "results": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    stats = audit(
        ev.read(a.folder / "result.json"),
        ev.read(a.inputs / "lane-fit/result.json"),
        git=a.git,
    )
    ev.check(stats == ev.read(a.folder / "summary.json"), "Stale weight summary")
    print(stats["elements"], {k: v["all"]["nmse"] for k, v in stats["results"].items()})


if __name__ == "__main__":
    main()
