"""Verify 128-row scaling without changing the 84-way decoder's tag budget."""

import argparse
import math
import re
import struct
from pathlib import Path

import evidence as ev
import matrix_grid_check as control
import radix_score_check as score
import summarize
from evidence import check

HERE = ev.HERE
OUT = ev.OUT.parent / "stripe-grid"
SOURCES = control.SOURCES | {
    "matrix_grid_check.py",
    "stripe_energy.py",
    "stripe_grid.rs",
    "stripe_grid.py",
    "stripe_grid_check.py",
    "matrix_grid.rs",
}
BYTES = 40 * 256 * (8 + 16)
ELEMENTS = 55_964_637_040


def bf16(value):
    return struct.unpack("<f", struct.pack("<I", value << 16))[0]


def code(power, train):
    check(all(ev.finite(a) and a > 0 for a in (power, train)), "Invalid weight energy")
    bits = struct.unpack("<I", struct.pack("<f", math.sqrt(power / train)))[0]
    rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16
    check(0x3F00 <= rounded < 0x4000, "Scale does not fit one byte")
    return rounded - 0x3F00


def power(previous, i):
    cols = 512 if i % 2 else 2048
    return previous["scales"][i][0] / (64 * cols)


def summary(row, before, i):
    expected = 4096 if i % 2 else 2048
    check(
        row["layer"] == i // 2 == before["layer"]
        and row["side"] == before["side"]
        and row["input"] == before["input"],
        "Unexpected tensor",
    )
    check(
        ev.finite(row["energy"])
        and math.isclose(row["energy"], before["energy"], rel_tol=1e-11, abs_tol=0.0),
        "Energy changed",
    )
    check(set(row["candidates"]) == {"stripe"}, "Wrong scheme")
    bank = row["candidates"]["stripe"]
    check(
        set(bank) == {"words", "loss"}
        and ev.finite(bank["loss"])
        and 0 < bank["loss"] < row["energy"],
        "Bad reconstruction",
    )
    for v in (bank["words"], row["scales"], row["stripes"]):
        ev.sha(v)
    histogram = row["histogram"]
    check(
        len(histogram) == 256
        and all(type(x) is int and x >= 0 for x in histogram)
        and sum(histogram) == expected,
        "Miscounted scales",
    )
    return bank["loss"] / before["energy"]


def scaled(codes):
    found = [x for x, n in enumerate(codes) if n]
    check(len(codes) == 256 and found, "Missing scales")
    return {
        "bytes": sum(codes),
        "unique": len(found),
        "min": bf16(0x3F00 + min(found)),
        "max": bf16(0x3F00 + max(found)),
        "identity": codes[128],
    }


def audit(d, prior, git):
    check(
        d["model"] == ev.REVISION
        and d["parent"] == prior["verified"]
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Mismatched control",
    )
    check(
        re.fullmatch("[0-9a-f]{40}", d["revision"]) and set(d["source"]) == SOURCES,
        "Incomplete provenance",
    )
    for k, v in d["source"].items():
        ev.sha(v)
        if git:
            check(
                summarize.historical(d["revision"], HERE / k) == v,
                "Different conversion source",
            )
    rows = d["rows"]
    refs = prior["matrices"]
    check(len(rows) == len(refs) == 80, "Incomplete model")
    before = [r["candidates"]["84"]["loss"] / r["energy"] for r in refs]
    after = [summary(r, s, i) for i, (r, s) in enumerate(zip(rows, refs, strict=True))]
    check(
        len({r["candidates"]["stripe"]["words"] for r in rows}) == 80,
        "Repeated word sequence",
    )
    stats = control.compare(before, after)
    histograms = {}
    for label, group in (("up", rows[::2]), ("down", rows[1::2]), ("all", rows)):
        histograms[label] = scaled(
            [sum(r["histogram"][j] for r in group) for j in range(256)]
        )
    total = score.model_bytes([84] * 80) + BYTES
    check(
        histograms["all"]["bytes"] == BYTES
        and score.BUDGET * 8 == 3 * ELEMENTS
        and total <= score.BUDGET,
        "Exceeded three bits",
    )
    return {
        "error": stats,
        "bytes": total,
        "bpw": total * 8 / ELEMENTS,
        "remaining": score.BUDGET - total,
        "scales": histograms,
    }


def verify(folder, inputs, git):
    parent, _ = control.verify(inputs / "matrix-grid", inputs, git)
    data = ev.read(folder / "fit.json")
    result = audit(data, parent, git)
    check(result == ev.read(folder / "summary.json"), "Stale summary")
    return data, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git)[1])
