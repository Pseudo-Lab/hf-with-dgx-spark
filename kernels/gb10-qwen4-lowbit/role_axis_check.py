"""Recompute byte budgets and matched errors for 80 real Qwen4 expert matrices."""

import argparse
import hashlib
import math
import re
from pathlib import Path

import cyclic_check as cyclic
import evidence as ev
import ring_pairs_check as pairs
import summarize

MOMENTS = "torch-ext/gb10_qwen4_lowbit/moments.py"
SOURCES = (
    "role_axis_check.py",
    "role_axis.py",
    "role_axis_run.py",
    MOMENTS,
    "cyclic_check.py",
)
OUT = ev.OUT.parent / "role-axis"
SUFFIXES = ("one", "sign", "trits")
TRANSFORMS = ("native", "walsh")
AXES = ("out", "in")


def tag(transform, axis, suffix):
    return f"{transform}.{axis}.{suffix}"


def control():
    d = ev.read(pairs.OUT / "sample.json")
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed prior",
    )
    cyclic.validate(d["rows"])
    return d


def header(d, anchor, git):
    ev.check(
        re.fullmatch("[0-9a-f]{40}", d["commit"])
        and d["revision"] == ev.REVISION
        and d["control"] == anchor["verified"]
        and set(d["source"]) == set(SOURCES)
        and len(d["sign_mask"]) == 512
        and hashlib.sha256(bytes.fromhex(d["sign_mask"])).hexdigest()
        == "16285cfca7b823c8343950ac1c68f5a41b70f58e205774c8624b27e1639bf3dd",
        "Different source or basis",
    )
    for k, sha in d["source"].items():
        ev.sha(sha)
        if git:
            ev.check(
                summarize.historical(d["commit"], ev.HERE / k) == sha, "Changed code"
            )


def size(m, k, axis, suffix):
    if axis == "in":
        m, k = k, m
    trits = 2 + (k + 4) // 5
    extra = {"one": 0, "sign": 2 + (k + 7) // 8, "trits": trits}
    return m * (trits + extra[suffix])


def validate(row, prior, part, layer):
    ev.check(
        row["part"] == prior["part"] == part
        and row["layer"] == prior["layer"] == layer
        and row["expert"] == prior["expert"] == cyclic.index(layer)
        and row["raw"] == prior["input_sha256"],
        "Changed BF16 sample",
    )
    ev.sha(row["gain"])
    for a, b in zip(
        row["energy"], (prior["energy"], prior["weighted_energy"]), strict=True
    ):
        ev.check(
            ev.finite(a) and a > 0 and math.isclose(a, b, rel_tol=2e-6),
            "Changed input energy",
        )
    m, k = next((m, k) for name, m, k in cyclic.PARTS if name == part)
    required = {tag(t, a, s) for t in TRANSFORMS for a in AXES for s in SUFFIXES}
    ev.check(set(row["variants"]) == required, "Missing axis")
    for key, data in row["variants"].items():
        _, axis, suffix = key.split(".")
        ev.check(
            type(data["bytes"]) is int and data["bytes"] == size(m, k, axis, suffix),
            "Wrong payload size",
        )
        ev.sha(data["packed"])
        ev.sha(data["decoded"])
        ev.check(
            len(data["sse"]) == 2 and all(ev.finite(v) and v > 0 for v in data["sse"]),
            "Invalid squared error",
        )


def choose(axis, part):
    if axis == "role":
        return "out" if part == "gate_up" else "in"
    if axis == "reverse":
        return "in" if part == "gate_up" else "out"
    return axis


def total(rows, old, transform, axis, suffix):
    def get(r):
        return r["variants"][tag(transform, choose(axis, r["part"]), suffix)]

    selected = list(map(get, rows))
    n = sum(r["values"] for r in old)
    size = sum(r["bytes"] for r in selected) + (256 if transform == "walsh" else 0)
    return {
        "bytes": size,
        "bpw": 8 * size / n,
        "relative": [
            math.fsum(y["sse"][j] for y in selected)
            / math.fsum(r["energy"][j] for r in rows)
            for j in (0, 1)
        ],
        "wins_vs_w2": sum(
            y["sse"][1] < r["weighted_sse"][-1]
            for y, r in zip(selected, old, strict=True)
        ),
        "wins_vs_reverse": sum(
            y["sse"][1]
            < r["variants"][
                tag(
                    transform,
                    "out" if choose(axis, r["part"]) == "in" else "in",
                    suffix,
                )
            ]["sse"][1]
            for y, r in zip(selected, rows, strict=True)
        ),
    }


def report(d, anchor, git):
    header(d, anchor, git)
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed payload",
    )
    all_rows = d["rows"]
    ev.check(len(all_rows) == 80, "Missing matrix")
    for index, row in enumerate(all_rows):
        validate(row, anchor["rows"][index * 2], cyclic.PARTS[index % 2][0], index // 2)
        ev.check(
            row["gain"] == all_rows[index - index % 2]["gain"], "Changed layer gain"
        )
    result = {}
    for part in ("gate_up", "down", "all"):
        rows = [r for r in all_rows if part in ("all", r["part"])]
        prev = [r for r in anchor["rows"] if part in ("all", r["part"])]
        result[part] = items = {}
        for b in (2, 3):
            old = prev[b - 2 :: 2]
            ev.check(all(r["bits"] == b for r in old), "Wrong control order")
            size = sum(r["bytes"] for r in old)
            items["w" + str(b)] = {
                "bytes": size,
                "bpw": 8 * size / sum(r["values"] for r in old),
                "relative": [
                    math.fsum(r[p + "sse"][-1] for r in old)
                    / math.fsum(r[p + "energy"] for r in old)
                    for p in ("", "weighted_")
                ],
            }
        for t in TRANSFORMS:
            for a in (*AXES, "role", "reverse") if part == "all" else AXES:
                for s in SUFFIXES:
                    items[tag(t, a, s)] = total(rows, prev[::2], t, a, s)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    summary = report(ev.read(a.folder / "sample.json"), control(), a.git)
    ev.check(summary == ev.read(a.folder / "summary.json"), "Changed aggregate")
    for name, item in summary["all"].items():
        if "role" in name or name in ("w2", "w3"):
            print(name, round(item["bpw"], 6), round(item["relative"][1], 8))


if __name__ == "__main__":
    main()
