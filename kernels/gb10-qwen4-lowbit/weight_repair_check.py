"""Validate the calibration-free expert repair experiment without NumPy or CUDA."""

import argparse
import math
import re
from pathlib import Path

import budgets
import evidence as ev
import pair_model_check as model
import summarize
import walsh_grid_check as grid

OUT = ev.OUT.parent / "weight-repair"
GEOMETRY = (("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512))
SOURCES = (
    *grid.SOURCES,
    "weight_repair.py",
    "weight_repair.rs",
    "weight_repair_check.py",
)
RANKS = {"2": [1, 4, 8, 14, 32, 64], "3": [1, 4, 8, 14]}
SAMPLE = "e62fd6eb851d660ee09933a7614896de3c1b605039974611438153c13c31b23c"


def choose(layer):
    return 4 * ((17 * layer + 5) % 64) + (3 * layer + 3) % 4


def tables(inputs, *, git):
    data = ev.read(inputs / "walsh-grid/fit.json")
    grid.audit(data, grid.references(inputs, git=git), git=git)
    return data


def storage(b, rank):
    ev.check(b in RANKS and type(rank) is int and rank >= 0, "Invalid budget")
    per = sum((m + k) // 8 + 2 for _, m, k in GEOMETRY)
    extra = rank * 256 * 40 * per
    base = model.size("packed" + b, scheme="cross128")
    n = base + extra
    return {
        "payload": n,
        "extra": extra,
        "bpw": 8 * n / budgets.PARAMETERS,
        "expert_bpw": int(b) + 7 / 8 + 8 * extra / budgets.EXPERTS,
    }


METHODS = ("binary", "sparse", "pages")


def validated(values, count):
    ev.sha(values["sha256"])
    loss = values["loss"]
    peak = values["max"]
    hits = values["exact"]
    ev.check(
        type(loss) is float
        and math.isfinite(loss)
        and loss > 0
        and type(peak) is float
        and 0 < peak <= 16
        and type(hits) is int
        and 0 <= hits < count
        and peak**2 <= loss + 1e-12 <= (count - hits) * peak**2 + 1e-9,
        "Invalid distortion",
    )


def matrix(b, row, op):
    _, m, k = GEOMETRY[op]
    n = m * k
    ev.sha(row["words"])
    ev.check(
        type(row["energy"]) is float and 0 < row["energy"] <= n * 64, "Missing energy"
    )
    base = row["base"]
    validated(base, n)
    ev.check(len(row["steps"]) == len(RANKS[b]), "Missing budget")
    for step, rank in zip(row["steps"], RANKS[b], strict=True):
        ev.check(set(step) == set(METHODS), "Missing method")
        size = rank * ((m + k) // 8 + 2)
        for method in METHODS:
            score = step[method]
            ev.sha(score["side"])
            validated(score, n)
            if method != "binary":
                nfix = (size - (2 * (n // 65536) if method == "pages" else 0)) // 4
                ev.check(
                    score["max"] <= base["max"]
                    and score["loss"] <= base["loss"]
                    and base["exact"] <= score["exact"] <= base["exact"] + nfix,
                    "Invalid sparse correction",
                )


def compare(rows, index, method):
    values = [r["steps"][index][method] for r in rows]
    base_loss = math.fsum(r["base"]["loss"] for r in rows)
    loss = math.fsum(r["loss"] for r in values)
    return {
        "loss": loss,
        "gain": 100 * (1 - loss / base_loss),
        "better": sum(
            s["loss"] < r["base"]["loss"] for r, s in zip(rows, values, strict=True)
        ),
        "peak": max(s["max"] for s in values),
        "exact": sum(s["exact"] for s in values),
    }


def report(b, rows):
    for i, row in enumerate(rows):
        matrix(b, row, i % 2)
    output = {"bytes": {str(r): storage(b, r) for r in [0, *RANKS[b]]}}
    ev.check(
        all(v["bpw"] <= 4 and v["expert_bpw"] <= 4 for v in output["bytes"].values()),
        "Budget exceeded",
    )
    for label, part in [("gate_up", rows[::2]), ("down", rows[1::2]), ("all", rows)]:
        scores = {
            "energy": math.fsum(r["energy"] for r in part),
            "loss": math.fsum(r["base"]["loss"] for r in part),
            "peak": max(r["base"]["max"] for r in part),
            "exact": sum(r["base"]["exact"] for r in part),
        }
        for j, rank in enumerate(RANKS[b]):
            step = {name: compare(part, j, name) for name in METHODS}
            step["pages_over_binary"] = sum(
                r["steps"][j]["pages"]["loss"] < r["steps"][j]["binary"]["loss"]
                for r in part
            )
            scores[str(rank)] = step
        output[label] = scores
    return output


def audit(data, book, *, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed record",
    )
    ev.check(
        data["parent"] == book["verified"]
        and data["model"] == ev.REVISION
        and data["sets"].keys() == RANKS.keys()
        and re.fullmatch("[0-9a-f]{40}", data["revision"])
        and set(data["source"]) == set(SOURCES),
        "Wrong source",
    )
    for name, h in data["source"].items():
        ev.sha(h)
        if git:
            ev.check(
                h == summarize.historical(data["revision"], ev.HERE / name),
                "Driver changed",
            )
    ev.check(
        len(data["samples"]) == 80 and ev.fingerprint(data["samples"]) == SAMPLE,
        "Different sample",
    )
    for i, (layer, expert, op, digest) in enumerate(data["samples"]):
        ev.sha(digest)
        ev.check(
            (layer, op) == divmod(i, 2)
            and expert == choose(layer)
            and (expert - 3 * layer - op) % 4 >= 2,
            "Wrong expert",
        )
    ev.check(
        all(len(rows) == 80 for rows in data["sets"].values()), "Missing projection"
    )
    for a, b in zip(*data["sets"].values(), strict=True):
        ev.check(a["energy"] == b["energy"], "Source mismatch")
    return {b: report(b, rows) for b, rows in data["sets"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    parser.add_argument("--git", action="store_true")
    a = parser.parse_args()
    stats = audit(
        ev.read(a.folder / "result.json"), tables(a.inputs, git=a.git), git=a.git
    )
    ev.check(stats == ev.read(a.folder / "summary.json"), "Different report")
    print("checked 80 expert matrices, two grids and 2400 repairs")
