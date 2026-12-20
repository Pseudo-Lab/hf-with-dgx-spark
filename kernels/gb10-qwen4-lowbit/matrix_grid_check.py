"""Check weight-only table selection, independent splits and 80 full matrices."""

import argparse
import hashlib
import math
import re
import struct
from pathlib import Path

import evidence as ev
import lane_fit_check as panel
import radix_check as base
import radix_score_check as score
import summarize
from evidence import check

MODES = ("fixed", "normalized", "weighted", "local")
SPLITS = ("third", "last")
STEPS = (0, 1, 2, 4, 8, 16, 32)
SOURCES = set(score.SOURCES) | {
    "matrix_grid.rs",
    "matrix_grid.py",
    "matrix_grid_check.py",
    "fit_p4.rs",
    "lane_fit.py",
    "radix_score_check.py",
    "p4_fit.py",
    "walsh_grid.py",
}
OUT = ev.OUT.parent / "matrix-grid"


def inputs(folder, git):
    raw, books, plan = score.verify(folder, git)
    ref = ev.read(folder / "radix-fit/fit.json")
    return raw, books, ref, plan


def select(trials):
    check(set(trials) == set(MODES), "Missing training mode")
    choices = []
    for name, d in trials.items():
        steps = (0,) if name == "fixed" else STEPS
        check(len(d["trace"]) == len(steps), "Wrong training length")
        for step, z in zip(steps, d["trace"], strict=True):
            check(
                len(z) == 5
                and type(z[0]) is int
                and z[0] == step
                and all(ev.finite(x) and 0 < x < 1 for x in z[1:]),
                "Invalid training score",
            )
        best = min(d["trace"], key=lambda t: (t[3], t[0]))
        check(type(d["step"]) is int and d["step"] == best[0], "Changed stopping step")
        ev.sha(d["book"])
        choices.append((best[3], best[0], name))
    return min(choices)[-1]


def pad(levels):
    check(len(levels) == 84, "Wrong radix")
    book = levels + [levels[i % 16] for i in range(84, 128)]
    base.verify_active(book, 84)
    return book


def digest(grids):
    check(len(grids) == 80, "Missing table")
    h = hashlib.sha256()
    for grid in grids:
        pad(grid)
        for row in grid:
            h.update(struct.pack("<4H", *row))
    return h.hexdigest()


def compare(before, after):
    check(
        len(before) == len(after) == 80
        and all(ev.finite(z) and 0 < z < 1 for z in before + after),
        "Invalid normalized loss",
    )

    def mean(values, side):
        if side is None:
            return math.fsum((2 - i % 2) * v for i, v in enumerate(values)) / 120
        return math.fsum(values[side::2]) / 40

    values = {}
    for label, side in (("both", None), ("up", 0), ("down", 1)):
        a, b = (mean(x, side) for x in (before, after))
        values[label] = {"before": a, "after": b, "reduction": 1 - b / a}
    return values | {"wins": sum(a > b for a, b in zip(before, after, strict=True))}


def trial(a, b):
    for r, t in zip(a["rows"], b["rows"], strict=True):
        check(
            len(t) == 6
            and r[0] == t[0]
            and r[3] == t[3]
            and 0 < t[1] < t[0]
            and 0 < t[2] < 2 * t[0]
            and type(t[4]) is int
            and 0 <= t[4] <= t[3]
            and t[5] == 0,
            "Changed held-out sample",
        )
    tags = b["tags"]
    check(
        len(tags) == 84
        and all(type(n) is int and n >= 0 for n in tags)
        and sum(tags) == 819200
        and sum(tags[1::2]) == sum(r[4] for r in b["rows"]),
        "Invalid tag counts",
    )
    ev.sha(b["words"])
    comp = compare(*[[r[1] / r[0] for r in data["rows"]] for data in (a, b)])
    return comp | {
        "pooled": math.fsum(r[1] for r in b["rows"])
        / math.fsum(r[0] for r in b["rows"])
    }


def screen(d, grid, ref):
    records = d["sets"]
    winner = select(records)
    check(d["winner"] == winner, "Changed choice")
    check(
        records["fixed"]["book"] == digest([grid[:84]] * 80)
        and records[winner]["book"] == digest(d["levels"]),
        "Selected tables changed",
    )
    check(
        records["fixed"]["trace"][0] == records["local"]["trace"][0]
        and records["normalized"]["trace"][0] == records["weighted"]["trace"][0],
        "Unmatched start",
    )
    scales = d["scales"]
    check(
        len(scales) == 80
        and all(ev.finite(x) and x > 0 for row in scales for x in row),
        "Invalid scale",
    )
    power = math.fsum(row[0] for row in scales) / 6553600
    for i, (energy, s) in enumerate(scales):
        count = 64 * (512 if i % 2 else 2048)
        check(
            math.isclose(s * s * power, energy / count, rel_tol=1e-12), "RMS mismatch"
        )
    results = {}
    for key in SPLITS:
        baseline = ref["sets"]["84"][key]
        check(baseline == records["fixed"][key], "Fixed CPU encoder mismatch")
        results[key] = {name: trial(baseline, r[key]) for name, r in records.items()}
    return results


def full(rows, anchor, plan, levels, base_grid):
    before = []
    after = []
    seen = set()
    for i, (item, old) in enumerate(zip(rows, anchor["rows"], strict=True)):
        check(
            all(item[k] == old[k] for k in ("layer", "side", "input", "energy"))
            and set(item["candidates"]) == set(old["candidates"]),
            "Different full input",
        )
        a = old["candidates"]
        b = item["candidates"]
        check(all(a[k] == b[k] for k in a if k != "84"), "Other banks differ")
        ev.sha(b["84"]["words"])
        seen.add(b["84"]["words"])
        check(
            set(b["84"]) == {"words", "loss"} and ev.finite(b["84"]["loss"]),
            "Invalid 84-row score",
        )
        if levels[i] == base_grid[:84]:
            check(a["84"] == b["84"], "Changed control table")
        before.append(a["84"]["loss"] / old["energy"])
        after.append(b["84"]["loss"] / old["energy"])
    check(len(seen) == 80, "Duplicate streams")
    results = compare(before, after)
    control = plan["modes"]["84"]
    check(
        results["both"]["before"] == control["score"]
        and control["bytes"] == score.model_bytes([84] * 80) <= score.BUDGET,
        "Changed reference or budget",
    )
    return results | {"bytes": control["bytes"], "bpw": control["bpw"]}


def audit(d, refs, git):
    anchor, books, ref, plan = refs
    check(
        d["parents"] == [anchor["verified"], ref["verified"]]
        and d["inputs"] == panel.INPUTS
        and d["model"] == ev.REVISION
        and re.fullmatch("[0-9a-f]{40}", d["revision"])
        and set(d["source"]) == SOURCES
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Different model, input or fit",
    )
    for key, value in d["source"].items():
        ev.sha(value)
        if git:
            check(
                summarize.historical(d["revision"], ev.HERE / key) == value,
                "Different fitting source",
            )
    summary = screen(d, books["84"], ref)
    return {
        "samples": summary,
        "winner": d["winner"],
        "full": full(d["matrices"], anchor, plan, d["levels"], books["84"]),
    }


def verify(folder, root, git):
    data = ev.read(folder / "fit.json")
    result = audit(data, inputs(root, git), git)
    check(result == ev.read(folder / "summary.json"), "Changed summary")
    return data, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    _, summary = verify(a.folder, a.inputs, a.git)
    print(summary["winner"], summary["full"])
