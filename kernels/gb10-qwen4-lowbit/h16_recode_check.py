"""Compare new W3 digits against the identical previous H16 refit on a CPU."""

import argparse
import csv
import io
import math
from pathlib import Path

import evidence as ev
import h16_polish_check as previous
import retrieval_check

OUT = ev.OUT.parent / "h16-recode"
SOURCES = previous.SOURCES | {"h16_recode_run.py", "h16_recode_check.py"}
SEARCHES = ("blind", "plain", "analytic", "mixed")
METHODS = ("joint", "repeat", *SEARCHES, "alternating")
PAIRS = tuple(("joint", k) for k in METHODS[1:]) + (("mixed", "alternating"),)
COUNTS = (
    "panels",
    "improved",
    "plain_improved",
    "scale",
    "gain",
    "signs",
    "changed",
    "paths",
    "symbols",
    "recoded",
    "low",
    "high",
)
LOSSES = ("weighted_sse", "sse")


def movement(a, b, counts, panels, paths):
    check = ev.check
    t = counts
    c = t["improved"]
    r = t["recoded"]
    check(
        set(t) == set(COUNTS)
        and all(type(v) is int and 0 <= v for v in t.values())
        and t["panels"] == panels
        and t["plain_improved"] <= c <= panels
        and c <= t["changed"] <= 128 * c
        and r <= t["paths"] <= r * 4
        and t["paths"] <= t["symbols"] <= t["paths"] * 32
        and max(t["low"], t["high"]) <= r <= t["low"] + t["high"]
        and max(r, t["scale"], t["gain"], t["signs"])
        <= c
        <= r + t["scale"] + t["gain"] + t["signs"],
        "Inconsistent path or panel accounting",
    )
    for metric, changed in zip(LOSSES, (c, t["plain_improved"]), strict=True):
        check(
            a[metric] >= b[metric] and (a[metric] > b[metric]) == bool(changed),
            "Error increased or did not match changed panels",
        )
    for key, changed in (
        ("base.low", t["low"]),
        ("base.high", t["high"]),
        ("base.scale", t["scale"]),
        ("code", t["gain"] + t["signs"]),
    ):
        check(
            (a["buffers"][key] != b["buffers"][key]) == bool(changed),
            "Inconsistent packed field " + key,
        )
    check((a["decoded"] != b["decoded"]) == bool(c), "Inconsistent payload change")
    if paths == "fixed":
        check(not r, "Changed W3 digits in the fixed-path control")
    if paths == "only":
        check(
            c == r and not (t["scale"] or t["gain"] or t["signs"]),
            "Changed correction during path-only search",
        )


def item(row, control):
    ev.check(
        all(
            row[k] == control[k]
            for k in ("layer", "expert", "part", "prior", "input_sha256")
        ),
        "Changed expert sample",
    )
    methods = row["methods"]
    baseline = control["methods"]["joint"]
    ev.check(
        set(methods) == set(METHODS)
        and row["pairs"].keys() == {a + "-" + b for a, b in PAIRS},
        "Incomplete controls",
    )
    for name, m in methods.items():
        ev.check(
            set(m) == set(baseline)
            and m["buffers"].keys() == baseline["buffers"].keys()
            and m["bytes"] == baseline["bytes"]
            and all(
                m["buffers"][k] == baseline["buffers"][k]
                for k in ("base.bias", "base.column", "tag")
            )
            and m["decoded"] == m["rust"] == m["triton"]
            and all(ev.finite(m[k]) and m[k] > 0 for k in (*LOSSES, "seconds")),
            "Changed weight layout, input metadata or decoded bits",
        )
        for sha in (*m["buffers"].values(), m["decoded"]):
            ev.sha(sha)
        if name == "joint":
            ev.check(
                all(m[k] == baseline[k] for k in baseline if k != "seconds"),
                "Different starting H16 refit",
            )
    n = control["pairs"]["stored-joint"]["panels"]
    for a, b in PAIRS:
        kind = (
            "only"
            if b in SEARCHES
            else "fixed"
            if b == "repeat" or a == "mixed"
            else "both"
        )
        movement(methods[a], methods[b], row["pairs"][a + "-" + b], n, kind)
    x, y, z = (
        row["pairs"][k]
        for k in ("joint-mixed", "mixed-alternating", "joint-alternating")
    )
    ev.check(
        max(x["improved"], y["improved"])
        <= z["improved"]
        <= x["improved"] + y["improved"]
        and all(x[k] == z[k] for k in ("paths", "symbols", "low", "high", "recoded"))
        and all(y[k] == z[k] for k in ("scale", "gain", "signs")),
        "Discontinuous alternation",
    )


def summary(rows):
    for part in ("gate_up", "down", "all"):
        group = [r for r in rows if part in ("all", r["part"])]
        for a, b in PAIRS:
            cells = {"part": part, "from": a, "to": b, "matrices": len(group)}
            diffs = [r["pairs"][a + "-" + b] for r in group]
            cells.update({k: sum(t[k] for t in diffs) for k in COUNTS})
            old = [r["methods"][a] for r in group]
            new = [r["methods"][b] for r in group]
            cells.update(
                bytes=sum(r["bytes"] for r in new),
                seconds=math.fsum(r["seconds"] for r in new),
            )
            for metric in LOSSES:
                left = math.fsum(r[metric] for r in old)
                right = math.fsum(r[metric] for r in new)
                cells[metric + "_before"] = left
                cells[metric + "_after"] = right
                cells[metric + "_ratio"] = right / left
                cells[metric + "_wins"] = sum(
                    x[metric] > y[metric] for x, y in zip(old, new, strict=True)
                )
            yield cells


def audit(data, control, shards, *, git):
    previous.audit(control, shards, git=git)
    retrieval_check.provenance(data, control, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        data["cache"] == control["cache"]
        and data["control"] == control["verified"]
        and len(data["rows"]) == 80,
        "Different source cache or sample",
    )
    for row, prev in zip(data["rows"], control["rows"], strict=True):
        item(row, prev)
    rows = list(summary(data["rows"]))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def arguments(p):
    p.add_argument("--control", type=Path, default=previous.OUT)
    p.add_argument("--shards", type=Path, default=previous.SHARDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    text = audit(
        ev.read(a.folder / "weights.json"),
        ev.read(a.control / "weights.json"),
        ev.read(a.shards / "shards.json"),
        git=a.git,
    )
    out = a.folder / "summary.csv"
    if a.write:
        out.write_text(text)
    ev.check(out.read_bytes() == text.encode(), "Stale H16 trellis results")
    print(text, end="")
