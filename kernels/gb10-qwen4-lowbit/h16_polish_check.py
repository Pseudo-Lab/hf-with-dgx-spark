"""Check weight-only H16 refits against the original model cache on a CPU."""

import argparse
import csv
import io
import math
from pathlib import Path

import evidence as ev
import h16_shards_check as shards
import retrieval_check

SOURCES = shards.SOURCES | {"h16_polish_run.py", "h16_polish_check.py"}
SHARDS = shards.OUT
OUT = ev.OUT.parent / "h16-polish"
ORDER = ("stored", "scales", "joint")
PAIRS = (("stored", "scales"), ("scales", "joint"), ("stored", "joint"))


def pair(earlier, later, cells, panels, scales):
    ev.check(
        set(cells)
        == {"panels", "improved", "plain_improved", "scale", "gain", "signs", "changed"}
        and all(type(v) is int and v >= 0 for v in cells.values())
        and cells["panels"] == panels
        and cells["plain_improved"] <= cells["improved"] <= panels
        and cells["improved"] <= cells["changed"] <= 128 * cells["improved"]
        and max(cells[k] for k in ("gain", "scale", "signs")) <= cells["improved"]
        and cells["improved"] <= cells["gain"] + cells["scale"] + cells["signs"]
        and (not scales or not cells["signs"]),
        "Invalid changes to panels",
    )
    a, b = earlier["buffers"], later["buffers"]
    ev.check(
        (a["base.scale"] != b["base.scale"]) == bool(cells["scale"])
        and (a["code"] != b["code"]) == bool(cells["gain"] + cells["signs"])
        and (earlier["decoded"] != later["decoded"]) == bool(cells["improved"])
        and later["sse"] <= earlier["sse"]
        and later["weighted_sse"] <= earlier["weighted_sse"]
        and (later["sse"] < earlier["sse"]) == bool(cells["plain_improved"])
        and (later["weighted_sse"] < earlier["weighted_sse"])
        == bool(cells["improved"]),
        "Inconsistent refit errors or packed signatures",
    )


def item(row, prior):
    ev.check(
        all(row[k] == prior[k] for k in ("layer", "expert", "part", "input_sha256"))
        and row["prior"] == prior["prior"][1],
        "Changed packed sample",
    )
    original = prior["shard"]
    methods = row["methods"]
    ev.check(
        set(methods) == set(ORDER)
        and set(row["pairs"]) == {a + "-" + b for a, b in PAIRS},
        "Missing refit control",
    )
    for name, data in methods.items():
        tensors = data["buffers"]
        ev.check(
            set(tensors) == set(original) - {"decoded"}
            and data["decoded"] == data["rust"] == data["triton"]
            and data["bytes"] == prior["bytes"]
            and all(ev.finite(data[k]) and data[k] > 0 for k in ("weighted_sse", "sse"))
            and ev.finite(data["seconds"])
            and data["seconds"] >= 0
            and (data["seconds"] == 0) == (name == "stored"),
            "Different restoration or payload size",
        )
        for k, digest in {**tensors, "decoded": data["decoded"]}.items():
            ev.sha(digest)
            if name == "stored" or k not in ("code", "base.scale", "decoded"):
                ev.check(digest == original[k], "Unexpected change to " + k)
    panels = (1024 * 2048 if row["part"] == "gate_up" else 2048 * 512) // 128
    for a, b in PAIRS:
        pair(methods[a], methods[b], row["pairs"][a + "-" + b], panels, b == "scales")
    ab, bc, ac = (row["pairs"][a + "-" + b] for a, b in PAIRS)
    ev.check(
        max(ab["improved"], bc["improved"])
        <= ac["improved"]
        <= ab["improved"] + bc["improved"]
        and bc["signs"] == ac["signs"],
        "Inconsistent two-step changes",
    )


def summary(rows):
    for part in ("gate_up", "down", "all"):
        sel = [x for x in rows if part in (x["part"], "all")]
        for a, b in PAIRS:
            delta = [x["pairs"][a + "-" + b] for x in sel]
            cells = {"part": part, "from": a, "to": b, "matrices": len(sel)}
            for k in (
                "panels",
                "improved",
                "plain_improved",
                "scale",
                "gain",
                "signs",
                "changed",
            ):
                cells[k] = sum(c[k] for c in delta)
            old = [r["methods"][a] for r in sel]
            new = [r["methods"][b] for r in sel]
            cells.update(
                bytes=sum(r["bytes"] for r in new),
                seconds=math.fsum(r["seconds"] for r in new),
            )
            for k in ("weighted_sse", "sse"):
                before = math.fsum(x[k] for x in old)
                after = math.fsum(x[k] for x in new)
                cells[k + "_before"] = before
                cells[k + "_after"] = after
                cells[k + "_ratio"] = after / before
                cells[k + "_wins"] = sum(
                    x[k] > y[k] for x, y in zip(old, new, strict=True)
                )
            yield cells


def audit(data, control, *, git):
    retrieval_check.provenance(data, control, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        data["shards"]
        == control["verified"]
        == ev.fingerprint({k: v for k, v in control.items() if k != "verified"})
        and data["cache"] == control["cache"]
        and len(control["rows"]) == len(data["rows"]) == 80,
        "Different sample source",
    )
    for row, prior in zip(data["rows"], control["rows"], strict=True):
        item(row, prior)
    rows = list(summary(data["rows"]))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--shards", type=Path, default=SHARDS)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    body = audit(
        ev.read(a.folder / "weights.json"), ev.read(a.shards / "shards.json"), git=a.git
    )
    dest = a.folder / "summary.csv"
    if a.write:
        dest.write_text(body)
    ev.check(dest.read_bytes() == body.encode(), "Stale H16 refit results")
    print(body, end="")
