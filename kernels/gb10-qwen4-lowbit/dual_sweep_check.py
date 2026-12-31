"""Offline coverage, provenance and agreement checks for the full stripe sweep."""

import argparse
import hashlib
import re
import struct
from pathlib import Path

import dual_kernel_check as kernel
import evidence as ev
import summarize

OUT = ev.OUT.parent / "dual-sweep"
SOURCES = kernel.dual.SOURCES | {
    "dual_kernel_check.py",
    "dual_sweep.py",
    "dual_sweep_check.py",
}
SCHEMES = ("stripe", "dual")


def inputs(root, git):
    control, old, _ = kernel.dual.inputs(root, git)
    new, _ = kernel.inputs(root, git)
    return control, old, new


def selection(i, n, k):
    b = hashlib.shake_256(("gb10/stripe/v1/" + str(i)).encode()).digest(n * 2)
    data = b"".join(
        struct.pack("<H", v % (4 * k)) for (v,) in struct.iter_unpack("<H", b)
    )
    return hashlib.sha256(data).hexdigest()


def integer(n, limit):
    return type(n) is int and 0 <= n <= limit


def verify_row(row, i, refs):
    n, k = (2048, 2048) if i % 2 == 0 else (4096, 512)
    a, b = refs
    ev.check(
        row["matrix"] == i
        and row["source"] == a["input"] == b["input"]
        and row["scales"] == a["scales"] == b["scales"]
        and row["picks"] == selection(i, n, k),
        "Unexpected sampled stripe",
    )
    ev.sha(row["sample"])
    for name, r in zip(SCHEMES, refs, strict=True):
        x = row[name]
        ev.sha(x["actual"])
        ev.check(
            x["actual"] == x["expected"]
            and x["input"] == r["candidates"][name]["words"]
            and x["groups"] == 4 * n
            and len(x["tags"]) == 84
            and all(integer(q, 4 * n) for q in x["tags"])
            and sum(x["tags"]) == 4 * n
            and all(integer(x[key], 4 * n) for key in ("tree", "ties", "tree_ties"))
            and x["tree_ties"] <= min(x["tree"], x["ties"])
            and x["ties"] + x["tree"] - x["tree_ties"] <= 4 * n,
            "Wrong word or missing groups",
        )
    ev.check(
        integer(row["word_changes"], 4 * n)
        and integer(row["tag_changes"], row["word_changes"])
        and (row["stripe"]["actual"] == row["dual"]["actual"])
        == (row["word_changes"] == 0),
        "Invalid count of changed tags",
    )
    return n


def audit(d, refs, git):
    ev.check(
        d["model"] == ev.REVISION
        and re.fullmatch("[0-9a-f]{40}", d["revision"])
        and d["parents"] == [x["verified"] for x in refs]
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
        and set(d["source"]) == SOURCES
        and len(d["rows"]) == 80,
        "Wrong model or source",
    )
    for k, v in d["source"].items():
        ev.sha(v)
        if git:
            ev.check(
                summarize.historical(d["revision"], ev.HERE / k) == v, "Different sweep"
            )
    rows = d["rows"]
    n = sum(
        verify_row(r, i, [q["rows"][i] for q in refs[1:]]) for i, r in enumerate(rows)
    )
    ev.check(
        n == 245760
        and all(len({r[k] for r in rows}) == 80 for k in ("sample", "picks")),
        "Incomplete independent samples",
    )
    out = {"stripes": n, "groups_per_scheme": 4 * n, "weights_per_scheme": 32 * n}
    for k in ("word_changes", "tag_changes"):
        out[k] = sum(r[k] for r in rows)
    for label in SCHEMES:
        hist = [sum(r[label]["tags"][i] for r in rows) for i in range(84)]
        out[label] = {
            k: sum(r[label][k] for r in rows) for k in ("ties", "tree", "tree_ties")
        }
        out[label].update(
            min_tag_count=min(hist),
            max_tag_count=max(hist),
            distinct=sum(t > 0 for t in hist),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "measure.json"), inputs(a.inputs, a.git), a.git)
    ev.check(result == ev.read(a.folder / "summary.json"), "Changed summary")
    print(result)
