"""Replay the prefix, selection rule and sample comparison for the longer fit."""

import argparse
import hashlib
import re
from pathlib import Path

import dual_grid_check as dual
import evidence as ev
import summarize

NAME = "walsh-half"
OUT = ev.OUT.parent / "dual-long"
SOURCES = dual.SOURCES | {"dual_long.py", "dual_long_check.py"}


def inputs(root, git):
    control = dual.single.verify(root / "matrix-grid", root, git)[0]
    previous = dual.verify(root / "dual-grid", root, git)[0]
    ev.check(
        previous["winner"] == NAME and previous["sets"][NAME]["step"] == 512,
        "Wrong starting point",
    )
    return control, previous


def selection(d, base):
    h = d["digests"]
    original = base["sets"][NAME]
    ev.check(
        set(h) == {"prefix", "end", "next", NAME} and h["prefix"] == original["digest"],
        "Changed 512-step grid",
    )
    for value in h.values():
        ev.sha(value)
    last = d["end"]
    ev.check(
        type(last) is int
        and 512 <= last <= 8192
        and type(d["fixed"]) is bool
        and d["fixed"] == (h["end"] == h["next"])
        and (d["fixed"] or last == 8192),
        "Invalid stop",
    )
    steps = sorted(set(dual.STEPS) | set(range(640, last + 1, 128)) | {last})
    trace = d["trace"]
    ev.check(
        trace[: len(dual.STEPS)] == original["trace"] and len(trace) == len(steps),
        "Prefix mismatch",
    )
    for i, t in zip(steps, trace, strict=True):
        ev.check(
            len(t) == 5
            and type(t[0]) is int
            and t[0] == i
            and all(ev.finite(v) and 0 < v < 1 for v in t[1:]),
            "Invalid loss",
        )
    winner = min(trace, key=lambda t: (t[3], t[0]))
    ev.check(
        type(d["step"]) is int and winner[0] == d["step"] and len(d["levels"]) == 80,
        "Changed selection",
    )
    data = bytes(base["sign"] + base["bank"]) + b"".join(
        dual.levels(g) for g in d["levels"]
    )
    ev.check(
        hashlib.sha256(data).hexdigest() == h[NAME]
        and (d["step"] != 512 or h[NAME] == h["prefix"])
        and (d["step"] != last or h[NAME] == h["end"]),
        "Different table",
    )
    return 1 - winner[3] / original["trace"][-1][3]


def audit(d, base, git):
    ev.check(
        d["parent"] == base["verified"]
        and d["model"] == ev.REVISION
        and re.fullmatch("[a-f0-9]{40}", d["revision"])
        and set(d["source"]) == SOURCES
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Wrong run",
    )
    for k, v in d["source"].items():
        ev.sha(v)
        if git:
            ev.check(
                summarize.historical(d["revision"], ev.HERE / k) == v,
                "Different implementation",
            )
    ev.check(d["scalar_groups"] == {"third": 640, "last": 640}, "Unverified endpoints")
    out = {
        "screen_reduction": selection(d, base),
        "end": d["end"],
        "fixed": d["fixed"],
        "step": d["step"],
    }
    for name in dual.single.SPLITS:
        out[name] = dual.single.trial(base["sets"][NAME][name], d[name])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "fit.json"), inputs(a.inputs, a.git)[1], a.git)
    ev.check(result == ev.read(a.folder / "summary.json"), "Stale summary")
    print(result)
